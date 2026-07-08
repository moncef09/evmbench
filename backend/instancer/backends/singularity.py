import asyncio
import os
import shlex
import signal
import time
from pathlib import Path

from instancer.backends.abc import BackendABC, StartWorkerOptions, StartWorkerResult
from instancer.core.config import settings


WORKER_TIMEOUT_S = int(os.environ.get('EVM_BENCH_CODEX_TIMEOUT_SECONDS', '10800'))

# Allowlist, not os.environ.copy(): the `singularity` binary itself depends on
# module-provided vars (LD_LIBRARY_PATH, etc.) beyond just PATH/cache dirs, but the
# instancer's own process environment holds DB/RabbitMQ DSNs and internal service
# tokens the worker has no business seeing. Deliberately excludes LC_CTYPE/LC_ALL:
# an SSH-forwarded host LC_CTYPE=UTF-8 (not a valid locale name by itself) breaks
# perl/postgres-style tooling inside the container if it leaks through -- confirmed
# live in Task 2/5. Locale is set explicitly and correctly further below instead.
_SINGULARITY_RUNTIME_VARS = (
    'PATH', 'HOME', 'USER', 'LOGNAME', 'LD_LIBRARY_PATH',
    'SINGULARITY_CACHEDIR', 'SINGULARITY_TMPDIR',
    'APPTAINER_CACHEDIR', 'APPTAINER_TMPDIR',
)


def _proc_start_time(pid: int) -> int | None:
    try:
        with open(f'/proc/{pid}/stat') as f:
            return int(f.read().split()[21])  # field 22: starttime (jiffies since boot)
    except FileNotFoundError:
        return None


class SingularityBackend(BackendABC):
    def __init__(self, args: dict[str, str]) -> None:
        super().__init__(args)
        self.sif_path = args.get('worker_sif') or settings.INSTANCER_WORKER_IMAGE
        # worker_init_dir: host path to the checked-out backend/docker/worker/ directory.
        # Required because /tmp/init.py (the image's own Dockerfile CMD path) is NOT
        # reliably reachable via `singularity exec` on this cluster's Singularity 3.6.4 --
        # /tmp is always overridden at runtime (host-shared without --containall, or a
        # fresh empty tmpfs with --containall), hiding whatever the image baked there
        # either way. Confirmed live in Task 5. We bind our own git checkout's copy of
        # init.py to a fresh mount point instead and invoke it from there.
        self.worker_init_dir = args['worker_init_dir']
        default_exec_args = (
            f'--containall --writable-tmpfs --bind {self.worker_init_dir}:/mnt/host_init'
        )
        self.exec_args: list[str] = shlex.split(args.get('exec_args', default_exec_args))
        self.command: list[str] = shlex.split(args.get('command', 'python3 /mnt/host_init/init.py'))
        self.state_dir = Path(args['state_dir'])  # e.g. run/$SLURM_JOB_ID
        self.pid_dir = self.state_dir / 'worker_pids'
        self.log_dir = self.state_dir / 'worker_logs'
        self.pid_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.max_conc = int(args.get('max_concurrency', os.environ.get('SLURM_CPUS_PER_TASK', '4')))
        self._watchers: set[asyncio.Task] = set()

    async def start_worker(self, options: StartWorkerOptions) -> StartWorkerResult:
        # Minimal explicit base env via an allowlist -- do NOT os.environ.copy(): the
        # instancer process environment holds DB/RabbitMQ DSNs and internal service
        # tokens the worker has no business seeing.
        worker_env = {k: v for k, v in os.environ.items() if k in _SINGULARITY_RUNTIME_VARS}
        worker_env.update({
            # Locale fix (Task 2/5): force a locale the container image actually has
            # (confirmed via `locale -a` inside the image), instead of inheriting
            # whatever the host session's LC_CTYPE happens to be.
            'SINGULARITYENV_LANG': 'C.utf8',
            'SINGULARITYENV_LC_ALL': 'C.utf8',

            'SINGULARITYENV_SECRETSVC_HOST': settings.INSTANCER_SECRETSVC_HOST,
            'SINGULARITYENV_SECRETSVC_PORT': str(settings.INSTANCER_SECRETSVC_PORT),
            'SINGULARITYENV_SECRETSVC_REF': options.secret_ref,
            'SINGULARITYENV_SECRETSVC_TOKEN': settings.INSTANCER_SECRETS_TOKEN_RO.get_secret_value(),
            'SINGULARITYENV_RESULTSVC_HOST': settings.INSTANCER_RESULTSVC_HOST,
            'SINGULARITYENV_RESULTSVC_PORT': str(settings.INSTANCER_RESULTSVC_PORT),
            'SINGULARITYENV_RESULTSVC_JOB_TOKEN': options.result_token,
            'SINGULARITYENV_JOB_ID': options.job_id,
            'SINGULARITYENV_AGENT_ID': options.model,

            # Writable-path fix (Task 5): NOT SINGULARITYENV_HOME -- this Singularity
            # version rejects it outright ("Overriding HOME ... is not permitted").
            # The image also bakes AUDIT_DIR/SUBMISSION_DIR as fixed Docker ENV
            # defaults under the read-only /home/agent tree, which short-circuits
            # init.py's AGENT_DIR-based fallback -- so AGENT_DIR alone is not enough;
            # every one of these four must be set explicitly to the writable overlay.
            'SINGULARITYENV_AGENT_DIR': '/tmp/agent_home',
            'SINGULARITYENV_AUDIT_DIR': '/tmp/agent_home/audit',
            'SINGULARITYENV_SUBMISSION_DIR': '/tmp/agent_home/submission',
            'SINGULARITYENV_LOGS_DIR': '/tmp/agent_home/logs',
            'SINGULARITYENV_TMPDIR': '/tmp',
            'SINGULARITYENV_XDG_CACHE_HOME': '/tmp/.cache',
            'SINGULARITYENV_FOUNDRY_CACHE_PATH': '/tmp/foundry-cache',
        })
        if settings.INSTANCER_OAI_PROXY_BASE_URL:
            worker_env['SINGULARITYENV_OAI_PROXY_BASE_URL'] = settings.INSTANCER_OAI_PROXY_BASE_URL

        log_path = self.log_dir / f'{options.job_id}.log'
        cmd = ['singularity', 'exec', *self.exec_args, self.sif_path, *self.command]

        logf = open(log_path, 'w')
        proc = await asyncio.create_subprocess_exec(
            *cmd, stdout=logf, stderr=asyncio.subprocess.STDOUT,
            env=worker_env, start_new_session=True,  # new pgid, so we can killpg cleanly
        )
        started = _proc_start_time(proc.pid) or int(time.time())
        (self.pid_dir / f'{options.job_id}.pid').write_text(f'{proc.pid}:{started}')

        watcher = asyncio.create_task(self._watch(proc, options.job_id))
        self._watchers.add(watcher)
        watcher.add_done_callback(self._watchers.discard)

        return StartWorkerResult(worker_id=str(proc.pid))

    async def _watch(self, proc: asyncio.subprocess.Process, job_id: str) -> None:
        try:
            await asyncio.wait_for(proc.wait(), timeout=WORKER_TIMEOUT_S)
        except TimeoutError:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
            try:
                await asyncio.wait_for(proc.wait(), timeout=30)
            except TimeoutError:
                os.killpg(pgid, signal.SIGKILL)
        finally:
            (self.pid_dir / f'{job_id}.pid').unlink(missing_ok=True)

    async def running_workers(self) -> int:
        alive = 0
        for f in self.pid_dir.glob('*.pid'):
            try:
                pid_s, started_s = f.read_text().split(':')
                pid, started = int(pid_s), int(started_s)
            except ValueError:
                f.unlink(missing_ok=True)
                continue
            current = _proc_start_time(pid)
            if current is not None and current == started:
                alive += 1
            else:
                f.unlink(missing_ok=True)  # pid gone or reused by a different process
        return alive

    def default_max_concurrency(self) -> int | None:
        return self.max_conc

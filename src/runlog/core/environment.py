"""Where a run executed: OS, Python, CPU, GPUs, container image, and the git state of the code.

Every probe runs through an injectable runner, so tests never start real processes, and a probe
that is missing, fails or hangs leaves its field empty instead of failing the run.
"""

import platform
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

from runlog.schemas import Environment, GitInfo, GpuInfo

# Runs a command in a directory and returns its stdout, or None when it is missing or fails.
Runner = Callable[[Sequence[str], Path | None], str | None]

TIMEOUT_S = 5.0
NVIDIA_SMI = [
    "nvidia-smi",
    "--query-gpu=name,driver_version,memory.total",
    "--format=csv,noheader",
]
CPUINFO = Path("/proc/cpuinfo")


def run_command(args: Sequence[str], cwd: Path | None = None) -> str | None:
    """The real runner: stdout of a command that exits 0 within TIMEOUT_S, else None."""
    try:
        done = subprocess.run(
            list(args), cwd=cwd, capture_output=True, text=True, timeout=TIMEOUT_S, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def collect_environment(
    *,
    image: str | None = None,
    image_digest: str | None = None,
    dph: float | None = None,
    instance_id: str | None = None,
    runner: Runner = run_command,
) -> Environment:
    return Environment(
        os=platform.platform(),
        python=platform.python_version(),
        cpu=_cpu(runner),
        gpus=parse_gpus(runner(NVIDIA_SMI, None)),
        image=image,
        image_digest=image_digest,
        dph=dph,
        instance_id=instance_id,
    )


def git_info(path: Path, *, runner: Runner = run_command) -> GitInfo:
    """The commit checked out at `path` and whether the tree has changes; (None, None) when
    `path` is not inside a git repository."""
    commit = (runner(["git", "rev-parse", "HEAD"], path) or "").strip()
    if not commit:
        return GitInfo(commit=None, dirty=None)
    status = runner(["git", "status", "--porcelain"], path)
    return GitInfo(commit=commit, dirty=None if status is None else bool(status.strip()))


def parse_gpus(csv: str | None) -> list[GpuInfo]:
    """GPUs from `nvidia-smi --format=csv,noheader` lines ("H100, 550.54, 81559 MiB"), with
    identical cards counted once."""
    counts: dict[tuple[str, str | None, float | None], int] = {}
    for line in (csv or "").splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3 or not parts[0]:
            continue
        name, driver, memory = parts
        key = (name, driver or None, _memory_gb(memory))
        counts[key] = counts.get(key, 0) + 1
    return [
        GpuInfo(name=name, count=count, driver=driver, memory_gb=memory_gb)
        for (name, driver, memory_gb), count in counts.items()
    ]


def _memory_gb(memory: str) -> float | None:
    number, _, unit = memory.partition(" ")
    try:
        mib = float(number)
    except ValueError:  # "[N/A]" on some virtual GPUs
        return None
    return round(mib / 1024, 1) if unit == "MiB" and mib >= 0 else None


def _cpu(runner: Runner) -> str | None:
    if platform.system() == "Darwin":
        name = runner(["sysctl", "-n", "machdep.cpu.brand_string"], None)
    else:
        name = _linux_cpu()
    return (name or "").strip() or platform.machine() or None


def _linux_cpu() -> str | None:
    try:
        lines = CPUINFO.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for line in lines:
        key, _, value = line.partition(":")
        if key.strip() == "model name":
            return value
    return None

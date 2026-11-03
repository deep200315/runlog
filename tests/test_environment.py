import platform
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from runlog.core import environment
from runlog.core.environment import (
    NVIDIA_SMI,
    collect_environment,
    git_info,
    parse_gpus,
    run_command,
)
from runlog.schemas import GitInfo, GpuInfo


class FakeRunner:
    """Answers commands from a table and records what was asked."""

    def __init__(self, answers: dict[str, str | None]) -> None:
        self.answers = answers
        self.asked: list[tuple[list[str], Path | None]] = []

    def __call__(self, args: Sequence[str], cwd: Path | None) -> str | None:
        self.asked.append((list(args), cwd))
        return self.answers.get(" ".join(args))


SMI = " ".join(NVIDIA_SMI)


@pytest.mark.unit
def test_gpus_come_from_nvidia_smi_and_identical_cards_are_counted() -> None:
    runner = FakeRunner(
        {
            SMI: "NVIDIA H100 80GB HBM3, 550.54.15, 81559 MiB\n"
            "NVIDIA H100 80GB HBM3, 550.54.15, 81559 MiB\n"
            "NVIDIA L4, 550.54.15, 23034 MiB\n"
        }
    )
    env = collect_environment(runner=runner)
    assert env.gpus == [
        GpuInfo(name="NVIDIA H100 80GB HBM3", count=2, driver="550.54.15", memory_gb=79.6),
        GpuInfo(name="NVIDIA L4", count=1, driver="550.54.15", memory_gb=22.5),
    ]
    assert (NVIDIA_SMI, None) in runner.asked


@pytest.mark.unit
def test_no_nvidia_smi_means_no_gpus() -> None:
    assert collect_environment(runner=FakeRunner({})).gpus == []


@pytest.mark.unit
def test_unreadable_gpu_lines_are_skipped_and_unknown_memory_is_none() -> None:
    gpus = parse_gpus("garbage\n\n, 1, 2 MiB\nA10, , [N/A]\nT4, 535, 15360 GiB\n")
    assert gpus == [
        GpuInfo(name="A10", count=1, driver=None, memory_gb=None),
        GpuInfo(name="T4", count=1, driver="535", memory_gb=None),
    ]


@pytest.mark.unit
def test_os_python_and_given_image_fields_are_recorded() -> None:
    env = collect_environment(
        image="vastai/pytorch:2.5",
        image_digest="sha256:abc",
        dph=0.42,
        instance_id="123",
        runner=FakeRunner({}),
    )
    assert env.os == platform.platform()
    assert env.python == platform.python_version()
    assert (env.image, env.image_digest, env.dph, env.instance_id) == (
        "vastai/pytorch:2.5",
        "sha256:abc",
        0.42,
        "123",
    )


@pytest.mark.unit
def test_cpu_on_macos_comes_from_sysctl(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    runner = FakeRunner({"sysctl -n machdep.cpu.brand_string": "Apple M6\n"})
    assert collect_environment(runner=runner).cpu == "Apple M6"


@pytest.mark.unit
def test_cpu_on_linux_comes_from_proc_cpuinfo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor\t: 0\nmodel name\t: AMD EPYC 7742 64-Core Processor\n")
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(environment, "CPUINFO", cpuinfo)
    assert collect_environment(runner=FakeRunner({})).cpu == "AMD EPYC 7742 64-Core Processor"


@pytest.mark.unit
@pytest.mark.parametrize("cpuinfo_text", [None, "processor\t: 0\nFeatures\t: fp asimd\n"])
def test_cpu_falls_back_to_the_machine_type(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cpuinfo_text: str | None
) -> None:
    cpuinfo = tmp_path / "cpuinfo"
    if cpuinfo_text is not None:
        cpuinfo.write_text(cpuinfo_text)
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(environment, "CPUINFO", cpuinfo)
    assert collect_environment(runner=FakeRunner({})).cpu == "aarch64"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("status", "dirty"), [("", False), (" M src/app.py\n?? new.py\n", True), (None, None)]
)
def test_git_info_reads_commit_and_dirty_flag(status: str | None, dirty: bool | None) -> None:
    runner = FakeRunner({"git rev-parse HEAD": "abc123\n", "git status --porcelain": status})
    assert git_info(Path("/repo"), runner=runner) == GitInfo(commit="abc123", dirty=dirty)
    assert all(cwd == Path("/repo") for _, cwd in runner.asked)


@pytest.mark.unit
def test_git_info_outside_a_repository_is_unknown() -> None:
    assert git_info(Path("/nowhere"), runner=FakeRunner({})) == GitInfo(commit=None, dirty=None)


@pytest.mark.integration
@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_git_info_on_a_real_repository(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    assert git_info(tmp_path) == GitInfo(commit=None, dirty=None)
    git("init", "-q")
    (tmp_path / "a.txt").write_text("a")
    git("add", "a.txt")
    git("commit", "-q", "-m", "first")
    clean = git_info(tmp_path)
    assert clean.dirty is False
    assert clean.commit is not None and len(clean.commit) == 40
    (tmp_path / "a.txt").write_text("b")
    assert git_info(tmp_path) == GitInfo(commit=clean.commit, dirty=True)


@pytest.mark.unit
def test_run_command_returns_stdout_of_a_successful_command() -> None:
    assert run_command([sys.executable, "-c", "print('hi')"]) == "hi\n"


@pytest.mark.unit
def test_run_command_returns_none_on_failure_or_missing_program(tmp_path: Path) -> None:
    assert run_command([sys.executable, "-c", "raise SystemExit(3)"]) is None
    assert run_command(["runlog-no-such-program"]) is None
    assert run_command([sys.executable, "-c", "pass"], tmp_path / "missing") is None


@pytest.mark.unit
def test_run_command_gives_up_on_a_hung_command(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def hang(args: list[str], **kwargs: Any) -> None:
        seen.update(kwargs)
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", hang)
    assert run_command(NVIDIA_SMI) is None
    assert seen["timeout"] == environment.TIMEOUT_S

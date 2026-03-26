#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
LOG_PATH = REPO_ROOT / "logs" / f"mlx_sleep_queue_{time.strftime('%Y%m%d_%H%M%S')}.txt"
TRAINER_PATH = str(REPO_ROOT / "train_gpt_mlx.py")


@dataclass(frozen=True)
class Job:
    name: str
    script: Path
    timeout_seconds: int


JOBS = [
    Job(
        "record_combo_10l_leaky_wd_local10",
        REPO_ROOT / "mlx_variants" / "record_combo_10l_leaky_wd_local10.py",
        90 * 60,
    ),
    Job(
        "record_combo_10l_leaky_wd_gptqlite_local10",
        REPO_ROOT / "mlx_variants" / "record_combo_10l_leaky_wd_gptqlite_local10.py",
        90 * 60,
    ),
    Job(
        "record_20260320_11l_efficient_proxy_local10",
        REPO_ROOT / "mlx_variants" / "record_20260320_11l_efficient_proxy_local10.py",
        2 * 60 * 60,
    ),
    Job(
        "record_20260320_11l_xsa4_proxy_local10",
        REPO_ROOT / "mlx_variants" / "record_20260320_11l_xsa4_proxy_local10.py",
        2 * 60 * 60,
    ),
    Job(
        "record_20260322_ema_gptqlite_proxy_local10",
        REPO_ROOT / "mlx_variants" / "record_20260322_ema_gptqlite_proxy_local10.py",
        2 * 60 * 60,
    ),
]


def log(message: str) -> None:
    stamped = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(stamped, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(stamped + "\n")


def active_trainers() -> list[str]:
    result = subprocess.run(
        ["pgrep", "-fal", TRAINER_PATH],
        capture_output=True,
        text=True,
        check=False,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def wait_for_idle() -> None:
    while True:
        running = active_trainers()
        if not running:
            log("No active MLX trainer detected. Starting queued work.")
            return
        log("Waiting for existing trainer to finish: " + " | ".join(running))
        time.sleep(60)


def terminate_process(proc: subprocess.Popen[bytes], name: str) -> int:
    log(f"{name}: timeout reached; sending SIGTERM")
    proc.terminate()
    try:
        return proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        log(f"{name}: still alive after SIGTERM; sending SIGKILL")
        proc.kill()
        return proc.wait()


def run_job(job: Job) -> int:
    if not job.script.exists():
        log(f"{job.name}: missing script {job.script}")
        return 127
    log(f"{job.name}: starting {job.script.name} with timeout={job.timeout_seconds // 60}m")
    start = time.time()
    next_heartbeat = start + 300
    proc = subprocess.Popen([str(PYTHON), str(job.script)], cwd=REPO_ROOT)
    while True:
        return_code = proc.poll()
        if return_code is not None:
            elapsed_min = (time.time() - start) / 60.0
            log(f"{job.name}: finished exit_code={return_code} elapsed={elapsed_min:.1f}m")
            return return_code
        now = time.time()
        if now - start > job.timeout_seconds:
            return terminate_process(proc, job.name)
        if now >= next_heartbeat:
            elapsed_min = (now - start) / 60.0
            log(f"{job.name}: still running elapsed={elapsed_min:.1f}m")
            next_heartbeat = now + 300
        time.sleep(15)


def main() -> int:
    log(f"Queue log: {LOG_PATH}")
    log("Queued jobs: " + ", ".join(job.name for job in JOBS))
    wait_for_idle()
    overall_status = 0
    for job in JOBS:
        status = run_job(job)
        if status != 0 and overall_status == 0:
            overall_status = status
    log(f"Queue complete overall_status={overall_status}")
    return overall_status


if __name__ == "__main__":
    raise SystemExit(main())

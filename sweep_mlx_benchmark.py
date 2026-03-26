#!/usr/bin/env python3
from __future__ import annotations

import csv
import os
import re
import statistics
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv" / "bin" / "python"
TRAIN_SCRIPT = ROOT / "train_gpt_mlx.py"
LOG_DIR = ROOT / "logs"

TRAIN_RE = re.compile(
    r"step:(?P<step>\d+)/(?P<iterations>\d+)\s+train_loss:(?P<train_loss>[0-9.]+)\s+"
    r"train_time:(?P<train_time_ms>[0-9.]+)ms step_avg:(?P<step_avg_ms>[0-9.]+)ms tok_s:(?P<tok_s>[0-9.]+)"
)
DONE_RE = re.compile(
    r"benchmark_only_complete step:(?P<step>\d+)/(?P<iterations>\d+)\s+"
    r"train_time:(?P<train_time_ms>[0-9.]+)ms step_avg:(?P<step_avg_ms>[0-9.]+)ms"
)


@dataclass(frozen=True)
class Experiment:
    train_batch_tokens: int
    grad_accum_steps: int
    mlx_max_microbatch_tokens: int
    mlx_eager_eval: int

    @property
    def microbatch_tokens(self) -> int:
        return self.train_batch_tokens // self.grad_accum_steps

    @property
    def slug(self) -> str:
        return (
            f"tb{self.train_batch_tokens}_ga{self.grad_accum_steps}_"
            f"mb{self.mlx_max_microbatch_tokens}_e{self.mlx_eager_eval}"
        )


def build_experiments() -> list[Experiment]:
    experiments: list[Experiment] = []
    by_batch = {
        32_768: [8, 4],
        65_536: [8, 4, 2],
    }
    max_micro_candidates = [4_096, 8_192, 16_384, 32_768]
    for train_batch_tokens, grad_accum_options in by_batch.items():
        for grad_accum_steps in grad_accum_options:
            microbatch_tokens = train_batch_tokens // grad_accum_steps
            valid_caps = [cap for cap in max_micro_candidates if cap <= microbatch_tokens]
            for mlx_eager_eval in (1, 0):
                for mlx_max_microbatch_tokens in valid_caps:
                    experiments.append(
                        Experiment(
                            train_batch_tokens=train_batch_tokens,
                            grad_accum_steps=grad_accum_steps,
                            mlx_max_microbatch_tokens=mlx_max_microbatch_tokens,
                            mlx_eager_eval=mlx_eager_eval,
                        )
                    )
    return experiments


def parse_log(log_path: Path) -> dict[str, object]:
    tok_s: list[float] = []
    step_avg_ms: list[float] = []
    completion_train_time_ms: float | None = None
    completion_step_avg_ms: float | None = None

    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if match := TRAIN_RE.search(line):
                tok_s.append(float(match.group("tok_s")))
                step_avg_ms.append(float(match.group("step_avg_ms")))
            if match := DONE_RE.search(line):
                completion_train_time_ms = float(match.group("train_time_ms"))
                completion_step_avg_ms = float(match.group("step_avg_ms"))

    if not tok_s:
        raise RuntimeError(f"No train metrics found in {log_path}")

    tail_tok_s = tok_s[-4:] if len(tok_s) >= 4 else tok_s
    tail_step_avg_ms = step_avg_ms[-4:] if len(step_avg_ms) >= 4 else step_avg_ms
    return {
        "mean_tok_s": statistics.mean(tail_tok_s),
        "median_tok_s": statistics.median(tail_tok_s),
        "mean_step_avg_ms": statistics.mean(tail_step_avg_ms),
        "final_step_avg_ms": tail_step_avg_ms[-1],
        "completion_train_time_ms": completion_train_time_ms,
        "completion_step_avg_ms": completion_step_avg_ms,
    }


def run_experiment(index: int, total: int, exp: Experiment, stamp: str) -> dict[str, object]:
    run_id = f"codex_mlxbench_{stamp}_{index:02d}_{exp.slug}"
    log_path = LOG_DIR / f"{run_id}.txt"
    env = os.environ.copy()
    env.update(
        {
            "RUN_ID": run_id,
            "ITERATIONS": "6",
            "WARMUP_STEPS": "2",
            "TRAIN_LOG_EVERY": "1",
            "VAL_LOSS_EVERY": "0",
            "VAL_BATCH_SIZE": "8192",
            "MAX_WALLCLOCK_SECONDS": "45",
            "BENCHMARK_ONLY": "1",
            "TRAIN_BATCH_TOKENS": str(exp.train_batch_tokens),
            "GRAD_ACCUM_STEPS": str(exp.grad_accum_steps),
            "MLX_MAX_MICROBATCH_TOKENS": str(exp.mlx_max_microbatch_tokens),
            "MLX_EAGER_EVAL": str(exp.mlx_eager_eval),
        }
    )

    print(
        f"[{index:02d}/{total:02d}] {exp.slug} "
        f"(microbatch={exp.microbatch_tokens})",
        flush=True,
    )
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(PYTHON), str(TRAIN_SCRIPT)],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        check=False,
    )
    wall_seconds = time.perf_counter() - t0

    result: dict[str, object] = {
        "run_id": run_id,
        "returncode": proc.returncode,
        "wall_seconds": round(wall_seconds, 3),
        "train_batch_tokens": exp.train_batch_tokens,
        "grad_accum_steps": exp.grad_accum_steps,
        "microbatch_tokens": exp.microbatch_tokens,
        "mlx_max_microbatch_tokens": exp.mlx_max_microbatch_tokens,
        "mlx_eager_eval": exp.mlx_eager_eval,
        "log_path": str(log_path),
    }
    if proc.returncode == 0 and log_path.exists():
        result.update(parse_log(log_path))
    return result


def main() -> None:
    if not PYTHON.exists():
        raise FileNotFoundError(f"Missing virtualenv python at {PYTHON}")
    if not TRAIN_SCRIPT.exists():
        raise FileNotFoundError(f"Missing training script at {TRAIN_SCRIPT}")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    experiments = build_experiments()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    results: list[dict[str, object]] = []

    for index, exp in enumerate(experiments, start=1):
        results.append(run_experiment(index, len(experiments), exp, stamp))

    csv_path = LOG_DIR / f"mlx_benchmark_sweep_{stamp}.csv"
    fieldnames = [
        "run_id",
        "returncode",
        "wall_seconds",
        "train_batch_tokens",
        "grad_accum_steps",
        "microbatch_tokens",
        "mlx_max_microbatch_tokens",
        "mlx_eager_eval",
        "mean_tok_s",
        "median_tok_s",
        "mean_step_avg_ms",
        "final_step_avg_ms",
        "completion_train_time_ms",
        "completion_step_avg_ms",
        "log_path",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    successful = [row for row in results if row.get("returncode") == 0 and row.get("mean_tok_s") is not None]
    successful.sort(key=lambda row: float(row["mean_tok_s"]), reverse=True)

    print()
    print(f"Wrote {csv_path}")
    print("Top configs by mean tail tok/s:")
    for row in successful[:10]:
        print(
            f"{row['mean_tok_s']:8.1f} tok/s  "
            f"tb={row['train_batch_tokens']:>5}  ga={row['grad_accum_steps']:>2}  "
            f"micro={row['microbatch_tokens']:>5}  cap={row['mlx_max_microbatch_tokens']:>5}  "
            f"eager={row['mlx_eager_eval']}"
        )


if __name__ == "__main__":
    main()

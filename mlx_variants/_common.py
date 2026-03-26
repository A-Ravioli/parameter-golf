#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINER = REPO_ROOT / "train_gpt_mlx.py"


def run_variant(name: str, env_overrides: dict[str, int | float | str]) -> None:
    merged = {
        "OUT_DIR": "logs",
        "MAX_WALLCLOCK_SECONDS": "300",
        "VAL_MAX_BATCHES": "64",
        "TRAIN_LOG_EVERY": "50",
        "VAL_LOSS_EVERY": "0",
    }
    merged.update({key: str(value) for key, value in env_overrides.items()})
    grad_accum_steps = int(merged.get("GRAD_ACCUM_STEPS", "8"))
    # Keep the truncated validation slice comparable when grad accumulation changes.
    merged.setdefault("VAL_BATCH_SIZE", str(8_192 * grad_accum_steps))
    merged.setdefault("RUN_ID", f"{name}_{time.strftime('%Y%m%d_%H%M%S')}")

    env = os.environ.copy()
    env.update(merged)
    os.chdir(REPO_ROOT)
    os.execvpe(str(sys.executable), [str(sys.executable), str(TRAINER)], env)

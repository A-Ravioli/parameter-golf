#!/usr/bin/env python3
from __future__ import annotations

from _common import run_variant


if __name__ == "__main__":
    run_variant(
        "mlx_smallbatch_default_local5",
        {
            "TRAIN_BATCH_TOKENS": 8_192,
            "GRAD_ACCUM_STEPS": 8,
            "WARMUP_STEPS": 5,
            "WARMDOWN_ITERS": 100,
        },
    )

#!/usr/bin/env python3
from __future__ import annotations

from _common import run_variant


if __name__ == "__main__":
    run_variant(
        "mlx_lowlr_fp16_local10",
        {
            "MAX_WALLCLOCK_SECONDS": 0,
            "ITERATIONS": 500,
            "TRAIN_BATCH_TOKENS": 8_192,
            "GRAD_ACCUM_STEPS": 8,
            "WARMUP_STEPS": 5,
            "WARMDOWN_ITERS": 100,
            "MATRIX_LR": 0.018,
            "SCALAR_LR": 0.018,
            "TIED_EMBED_LR": 0.028,
            "FP16_EMBED_EXPORT": 1,
        },
    )

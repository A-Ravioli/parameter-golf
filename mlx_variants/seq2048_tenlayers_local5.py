#!/usr/bin/env python3
from __future__ import annotations

from _common import run_variant


if __name__ == "__main__":
    run_variant(
        "mlx_seq2048_tenlayers_local5",
        {
            "TRAIN_SEQ_LEN": 2_048,
            "TRAIN_BATCH_TOKENS": 16_384,
            "GRAD_ACCUM_STEPS": 8,
            "WARMUP_STEPS": 5,
            "WARMDOWN_ITERS": 150,
            "MATRIX_LR": 0.018,
            "SCALAR_LR": 0.018,
            "TIED_EMBED_LR": 0.028,
            "FP16_EMBED_EXPORT": 1,
            "NUM_LAYERS": 10,
        },
    )

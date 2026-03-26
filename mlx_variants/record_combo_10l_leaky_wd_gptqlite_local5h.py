#!/usr/bin/env python3
from __future__ import annotations

from _common import run_variant


if __name__ == "__main__":
    run_variant(
        "mlx_record_combo_10l_leaky_wd_gptqlite_local5h",
        {
            "MAX_WALLCLOCK_SECONDS": 18_000,
            "ITERATIONS": 20_000,
            "TRAIN_BATCH_TOKENS": 8_192,
            "GRAD_ACCUM_STEPS": 8,
            "WARMUP_STEPS": 5,
            "WARMDOWN_ITERS": 4_000,
            "MATRIX_LR": 0.018,
            "SCALAR_LR": 0.018,
            "TIED_EMBED_LR": 0.028,
            "FP16_EMBED_EXPORT": 1,
            "NUM_LAYERS": 10,
            "MUON_WEIGHT_DECAY": 0.04,
            "ADAM_WEIGHT_DECAY": 0.01,
            "MLP_ACTIVATION": "leakyrelu2",
            "LEAKY_RELU_SLOPE": 0.5,
            "GPTQ_LITE_EXPORT": 1,
        },
    )

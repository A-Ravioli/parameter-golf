#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import psutil
import wandb


REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINER = REPO_ROOT / "train_gpt_mlx.py"
LOG_DIR = REPO_ROOT / "logs"
WANDB_DIR = LOG_DIR / "wandb"
TARGET_FINAL_BPB = 1.22436570
TARGET_PRE_BPB = 1.2172

STEP_RE = re.compile(
    r"step:(\d+)/(\d+) train_loss:(\S+) train_time:(\d+)ms step_avg:(\S+)ms tok_s:(\d+)"
)
VAL_RE = re.compile(
    r"step:(\d+)/(\d+) val_loss:(\S+) val_bpb:(\S+) train_time:(\d+)ms step_avg:(\S+)ms"
)
FINAL_RE = re.compile(r"final_int8_zlib_roundtrip_exact val_loss:(\S+) val_bpb:(\S+)")
SIZE_RE = re.compile(r"serialized_model_int8_zlib:(\d+) bytes")
VAL_TOKENS_RE = re.compile(r"val_loader:shards pattern=.* tokens:(\d+)")
MODEL_RE = re.compile(
    r"model_params:(\d+) vocab_size:(\d+) layers:(\d+) dim:(\d+) heads:(\d+) kv_heads:(\d+) seq_len:(\d+)"
)
ITER_RE = re.compile(
    r"iterations:(\d+) train_batch_tokens:(\d+) grad_accum_steps:(\d+) .* val_batch_size:(\d+) .* max_wallclock_seconds:(\S+)"
)
STOP_TARGET_RE = re.compile(
    r"stopping_early: val_bpb_target target:(\S+) reached:(\S+) train_time:(\d+)ms step:(\d+)/(\d+)"
)


@dataclass
class BaselineConfig:
    run_id: str
    iterations: int = 20_000
    val_loss_every: int = 200
    val_batch_size: int = 524_288
    train_batch_tokens: int = 524_288
    grad_accum_steps: int = 8
    train_seq_len: int = 1024
    vocab_size: int = 1024
    num_layers: int = 9
    model_dim: int = 512
    num_heads: int = 8
    num_kv_heads: int = 4
    mlp_mult: int = 2
    tie_embeddings: int = 1
    tied_embed_lr: float = 0.05
    train_log_every: int = 50
    max_wallclock_seconds: float = 0.0
    stop_on_val_bpb: float = TARGET_PRE_BPB
    data_path: str = "./data/datasets/fineweb10B_sp1024"
    tokenizer_path: str = "./data/tokenizers/fineweb_1024_bpe.model"
    out_dir: str = "logs"


@dataclass
class RuntimeMetrics:
    current_step: int = 0
    train_loss: float | None = None
    train_time_ms: int = 0
    step_avg_ms: float = 0.0
    tok_s: int = 0
    current_rss_mib: float = 0.0
    peak_rss_mib: float = 0.0
    tokens_seen: int = 0
    eval_passes: int = 0
    eval_tokens_seen: int = 0
    train_flops: float = 0.0
    eval_flops: float = 0.0
    total_flops: float = 0.0
    est_avg_train_tflops_s: float = 0.0
    latest_val_loss: float | None = None
    latest_val_bpb: float | None = None
    final_val_loss: float | None = None
    final_val_bpb: float | None = None
    quantized_bytes: int | None = None
    target_pre_bpb_reached: bool = False
    target_pre_bpb_step: int | None = None
    target_pre_bpb_train_time_ms: int | None = None


def transformer_forward_flops_per_token(cfg: BaselineConfig) -> float:
    d = cfg.model_dim
    t = cfg.train_seq_len
    h = cfg.num_heads
    kv_h = cfg.num_kv_heads
    d_head = d // h
    kv_dim = kv_h * d_head
    hidden = cfg.mlp_mult * d
    qkv_proj = 2.0 * d * (d + 2 * kv_dim)
    attn_out = 2.0 * d * d
    attn_quadratic = 4.0 * t * d
    mlp = 4.0 * d * hidden
    logits = 2.0 * d * cfg.vocab_size
    small_ops = 8.0 * d + 2.0 * hidden
    return cfg.num_layers * (qkv_proj + attn_out + attn_quadratic + mlp + small_ops) + logits


def training_flops_per_token(cfg: BaselineConfig) -> float:
    return 3.0 * transformer_forward_flops_per_token(cfg)


def validation_tokens_per_pass(cfg: BaselineConfig, val_token_count: int) -> int:
    val_batch_tokens = cfg.val_batch_size // cfg.grad_accum_steps
    val_batch_seqs = val_batch_tokens // cfg.train_seq_len
    total_seqs = val_token_count // cfg.train_seq_len
    total_batches = max((total_seqs + val_batch_seqs - 1) // val_batch_seqs, 1)
    processed_seqs = 0
    for batch_idx, batch_seq_start in enumerate(range(0, total_seqs, val_batch_seqs), start=1):
        if batch_idx > total_batches:
            break
        batch_seq_end = min(batch_seq_start + val_batch_seqs, total_seqs)
        processed_seqs += batch_seq_end - batch_seq_start
    return processed_seqs * cfg.train_seq_len


class MemorySampler(threading.Thread):
    def __init__(self, pid: int) -> None:
        super().__init__(daemon=True)
        self.process = psutil.Process(pid)
        self.peak_rss = 0
        self.current_rss = 0
        self.stop_event = threading.Event()

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                self.current_rss = self.process.memory_info().rss
                self.peak_rss = max(self.peak_rss, self.current_rss)
            except psutil.Error:
                break
            self.stop_event.wait(1.0)

    def stop(self) -> None:
        self.stop_event.set()


def dump_summary(path: Path, cfg: BaselineConfig, metrics: RuntimeMetrics, extra: dict | None = None) -> None:
    payload = {
        "config": asdict(cfg),
        "metrics": asdict(metrics),
    }
    if extra:
        payload.update(extra)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    WANDB_DIR.mkdir(parents=True, exist_ok=True)
    run_id = f"mlx_naive_baseline_tracked_{time.strftime('%Y%m%d_%H%M%S')}"
    cfg = BaselineConfig(run_id=run_id)
    wrapper_log = LOG_DIR / f"{run_id}_wrapper.txt"
    summary_json = LOG_DIR / f"{run_id}_summary.json"

    def wlog(msg: str) -> None:
        stamped = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(stamped, flush=True)
        with wrapper_log.open("a", encoding="utf-8") as f:
            print(stamped, file=f)

    env = os.environ.copy()
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "RUN_ID": cfg.run_id,
            "DATA_PATH": cfg.data_path,
            "TOKENIZER_PATH": cfg.tokenizer_path,
            "VOCAB_SIZE": str(cfg.vocab_size),
            "NUM_LAYERS": str(cfg.num_layers),
            "MODEL_DIM": str(cfg.model_dim),
            "NUM_HEADS": str(cfg.num_heads),
            "NUM_KV_HEADS": str(cfg.num_kv_heads),
            "MLP_MULT": str(cfg.mlp_mult),
            "TIE_EMBEDDINGS": str(cfg.tie_embeddings),
            "TIED_EMBED_LR": str(cfg.tied_embed_lr),
            "TRAIN_BATCH_TOKENS": str(cfg.train_batch_tokens),
            "TRAIN_SEQ_LEN": str(cfg.train_seq_len),
            "VAL_BATCH_SIZE": str(cfg.val_batch_size),
            "TRAIN_LOG_EVERY": str(cfg.train_log_every),
            "VAL_LOSS_EVERY": str(cfg.val_loss_every),
            "ITERATIONS": str(cfg.iterations),
            "MAX_WALLCLOCK_SECONDS": str(cfg.max_wallclock_seconds),
            "STOP_ON_VAL_BPB": str(cfg.stop_on_val_bpb),
            "OUT_DIR": cfg.out_dir,
        }
    )

    wandb_mode = os.environ.get("WANDB_MODE", "offline")
    wb = wandb.init(
        project=os.environ.get("WANDB_PROJECT", "parameter-golf-baselines"),
        entity=os.environ.get("WANDB_ENTITY") or None,
        name=run_id,
        dir=str(WANDB_DIR),
        mode=wandb_mode,
        config=asdict(cfg) | {"target_final_bpb": TARGET_FINAL_BPB, "target_pre_bpb": TARGET_PRE_BPB},
    )
    wlog(f"wandb_mode:{wandb_mode}")
    wlog(f"wandb_dir:{WANDB_DIR}")

    proc = subprocess.Popen(
        [str(REPO_ROOT / ".venv" / "bin" / "python"), str(TRAINER)],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    wlog(f"child_pid:{proc.pid}")
    sampler = MemorySampler(proc.pid)
    sampler.start()

    metrics = RuntimeMetrics()
    train_flops_per_token_est = training_flops_per_token(cfg)
    forward_flops_per_token_est = transformer_forward_flops_per_token(cfg)
    val_token_count = 0
    val_tokens_per_pass = 0

    dump_summary(
        summary_json,
        cfg,
        metrics,
        {
            "wrapper_log": str(wrapper_log),
            "wandb_mode": wandb_mode,
            "child_pid": proc.pid,
            "estimated_train_flops_per_token": train_flops_per_token_est,
            "estimated_forward_flops_per_token": forward_flops_per_token_est,
        },
    )

    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.rstrip("\n")
        print(line, flush=True)
        with wrapper_log.open("a", encoding="utf-8") as f:
            print(line, file=f)
        metrics.current_rss_mib = sampler.current_rss / (1024 * 1024)
        metrics.peak_rss_mib = sampler.peak_rss / (1024 * 1024)

        if not val_token_count:
            m = VAL_TOKENS_RE.search(line)
            if m:
                val_token_count = int(m.group(1))
                val_tokens_per_pass = validation_tokens_per_pass(cfg, val_token_count)

        step_match = STEP_RE.search(line)
        if step_match:
            metrics.current_step = int(step_match.group(1))
            metrics.train_loss = float(step_match.group(3))
            metrics.train_time_ms = int(step_match.group(4))
            metrics.step_avg_ms = float(step_match.group(5))
            metrics.tok_s = int(step_match.group(6))
            metrics.tokens_seen = metrics.current_step * cfg.train_batch_tokens
            metrics.train_flops = metrics.tokens_seen * train_flops_per_token_est
            metrics.eval_flops = metrics.eval_tokens_seen * forward_flops_per_token_est
            metrics.total_flops = metrics.train_flops + metrics.eval_flops
            metrics.current_rss_mib = sampler.current_rss / (1024 * 1024)
            metrics.peak_rss_mib = sampler.peak_rss / (1024 * 1024)
            if metrics.train_time_ms > 0:
                metrics.est_avg_train_tflops_s = metrics.train_flops / (metrics.train_time_ms / 1000.0) / 1e12
            dump_summary(summary_json, cfg, metrics)
            wb.log(
                {
                    "step": metrics.current_step,
                    "train/loss": metrics.train_loss,
                    "train/time_ms": metrics.train_time_ms,
                    "train/step_avg_ms": metrics.step_avg_ms,
                    "train/tok_s": metrics.tok_s,
                    "train/tokens_seen": metrics.tokens_seen,
                    "train/estimated_flops_total": metrics.train_flops,
                    "train/estimated_avg_tflops_s": metrics.est_avg_train_tflops_s,
                    "process/rss_mib": metrics.current_rss_mib,
                    "process/peak_rss_mib": metrics.peak_rss_mib,
                },
                step=metrics.current_step,
            )
            continue

        val_match = VAL_RE.search(line)
        if val_match:
            step = int(val_match.group(1))
            metrics.latest_val_loss = float(val_match.group(3))
            metrics.latest_val_bpb = float(val_match.group(4))
            metrics.train_time_ms = int(val_match.group(5))
            metrics.current_step = max(metrics.current_step, step)
            metrics.eval_passes += 1
            metrics.eval_tokens_seen = metrics.eval_passes * val_tokens_per_pass
            metrics.eval_flops = metrics.eval_tokens_seen * forward_flops_per_token_est
            metrics.total_flops = metrics.train_flops + metrics.eval_flops
            metrics.current_rss_mib = sampler.current_rss / (1024 * 1024)
            metrics.peak_rss_mib = sampler.peak_rss / (1024 * 1024)
            if not metrics.target_pre_bpb_reached and metrics.latest_val_bpb <= TARGET_PRE_BPB:
                metrics.target_pre_bpb_reached = True
                metrics.target_pre_bpb_step = step
                metrics.target_pre_bpb_train_time_ms = metrics.train_time_ms
            dump_summary(summary_json, cfg, metrics)
            wb.log(
                {
                    "step": step,
                    "val/loss": metrics.latest_val_loss,
                    "val/bpb": metrics.latest_val_bpb,
                    "val/eval_passes": metrics.eval_passes,
                    "val/eval_tokens_seen": metrics.eval_tokens_seen,
                    "compute/estimated_total_flops": metrics.total_flops,
                    "process/rss_mib": metrics.current_rss_mib,
                    "process/peak_rss_mib": metrics.peak_rss_mib,
                },
                step=step,
            )
            continue

        final_match = FINAL_RE.search(line)
        if final_match:
            metrics.final_val_loss = float(final_match.group(1))
            metrics.final_val_bpb = float(final_match.group(2))
            dump_summary(summary_json, cfg, metrics)
            wb.summary["final_val_loss"] = metrics.final_val_loss
            wb.summary["final_val_bpb"] = metrics.final_val_bpb
            wb.summary["target_final_bpb"] = TARGET_FINAL_BPB
            wb.summary["matched_or_beat_target_final_bpb"] = metrics.final_val_bpb <= TARGET_FINAL_BPB
            continue

        size_match = SIZE_RE.search(line)
        if size_match:
            metrics.quantized_bytes = int(size_match.group(1))
            dump_summary(summary_json, cfg, metrics)
            wb.summary["quantized_bytes"] = metrics.quantized_bytes
            continue

        stop_match = STOP_TARGET_RE.search(line)
        if stop_match:
            metrics.target_pre_bpb_reached = True
            metrics.target_pre_bpb_train_time_ms = int(stop_match.group(3))
            metrics.target_pre_bpb_step = int(stop_match.group(4))
            dump_summary(summary_json, cfg, metrics)
            continue

        if line.startswith("warmup_step:"):
            dump_summary(summary_json, cfg, metrics)

    return_code = proc.wait()
    sampler.stop()
    sampler.join(timeout=2.0)
    metrics.current_rss_mib = sampler.current_rss / (1024 * 1024)
    metrics.peak_rss_mib = sampler.peak_rss / (1024 * 1024)
    metrics.total_flops = metrics.train_flops + metrics.eval_flops
    dump_summary(summary_json, cfg, metrics, {"return_code": return_code})
    wb.summary["return_code"] = return_code
    wb.summary["peak_rss_mib"] = metrics.peak_rss_mib
    wb.summary["estimated_train_flops_total"] = metrics.train_flops
    wb.summary["estimated_eval_flops_total"] = metrics.eval_flops
    wb.summary["estimated_total_flops"] = metrics.total_flops
    wb.summary["target_pre_bpb_reached"] = metrics.target_pre_bpb_reached
    if metrics.target_pre_bpb_step is not None:
        wb.summary["target_pre_bpb_step"] = metrics.target_pre_bpb_step
    if metrics.target_pre_bpb_train_time_ms is not None:
        wb.summary["target_pre_bpb_train_time_ms"] = metrics.target_pre_bpb_train_time_ms
    wb.finish()
    wlog(f"return_code:{return_code}")
    wlog(f"summary_json:{summary_json}")
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())

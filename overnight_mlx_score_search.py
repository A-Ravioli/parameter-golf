#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


WORKDIR = Path(__file__).resolve().parent
LOG_DIR = WORKDIR / "logs"
PYTHON = WORKDIR / ".venv" / "bin" / "python"
TRAINER = WORKDIR / "train_gpt_mlx.py"


@dataclass(frozen=True)
class Idea:
    name: str
    hypothesis: str
    env: dict[str, int | float | str]
    warmdown_frac: float = 0.20
    warmup_steps: int = 5


IDEAS: list[Idea] = [
    Idea("anchor_base", "Re-test the best local recipe as the overnight anchor.", {}),
    Idea("warmdown_short", "Try a faster decay to see if the small-batch run benefits from earlier annealing.", {}, warmdown_frac=0.10),
    Idea("warmdown_long", "Try a gentler late decay while keeping the winning optimizer settings.", {}, warmdown_frac=0.30),
    Idea("warmdown_very_long", "Lean on a very long decay in case the local run is still undertrained.", {}, warmdown_frac=0.50),
    Idea("lr_lower", "Push LR slightly below the current winner to check if we are still a bit hot locally.", {"MATRIX_LR": 0.018, "SCALAR_LR": 0.018, "TIED_EMBED_LR": 0.028}),
    Idea("lr_higher", "Test whether the best run is slightly under-stepping and can absorb a modest LR bump.", {"MATRIX_LR": 0.022, "SCALAR_LR": 0.022, "TIED_EMBED_LR": 0.032}),
    Idea("embed_lr_high", "Keep matrix/scalar LR fixed but push the tied embedding faster.", {"TIED_EMBED_LR": 0.040}),
    Idea("embed_lr_low", "Back off the tied embedding LR in case the export-sensitive tensor wants a gentler schedule.", {"TIED_EMBED_LR": 0.025}),
    Idea("ga4_same_batch", "Use fewer accumulation steps at the same effective batch to change optimizer noise and step shape.", {"GRAD_ACCUM_STEPS": 4}),
    Idea("batch16384_ga8", "Test a slightly larger effective batch while keeping the rest of the winning recipe.", {"TRAIN_BATCH_TOKENS": 16384, "GRAD_ACCUM_STEPS": 8}),
    Idea("batch4096_ga4", "Test a smaller effective batch for more updates per token budget.", {"TRAIN_BATCH_TOKENS": 4096, "GRAD_ACCUM_STEPS": 4}),
    Idea("batch12288_ga6", "Probe a midpoint batch between 8192 and 16384.", {"TRAIN_BATCH_TOKENS": 12288, "GRAD_ACCUM_STEPS": 6}),
    Idea("batch16384_ga4", "Use a larger logical microbatch at 16k effective tokens.", {"TRAIN_BATCH_TOKENS": 16384, "GRAD_ACCUM_STEPS": 4}),
    Idea("batch24576_ga6", "Check whether modestly fewer optimizer updates can still pay off if gradients are cleaner.", {"TRAIN_BATCH_TOKENS": 24576, "GRAD_ACCUM_STEPS": 6}),
    Idea("ga2_same_batch", "Run the anchor batch with very low accumulation to alter gradient freshness.", {"GRAD_ACCUM_STEPS": 2}),
    Idea("muon97", "Raise Muon momentum a bit without going all the way to the record-run setting.", {"MUON_MOMENTUM": 0.97, "MUON_MOMENTUM_WARMUP_START": 0.90, "MUON_MOMENTUM_WARMUP_STEPS": 800}),
    Idea("muon99_longwarm", "Borrow the aggressive Muon momentum schedule seen in strong record runs.", {"MUON_MOMENTUM": 0.99, "MUON_MOMENTUM_WARMUP_START": 0.92, "MUON_MOMENTUM_WARMUP_STEPS": 1500}),
    Idea("gradclip_1", "Add moderate gradient clipping to stabilize the late phase.", {"GRAD_CLIP_NORM": 1.0}),
    Idea("gradclip_0_5", "Try stronger clipping in case local small-batch noise is still spiky.", {"GRAD_CLIP_NORM": 0.5}),
    Idea("muon_steps7", "Use a deeper Newton-Schulz backend for Muon updates.", {"MUON_BACKEND_STEPS": 7}),
    Idea("muon_wd_0_01", "Add light Muon weight decay to improve quantization-friendly weight scale.", {"MUON_WEIGHT_DECAY": 0.01}),
    Idea("muon_wd_0_02", "Use moderate Muon weight decay, a recurring pattern in top records.", {"MUON_WEIGHT_DECAY": 0.02}),
    Idea("muon_wd_0_04", "Push Muon weight decay to the stronger record-inspired setting.", {"MUON_WEIGHT_DECAY": 0.04}),
    Idea("muon_wd0_02_adam0_005", "Pair moderate Muon WD with light Adam WD on embeddings and control tensors.", {"MUON_WEIGHT_DECAY": 0.02, "ADAM_WEIGHT_DECAY": 0.005}),
    Idea("muon_wd0_04_adam0_01", "Pair stronger Muon WD with moderate Adam WD to test a quantization-friendly regime.", {"MUON_WEIGHT_DECAY": 0.04, "ADAM_WEIGHT_DECAY": 0.01}),
    Idea("ten_layers", "Spend remaining artifact budget on one extra transformer block.", {"NUM_LAYERS": 10}),
    Idea("ten_layers_wd", "Combine a 10-layer model with the most plausible regularizer knob from the records.", {"NUM_LAYERS": 10, "MUON_WEIGHT_DECAY": 0.02}),
    Idea("mlp3_batch4096", "Try a wider 3x MLP with a smaller batch to keep memory under control.", {"MLP_MULT": 3, "TRAIN_BATCH_TOKENS": 4096, "GRAD_ACCUM_STEPS": 4}),
    Idea("mlp3_wd_batch4096", "Combine the wider MLP with Muon WD, which helped similar record architectures.", {"MLP_MULT": 3, "TRAIN_BATCH_TOKENS": 4096, "GRAD_ACCUM_STEPS": 4, "MUON_WEIGHT_DECAY": 0.02}),
    Idea("seq2048_tenlayers_lowlr", "Try longer training context with an extra layer and lower LR, mirroring record-run direction in a local-friendly form.", {"TRAIN_SEQ_LEN": 2048, "TRAIN_BATCH_TOKENS": 16384, "GRAD_ACCUM_STEPS": 8, "NUM_LAYERS": 10, "MATRIX_LR": 0.018, "SCALAR_LR": 0.018, "TIED_EMBED_LR": 0.028}, warmdown_frac=0.30),
]

STAGES: list[dict[str, int | str]] = [
    {"name": "stage1", "iterations": 250, "val_max_batches": 64, "promote_top": 8},
    {"name": "stage2", "iterations": 500, "val_max_batches": 64, "promote_top": 3},
    {"name": "stage3", "iterations": 900, "val_max_batches": 128, "promote_top": 1},
    {"name": "full_eval", "iterations": 900, "val_max_batches": 0, "promote_top": 0},
]

BASE_ENV: dict[str, int | float | str] = {
    "OUT_DIR": "logs",
    "MAX_WALLCLOCK_SECONDS": 0,
    "VAL_LOSS_EVERY": 0,
    "TRAIN_LOG_EVERY": 50,
    "TRAIN_BATCH_TOKENS": 8192,
    "GRAD_ACCUM_STEPS": 8,
    "MATRIX_LR": 0.020,
    "SCALAR_LR": 0.020,
    "TIED_EMBED_LR": 0.030,
    "TRAIN_SEQ_LEN": 1024,
    "NUM_LAYERS": 9,
    "MLP_MULT": 2,
    "MLX_EAGER_EVAL": 1,
    "MLX_MAX_MICROBATCH_TOKENS": 8192,
    "FP16_EMBED_EXPORT": 1,
    "SEED": 1337,
}
BASE_VAL_BATCH_TOKENS = 8192

SUMMARY_FIELDS = [
    "search_id",
    "stage",
    "stage_index",
    "stage_position",
    "run_id",
    "idea_name",
    "hypothesis",
    "iterations",
    "warmup_steps",
    "warmdown_iters",
    "val_max_batches",
    "exit_code",
    "completed",
    "wall_seconds",
    "final_val_loss",
    "final_val_bpb",
    "artifact_bytes",
    "last_logged_step",
    "last_logged_iterations",
    "last_logged_val_loss",
    "last_logged_val_bpb",
    "last_train_loss",
    "last_tok_s",
    "log_path",
    "stdout_tail",
    "env_overrides_json",
]


def timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def stringify_env(env: dict[str, int | float | str]) -> dict[str, str]:
    return {key: str(value) for key, value in env.items()}


def build_run_env(idea: Idea, stage: dict[str, int | str]) -> tuple[dict[str, str], int, int]:
    env = dict(BASE_ENV)
    env.update(idea.env)
    iterations = int(stage["iterations"])
    grad_accum_steps = int(env["GRAD_ACCUM_STEPS"])
    warmdown_iters = max(1, int(round(iterations * idea.warmdown_frac)))
    if iterations > 1:
        warmdown_iters = min(warmdown_iters, iterations - 1)
    else:
        warmdown_iters = 0
    env["VAL_BATCH_SIZE"] = int(env.get("VAL_BATCH_SIZE", BASE_VAL_BATCH_TOKENS * grad_accum_steps))
    env["ITERATIONS"] = iterations
    env["WARMUP_STEPS"] = idea.warmup_steps
    env["WARMDOWN_ITERS"] = warmdown_iters
    env["VAL_MAX_BATCHES"] = int(stage["val_max_batches"])
    return stringify_env(env), iterations, warmdown_iters


def parse_log(log_path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "completed": False,
        "final_val_loss": "",
        "final_val_bpb": "",
        "artifact_bytes": "",
        "last_logged_step": "",
        "last_logged_iterations": "",
        "last_logged_val_loss": "",
        "last_logged_val_bpb": "",
        "last_train_loss": "",
        "last_tok_s": "",
    }
    if not log_path.exists():
        return result

    text = log_path.read_text(encoding="utf-8", errors="replace")

    final_match = re.search(r"final_int8_zlib_roundtrip_exact val_loss:(\S+) val_bpb:(\S+)", text)
    if final_match:
        result["completed"] = True
        result["final_val_loss"] = float(final_match.group(1))
        result["final_val_bpb"] = float(final_match.group(2))

    artifact_match = re.search(r"serialized_model_int8_zlib:(\d+) bytes", text)
    if artifact_match:
        result["artifact_bytes"] = int(artifact_match.group(1))

    val_matches = re.findall(r"step:(\d+)/(\d+) val_loss:(\S+) val_bpb:(\S+)", text)
    if val_matches:
        last_val = val_matches[-1]
        result["last_logged_step"] = int(last_val[0])
        result["last_logged_iterations"] = int(last_val[1])
        result["last_logged_val_loss"] = float(last_val[2])
        result["last_logged_val_bpb"] = float(last_val[3])

    train_matches = re.findall(r"step:(\d+)/(\d+) train_loss:(\S+).*?tok_s:(\d+)", text)
    if train_matches:
        last_train = train_matches[-1]
        result["last_train_loss"] = float(last_train[2])
        result["last_tok_s"] = int(last_train[3])
        if result["last_logged_step"] == "":
            result["last_logged_step"] = int(last_train[0])
            result["last_logged_iterations"] = int(last_train[1])

    return result


def write_summary_csv(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in SUMMARY_FIELDS})


def rank_key(row: dict[str, Any]) -> tuple[float, int]:
    final_val_bpb = row.get("final_val_bpb")
    artifact_bytes = row.get("artifact_bytes")
    bpb = float(final_val_bpb) if isinstance(final_val_bpb, (float, int)) else float("inf")
    size = int(artifact_bytes) if isinstance(artifact_bytes, int) else sys.maxsize
    return (bpb, size)


def log_runner_line(runner_log: Path, message: str) -> None:
    print(message, flush=True)
    with runner_log.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def run_one(
    search_id: str,
    stage: dict[str, int | str],
    stage_index: int,
    stage_position: int,
    stage_total: int,
    idea: Idea,
    runner_log: Path,
) -> dict[str, Any]:
    env_overrides, iterations, warmdown_iters = build_run_env(idea, stage)
    run_id = f"{search_id}_{stage['name']}_{stage_position:02d}_{idea.name}"
    env = os.environ.copy()
    env.update(env_overrides)
    env["RUN_ID"] = run_id
    log_path = LOG_DIR / f"{run_id}.txt"

    log_runner_line(
        runner_log,
        (
            f"[{stage['name']}] {stage_position:02d}/{stage_total:02d} {idea.name} "
            f"iters={iterations} warmdown={warmdown_iters} env={json.dumps(env_overrides, sort_keys=True)}"
        ),
    )

    started = time.time()
    proc = subprocess.run(
        [str(PYTHON), str(TRAINER)],
        cwd=WORKDIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    wall_seconds = round(time.time() - started, 2)
    stdout_lines = proc.stdout.splitlines()
    stdout_tail = "\n".join(stdout_lines[-30:])

    parsed = parse_log(log_path)
    result: dict[str, Any] = {
        "search_id": search_id,
        "stage": stage["name"],
        "stage_index": stage_index,
        "stage_position": stage_position,
        "run_id": run_id,
        "idea_name": idea.name,
        "hypothesis": idea.hypothesis,
        "iterations": iterations,
        "warmup_steps": idea.warmup_steps,
        "warmdown_iters": warmdown_iters,
        "val_max_batches": int(stage["val_max_batches"]),
        "exit_code": proc.returncode,
        "wall_seconds": wall_seconds,
        "log_path": str(log_path),
        "stdout_tail": stdout_tail,
        "env_overrides_json": json.dumps(env_overrides, sort_keys=True),
    }
    result.update(parsed)

    status = "ok" if result["completed"] else "incomplete"
    metric = result["final_val_bpb"] if result["final_val_bpb"] != "" else result["last_logged_val_bpb"]
    log_runner_line(
        runner_log,
        f"[{stage['name']}] {idea.name} exit={proc.returncode} status={status} metric={metric} wall={wall_seconds}s log={log_path.name}",
    )
    if stdout_tail:
        log_runner_line(runner_log, f"[{stage['name']}] {idea.name} stdout_tail:\n{stdout_tail}")

    return result


def main() -> int:
    if not PYTHON.exists():
        raise FileNotFoundError(f"Missing virtualenv python at {PYTHON}")
    if not TRAINER.exists():
        raise FileNotFoundError(f"Missing trainer at {TRAINER}")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    search_id = f"overnight_mlx_score_{timestamp()}"
    runner_log = LOG_DIR / f"{search_id}_runner.txt"
    summary_csv = LOG_DIR / f"{search_id}_summary.csv"
    summary_jsonl = LOG_DIR / f"{search_id}_results.jsonl"
    manifest_json = LOG_DIR / f"{search_id}_manifest.json"

    manifest = {
        "search_id": search_id,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": str(PYTHON),
        "trainer": str(TRAINER),
        "base_env": stringify_env(BASE_ENV),
        "stages": STAGES,
        "ideas": [asdict(idea) for idea in IDEAS],
        "notes": [
            "Stage1/2/3 use subset validation via VAL_MAX_BATCHES for faster local ranking.",
            "The final stage reruns the strongest config with full validation if the earlier stages complete.",
        ],
    }
    manifest_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    log_runner_line(runner_log, f"search_id:{search_id}")
    log_runner_line(runner_log, f"manifest:{manifest_json}")
    log_runner_line(runner_log, f"summary_csv:{summary_csv}")
    log_runner_line(runner_log, f"summary_jsonl:{summary_jsonl}")

    idea_by_name = {idea.name: idea for idea in IDEAS}
    active_ideas = list(IDEAS)
    all_results: list[dict[str, Any]] = []

    for stage_index, stage in enumerate(STAGES, start=1):
        if not active_ideas:
            log_runner_line(runner_log, f"[{stage['name']}] no active ideas remain; stopping early")
            break

        log_runner_line(runner_log, f"[{stage['name']}] starting with {len(active_ideas)} ideas")
        stage_results: list[dict[str, Any]] = []
        stage_total = len(active_ideas)
        for stage_position, idea in enumerate(active_ideas, start=1):
            result = run_one(search_id, stage, stage_index, stage_position, stage_total, idea, runner_log)
            all_results.append(result)
            stage_results.append(result)
            with summary_jsonl.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result, sort_keys=True) + "\n")
            write_summary_csv(all_results, summary_csv)
            log_runner_line(runner_log, f"[{stage['name']}] progress {stage_position}/{stage_total}")

        promote_top = int(stage["promote_top"])
        if promote_top <= 0:
            log_runner_line(runner_log, f"[{stage['name']}] final stage complete")
            break

        completed = [row for row in stage_results if row.get("completed")]
        ranked = sorted(completed, key=rank_key)
        if not ranked:
            log_runner_line(runner_log, f"[{stage['name']}] no completed runs to promote; stopping")
            break
        promoted_names = [row["idea_name"] for row in ranked[:promote_top]]
        active_ideas = [idea_by_name[name] for name in promoted_names]
        log_runner_line(runner_log, f"[{stage['name']}] promoted:{', '.join(promoted_names)}")

    completed_rows = [row for row in all_results if row.get("completed")]
    if completed_rows:
        best = min(completed_rows, key=rank_key)
        log_runner_line(
            runner_log,
            (
                f"best_run:{best['run_id']} idea:{best['idea_name']} stage:{best['stage']} "
                f"final_val_bpb:{best['final_val_bpb']} artifact_bytes:{best['artifact_bytes']}"
            ),
        )
    else:
        log_runner_line(runner_log, "best_run:none")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

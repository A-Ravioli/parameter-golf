#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from dataclasses import asdict, dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


ROOT = Path(__file__).resolve().parent
DEFAULT_LOG_DIR = ROOT / "logs"
TRAIN_SCRIPT = ROOT / "train_gpt_mlx.py"
HOST = "127.0.0.1"
PORT = 8765

RUN_FIELDS = [
    ("RUN_ID", ""),
    ("DATA_PATH", "./data/datasets/fineweb10B_sp1024"),
    ("TOKENIZER_PATH", "./data/tokenizers/fineweb_1024_bpe.model"),
    ("SEED", "1337"),
    ("ITERATIONS", "200"),
    ("TRAIN_BATCH_TOKENS", "65536"),
    ("TRAIN_SEQ_LEN", "1024"),
    ("VAL_LOSS_EVERY", "50"),
    ("VAL_BATCH_SIZE", "65536"),
    ("GRAD_ACCUM_STEPS", "8"),
    ("NUM_LAYERS", "9"),
    ("MODEL_DIM", "512"),
    ("NUM_HEADS", "8"),
    ("NUM_KV_HEADS", "4"),
    ("MLP_MULT", "2"),
    ("TIED_EMBED_LR", "0.05"),
    ("MATRIX_LR", "0.04"),
    ("SCALAR_LR", "0.04"),
    ("MLX_MAX_MICROBATCH_TOKENS", "8192"),
    ("MAX_WALLCLOCK_SECONDS", "600"),
]

METRIC_PATTERNS = {
    "train": re.compile(
        r"step:(?P<step>\d+)/(?P<iterations>\d+)\s+train_loss:(?P<train_loss>[0-9.]+).*train_time:(?P<train_time_ms>[0-9.]+)ms"
    ),
    "val": re.compile(
        r"step:(?P<step>\d+)/(?P<iterations>\d+)\s+val_loss:(?P<val_loss>[0-9.]+)\s+val_bpb:(?P<val_bpb>[0-9.]+).*train_time:(?P<train_time_ms>[0-9.]+)ms"
    ),
    "final": re.compile(
        r"final_int8_zlib_roundtrip(?:_exact)?\s+val_loss:(?P<final_val_loss>[0-9.]+)\s+val_bpb:(?P<final_val_bpb>[0-9.]+)"
    ),
    "artifact": re.compile(r"serialized_model_int8_zlib:(?P<artifact_bytes>\d+)\s+bytes"),
}

HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Parameter Golf MLX Runner</title>
  <style>
    :root {
      --bg: #f4efe5;
      --panel: #fffdf8;
      --ink: #192126;
      --muted: #5c6a72;
      --accent: #0f766e;
      --accent-2: #d97706;
      --line: #d9d0c2;
      --good: #166534;
      --bad: #b91c1c;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, #fff4d8 0%, rgba(255,244,216,0.3) 30%, transparent 50%),
        linear-gradient(180deg, #f8f4ec 0%, var(--bg) 100%);
    }
    .wrap {
      display: grid;
      grid-template-columns: 360px 1fr;
      gap: 16px;
      min-height: 100vh;
      padding: 16px;
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 16px;
      box-shadow: 0 12px 40px rgba(25,33,38,0.08);
      overflow: hidden;
    }
    .panel .hd {
      padding: 16px 18px 8px;
      font-weight: 700;
      font-size: 18px;
    }
    .panel .bd {
      padding: 0 18px 18px;
    }
    .fields {
      display: grid;
      grid-template-columns: 1fr;
      gap: 10px;
    }
    label {
      display: grid;
      gap: 4px;
      font-size: 12px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }
    input {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 10px 12px;
      font-size: 14px;
      color: var(--ink);
      background: white;
    }
    .actions {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      margin-top: 14px;
    }
    button {
      border: 0;
      border-radius: 12px;
      padding: 11px 14px;
      font-weight: 700;
      cursor: pointer;
      color: white;
      background: var(--accent);
    }
    button.secondary { background: var(--accent-2); }
    button.ghost { background: #38434a; }
    .status {
      margin-top: 14px;
      padding: 12px;
      border-radius: 12px;
      background: #f5f7f7;
      border: 1px solid var(--line);
      color: var(--muted);
      min-height: 60px;
      white-space: pre-wrap;
    }
    .main {
      display: grid;
      grid-template-rows: auto auto 1fr;
      gap: 16px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }
    th, td {
      border-bottom: 1px solid var(--line);
      text-align: left;
      padding: 10px 8px;
    }
    th { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; }
    tr:hover { background: #fcfaf6; }
    tr.selected { background: #eef8f6; }
    .badge {
      display: inline-block;
      padding: 4px 8px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
      background: #edf7f5;
      color: var(--accent);
    }
    .badge.bad { background: #fdecec; color: var(--bad); }
    .summary {
      padding: 12px 14px;
      border: 1px solid var(--line);
      border-radius: 12px;
      background: #faf8f3;
      color: var(--muted);
    }
    pre {
      margin: 0;
      padding: 16px;
      border-radius: 14px;
      background: #11161a;
      color: #d7e0e6;
      overflow: auto;
      font: 12px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace;
      min-height: 420px;
    }
    @media (max-width: 1080px) {
      .wrap { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="panel">
      <div class="hd">MLX Run Config</div>
      <div class="bd">
        <div class="fields" id="fields"></div>
        <div class="actions">
          <button onclick="startRun()">Start Run</button>
          <button class="secondary" onclick="stopRun()">Stop Run</button>
          <button class="ghost" onclick="loadSelectedIntoForm()">Load Selected</button>
          <button class="ghost" onclick="refreshAll()">Refresh</button>
        </div>
        <div class="status" id="statusBox">Choose a config, start a run, and monitor it here. Defaults are smoke-test sized.</div>
      </div>
    </div>
    <div class="main">
      <div class="panel">
        <div class="hd">Runs</div>
        <div class="bd">
          <table>
            <thead>
              <tr>
                <th>Run</th>
                <th>Status</th>
                <th>Step</th>
                <th>Train Loss</th>
                <th>Val BPB</th>
                <th>Final BPB</th>
                <th>Artifact Bytes</th>
              </tr>
            </thead>
            <tbody id="runsBody"></tbody>
          </table>
        </div>
      </div>
      <div class="summary" id="summaryBox">Select a run to inspect its metrics and logs.</div>
      <div class="panel">
        <div class="hd">Log</div>
        <div class="bd"><pre id="logBox"></pre></div>
      </div>
    </div>
  </div>
  <script>
    const fields = %RUN_FIELDS_JSON%;
    let selectedRunId = null;

    function defaultRunId() {
      const now = new Date();
      const stamp = now.toISOString().replace(/[-:]/g, '').replace('T', '_').slice(0, 15);
      return `mlx_gui_${stamp}_${Math.random().toString(16).slice(2, 8)}`;
    }

    function initForm() {
      const container = document.getElementById('fields');
      fields.forEach(([name, value]) => {
        const label = document.createElement('label');
        label.textContent = name;
        const input = document.createElement('input');
        input.id = `field_${name}`;
        input.value = value || (name === 'RUN_ID' ? defaultRunId() : '');
        label.appendChild(input);
        container.appendChild(label);
      });
    }

    function formData() {
      const out = {};
      fields.forEach(([name]) => {
        out[name] = document.getElementById(`field_${name}`).value.trim();
      });
      return out;
    }

    function setStatus(text) {
      document.getElementById('statusBox').textContent = text;
    }

    async function api(path, options) {
      const res = await fetch(path, options);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `Request failed: ${res.status}`);
      return data;
    }

    async function startRun() {
      try {
        const payload = formData();
        if (!payload.RUN_ID) {
          payload.RUN_ID = defaultRunId();
          document.getElementById('field_RUN_ID').value = payload.RUN_ID;
        }
        const data = await api('/api/start', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify(payload),
        });
        selectedRunId = data.run_id;
        setStatus(`Running ${data.run_id}`);
        await refreshAll();
      } catch (err) {
        setStatus(String(err));
      }
    }

    async function stopRun() {
      try {
        const data = await api('/api/stop', {method: 'POST'});
        setStatus(data.message);
        await refreshAll();
      } catch (err) {
        setStatus(String(err));
      }
    }

    async function refreshAll() {
      try {
        const data = await api('/api/status');
        renderRuns(data.runs);
        if (!selectedRunId && data.runs.length) selectedRunId = data.runs[0].run_id;
        if (selectedRunId) await loadRun(selectedRunId);
        if (data.active_run_id) setStatus(`Running ${data.active_run_id}`);
      } catch (err) {
        setStatus(String(err));
      }
    }

    function renderRuns(runs) {
      const body = document.getElementById('runsBody');
      body.innerHTML = '';
      runs.forEach(run => {
        const tr = document.createElement('tr');
        if (run.run_id === selectedRunId) tr.className = 'selected';
        tr.onclick = async () => {
          selectedRunId = run.run_id;
          renderRuns(runs);
          await loadRun(run.run_id);
        };
        const statusClass = /Failed|Stopped|Exited/.test(run.status) ? 'badge bad' : 'badge';
        tr.innerHTML = `
          <td>${run.run_id}</td>
          <td><span class="${statusClass}">${run.status}</span></td>
          <td>${run.step}</td>
          <td>${run.train_loss}</td>
          <td>${run.val_bpb}</td>
          <td>${run.final_bpb}</td>
          <td>${run.artifact_bytes}</td>
        `;
        body.appendChild(tr);
      });
    }

    async function loadRun(runId) {
      const data = await api(`/api/log?run_id=${encodeURIComponent(runId)}`);
      const s = data.summary;
      document.getElementById('summaryBox').textContent =
        `Status: ${s.status} | Step: ${s.step} | Train loss: ${s.train_loss} | Latest val_bpb: ${s.val_bpb} | Final val_bpb: ${s.final_bpb} | Artifact bytes: ${s.artifact_bytes} | Log: ${s.log_path || '-'}`;
      document.getElementById('logBox').textContent = data.log;
    }

    async function loadSelectedIntoForm() {
      if (!selectedRunId) return;
      const data = await api(`/api/config?run_id=${encodeURIComponent(selectedRunId)}`);
      for (const [key, value] of Object.entries(data.config)) {
        const input = document.getElementById(`field_${key}`);
        if (input) input.value = value;
      }
      document.getElementById('field_RUN_ID').value = defaultRunId();
      setStatus(`Loaded config from ${selectedRunId} into the form.`);
    }

    initForm();
    refreshAll();
    setInterval(refreshAll, 2000);
  </script>
</body>
</html>
"""


@dataclass
class RunSummary:
    run_id: str
    status: str
    step: str = "-"
    train_loss: str = "-"
    val_bpb: str = "-"
    final_bpb: str = "-"
    train_time_ms: str = "-"
    artifact_bytes: str = "-"
    log_path: str | None = None
    last_modified: float = 0.0


def default_run_id() -> str:
    return f"mlx_gui_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"


def parse_run_log(log_path: Path, is_running: bool) -> RunSummary:
    last_modified = log_path.stat().st_mtime if log_path.exists() else 0.0
    summary = RunSummary(
        run_id=log_path.stem,
        status="Running" if is_running else "Finished",
        log_path=str(log_path),
        last_modified=last_modified,
    )
    saw_traceback = False
    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                if "Traceback" in line:
                    saw_traceback = True
                if match := METRIC_PATTERNS["train"].search(line):
                    summary.step = f"{match.group('step')}/{match.group('iterations')}"
                    summary.train_loss = match.group("train_loss")
                    summary.train_time_ms = match.group("train_time_ms")
                if match := METRIC_PATTERNS["val"].search(line):
                    summary.step = f"{match.group('step')}/{match.group('iterations')}"
                    summary.val_bpb = match.group("val_bpb")
                    summary.train_time_ms = match.group("train_time_ms")
                if match := METRIC_PATTERNS["final"].search(line):
                    summary.final_bpb = match.group("final_val_bpb")
                    if not is_running:
                        summary.status = "Completed"
                if match := METRIC_PATTERNS["artifact"].search(line):
                    summary.artifact_bytes = match.group("artifact_bytes")
    except FileNotFoundError:
        pass
    if not is_running and saw_traceback:
        summary.status = "Failed"
    elif not is_running and summary.final_bpb == "-" and summary.step != "-":
        summary.status = "Exited"
    return summary


class RunManager:
    def __init__(self) -> None:
        self.log_dir = DEFAULT_LOG_DIR
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.process: subprocess.Popen[str] | None = None
        self.active_run_id: str | None = None
        self.active_log_path: Path | None = None

    def list_runs(self) -> list[RunSummary]:
        with self.lock:
            active_log_path = self.active_log_path
            running = self.process is not None and self.process.poll() is None
        summaries: list[RunSummary] = []
        for log_path in sorted(self.log_dir.glob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True):
            is_running = running and active_log_path == log_path
            summaries.append(parse_run_log(log_path, is_running))
        return summaries

    def start_run(self, env_updates: dict[str, str]) -> str:
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                raise RuntimeError("A run is already active. Stop it before launching another one.")

            run_id = env_updates.get("RUN_ID", "").strip() or default_run_id()
            env = os.environ.copy()
            env["OUT_DIR"] = str(self.log_dir)
            env["PYTHONUNBUFFERED"] = "1"
            for key, value in env_updates.items():
                value = value.strip()
                if value:
                    env[key] = value
            env["RUN_ID"] = run_id

            log_path = self.log_dir / f"{run_id}.txt"
            if log_path.exists():
                log_path.write_text("", encoding="utf-8")

            self.process = subprocess.Popen(
                [sys.executable, str(TRAIN_SCRIPT)],
                cwd=ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            self.active_run_id = run_id
            self.active_log_path = log_path
            threading.Thread(target=self._drain_process, args=(self.process,), daemon=True).start()
            return run_id

    def _drain_process(self, process: subprocess.Popen[str]) -> None:
        assert process.stdout is not None
        for _line in process.stdout:
            pass
        process.wait()
        with self.lock:
            if self.process is process:
                self.process = None

    def stop_run(self) -> str:
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                return "No active run to stop."
            process = self.process
            run_id = self.active_run_id
        if sys.platform == "win32":
            process.terminate()
        else:
            process.send_signal(signal.SIGINT)
        return f"Stopping {run_id}..."

    def read_log(self, run_id: str) -> tuple[RunSummary, str]:
        log_path = self.log_dir / f"{run_id}.txt"
        with self.lock:
            is_running = self.active_log_path == log_path and self.process is not None and self.process.poll() is None
        summary = parse_run_log(log_path, is_running)
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        return summary, log_text

    def config_from_log(self, run_id: str) -> dict[str, str]:
        log_path = self.log_dir / f"{run_id}.txt"
        config: dict[str, str] = {}
        if not log_path.exists():
            return config
        names = {name for name, _ in RUN_FIELDS}
        with log_path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                stripped = line.strip()
                for name in names:
                    prefix = f"{name.lower()}:"
                    if stripped.lower().startswith(prefix):
                        config[name] = stripped.split(":", 1)[1].strip()
        return config


MANAGER = RunManager()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_html()
            return
        if parsed.path == "/api/status":
            self._send_json(
                {
                    "runs": [asdict(summary) for summary in MANAGER.list_runs()],
                    "active_run_id": MANAGER.active_run_id,
                }
            )
            return
        if parsed.path == "/api/log":
            run_id = parse_qs(parsed.query).get("run_id", [""])[0]
            summary, log_text = MANAGER.read_log(run_id)
            self._send_json({"summary": asdict(summary), "log": log_text})
            return
        if parsed.path == "/api/config":
            run_id = parse_qs(parsed.query).get("run_id", [""])[0]
            self._send_json({"config": MANAGER.config_from_log(run_id)})
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/start":
            payload = self._read_json()
            try:
                run_id = MANAGER.start_run({str(k): str(v) for k, v in payload.items()})
            except RuntimeError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.CONFLICT)
                return
            self._send_json({"run_id": run_id})
            return
        if parsed.path == "/api/stop":
            self._send_json({"message": MANAGER.stop_run()})
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def log_message(self, format: str, *args) -> None:
        return

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8"))

    def _send_html(self) -> None:
        body = HTML.replace("%RUN_FIELDS_JSON%", json.dumps(RUN_FIELDS)).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, data: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    if not TRAIN_SCRIPT.exists():
        raise FileNotFoundError(f"Could not find training script at {TRAIN_SCRIPT}")
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    url = f"http://{HOST}:{PORT}"
    print(f"MLX runner available at {url}")
    print("Press Ctrl+C to stop the server.")
    threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

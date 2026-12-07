#!/usr/bin/env python
"""M1C integrated CPU smoke: real Flower path with tiny local model + synthetic fixtures.

Infrastructure validation only — not scientific paper evidence.

Preferred order:
1. Flower simulation backend (Ray) — often unavailable on Win+Py3.13
2. Local SuperLink + SuperNode deployment (insecure, localhost)
3. Report exact blocker if neither works (do not claim mock success)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_CONFIG = REPO_ROOT / "tests" / "fixtures" / "config"
EVIDENCE_DIR = REPO_ROOT / "docs" / "plan"
EVIDENCE_PATH = EVIDENCE_DIR / "m1c-smoke-evidence.md"

SMOKE_FIXED_UTC = "2024-01-27T10:15:00+00:00"
API_PORT = 8000
CONTROL_ADDR = "127.0.0.1:9093"
FLEET_ADDR = "127.0.0.1:9092"


def _venv_bin(name: str) -> Path:
    scripts = Path(sys.executable).parent
    cand = scripts / name
    if cand.exists():
        return cand
    cand_exe = scripts / f"{name}.exe"
    if cand_exe.exists():
        return cand_exe
    which = shutil.which(name)
    if which:
        return Path(which)
    raise FileNotFoundError(f"Could not find executable {name}")


def _portable_path(path: str | Path) -> str:
    """Replace machine-specific absolute prefixes with portable placeholders."""
    text = str(path)
    root = str(REPO_ROOT)
    venv = str(Path(sys.executable).parent.parent)
    if text.startswith(root):
        text = "<repo-root>" + text[len(root) :]
    if text.startswith(venv):
        text = "<venv>" + text[len(venv) :]
    # Normalise separators in committed evidence.
    return text.replace("\\", "/")


def _strip_ansi(text: str) -> str:
    import re

    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def _env_spec() -> dict:
    import flwr
    import peft
    import torch
    import transformers

    return {
        "python": sys.version.split()[0],
        "executable": _portable_path(sys.executable),
        "platform": sys.platform,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "flwr": flwr.__version__,
        "peft": peft.__version__,
        "transformers": transformers.__version__,
        "cwd": "<repo-root>",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _child_env() -> dict:
    """Ensure venv Scripts are on PATH so flower-superexec resolves on Windows."""
    env = os.environ.copy()
    scripts = str(Path(sys.executable).parent)
    env["PATH"] = scripts + os.pathsep + env.get("PATH", "")
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return env


def _smoke_run_config_toml(path: Path) -> Path:
    """Write a TOML override file (avoids flwr CLI quoting issues with timestamps)."""
    content = f"""
num-server-rounds = 2
num-clients = 3
min-fit-clients = 3
min-available-clients = 3
min-evaluate-clients = 3
carbon-aware-enabled = false
api-base-url = "http://127.0.0.1:{API_PORT}"
allow-unverified-positional = false
model.backend = "tiny_local"
model.name = "tiny://m1c-smoke"
model.torch_dtype = "float32"
model.device_map = "none"
model.gradient_checkpointing = false
model.baseline = "padded_factor_avg"
model.lora.distribution = "homo"
model.lora.peft_lora_r = 4
model.lora.peft_lora_alpha = 8
model.lora.target_modules = "q_proj,v_proj"
model.lora.lora_dropout = 0.0
train.seq_length = 64
train.num_epochs = 1
train.warmup = 0
train.learning_rate_max = 0.0001
train.learning_rate_min = 0.00001
train.save_every_round = 0
train.generation.max_new_tokens = 4
train.training_arguments.per_device_train_batch_size = 1
train.training_arguments.gradient_accumulation_steps = 1
train.training_arguments.gradient_checkpointing = false
train.training_arguments.eval_strategy = "no"
train.training_arguments.logging_steps = 1
strategy.fraction_fit = 1.0
strategy.fraction_evaluate = 1.0
early_stop.enabled = false
runtime.seed = 42
runtime.clock_mode = "fixed"
runtime.fixed_utc_timestamp = "{SMOKE_FIXED_UTC}"
runtime.assumed-power-w = 100.0
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.strip() + "\n", encoding="utf-8")
    return path


def start_api(log_path: Path) -> subprocess.Popen:
    code = f"""
import uvicorn
from api.config_api_server import create_app
from flowertune_flexlora.time_clock import FixedUtcClock
app, manager = create_app(
    config_path=r"{FIXTURE_CONFIG.as_posix()}",
    clock=FixedUtcClock("{SMOKE_FIXED_UTC}"),
)
print("API_READY", flush=True)
uvicorn.run(app, host="127.0.0.1", port={API_PORT}, log_level="warning")
"""
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=_child_env(),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        text=True,
    )
    proc._log_f = log_f  # type: ignore[attr-defined]
    # Wait until healthy
    import urllib.request

    deadline = time.time() + 60
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"API exited early; see {log_path}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{API_PORT}/", timeout=1) as resp:
                if resp.status == 200:
                    return proc
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"API did not become ready; see {log_path}")


def try_simulation(evidence: dict) -> bool:
    evidence["simulation_attempted"] = True
    try:
        import ray  # noqa: F401

        evidence["ray_import"] = "ok"
    except Exception as exc:
        evidence["ray_import"] = f"FAILED: {exc}"
        evidence["simulation_blocker"] = (
            "Flower simulation backend requires Ray. On this host "
            f"(platform={sys.platform}, python={sys.version.split()[0]}), "
            "Ray is not installed. Flower's flwr[simulation] marker also "
            "excludes Ray on win32 for Python >=3.13. Simulation cannot run."
        )
        return False

    # If Ray imports, try run_simulation (still may fail for other reasons).
    try:
        from flwr.simulation import run_simulation
        from flowertune_flexlora.client_app import app as client_app
        from flowertune_flexlora.server_app import app as server_app

        evidence["simulation_note"] = (
            "Ray import succeeded; run_simulation still needs project Context "
            "run-config injection which flwr run provides. Prefer flwr run "
            "against a simulation federation when Ray is available."
        )
        # Do not call run_simulation without proper Context config here.
        evidence["simulation_ran"] = False
        evidence["simulation_blocker"] = (
            "Ray present, but programmatic run_simulation lacks pyproject "
            "run-config Context wiring in this harness; use flwr run with "
            "local-simulation federation when Ray is available."
        )
        return False
    except Exception as exc:
        evidence["simulation_blocker"] = f"{type(exc).__name__}: {exc}"
        return False


def start_superlink(log_path: Path) -> subprocess.Popen:
    exe = _venv_bin("flower-superlink")
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            str(exe),
            "--insecure",
            "--disable-runtime-dependency-installation",
            "--control-api-address=0.0.0.0:9093",
            "--fleet-api-address=0.0.0.0:9092",
            "--serverappio-api-address=0.0.0.0:9091",
        ],
        cwd=str(REPO_ROOT),
        env=_child_env(),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        text=True,
    )
    proc._log_f = log_f  # type: ignore[attr-defined]
    time.sleep(5)
    if proc.poll() is not None:
        raise RuntimeError(f"SuperLink exited early; see {log_path}")
    return proc


def start_supernodes(log_dir: Path) -> list[subprocess.Popen]:
    exe = _venv_bin("flower-supernode")
    procs = []
    # Distinct ClientAppIo ports for 3 nodes
    ports = [9094, 9096, 9097]
    for partition_id, port in enumerate(ports):
        log_f = open(log_dir / f"supernode_{partition_id}.log", "w", encoding="utf-8")
        proc = subprocess.Popen(
            [
                str(exe),
                "--insecure",
                f"--superlink={FLEET_ADDR}",
                f"--clientappio-api-address=127.0.0.1:{port}",
                "--isolation=subprocess",
                "--node-config",
                f"partition-id={partition_id} num-partitions=3",
            ],
            cwd=str(REPO_ROOT),
            env=_child_env(),
            stdout=log_f,
            stderr=subprocess.STDOUT,
            text=True,
        )
        proc._log_f = log_f  # type: ignore[attr-defined]
        procs.append(proc)
    time.sleep(5)
    for i, proc in enumerate(procs):
        if proc.poll() is not None:
            raise RuntimeError(f"SuperNode {i} exited early; see logs in {log_dir}")
    return procs


def run_flwr_deployment(log_path: Path, run_config_toml: Path) -> subprocess.CompletedProcess:
    flwr = _venv_bin("flwr")
    # address/insecure come from the migrated Flower config / pyproject federation
    # entry; do not pass them via --federation-config (rejected as simulation fields).
    cmd = [
        str(flwr),
        "run",
        ".",
        "local-deployment",
        "--stream",
        "--run-config",
        str(run_config_toml),
    ]
    with open(log_path, "w", encoding="utf-8") as log_f:
        return subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=_child_env(),
            stdout=log_f,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=1800,
        )


def terminate(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            if sys.platform == "win32":
                proc.terminate()
            else:
                os.kill(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
    finally:
        log_f = getattr(proc, "_log_f", None)
        if log_f:
            try:
                log_f.close()
            except Exception:
                pass


def write_evidence(evidence: dict) -> None:
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(evidence.get("env", {}))
    # Ensure portable paths even if callers passed absolutes earlier.
    for key in ("executable", "cwd"):
        if key in env:
            env[key] = _portable_path(env[key])
    commands = [_portable_path(c) for c in evidence.get("commands", [])]
    log_tail = _strip_ansi(str(evidence.get("log_tail") or ""))
    log_tail = _portable_path(log_tail)
    lines = [
        "# M1C integrated smoke evidence",
        "",
        "Infrastructure validation only. Not scientific paper evidence.",
        "",
        f"- Generated (UTC): `{env.get('timestamp_utc', '')}`",
        "- Branch: `fix/m1c-integrated-smoke`",
        "",
        "## Environment",
        "",
        "```json",
        json.dumps(env, indent=2),
        "```",
        "",
        "## Commands",
        "",
    ]
    for cmd in commands:
        lines.append(f"- `{cmd}`")
    lines.extend(
        [
            "",
            "## Results",
            "",
            f"- Simulation attempted: `{evidence.get('simulation_attempted')}`",
            f"- Simulation success: `{evidence.get('simulation_success')}`",
            f"- Simulation blocker: `{evidence.get('simulation_blocker')}`",
            f"- Deployment attempted: `{evidence.get('deployment_attempted')}`",
            f"- Deployment success: `{evidence.get('deployment_success')}`",
            f"- Deployment exit code: `{evidence.get('deployment_exit_code')}`",
            f"- Deployment blocker: `{evidence.get('deployment_blocker')}`",
            f"- GPU checks: `{evidence.get('gpu_checks', 'skipped (CUDA False)')}`",
            "",
            "## Notes",
            "",
        ]
    )
    for note in evidence.get("notes", []):
        lines.append(f"- {_portable_path(_strip_ansi(str(note)))}")
    if log_tail.strip():
        lines.extend(["", "## Log tail", "", "```", log_tail[-4000:], "```"])
    EVIDENCE_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote evidence to {EVIDENCE_PATH}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-deployment",
        action="store_true",
        help="Only probe simulation availability; do not start SuperLink",
    )
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    log_dir = REPO_ROOT / "results" / "m1c_smoke_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    evidence: dict = {
        "env": _env_spec(),
        "commands": [],
        "notes": [
            "Uses tests/fixtures/config synthetic instruction JSON + carbon CSVs only.",
            "Uses model.backend=tiny_local (no foundation-model download).",
            "Emission accounting remains fixed_power_estimate with synthetic-test labels.",
            "GPU training checks skipped on CUDA-unavailable hosts.",
        ],
        "gpu_checks": "skipped (CUDA False)" if not evidence_env_cuda() else "not run",
        "simulation_attempted": False,
        "simulation_success": False,
        "deployment_attempted": False,
        "deployment_success": False,
    }

    # Ensure pyproject has required override keys
    ensure_pyproject_smoke_keys()

    evidence["simulation_success"] = try_simulation(evidence)

    if args.skip_deployment and not evidence["simulation_success"]:
        write_evidence(evidence)
        return 2

    api_proc = None
    link_proc = None
    node_procs: list[subprocess.Popen] = []
    try:
        evidence["deployment_attempted"] = True
        evidence["commands"].append(
            f"python scripts/run_m1c_smoke.py  # starts API on :{API_PORT}, SuperLink, 3 SuperNodes, flwr run"
        )
        api_proc = start_api(log_dir / "api.log")
        evidence["commands"].append(
            f"API create_app(config_path=tests/fixtures/config, fixed_utc={SMOKE_FIXED_UTC})"
        )

        link_proc = start_superlink(log_dir / "superlink.log")
        evidence["commands"].append(
            "flower-superlink --insecure --disable-runtime-dependency-installation "
            "--control-api-address=0.0.0.0:9093 --fleet-api-address=0.0.0.0:9092"
        )
        node_procs = start_supernodes(log_dir)
        evidence["commands"].append(
            "flower-supernode x3 with partition-id=0..2 num-partitions=3"
        )

        run_log = log_dir / "flwr_run.log"
        run_cfg = _smoke_run_config_toml(log_dir / "smoke_run_config.toml")
        evidence["commands"].append(
            f"flwr run . local-deployment --stream --run-config {run_cfg}"
        )
        result = run_flwr_deployment(run_log, run_cfg)
        evidence["deployment_exit_code"] = result.returncode
        try:
            evidence["log_tail"] = run_log.read_text(encoding="utf-8", errors="replace")[-8000:]
        except Exception:
            evidence["log_tail"] = ""
        if result.returncode == 0:
            evidence["deployment_success"] = True
            evidence["notes"].append("Local Flower deployment smoke completed with exit code 0.")
        else:
            evidence["deployment_success"] = False
            evidence["deployment_blocker"] = (
                f"flwr run exited {result.returncode}; see {run_log}"
            )
    except Exception as exc:
        evidence["deployment_success"] = False
        evidence["deployment_blocker"] = f"{type(exc).__name__}: {exc}"
        evidence["notes"].append(traceback.format_exc()[-2000:])
    finally:
        for p in node_procs:
            terminate(p)
        terminate(link_proc)
        terminate(api_proc)

    write_evidence(evidence)
    if evidence.get("deployment_success") or evidence.get("simulation_success"):
        return 0
    return 1


def evidence_env_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def ensure_pyproject_smoke_keys() -> None:
    """No-op placeholder: keys are added to pyproject.toml in the M1C commit."""
    return


if __name__ == "__main__":
    raise SystemExit(main())

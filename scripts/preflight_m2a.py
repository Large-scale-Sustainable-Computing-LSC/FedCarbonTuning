#!/usr/bin/env python
"""M2A offline execution-host preflight (no training, no downloads).

Copyable invocation (on the eventual GPU host, from repo root)::

    python scripts/preflight_m2a.py
    python scripts/preflight_m2a.py --json-out results/m2a_preflight/preflight.json

Exit codes:
  0 — all required checks passed on *this* host
  1 — one or more required blockers (not ready for FM calibration)
  2 — unexpected preflight error

Machine-specific JSON/Markdown reports are written under ``results/`` (gitignored).
Passing helper-test CPU workstations is *not* paper GPU readiness.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "m2a_preflight"

# Configured foundation model id (weights themselves are not downloaded here).
CONFIGURED_MODEL_ID = "datajuicer/LLaMA-1B-dj-refine-150B"

REQUIRED_PACKAGES = (
    "torch",
    "transformers",
    "peft",
    "flwr",
    "fastapi",
    "pandas",
    "numpy",
    "evaluate",
    "rouge_score",
)

# Production layout expected by the config API (may be absent — report blockers).
EXPECTED_CLIENT_IDS = (0, 1, 2)
EXPECTED_CSV = {
    0: "AU-NSW_2025_hourly.csv",
    1: "CN_2025_hourly.csv",
    2: "US-CAL-LDWP_2025_hourly.csv",
}

# Soft thresholds for labelling (failures still named explicitly).
MIN_VRAM_MIB_FOR_FM = 16 * 1024  # advisory for ~1B LoRA FF; not a paper guarantee
MIN_FREE_DISK_GIB = 20.0


@dataclass
class CheckResult:
    name: str
    status: str  # pass | fail | warn | skip
    required: bool
    detail: str
    evidence: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PreflightReport:
    timestamp_utc: str
    host_class: str
    overall_status: str
    ready_for_fm_calibration: bool
    checks: List[CheckResult]
    blockers: List[str]
    notes: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp_utc": self.timestamp_utc,
            "host_class": self.host_class,
            "overall_status": self.overall_status,
            "ready_for_fm_calibration": self.ready_for_fm_calibration,
            "blockers": list(self.blockers),
            "notes": list(self.notes),
            "checks": [asdict(c) for c in self.checks],
            "configured_model_id": CONFIGURED_MODEL_ID,
            "disclaimer": (
                "This report describes the host where preflight was executed. "
                "A pass on a CPU helper workstation is not GPU-paper readiness. "
                "M2A docs alone do not authorise substantial training."
            ),
        }


ProbeFn = Callable[[], Dict[str, Any]]


def _run_cmd(args: List[str], timeout: float = 15.0) -> Dict[str, Any]:
    try:
        completed = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "ok": completed.returncode == 0,
            "returncode": completed.returncode,
            "stdout": (completed.stdout or "").strip(),
            "stderr": (completed.stderr or "").strip(),
        }
    except FileNotFoundError as exc:
        return {"ok": False, "returncode": None, "stdout": "", "stderr": str(exc)}
    except subprocess.TimeoutExpired:
        return {"ok": False, "returncode": None, "stdout": "", "stderr": "timeout"}


def probe_platform() -> Dict[str, Any]:
    return {
        "platform": sys.platform,
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "cwd": str(Path.cwd()),
        "repo_root": str(REPO_ROOT),
    }


def probe_nvidia_smi() -> Dict[str, Any]:
    raw = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.free,driver_version,power.limit",
            "--format=csv,noheader,nounits",
        ]
    )
    gpus: List[Dict[str, Any]] = []
    if raw["ok"] and raw["stdout"]:
        for line in raw["stdout"].splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            try:
                gpus.append(
                    {
                        "index": int(parts[0]),
                        "name": parts[1],
                        "memory_total_mib": float(parts[2]),
                        "memory_free_mib": float(parts[3]),
                        "driver_version": parts[4],
                        "power_limit_w": float(parts[5]) if parts[5] not in {"", "[N/A]"} else None,
                    }
                )
            except ValueError:
                continue
    return {"nvidia_smi_ok": bool(raw["ok"]), "gpus": gpus, "raw": raw}


def probe_nvml_power() -> Dict[str, Any]:
    """Best-effort NVML power read without requiring pynvml at import time."""
    try:
        import pynvml  # type: ignore
    except Exception:
        # Fall back to nvidia-smi instantaneous power draw query.
        raw = _run_cmd(
            [
                "nvidia-smi",
                "--query-gpu=index,power.draw",
                "--format=csv,noheader,nounits",
            ]
        )
        readable = False
        samples: List[Dict[str, Any]] = []
        if raw["ok"] and raw["stdout"]:
            for line in raw["stdout"].splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 2:
                    continue
                try:
                    draw = float(parts[1])
                except ValueError:
                    continue
                samples.append({"index": int(parts[0]), "power_draw_w": draw})
                readable = True
        return {
            "backend": "nvidia-smi",
            "board_power_telemetry_usable": readable,
            "samples": samples,
            "raw": raw,
        }

    try:
        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        samples = []
        for i in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            try:
                mw = pynvml.nvmlDeviceGetPowerUsage(handle)
                samples.append({"index": i, "power_draw_w": mw / 1000.0})
            except Exception as exc:  # noqa: BLE001 — collect per-device failure
                samples.append({"index": i, "error": str(exc)})
        pynvml.nvmlShutdown()
        usable = any("power_draw_w" in s for s in samples)
        return {
            "backend": "pynvml",
            "board_power_telemetry_usable": usable,
            "samples": samples,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "backend": "pynvml",
            "board_power_telemetry_usable": False,
            "samples": [],
            "error": str(exc),
        }


def probe_torch_cuda() -> Dict[str, Any]:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return {"import_ok": False, "error": str(exc)}
    cuda = bool(torch.cuda.is_available())
    info: Dict[str, Any] = {
        "import_ok": True,
        "torch_version": torch.__version__,
        "cuda_available": cuda,
        "device_count": int(torch.cuda.device_count()) if cuda else 0,
    }
    if cuda:
        try:
            info["cuda_version_torch"] = getattr(torch.version, "cuda", None)
            info["device0_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["device0_total_memory_bytes"] = int(props.total_memory)
        except Exception as exc:  # noqa: BLE001
            info["device_query_error"] = str(exc)
    return info


def probe_packages() -> Dict[str, Any]:
    found: Dict[str, Any] = {}
    missing: List[str] = []
    for name in REQUIRED_PACKAGES:
        try:
            mod = __import__(name if name != "rouge_score" else "rouge_score")
            ver = getattr(mod, "__version__", None)
            found[name] = ver or "unknown"
        except Exception as exc:  # noqa: BLE001
            missing.append(name)
            found[name] = f"MISSING: {exc}"
    # flwr range sanity (declared >=1.32,<2) — avoid hard dep on packaging
    flwr_ok = "flwr" not in missing
    flwr_note = None
    if flwr_ok:
        try:
            import flwr

            raw = flwr.__version__.split("+")[0]
            parts = [int(p) for p in raw.split(".")[:2]]
            while len(parts) < 2:
                parts.append(0)
            major, minor = parts[0], parts[1]
            # Declared: flwr>=1.32.0,<2
            flwr_ok = major == 1 and minor >= 32
            flwr_note = f"flwr={flwr.__version__}"
        except Exception as exc:  # noqa: BLE001
            flwr_ok = False
            flwr_note = str(exc)
    return {
        "packages": found,
        "missing": missing,
        "flwr_range_ok": flwr_ok,
        "flwr_note": flwr_note,
    }


def probe_storage(path: Optional[Path] = None) -> Dict[str, Any]:
    target = path or REPO_ROOT
    usage = shutil.disk_usage(str(target))
    free_gib = usage.free / (1024**3)
    return {
        "path": str(target),
        "free_gib": round(free_gib, 2),
        "total_gib": round(usage.total / (1024**3), 2),
        "meets_min_free": free_gib >= MIN_FREE_DISK_GIB,
        "min_free_gib": MIN_FREE_DISK_GIB,
    }


def probe_dataset_and_model(
    config_root: Optional[Path] = None,
    model_cache_hint: Optional[Path] = None,
) -> Dict[str, Any]:
    root = config_root or (REPO_ROOT / "config")
    missing_files: List[str] = []
    present_files: List[str] = []
    for cid in EXPECTED_CLIENT_IDS:
        client_dir = root / str(cid)
        for kind in ("training", "eval", "test"):
            rel = f"{cid}/local_{kind}_{cid}.json"
            path = root / str(cid) / f"local_{kind}_{cid}.json"
            if path.is_file():
                present_files.append(rel)
            else:
                missing_files.append(rel)
        csv_name = EXPECTED_CSV[cid]
        csv_path = client_dir / csv_name
        rel_csv = f"{cid}/{csv_name}"
        if csv_path.is_file():
            present_files.append(rel_csv)
        else:
            missing_files.append(rel_csv)

    # Model weights: do not download. Look for an optional local marker/cache only.
    cache_candidates = []
    if model_cache_hint:
        cache_candidates.append(model_cache_hint)
    env_home = os.environ.get("HF_HOME") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if env_home:
        cache_candidates.append(Path(env_home))
    cache_candidates.append(REPO_ROOT / "models")

    model_present = False
    model_evidence: List[str] = []
    for base in cache_candidates:
        if not base:
            continue
        # Heuristic: any directory mentioning the model id slug.
        slug = CONFIGURED_MODEL_ID.replace("/", "--")
        if base.is_dir():
            model_evidence.append(str(base))
            for child in base.rglob("*"):
                if slug in str(child) and child.is_file():
                    model_present = True
                    model_evidence.append(str(child))
                    break
        if model_present:
            break

    return {
        "config_root": str(root),
        "config_root_exists": root.is_dir(),
        "present_files": present_files,
        "missing_files": missing_files,
        "production_config_complete": len(missing_files) == 0,
        "configured_model_id": CONFIGURED_MODEL_ID,
        "local_model_snapshot_detected": model_present,
        "model_search_evidence": model_evidence[:8],
        "immutable_revision_recorded": False,  # filled only via source manifest process
        "note": (
            "Missing production config/model is expected on the helper-test host. "
            "Do not download or substitute assets from this preflight."
        ),
    }


def classify_host(torch_info: Dict[str, Any], smi: Dict[str, Any]) -> str:
    if torch_info.get("cuda_available") and smi.get("gpus"):
        return "cuda_gpu"
    if smi.get("gpus"):
        return "nvidia_present_torch_cpu_or_broken"
    if torch_info.get("import_ok") and not torch_info.get("cuda_available"):
        return "cpu_torch"
    return "unknown"


def run_preflight(
    *,
    probes: Optional[Dict[str, ProbeFn]] = None,
    config_root: Optional[Path] = None,
    require_production_data: bool = True,
    require_board_power: bool = True,
    require_local_model: bool = True,
) -> PreflightReport:
    """Run checks. ``probes`` allows unit tests to inject fake subsystem results."""
    probes = probes or {}
    platform = (probes.get("platform") or probe_platform)()
    smi = (probes.get("nvidia_smi") or probe_nvidia_smi)()
    power = (probes.get("nvml_power") or probe_nvml_power)()
    torch_info = (probes.get("torch_cuda") or probe_torch_cuda)()
    packages = (probes.get("packages") or probe_packages)()
    storage = (probes.get("storage") or probe_storage)()
    data = (probes.get("dataset_model") or (lambda: probe_dataset_and_model(config_root)))()

    checks: List[CheckResult] = []
    notes: List[str] = []

    checks.append(
        CheckResult(
            name="platform",
            status="pass",
            required=True,
            detail=f"python={platform.get('python')} platform={platform.get('platform')}",
            evidence=platform,
        )
    )

    cuda_ok = bool(torch_info.get("cuda_available"))
    checks.append(
        CheckResult(
            name="gpu_cuda",
            status="pass" if cuda_ok else "fail",
            required=True,
            detail=(
                "torch.cuda.is_available() is True"
                if cuda_ok
                else "CUDA not available to torch — FM calibration blocked on this host"
            ),
            evidence=torch_info,
        )
    )

    gpus = smi.get("gpus") or []
    driver_ok = bool(smi.get("nvidia_smi_ok") and gpus)
    vram = max((g.get("memory_total_mib") or 0.0) for g in gpus) if gpus else 0.0
    checks.append(
        CheckResult(
            name="gpu_driver",
            status="pass" if driver_ok else "fail",
            required=True,
            detail=(
                f"nvidia-smi OK; devices={len(gpus)}; max_total_vram_mib={vram}"
                if driver_ok
                else "nvidia-smi failed or reported no GPUs"
            ),
            evidence=smi,
        )
    )

    vram_ok = vram >= MIN_VRAM_MIB_FOR_FM
    checks.append(
        CheckResult(
            name="gpu_vram",
            status="pass" if vram_ok else ("fail" if driver_ok else "fail"),
            required=True,
            detail=(
                f"max total VRAM {vram} MiB meets advisory minimum {MIN_VRAM_MIB_FOR_FM} MiB"
                if vram_ok
                else f"max total VRAM {vram} MiB below advisory minimum {MIN_VRAM_MIB_FOR_FM} MiB"
            ),
            evidence={"max_total_vram_mib": vram, "min_required_mib": MIN_VRAM_MIB_FOR_FM},
        )
    )

    power_ok = bool(power.get("board_power_telemetry_usable"))
    checks.append(
        CheckResult(
            name="board_power_telemetry",
            status="pass" if power_ok else ("fail" if require_board_power else "warn"),
            required=require_board_power,
            detail=(
                f"Board power readable via {power.get('backend')}"
                if power_ok
                else "Board power telemetry not usable — metered GPU-board energy claims blocked"
            ),
            evidence=power,
        )
    )
    notes.append(
        "Whole-system energy metering is optional and must be labelled separately from GPU board energy."
    )

    pkg_missing = packages.get("missing") or []
    pkg_ok = not pkg_missing and bool(packages.get("flwr_range_ok"))
    checks.append(
        CheckResult(
            name="python_packages",
            status="pass" if pkg_ok else "fail",
            required=True,
            detail=(
                "Required packages importable; flwr in declared range"
                if pkg_ok
                else f"Package issues missing={pkg_missing} flwr_note={packages.get('flwr_note')}"
            ),
            evidence=packages,
        )
    )

    storage_ok = bool(storage.get("meets_min_free"))
    checks.append(
        CheckResult(
            name="storage",
            status="pass" if storage_ok else "fail",
            required=True,
            detail=(
                f"free_gib={storage.get('free_gib')} (min {MIN_FREE_DISK_GIB})"
            ),
            evidence=storage,
        )
    )

    data_ok = bool(data.get("production_config_complete"))
    checks.append(
        CheckResult(
            name="dataset_traces",
            status="pass" if data_ok else ("fail" if require_production_data else "warn"),
            required=require_production_data,
            detail=(
                "Production ./config JSON+CSV present for clients 0–2"
                if data_ok
                else f"Missing production config files ({len(data.get('missing_files') or [])}); see evidence"
            ),
            evidence=data,
        )
    )

    model_ok = bool(data.get("local_model_snapshot_detected")) and bool(
        data.get("immutable_revision_recorded")
    )
    # Local snapshot without recorded revision is still a blocker for calibration.
    if data.get("local_model_snapshot_detected") and not data.get("immutable_revision_recorded"):
        model_detail = (
            "Local model-like files detected but immutable revision is not recorded in the source manifest"
        )
        model_status = "fail" if require_local_model else "warn"
    elif model_ok:
        model_detail = "Local model snapshot detected and revision flagged recorded"
        model_status = "pass"
    else:
        model_detail = (
            "No local foundation-model snapshot detected; preflight does not download weights"
        )
        model_status = "fail" if require_local_model else "warn"

    checks.append(
        CheckResult(
            name="model_revision_availability",
            status=model_status,
            required=require_local_model,
            detail=model_detail,
            evidence={
                "configured_model_id": CONFIGURED_MODEL_ID,
                "local_model_snapshot_detected": data.get("local_model_snapshot_detected"),
                "immutable_revision_recorded": data.get("immutable_revision_recorded"),
                "model_search_evidence": data.get("model_search_evidence"),
            },
        )
    )

    host_class = classify_host(torch_info, smi)
    if host_class == "cpu_torch":
        notes.append(
            "Host classified as cpu_torch. Do not claim M2A GPU readiness from this workstation."
        )

    blockers = [
        c.name + ": " + c.detail
        for c in checks
        if c.required and c.status == "fail"
    ]
    ready = len(blockers) == 0
    overall = "pass" if ready else "fail"

    return PreflightReport(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        host_class=host_class,
        overall_status=overall,
        ready_for_fm_calibration=ready,
        checks=checks,
        blockers=blockers,
        notes=notes,
    )


def render_markdown(report: PreflightReport) -> str:
    lines = [
        "# M2A preflight report (local)",
        "",
        f"- Generated (UTC): `{report.timestamp_utc}`",
        f"- Host class: `{report.host_class}`",
        f"- Overall: `{report.overall_status}`",
        f"- Ready for FM calibration: `{report.ready_for_fm_calibration}`",
        "",
        "## Blockers",
        "",
    ]
    if report.blockers:
        for b in report.blockers:
            lines.append(f"- {b}")
    else:
        lines.append("- None")
    lines.extend(["", "## Checks", ""])
    lines.append("| Check | Status | Required | Detail |")
    lines.append("|-------|--------|----------|--------|")
    for c in report.checks:
        detail = c.detail.replace("|", "\\|")
        lines.append(f"| {c.name} | {c.status} | {c.required} | {detail} |")
    lines.extend(["", "## Notes", ""])
    for n in report.notes:
        lines.append(f"- {n}")
    lines.extend(
        [
            "",
            "## Disclaimer",
            "",
            report.to_dict()["disclaimer"],
            "",
        ]
    )
    return "\n".join(lines)


def write_reports(report: PreflightReport, out_dir: Path, json_out: Optional[Path] = None) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = json_out or (out_dir / "preflight.json")
    md_path = out_dir / "preflight.md"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="M2A offline GPU-host preflight (no training).")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory for local machine-specific reports (default: results/m2a_preflight)",
    )
    p.add_argument("--json-out", type=Path, default=None, help="Optional explicit JSON path")
    p.add_argument(
        "--config-root",
        type=Path,
        default=None,
        help="Override config root (default: ./config)",
    )
    p.add_argument(
        "--allow-missing-data",
        action="store_true",
        help="Treat missing production config/model as warnings (diagnostics only)",
    )
    p.add_argument(
        "--allow-missing-board-power",
        action="store_true",
        help="Do not fail when board power telemetry is unavailable",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    try:
        report = run_preflight(
            config_root=args.config_root,
            require_production_data=not args.allow_missing_data,
            require_board_power=not args.allow_missing_board_power,
            require_local_model=not args.allow_missing_data,
        )
        paths = write_reports(report, args.out_dir, args.json_out)
        print(f"M2A preflight overall={report.overall_status} host_class={report.host_class}")
        print(f"ready_for_fm_calibration={report.ready_for_fm_calibration}")
        if report.blockers:
            print("blockers:")
            for b in report.blockers:
                print(f"  - {b}")
        print(f"wrote {paths['json']}")
        print(f"wrote {paths['markdown']}")
        return 0 if report.ready_for_fm_calibration else 1
    except Exception as exc:  # noqa: BLE001
        print(f"preflight internal error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

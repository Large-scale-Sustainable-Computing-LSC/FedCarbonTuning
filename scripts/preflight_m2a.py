#!/usr/bin/env python
"""M2A offline execution-host preflight (no training, no downloads).

Copyable invocations (from repo root on the execution host)::

    # Diagnostics only (never claims calibration readiness via allow-missing):
    python scripts/preflight_m2a.py --profile diagnostic

    # Single-client fixed-work calibration prerequisites:
    python scripts/preflight_m2a.py --profile single_client_fixed_work_calibration \\
        --manifest path/to/manifest.json --device cuda:0

    # Measured GPU-board energy prerequisites:
    python scripts/preflight_m2a.py --profile measured_gpu_energy \\
        --manifest path/to/manifest.json --device cuda:0

    # Federated carbon-policy prerequisites (includes traces):
    python scripts/preflight_m2a.py --profile federated_carbon_policy \\
        --manifest path/to/manifest.json --device cuda:0

Exit codes:
  0 — selected profile readiness is True on *this* host
  1 — unmet required checks for the selected profile
  2 — unexpected preflight error

``ready_for_fm_calibration`` is True only for calibration/energy/federated profiles
when all *required* checks for that profile pass. Allow-missing / waive flags never
promote missing required evidence to readiness True; they only mark waived/unmet.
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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from flowertune_flexlora.m2a_manifest import (  # noqa: E402
    load_manifest,
    merge_run_requirements,
    validate_manifest,
)

DEFAULT_OUT_DIR = REPO_ROOT / "results" / "m2a_preflight"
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

# Advisory only — a pass does not prove the workload fits or kernels succeed.
ADVISORY_VRAM_MIB = 16 * 1024
MIN_FREE_DISK_GIB = 20.0

PROFILE_DIAGNOSTIC = "diagnostic"
PROFILE_SINGLE = "single_client_fixed_work_calibration"
PROFILE_ENERGY = "measured_gpu_energy"
PROFILE_FEDERATED = "federated_carbon_policy"
ALL_PROFILES = (
    PROFILE_DIAGNOSTIC,
    PROFILE_SINGLE,
    PROFILE_ENERGY,
    PROFILE_FEDERATED,
)

# Checks required per readiness profile (names must match CheckResult.name).
PROFILE_REQUIRED: Dict[str, Tuple[str, ...]] = {
    PROFILE_DIAGNOSTIC: ("platform", "python_packages"),
    PROFILE_SINGLE: (
        "platform",
        "python_packages",
        "storage",
        "manifest_present",
        "manifest_model",
        "manifest_datasets",
        "gpu_cuda",
        "device_mapping",
        # vram_advisory is advisory: recorded but not a hard readiness gate
    ),
    PROFILE_ENERGY: (
        "platform",
        "python_packages",
        "storage",
        "manifest_present",
        "manifest_model",
        "manifest_datasets",
        "gpu_cuda",
        "device_mapping",
        "board_power_telemetry",
    ),
    PROFILE_FEDERATED: (
        "platform",
        "python_packages",
        "storage",
        "manifest_present",
        "manifest_model",
        "manifest_datasets",
        "manifest_traces",
        "gpu_cuda",
        "device_mapping",
        "board_power_telemetry",
    ),
}


@dataclass
class CheckResult:
    name: str
    status: str  # pass | fail | warn | skip | waived
    required_for_profile: bool
    detail: str
    evidence: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PreflightReport:
    timestamp_utc: str
    host_class: str
    profile: str
    overall_status: str
    ready_for_fm_calibration: bool
    readiness: Dict[str, bool]
    checks: List[CheckResult]
    blockers: List[str]
    unmet: List[str]
    waived: List[str]
    notes: List[str]
    execution_device: Optional[str] = None
    manifest_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp_utc": self.timestamp_utc,
            "host_class": self.host_class,
            "profile": self.profile,
            "execution_device": self.execution_device,
            "manifest_path": self.manifest_path,
            "overall_status": self.overall_status,
            "ready_for_fm_calibration": self.ready_for_fm_calibration,
            "readiness": dict(self.readiness),
            "blockers": list(self.blockers),
            "unmet": list(self.unmet),
            "waived": list(self.waived),
            "notes": list(self.notes),
            "checks": [asdict(c) for c in self.checks],
            "configured_model_id": CONFIGURED_MODEL_ID,
            "disclaimer": (
                "This report describes the host where preflight was executed. "
                "A pass on a CPU helper workstation is not GPU-paper readiness. "
                "Allow-missing/waive flags never set ready_for_fm_calibration=True "
                "when required evidence is missing. "
                "VRAM advisory pass does not prove workload fit. "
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
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def probe_nvidia_smi() -> Dict[str, Any]:
    raw = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.total,memory.free,driver_version,"
            "power.limit,power.draw",
            "--format=csv,noheader,nounits",
        ]
    )
    gpus: List[Dict[str, Any]] = []
    if raw["ok"] and raw["stdout"]:
        for line in raw["stdout"].splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 8:
                continue
            try:
                power_limit = parts[6]
                power_draw = parts[7]
                gpus.append(
                    {
                        "index": int(parts[0]),
                        "uuid": parts[1],
                        "name": parts[2],
                        "memory_total_mib": float(parts[3]),
                        "memory_free_mib": float(parts[4]),
                        "driver_version": parts[5],
                        "power_limit_w": (
                            float(power_limit)
                            if power_limit not in {"", "[N/A]", "N/A"}
                            else None
                        ),
                        "power_draw_w": (
                            float(power_draw)
                            if power_draw not in {"", "[N/A]", "N/A"}
                            else None
                        ),
                    }
                )
            except ValueError:
                continue
    return {"nvidia_smi_ok": bool(raw["ok"]), "gpus": gpus, "raw": raw}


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
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if cuda:
        devices = []
        for i in range(int(torch.cuda.device_count())):
            entry: Dict[str, Any] = {"torch_index": i}
            try:
                entry["name"] = torch.cuda.get_device_name(i)
                props = torch.cuda.get_device_properties(i)
                entry["total_memory_bytes"] = int(props.total_memory)
                # Best-effort UUID if exposed by torch
                uuid = None
                for attr in ("uuid", "uuid_str"):
                    if hasattr(props, attr):
                        uuid = str(getattr(props, attr))
                        break
                entry["uuid"] = uuid
            except Exception as exc:  # noqa: BLE001
                entry["error"] = str(exc)
            devices.append(entry)
        info["devices"] = devices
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


def parse_execution_device(spec: Optional[str]) -> Dict[str, Any]:
    if not spec:
        return {
            "ok": False,
            "error": "execution device not specified (pass --device cuda:N)",
            "spec": spec,
        }
    text = str(spec).strip().lower()
    if text == "cpu":
        return {"ok": True, "kind": "cpu", "torch_index": None, "spec": spec}
    if text.startswith("cuda:"):
        try:
            idx = int(text.split(":", 1)[1])
        except ValueError:
            return {"ok": False, "error": f"invalid device spec: {spec!r}", "spec": spec}
        return {"ok": True, "kind": "cuda", "torch_index": idx, "spec": spec}
    if text.startswith("cuda") and text[4:].isdigit():
        return {
            "ok": True,
            "kind": "cuda",
            "torch_index": int(text[4:]),
            "spec": spec,
        }
    return {"ok": False, "error": f"unsupported device spec: {spec!r}", "spec": spec}


def _parse_cuda_visible_devices(raw: Optional[str]) -> Optional[List[str]]:
    if raw is None or raw.strip() == "":
        return None
    # CUDA_VISIBLE_DEVICES may be indices or UUIDs
    return [p.strip() for p in raw.split(",") if p.strip() != ""]


def map_torch_to_physical(
    torch_index: int,
    *,
    smi_gpus: Sequence[Dict[str, Any]],
    torch_info: Dict[str, Any],
    cuda_visible_devices: Optional[str],
) -> Dict[str, Any]:
    """Map Torch logical cuda:i to a physical GPU via UUID or CVD remapping.

    Reports unsupported MIG/shared mappings as not-ready unknowns.
    """
    result: Dict[str, Any] = {
        "torch_index": torch_index,
        "mapped": False,
        "physical_index": None,
        "uuid": None,
        "mapping_method": None,
        "limitations": [],
        "detail": "",
    }
    cvd = _parse_cuda_visible_devices(cuda_visible_devices)
    physical_pool = list(smi_gpus)

    # Detect possible MIG naming
    for g in physical_pool:
        name = str(g.get("name") or "")
        if "MIG" in name.upper():
            result["limitations"].append(
                "MIG device detected; board-power attribution may be unsupported"
            )

    # Prefer UUID match from torch properties when available
    torch_devices = list(torch_info.get("devices") or [])
    torch_dev = next((d for d in torch_devices if d.get("torch_index") == torch_index), None)
    torch_uuid = (torch_dev or {}).get("uuid")

    if torch_uuid:
        for g in physical_pool:
            if str(g.get("uuid")) == str(torch_uuid):
                result.update(
                    {
                        "mapped": True,
                        "physical_index": g.get("index"),
                        "uuid": g.get("uuid"),
                        "mapping_method": "uuid",
                        "detail": f"matched uuid {g.get('uuid')}",
                        "physical_gpu": g,
                    }
                )
                return result
        # Torch reported a UUID that does not appear in nvidia-smi inventory.
        result["detail"] = (
            f"torch uuid {torch_uuid} not found in nvidia-smi GPU inventory"
        )
        result["limitations"].append("torch_uuid_mismatch")
        return result

    # CVD index remapping: torch index i -> CVD list entry -> physical
    if cvd is not None:
        if torch_index < 0 or torch_index >= len(cvd):
            result["detail"] = (
                f"torch index {torch_index} outside CUDA_VISIBLE_DEVICES={cvd!r}"
            )
            return result
        token = cvd[torch_index]
        # UUID token
        for g in physical_pool:
            if str(g.get("uuid")) == token:
                result.update(
                    {
                        "mapped": True,
                        "physical_index": g.get("index"),
                        "uuid": g.get("uuid"),
                        "mapping_method": "cuda_visible_devices_uuid",
                        "detail": f"CVD[{torch_index}]={token} -> uuid match",
                        "physical_gpu": g,
                    }
                )
                return result
        # Numeric physical index token
        if token.isdigit():
            phys_idx = int(token)
            for g in physical_pool:
                if int(g.get("index")) == phys_idx:
                    result.update(
                        {
                            "mapped": True,
                            "physical_index": phys_idx,
                            "uuid": g.get("uuid"),
                            "mapping_method": "cuda_visible_devices_index",
                            "detail": f"CVD[{torch_index}]={token} -> physical index",
                            "physical_gpu": g,
                        }
                    )
                    return result
        result["detail"] = f"unsupported CUDA_VISIBLE_DEVICES token: {token!r}"
        result["limitations"].append("unknown_cvd_mapping")
        return result

    # No CVD: identity mapping torch_index -> physical index when counts align
    if torch_index < 0 or torch_index >= len(physical_pool):
        result["detail"] = (
            f"torch index {torch_index} out of range for {len(physical_pool)} nvidia-smi GPUs"
        )
        return result

    # If torch UUID missing and no CVD, identity is best-effort and must be labelled
    g = physical_pool[torch_index]
    if len(torch_devices) and len(torch_devices) != len(physical_pool):
        result["limitations"].append(
            "torch device_count != nvidia-smi GPU count; identity mapping unreliable"
        )
        result["detail"] = "device count mismatch; refusing readiness claim"
        return result

    result.update(
        {
            "mapped": True,
            "physical_index": g.get("index"),
            "uuid": g.get("uuid"),
            "mapping_method": "identity_no_cvd",
            "detail": (
                "identity mapping without torch UUID verification "
                "(record as best-effort; prefer UUID)"
            ),
            "physical_gpu": g,
        }
    )
    if not torch_uuid:
        result["limitations"].append("torch_uuid_unavailable")
    return result


def classify_host(torch_info: Dict[str, Any], smi: Dict[str, Any]) -> str:
    if torch_info.get("cuda_available") and smi.get("gpus"):
        return "cuda_gpu"
    if smi.get("gpus"):
        return "nvidia_present_torch_cpu_or_broken"
    if torch_info.get("import_ok") and not torch_info.get("cuda_available"):
        return "cpu_torch"
    return "unknown"


def _check(
    name: str,
    status: str,
    required: bool,
    detail: str,
    evidence: Optional[Dict[str, Any]] = None,
) -> CheckResult:
    return CheckResult(
        name=name,
        status=status,
        required_for_profile=required,
        detail=detail,
        evidence=evidence or {},
    )


def evaluate_profile_readiness(
    checks: Sequence[CheckResult],
    profile: str,
) -> Tuple[bool, List[str], List[str], List[str]]:
    """Return (ready, blockers, unmet, waived) for one profile.

    Waived required checks count as unmet for readiness (never promote to ready).
    """
    required_names = set(PROFILE_REQUIRED.get(profile, ()))
    by_name = {c.name: c for c in checks}
    blockers: List[str] = []
    unmet: List[str] = []
    waived: List[str] = []
    for name in sorted(required_names):
        c = by_name.get(name)
        if c is None:
            msg = f"{name}: missing check result"
            blockers.append(msg)
            unmet.append(msg)
            continue
        if c.status == "waived":
            msg = f"{name}: waived ({c.detail})"
            waived.append(msg)
            unmet.append(msg)
            blockers.append(msg)
            continue
        if c.status != "pass":
            msg = f"{name}: {c.detail}"
            blockers.append(msg)
            unmet.append(msg)
    ready = len(unmet) == 0
    return ready, blockers, unmet, waived


def run_preflight(
    *,
    profile: str = PROFILE_DIAGNOSTIC,
    manifest_path: Optional[Path] = None,
    execution_device: Optional[str] = None,
    probes: Optional[Dict[str, ProbeFn]] = None,
    waive_checks: Optional[Sequence[str]] = None,
) -> PreflightReport:
    if profile not in ALL_PROFILES:
        raise ValueError(f"unknown profile {profile!r}; expected one of {ALL_PROFILES}")

    probes = probes or {}
    waive = set(waive_checks or [])
    required = set(PROFILE_REQUIRED[profile])

    platform = (probes.get("platform") or probe_platform)()
    smi = (probes.get("nvidia_smi") or probe_nvidia_smi)()
    torch_info = (probes.get("torch_cuda") or probe_torch_cuda)()
    packages = (probes.get("packages") or probe_packages)()
    storage = (probes.get("storage") or probe_storage)()

    checks: List[CheckResult] = []
    notes: List[str] = []

    def req(name: str) -> bool:
        return name in required

    def maybe_waive(name: str, status: str, detail: str, evidence: Dict[str, Any]) -> CheckResult:
        if name in waive and status != "pass":
            return _check(
                name,
                "waived",
                req(name),
                f"waived: {detail}",
                {**evidence, "waived": True, "original_status": status},
            )
        return _check(name, status, req(name), detail, evidence)

    # platform
    checks.append(
        _check(
            "platform",
            "pass",
            req("platform"),
            f"python={platform.get('python')} platform={platform.get('platform')}",
            platform,
        )
    )

    # packages
    pkg_missing = packages.get("missing") or []
    pkg_ok = not pkg_missing and bool(packages.get("flwr_range_ok"))
    checks.append(
        maybe_waive(
            "python_packages",
            "pass" if pkg_ok else "fail",
            (
                "Required packages importable; flwr in declared range"
                if pkg_ok
                else f"Package issues missing={pkg_missing} flwr_note={packages.get('flwr_note')}"
            ),
            packages,
        )
    )

    # storage
    storage_ok = bool(storage.get("meets_min_free"))
    checks.append(
        maybe_waive(
            "storage",
            "pass" if storage_ok else "fail",
            f"free_gib={storage.get('free_gib')} (min {MIN_FREE_DISK_GIB})",
            storage,
        )
    )

    # CUDA availability
    cuda_ok = bool(torch_info.get("cuda_available"))
    checks.append(
        maybe_waive(
            "gpu_cuda",
            "pass" if cuda_ok else "fail",
            (
                "torch.cuda.is_available() is True"
                if cuda_ok
                else "CUDA not available to torch"
            ),
            torch_info,
        )
    )

    # Device mapping + VRAM advisory + board power on the *same* device
    device_parse = parse_execution_device(execution_device)
    mapping: Dict[str, Any] = {
        "mapped": False,
        "detail": "execution device not evaluated",
    }
    physical_gpu: Dict[str, Any] = {}
    if profile == PROFILE_DIAGNOSTIC and not execution_device:
        checks.append(
            _check(
                "device_mapping",
                "skip",
                req("device_mapping"),
                "diagnostic profile without --device; device mapping skipped",
                {"spec": execution_device},
            )
        )
        checks.append(
            _check(
                "vram_advisory",
                "skip",
                False,
                "skipped without execution device",
                {},
            )
        )
        checks.append(
            _check(
                "board_power_telemetry",
                "skip",
                req("board_power_telemetry"),
                "skipped without execution device",
                {},
            )
        )
    elif not device_parse.get("ok"):
        checks.append(
            maybe_waive(
                "device_mapping",
                "fail",
                device_parse.get("error") or "invalid device",
                device_parse,
            )
        )
        checks.append(
            _check(
                "vram_advisory",
                "fail",
                False,
                "VRAM advisory not evaluated (device mapping failed)",
                {},
            )
        )
        checks.append(
            maybe_waive(
                "board_power_telemetry",
                "fail",
                "Board power not evaluated (device mapping failed)",
                {},
            )
        )
    elif device_parse.get("kind") == "cpu":
        checks.append(
            maybe_waive(
                "device_mapping",
                "fail",
                "execution device is cpu; GPU calibration profiles require cuda:N",
                device_parse,
            )
        )
        checks.append(
            _check(
                "vram_advisory",
                "fail",
                False,
                "no GPU VRAM on cpu device",
                {},
            )
        )
        checks.append(
            maybe_waive(
                "board_power_telemetry",
                "fail",
                "no GPU board power on cpu device",
                {},
            )
        )
    else:
        torch_index = int(device_parse["torch_index"])
        mapping = map_torch_to_physical(
            torch_index,
            smi_gpus=list(smi.get("gpus") or []),
            torch_info=torch_info,
            cuda_visible_devices=platform.get("cuda_visible_devices")
            or os.environ.get("CUDA_VISIBLE_DEVICES"),
        )
        physical_gpu = dict(mapping.get("physical_gpu") or {})
        map_ok = bool(mapping.get("mapped")) and not any(
            lim in {"unknown_cvd_mapping"} for lim in (mapping.get("limitations") or [])
        )
        # Count mismatch already sets mapped False-ish via detail; enforce
        if "device count mismatch" in str(mapping.get("detail") or ""):
            map_ok = False
        if mapping.get("limitations"):
            notes.append("device limitations: " + ", ".join(mapping["limitations"]))
        checks.append(
            maybe_waive(
                "device_mapping",
                "pass" if map_ok else "fail",
                mapping.get("detail") or ("mapped" if map_ok else "unmapped"),
                mapping,
            )
        )

        vram = float(physical_gpu.get("memory_total_mib") or 0.0)
        vram_ok = vram >= ADVISORY_VRAM_MIB
        checks.append(
            _check(
                "vram_advisory",
                "pass" if (map_ok and vram_ok) else ("warn" if map_ok else "fail"),
                False,  # advisory never gates readiness alone
                (
                    f"device VRAM {vram} MiB vs advisory {ADVISORY_VRAM_MIB} MiB; "
                    "advisory pass does not prove workload fit or kernel success"
                    if map_ok
                    else "VRAM advisory skipped/failed due to mapping"
                ),
                {
                    "memory_total_mib": vram,
                    "advisory_mib": ADVISORY_VRAM_MIB,
                    "uuid": mapping.get("uuid"),
                },
            )
        )

        draw = physical_gpu.get("power_draw_w")
        power_ok = (
            map_ok
            and draw is not None
            and isinstance(draw, (int, float))
            and float(draw) >= 0.0
            and float(draw) == float(draw)  # finite
        )
        checks.append(
            maybe_waive(
                "board_power_telemetry",
                "pass" if power_ok else "fail",
                (
                    f"finite nonnegative board power_draw_w={draw} on uuid={mapping.get('uuid')}"
                    if power_ok
                    else (
                        "board power missing/non-finite on mapped device; "
                        "metered GPU-board energy blocked"
                    )
                ),
                {
                    "power_draw_w": draw,
                    "power_limit_w": physical_gpu.get("power_limit_w"),
                    "uuid": mapping.get("uuid"),
                    "physical_index": mapping.get("physical_index"),
                },
            )
        )

    # Manifest validation (real files when path provided)
    manifest_data = None
    manifest_result = None
    if manifest_path is None:
        checks.append(
            maybe_waive(
                "manifest_present",
                "fail",
                "no --manifest supplied; cannot validate model/datasets/traces",
                {},
            )
        )
        for name, detail in (
            ("manifest_model", "skipped: no manifest"),
            ("manifest_datasets", "skipped: no manifest"),
            ("manifest_traces", "skipped: no manifest"),
        ):
            st = "skip" if name not in required else "fail"
            checks.append(maybe_waive(name, st, detail, {}))
    else:
        mpath = Path(manifest_path)
        if not mpath.is_file():
            checks.append(
                maybe_waive(
                    "manifest_present",
                    "fail",
                    f"manifest file missing: {mpath}",
                    {"path": str(mpath)},
                )
            )
            for name in ("manifest_model", "manifest_datasets", "manifest_traces"):
                checks.append(
                    maybe_waive(name, "fail", "skipped: manifest file missing", {})
                )
        else:
            try:
                manifest_data = (
                    probes.get("manifest_loader")(mpath)
                    if probes.get("manifest_loader")
                    else load_manifest(mpath)
                )
                checks.append(
                    _check(
                        "manifest_present",
                        "pass",
                        req("manifest_present"),
                        f"loaded manifest {mpath}",
                        {
                            "path": str(mpath),
                            "model_id": (manifest_data.get("model") or {}).get("model_id"),
                            "immutable_revision": (manifest_data.get("model") or {}).get(
                                "immutable_revision"
                            ),
                        },
                    )
                )
            except Exception as exc:  # noqa: BLE001
                checks.append(
                    maybe_waive(
                        "manifest_present",
                        "fail",
                        f"manifest load error: {exc}",
                        {"path": str(mpath)},
                    )
                )
                for name in ("manifest_model", "manifest_datasets", "manifest_traces"):
                    checks.append(
                        maybe_waive(name, "fail", "skipped: manifest load error", {})
                    )
                manifest_data = None

        if manifest_data is not None:
            need_traces = "manifest_traces" in required
            need_datasets = "manifest_datasets" in required
            need_model = "manifest_model" in required
            try:
                run_req = merge_run_requirements(profile, manifest_data)
            except ValueError as exc:
                run_req = None
                notes.append(f"run requirements error: {exc}")
            if probes.get("manifest_validate"):
                manifest_result = probes["manifest_validate"](
                    manifest_data,
                    require_traces=need_traces,
                    require_datasets=need_datasets,
                    require_model=need_model,
                    profile=profile,
                    run_requirements=run_req,
                )
            elif run_req is None:
                from flowertune_flexlora.m2a_manifest import ManifestValidationResult

                manifest_result = ManifestValidationResult(
                    ok=False,
                    errors=[f"run requirements invalid"],
                    model_ok=False,
                    datasets_ok=False,
                    traces_ok=False,
                    revision_ok=False,
                )
            else:
                # Profile declares required clients/splits; force asset flags from profile checks.
                run_req.require_traces = need_traces
                run_req.require_datasets = need_datasets
                run_req.require_model = need_model
                if need_traces:
                    run_req.require_coverage_bounds = True
                manifest_result = validate_manifest(
                    manifest_data,
                    run_requirements=run_req,
                    profile=profile,
                )
            evid = manifest_result.to_dict()
            checks.append(
                maybe_waive(
                    "manifest_model",
                    "pass" if manifest_result.model_ok else "fail",
                    (
                        f"model ok id={manifest_result.model_id} "
                        f"rev={manifest_result.immutable_revision}"
                        if manifest_result.model_ok
                        else "model validation failed: "
                        + "; ".join(
                            e
                            for e in manifest_result.errors
                            if not e.startswith("dataset:")
                            and not e.startswith("trace:")
                            and not e.startswith("datasets.")
                            and not e.startswith("traces.")
                        )[:500]
                    ),
                    evid,
                )
            )
            checks.append(
                maybe_waive(
                    "manifest_datasets",
                    "pass" if manifest_result.datasets_ok else "fail",
                    (
                        "dataset splits/hashes ok"
                        if manifest_result.datasets_ok
                        else "dataset validation failed: "
                        + "; ".join(
                            e for e in manifest_result.errors if e.startswith("dataset:")
                        )[:500]
                    ),
                    evid,
                )
            )
            if need_traces:
                checks.append(
                    maybe_waive(
                        "manifest_traces",
                        "pass" if manifest_result.traces_ok else "fail",
                        (
                            "trace schema/coverage/hashes ok"
                            if manifest_result.traces_ok
                            else "trace validation failed: "
                            + "; ".join(
                                e
                                for e in manifest_result.errors
                                if e.startswith("trace:") or e.startswith("traces.")
                            )[:500]
                        ),
                        evid,
                    )
                )
            else:
                checks.append(
                    _check(
                        "manifest_traces",
                        "skip",
                        False,
                        "traces not required for this profile "
                        "(single-client energy/calibration without CI accounting)",
                        {"traces_evaluated": False},
                    )
                )

    host_class = classify_host(torch_info, smi)
    if host_class == "cpu_torch":
        notes.append(
            "Host classified as cpu_torch. Do not claim M2A GPU readiness from this workstation."
        )
    notes.append(
        "RAPL is component/domain energy unless whole-node coverage is independently established."
    )
    notes.append(
        "Allow-missing/waive never sets ready_for_fm_calibration=True when required checks are unmet."
    )

    # Compute readiness for all profiles from the same check vector
    readiness: Dict[str, bool] = {}
    for p in ALL_PROFILES:
        ready_p, _, _, _ = evaluate_profile_readiness(checks, p)
        readiness[p] = ready_p
    # Diagnostic complete == diagnostic profile ready
    readiness["diagnostic_complete"] = readiness[PROFILE_DIAGNOSTIC]

    ready, blockers, unmet, waived = evaluate_profile_readiness(checks, profile)
    # Safety: never ready if any waived required check exists
    if waived and profile != PROFILE_DIAGNOSTIC:
        ready = False
    if profile == PROFILE_DIAGNOSTIC:
        # Diagnostic readiness is diagnostic_complete only; FM calibration flag false
        ready_for_fm = False
        notes.append(
            "diagnostic profile never sets ready_for_fm_calibration=True"
        )
    else:
        ready_for_fm = ready
        readiness[profile] = ready_for_fm

    overall = "pass" if ready else "fail"
    if profile == PROFILE_DIAGNOSTIC:
        overall = "pass" if readiness["diagnostic_complete"] else "fail"

    return PreflightReport(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        host_class=host_class,
        profile=profile,
        overall_status=overall,
        ready_for_fm_calibration=ready_for_fm if profile != PROFILE_DIAGNOSTIC else False,
        readiness=readiness,
        checks=checks,
        blockers=blockers if profile != PROFILE_DIAGNOSTIC else (
            blockers if not readiness["diagnostic_complete"] else []
        ),
        unmet=unmet,
        waived=waived,
        notes=notes,
        execution_device=execution_device,
        manifest_path=str(manifest_path) if manifest_path else None,
    )


def render_markdown(report: PreflightReport) -> str:
    lines = [
        "# M2A preflight report (local)",
        "",
        f"- Generated (UTC): `{report.timestamp_utc}`",
        f"- Host class: `{report.host_class}`",
        f"- Profile: `{report.profile}`",
        f"- Execution device: `{report.execution_device}`",
        f"- Manifest: `{report.manifest_path}`",
        f"- Overall: `{report.overall_status}`",
        f"- Ready for FM calibration: `{report.ready_for_fm_calibration}`",
        "",
        "## Readiness profiles",
        "",
    ]
    for k, v in sorted(report.readiness.items()):
        lines.append(f"- `{k}`: `{v}`")
    lines.extend(["", "## Blockers", ""])
    if report.blockers:
        for b in report.blockers:
            lines.append(f"- {b}")
    else:
        lines.append("- None")
    lines.extend(["", "## Unmet", ""])
    if report.unmet:
        for u in report.unmet:
            lines.append(f"- {u}")
    else:
        lines.append("- None")
    lines.extend(["", "## Waived", ""])
    if report.waived:
        for w in report.waived:
            lines.append(f"- {w}")
    else:
        lines.append("- None")
    lines.extend(["", "## Checks", ""])
    lines.append("| Check | Status | Required | Detail |")
    lines.append("|-------|--------|----------|--------|")
    for c in report.checks:
        detail = c.detail.replace("|", "\\|")
        lines.append(
            f"| {c.name} | {c.status} | {c.required_for_profile} | {detail} |"
        )
    lines.extend(["", "## Notes", ""])
    for n in report.notes:
        lines.append(f"- {n}")
    lines.extend(["", "## Disclaimer", "", report.to_dict()["disclaimer"], ""])
    return "\n".join(lines)


def write_reports(
    report: PreflightReport, out_dir: Path, json_out: Optional[Path] = None
) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = json_out or (out_dir / "preflight.json")
    md_path = out_dir / "preflight.md"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="M2A offline host preflight with manifest validation (no training)."
    )
    p.add_argument(
        "--profile",
        choices=ALL_PROFILES,
        default=PROFILE_DIAGNOSTIC,
        help="Readiness profile to evaluate",
    )
    p.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Machine-readable asset manifest JSON (required for calibration profiles)",
    )
    p.add_argument(
        "--device",
        default=None,
        help="Execution device, e.g. cuda:0 (required for GPU profiles)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory for local machine-specific reports",
    )
    p.add_argument("--json-out", type=Path, default=None)
    p.add_argument(
        "--waive",
        action="append",
        default=[],
        help=(
            "Mark a check as waived (repeatable). Waived required checks remain unmet "
            "for ready_for_fm_calibration."
        ),
    )
    # Backward-compatible aliases that ONLY add waivers; never force readiness True
    p.add_argument(
        "--allow-missing-data",
        action="store_true",
        help="Waive manifest_model/datasets/traces (still unmet for calibration readiness)",
    )
    p.add_argument(
        "--allow-missing-board-power",
        action="store_true",
        help="Waive board_power_telemetry (still unmet for energy readiness)",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    waive = list(args.waive or [])
    if args.allow_missing_data:
        waive.extend(["manifest_model", "manifest_datasets", "manifest_traces", "manifest_present"])
    if args.allow_missing_board_power:
        waive.append("board_power_telemetry")
    try:
        report = run_preflight(
            profile=args.profile,
            manifest_path=args.manifest,
            execution_device=args.device,
            waive_checks=waive,
        )
        paths = write_reports(report, args.out_dir, args.json_out)
        print(
            f"M2A preflight profile={report.profile} overall={report.overall_status} "
            f"host_class={report.host_class}"
        )
        print(f"ready_for_fm_calibration={report.ready_for_fm_calibration}")
        print(f"readiness={json.dumps(report.readiness, sort_keys=True)}")
        if report.unmet:
            print("unmet:")
            for u in report.unmet:
                print(f"  - {u}")
        if report.waived:
            print("waived:")
            for w in report.waived:
                print(f"  - {w}")
        print(f"wrote {paths['json']}")
        print(f"wrote {paths['markdown']}")
        if report.profile == PROFILE_DIAGNOSTIC:
            return 0 if report.readiness.get("diagnostic_complete") else 1
        return 0 if report.ready_for_fm_calibration else 1
    except Exception as exc:  # noqa: BLE001
        print(f"preflight internal error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

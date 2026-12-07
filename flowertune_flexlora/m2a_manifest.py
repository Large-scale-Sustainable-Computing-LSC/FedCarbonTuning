"""Machine-readable M2A asset manifest load and fail-closed filesystem validation.

Does not download files. Does not infer model readiness from path substrings.
Does not impute, interpolate, or fill carbon traces from neighbours/future hours.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from api.trace_validation import (
    INTENSITY_COL,
    UTC_COL,
    TraceValidationError,
    validate_carbon_dataframe,
)

MANIFEST_VERSION = 1
HASH_CHUNK = 1024 * 1024

# Profiles that declare default run requirements (overridable via manifest["run"]).
PROFILE_SINGLE = "single_client_fixed_work_calibration"
PROFILE_ENERGY = "measured_gpu_energy"
PROFILE_FEDERATED = "federated_carbon_policy"

MUTABLE_REVISION_NAMES = {
    "main",
    "master",
    "develop",
    "development",
    "latest",
    "head",
    "trunk",
    "default",
    "stable",
    "release",
}

PLACEHOLDER_PATTERNS = (
    re.compile(r"^<[^>]*>$"),
    re.compile(r"(?i)^(todo|tbd|changeme|replace.?me|your-.+|xxx+)$"),
    re.compile(r"(?i)^hub-revision"),
    re.compile(r"(?i)^<.*>$"),
)

@dataclass
class RunRequirements:
    """What the selected run/profile must find in the manifest."""

    profile: str
    expected_client_ids: List[int]
    required_splits: List[str]
    require_model: bool = True
    require_datasets: bool = True
    require_traces: bool = False
    expected_regions: Dict[int, str] = field(default_factory=dict)
    coverage_utc_start: Optional[str] = None
    coverage_utc_end: Optional[str] = None
    resolution: str = "1h"
    forecast_lookback_hours: int = 0
    require_coverage_bounds: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile": self.profile,
            "expected_client_ids": list(self.expected_client_ids),
            "required_splits": list(self.required_splits),
            "require_model": self.require_model,
            "require_datasets": self.require_datasets,
            "require_traces": self.require_traces,
            "expected_regions": {str(k): v for k, v in self.expected_regions.items()},
            "coverage_utc_start": self.coverage_utc_start,
            "coverage_utc_end": self.coverage_utc_end,
            "resolution": self.resolution,
            "forecast_lookback_hours": self.forecast_lookback_hours,
            "require_coverage_bounds": self.require_coverage_bounds,
        }


def default_run_requirements(profile: str) -> RunRequirements:
    """Declare expected clients/splits per readiness profile."""
    if profile in {PROFILE_SINGLE, PROFILE_ENERGY}:
        # Calibration / energy: single client; train+eval only (no test required).
        return RunRequirements(
            profile=profile,
            expected_client_ids=[0],
            required_splits=["training", "eval"],
            require_model=True,
            require_datasets=True,
            require_traces=False,
            require_coverage_bounds=False,
        )
    if profile == PROFILE_FEDERATED:
        return RunRequirements(
            profile=profile,
            expected_client_ids=[0, 1, 2],
            required_splits=["training", "eval", "test"],
            require_model=True,
            require_datasets=True,
            require_traces=True,
            expected_regions={0: "AU-NSW", 1: "CN", 2: "US-CAL-LDWP"},
            resolution="1h",
            forecast_lookback_hours=0,
            require_coverage_bounds=True,
        )
    # diagnostic / unknown: no asset requirements
    return RunRequirements(
        profile=profile,
        expected_client_ids=[],
        required_splits=[],
        require_model=False,
        require_datasets=False,
        require_traces=False,
    )


def merge_run_requirements(
    profile: str, manifest: Dict[str, Any]
) -> RunRequirements:
    """Overlay optional manifest['run'] declarations onto profile defaults."""
    base = default_run_requirements(profile)
    run = manifest.get("run")
    if not isinstance(run, dict):
        return base
    if "expected_client_ids" in run:
        ids = run["expected_client_ids"]
        if not isinstance(ids, list) or not ids:
            raise ValueError("run.expected_client_ids must be a non-empty list when present")
        base.expected_client_ids = [int(x) for x in ids]
    if "required_splits" in run:
        splits = run["required_splits"]
        if not isinstance(splits, list) or not splits:
            raise ValueError("run.required_splits must be a non-empty list when present")
        base.required_splits = [str(s) for s in splits]
    if "expected_regions" in run:
        regions = run["expected_regions"]
        if not isinstance(regions, dict):
            raise ValueError("run.expected_regions must be an object mapping client_id->region")
        base.expected_regions = {int(k): str(v) for k, v in regions.items()}
    if "coverage_utc_start" in run:
        base.coverage_utc_start = run["coverage_utc_start"]
    if "coverage_utc_end" in run:
        base.coverage_utc_end = run["coverage_utc_end"]
    if "resolution" in run:
        base.resolution = str(run["resolution"])
    if "forecast_lookback_hours" in run:
        base.forecast_lookback_hours = int(run["forecast_lookback_hours"])
        if base.forecast_lookback_hours < 0:
            raise ValueError("run.forecast_lookback_hours must be >= 0")
    if "require_traces" in run:
        base.require_traces = bool(run["require_traces"])
    if "require_coverage_bounds" in run:
        base.require_coverage_bounds = bool(run["require_coverage_bounds"])
    elif base.require_traces:
        base.require_coverage_bounds = True
    return base


@dataclass
class FileCheck:
    path: str
    expected_sha256: Optional[str]
    status: str  # pass | fail | missing
    detail: str
    actual_sha256: Optional[str] = None


@dataclass
class ManifestValidationResult:
    ok: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    file_checks: List[FileCheck] = field(default_factory=list)
    model_id: Optional[str] = None
    immutable_revision: Optional[str] = None
    local_snapshot_path: Optional[str] = None
    provenance: Dict[str, Any] = field(default_factory=dict)
    datasets_ok: bool = False
    model_ok: bool = False
    traces_ok: bool = False
    traces_evaluated: bool = False
    revision_ok: bool = False
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "model_id": self.model_id,
            "immutable_revision": self.immutable_revision,
            "local_snapshot_path": self.local_snapshot_path,
            "provenance": dict(self.provenance),
            "datasets_ok": self.datasets_ok,
            "model_ok": self.model_ok,
            "traces_ok": self.traces_ok,
            "traces_evaluated": self.traces_evaluated,
            "revision_ok": self.revision_ok,
            "file_checks": [
                {
                    "path": f.path,
                    "expected_sha256": f.expected_sha256,
                    "actual_sha256": f.actual_sha256,
                    "status": f.status,
                    "detail": f.detail,
                }
                for f in self.file_checks
            ],
            "evidence": dict(self.evidence),
        }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(HASH_CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: Path) -> Dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("manifest root must be a JSON object")
    version = raw.get("manifest_version")
    if version != MANIFEST_VERSION:
        raise ValueError(
            f"unsupported manifest_version={version!r}; expected {MANIFEST_VERSION}"
        )
    return raw


def _resolve(base: Path, rel: str) -> Path:
    p = Path(rel)
    if p.is_absolute():
        return p
    return (base / p).resolve()


def _check_file(
    path: Path,
    expected_sha256: Optional[str],
    *,
    label: str,
) -> FileCheck:
    if not path.is_file():
        return FileCheck(
            path=str(path),
            expected_sha256=expected_sha256,
            status="missing",
            detail=f"{label}: file missing",
        )
    if not expected_sha256:
        return FileCheck(
            path=str(path),
            expected_sha256=None,
            status="fail",
            detail=f"{label}: sha256 required in manifest (no silent skip)",
        )
    actual = sha256_file(path)
    if actual.lower() != expected_sha256.lower():
        return FileCheck(
            path=str(path),
            expected_sha256=expected_sha256.lower(),
            actual_sha256=actual,
            status="fail",
            detail=f"{label}: sha256 mismatch",
        )
    return FileCheck(
        path=str(path),
        expected_sha256=expected_sha256.lower(),
        actual_sha256=actual,
        status="pass",
        detail=f"{label}: ok",
    )


def _weight_files_from_index(index_path: Path) -> List[str]:
    data = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = data.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"weight index missing non-empty weight_map: {index_path}")
    seen = set()
    ordered: List[str] = []
    for shard in weight_map.values():
        if not isinstance(shard, str):
            raise ValueError(f"non-string shard name in weight_map of {index_path}")
        if shard not in seen:
            seen.add(shard)
            ordered.append(shard)
    return ordered


def _norm_unit(raw: str) -> str:
    text = str(raw).strip().lower().replace(" ", "")
    text = text.replace("₂", "2")
    return text


def validate_immutable_revision(
    revision: Any,
    *,
    content_addressed: Optional[Dict[str, Any]] = None,
    verified_local_digest: Optional[str] = None,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Accept only immutable commit ids or verified content-addressed snapshots.

    Local file hashes verify on-disk bytes only. They do **not** prove that those
    bytes correspond to a claimed upstream Hub/git commit unless that association
    is separately evidenced (asserted provenance).
    """
    evidence: Dict[str, Any] = {
        "verified_locally": [],
        "asserted_provenance_only": [],
        "note": (
            "Local sha256 checks verify on-disk bytes. They do not by themselves "
            "prove association with a claimed upstream commit/revision."
        ),
    }

    if content_addressed is not None:
        if not isinstance(content_addressed, dict):
            return False, "content_addressed_local_snapshot must be an object", evidence
        algo = str(content_addressed.get("algorithm") or "").lower()
        digest = content_addressed.get("digest")
        if algo != "sha256":
            return False, f"unsupported content-addressed algorithm: {algo!r}", evidence
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            return False, "content_addressed digest must be 64-char hex sha256", evidence
        if verified_local_digest is None:
            return (
                False,
                "content-addressed snapshot declared but local digest was not computed",
                evidence,
            )
        if verified_local_digest.lower() != digest.lower():
            return (
                False,
                "content-addressed digest mismatch vs recomputed local snapshot digest",
                evidence,
            )
        evidence["verified_locally"].append("content_addressed_snapshot_sha256")
        evidence["kind"] = "content_addressed_local_snapshot"
        return True, f"content-addressed local snapshot sha256={digest.lower()}", evidence

    if revision is None or revision == "":
        return False, "model.immutable_revision missing", evidence
    if not isinstance(revision, str):
        return False, "model.immutable_revision must be a string when not content-addressed", evidence

    text = revision.strip()
    for pat in PLACEHOLDER_PATTERNS:
        if pat.search(text):
            return False, f"placeholder immutable_revision rejected: {text!r}", evidence
    if "<" in text or ">" in text:
        return False, f"placeholder immutable_revision rejected: {text!r}", evidence

    lower = text.lower()
    if lower in MUTABLE_REVISION_NAMES:
        return False, f"mutable revision name rejected: {text!r}", evidence
    # Common mutable tag/branch patterns
    if re.fullmatch(r"(?i)v?\d+\.\d+(\.\d+)?(-[A-Za-z0-9.]+)?", text) and not re.fullmatch(
        r"[0-9a-fA-F]{7,40}", text
    ):
        return False, f"mutable tag-like revision rejected: {text!r}", evidence
    if "/" in text or text.startswith("refs/"):
        return False, f"branch/ref-like revision rejected: {text!r}", evidence

    if re.fullmatch(r"[0-9a-fA-F]{40}", text):
        evidence["kind"] = "git_or_hub_commit_sha40"
        evidence["asserted_provenance_only"].append(
            "immutable_revision string claimed as upstream commit; "
            "local hashes do not prove that binding"
        )
        return True, f"immutable commit-like revision {text.lower()}", evidence

    if re.fullmatch(r"[0-9a-fA-F]{7,39}", text):
        # Accept short SHAs only if explicitly allowed? User asked for supported
        # immutable identifier — require full 40 for fail-closed, reject short.
        return (
            False,
            f"short SHA {text!r} rejected; require full 40-char commit id "
            "or content_addressed_local_snapshot",
            evidence,
        )

    return (
        False,
        f"unsupported immutable_revision {text!r}; "
        "require 40-char hex commit id or content_addressed_local_snapshot",
        evidence,
    )


def compute_listed_snapshot_digest(file_checks: Sequence[FileCheck]) -> Optional[str]:
    """Content-address local snapshot from sorted path+sha256 of passed file checks."""
    lines = []
    for fc in file_checks:
        if fc.status != "pass" or not fc.actual_sha256:
            continue
        lines.append(f"{fc.actual_sha256.lower()}  {Path(fc.path).name}")
    if not lines:
        return None
    payload = "\n".join(sorted(lines)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _parse_utc_required(value: Any, *, field_name: str) -> datetime:
    if value is None or value == "":
        raise ValueError(f"{field_name} missing")
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        raise ValueError(f"{field_name} must be timezone-aware UTC (got naive {value!r})")
    return ts.tz_convert("UTC").to_pydatetime()


def _validate_resolution(resolution: str) -> None:
    norm = str(resolution).strip().lower().replace(" ", "")
    if norm not in {"1h", "1hour", "hourly", "60m", "60min"}:
        raise ValueError(
            f"unsupported trace resolution {resolution!r}; only hourly (1h) is supported"
        )


def validate_manifest(
    manifest: Dict[str, Any],
    *,
    run_requirements: Optional[RunRequirements] = None,
    require_traces: Optional[bool] = None,
    require_datasets: Optional[bool] = None,
    require_model: Optional[bool] = None,
    profile: Optional[str] = None,
) -> ManifestValidationResult:
    """Validate local files against an explicit manifest (fail-closed)."""
    result = ManifestValidationResult(ok=True)
    result.provenance = dict(manifest.get("provenance") or {})

    if run_requirements is None:
        try:
            run_requirements = merge_run_requirements(
                profile or str((manifest.get("run") or {}).get("profile") or "diagnostic"),
                manifest,
            )
        except ValueError as exc:
            result.errors.append(f"run requirements invalid: {exc}")
            result.ok = False
            result.evidence["run_requirements_error"] = str(exc)
            return result

    if require_traces is not None:
        run_requirements.require_traces = require_traces
    if require_datasets is not None:
        run_requirements.require_datasets = require_datasets
    if require_model is not None:
        run_requirements.require_model = require_model

    req = run_requirements
    result.evidence["run_requirements"] = req.to_dict()

    model = manifest.get("model")
    if require_model if require_model is not None else req.require_model:
        if not isinstance(model, dict):
            result.errors.append("model section missing or not an object")
            result.model_ok = False
            result.revision_ok = False
            model = {}
    else:
        model = dict(model or {})

    result.model_id = model.get("model_id") if isinstance(model, dict) else None
    result.immutable_revision = (
        model.get("immutable_revision") if isinstance(model, dict) else None
    )
    snapshot_raw = model.get("local_snapshot_path") if isinstance(model, dict) else None
    result.local_snapshot_path = snapshot_raw

    need_model = req.require_model
    snapshot = Path(snapshot_raw).expanduser() if snapshot_raw else None

    # --- Immutable revision (before treating model as ok) ---
    content_addr = None
    if isinstance(model, dict):
        content_addr = model.get("content_addressed_local_snapshot")
    # Digest may be filled after file checks; first-pass structural validation:
    rev_ok, rev_detail, rev_evidence = validate_immutable_revision(
        result.immutable_revision if content_addr is None else None,
        content_addressed=content_addr if content_addr is not None else None,
        verified_local_digest=None if content_addr is not None else None,
    )
    # For content-addressed we defer final digest check until files are hashed.
    if content_addr is None:
        result.revision_ok = rev_ok
        if need_model and not rev_ok:
            result.errors.append(f"model.immutable_revision: {rev_detail}")
        result.evidence["revision"] = rev_evidence
        result.evidence["revision_detail"] = rev_detail
    else:
        # Structural pre-check without digest
        if not isinstance(content_addr, dict):
            result.revision_ok = False
            result.errors.append("model.content_addressed_local_snapshot must be an object")
        elif str(content_addr.get("algorithm") or "").lower() != "sha256":
            result.revision_ok = False
            result.errors.append("content_addressed_local_snapshot.algorithm must be sha256")
        elif not re.fullmatch(
            r"[0-9a-fA-F]{64}", str(content_addr.get("digest") or "")
        ):
            result.revision_ok = False
            result.errors.append(
                "content_addressed_local_snapshot.digest must be 64-char hex"
            )
        else:
            result.immutable_revision = f"content_addressed:sha256:{content_addr.get('digest')}"
            result.evidence["revision_pending_digest_verify"] = True

    if need_model:
        if not result.model_id:
            result.errors.append("model.model_id missing")
        if not snapshot_raw:
            result.errors.append("model.local_snapshot_path missing")
        if snapshot is not None and not snapshot.is_dir():
            result.errors.append(
                f"model.local_snapshot_path is not a directory: {snapshot}"
            )

    if need_model and snapshot is not None and snapshot.is_dir() and isinstance(model, dict):
        cfg = model.get("config_file") or {}
        if not isinstance(cfg, dict) or not cfg.get("path"):
            result.errors.append("model.config_file.path missing")
        else:
            fc = _check_file(
                _resolve(snapshot, cfg["path"]),
                cfg.get("sha256"),
                label="model.config_file",
            )
            result.file_checks.append(fc)
            if fc.status != "pass":
                result.errors.append(fc.detail)

        tok_files = model.get("tokenizer_files") or []
        if not isinstance(tok_files, list) or not tok_files:
            result.errors.append("model.tokenizer_files empty")
        else:
            for i, entry in enumerate(tok_files):
                if not isinstance(entry, dict) or not entry.get("path"):
                    result.errors.append(f"model.tokenizer_files[{i}] invalid")
                    continue
                fc = _check_file(
                    _resolve(snapshot, entry["path"]),
                    entry.get("sha256"),
                    label=f"tokenizer:{entry['path']}",
                )
                result.file_checks.append(fc)
                if fc.status != "pass":
                    result.errors.append(fc.detail)

        weight_index = model.get("weight_index")
        weight_files = list(model.get("weight_files") or [])
        shard_names_from_index: List[str] = []

        if weight_index:
            if not isinstance(weight_index, dict) or not weight_index.get("path"):
                result.errors.append("model.weight_index.path missing")
            else:
                index_path = _resolve(snapshot, weight_index["path"])
                fc = _check_file(
                    index_path,
                    weight_index.get("sha256"),
                    label="model.weight_index",
                )
                result.file_checks.append(fc)
                if fc.status != "pass":
                    result.errors.append(fc.detail)
                elif index_path.is_file():
                    try:
                        shard_names_from_index = _weight_files_from_index(index_path)
                    except ValueError as exc:
                        result.errors.append(str(exc))

        declared: Dict[str, Optional[str]] = {}
        for i, entry in enumerate(weight_files):
            if not isinstance(entry, dict) or not entry.get("path"):
                result.errors.append(f"model.weight_files[{i}] invalid")
                continue
            declared[entry["path"].replace("\\", "/")] = entry.get("sha256")

        required_shards = shard_names_from_index or list(declared.keys())
        if not required_shards:
            result.errors.append(
                "no weight shards declared (provide weight_index and/or weight_files)"
            )

        for shard_rel in required_shards:
            norm = shard_rel.replace("\\", "/")
            expected = declared.get(norm)
            if expected is None and norm not in declared:
                result.errors.append(
                    f"weight shard referenced by index but missing from "
                    f"weight_files with sha256: {norm}"
                )
                result.file_checks.append(
                    FileCheck(
                        path=str(_resolve(snapshot, norm)),
                        expected_sha256=None,
                        status="fail",
                        detail=f"weight shard undeclared in manifest: {norm}",
                    )
                )
                continue
            fc = _check_file(
                _resolve(snapshot, norm),
                expected,
                label=f"weight:{norm}",
            )
            result.file_checks.append(fc)
            if fc.status != "pass":
                result.errors.append(fc.detail)

        if content_addr is not None and isinstance(content_addr, dict):
            local_digest = compute_listed_snapshot_digest(result.file_checks)
            rev_ok, rev_detail, rev_evidence = validate_immutable_revision(
                None,
                content_addressed=content_addr,
                verified_local_digest=local_digest,
            )
            result.revision_ok = rev_ok
            result.evidence["revision"] = rev_evidence
            result.evidence["revision_detail"] = rev_detail
            result.evidence["recomputed_local_snapshot_digest"] = local_digest
            if not rev_ok:
                result.errors.append(f"model.content_addressed_local_snapshot: {rev_detail}")

        model_file_fail = any(
            fc.status != "pass"
            for fc in result.file_checks
            if fc.detail.startswith(
                ("model.", "tokenizer:", "weight:", "weight shard", "weight_extra:")
            )
        )
        model_error_present = any(
            e.startswith(
                (
                    "model.",
                    "tokenizer:",
                    "weight:",
                    "weight shard",
                    "no weight shards",
                )
            )
            for e in result.errors
        )
        result.model_ok = (
            bool(result.model_id and snapshot and snapshot.is_dir())
            and result.revision_ok
            and not model_file_fail
            and not model_error_present
        )
    elif need_model:
        result.model_ok = False
    else:
        result.model_ok = True
        if not need_model:
            result.revision_ok = True

    # --- Datasets (required clients/splits) ---
    datasets = manifest.get("datasets")
    if req.require_datasets:
        if not isinstance(datasets, dict):
            result.errors.append("datasets section missing or not an object")
            result.datasets_ok = False
        else:
            data_root = (
                Path(datasets["path_root"]).expanduser()
                if datasets.get("path_root")
                else None
            )
            clients = datasets.get("clients")
            if not isinstance(clients, list):
                result.errors.append("datasets.clients must be a list")
                result.datasets_ok = False
            elif not clients:
                result.errors.append("datasets.clients empty")
                result.datasets_ok = False
            else:
                ds_errors_before = len(result.errors)
                seen_ids: List[int] = []
                by_id: Dict[int, Dict[str, Any]] = {}
                for i, client in enumerate(clients):
                    if not isinstance(client, dict):
                        result.errors.append(f"datasets.clients[{i}] not an object")
                        continue
                    if "client_id" not in client:
                        result.errors.append(f"datasets.clients[{i}].client_id missing")
                        continue
                    try:
                        cid = int(client["client_id"])
                    except (TypeError, ValueError):
                        result.errors.append(
                            f"datasets.clients[{i}].client_id invalid: {client.get('client_id')!r}"
                        )
                        continue
                    if cid in by_id:
                        result.errors.append(f"datasets: duplicate client_id {cid}")
                        continue
                    by_id[cid] = client
                    seen_ids.append(cid)
                    splits = client.get("splits")
                    if not isinstance(splits, dict):
                        result.errors.append(
                            f"datasets client {cid}: splits must be an object"
                        )
                        continue
                    if not splits:
                        result.errors.append(
                            f"datasets client {cid}: splits dictionary empty"
                        )
                        continue

                for cid in req.expected_client_ids:
                    if cid not in by_id:
                        result.errors.append(
                            f"datasets: required client_id {cid} missing from manifest"
                        )
                        continue
                    splits = by_id[cid].get("splits") or {}
                    if not isinstance(splits, dict) or not splits:
                        continue  # already errored
                    for split_name in req.required_splits:
                        if split_name not in splits:
                            result.errors.append(
                                f"datasets client {cid}: required split {split_name!r} missing"
                            )
                            continue
                        meta = splits[split_name]
                        if not isinstance(meta, dict) or not meta.get("path"):
                            result.errors.append(
                                f"datasets client {cid} split {split_name}: path missing"
                            )
                            continue
                        path = Path(meta["path"]).expanduser()
                        if not path.is_absolute() and data_root is not None:
                            path = _resolve(data_root, meta["path"])
                        elif not path.is_absolute():
                            path = Path(meta["path"]).resolve()
                        fc = _check_file(
                            path,
                            meta.get("sha256"),
                            label=f"dataset:c{cid}:{split_name}",
                        )
                        result.file_checks.append(fc)
                        if fc.status != "pass":
                            result.errors.append(fc.detail)
                    # Extra splits (e.g. test) are allowed but not required
                    for split_name, meta in splits.items():
                        if split_name in req.required_splits:
                            continue
                        if not isinstance(meta, dict) or not meta.get("path"):
                            result.warnings.append(
                                f"datasets client {cid}: optional split {split_name!r} invalid"
                            )
                            continue
                        path = Path(meta["path"]).expanduser()
                        if not path.is_absolute() and data_root is not None:
                            path = _resolve(data_root, meta["path"])
                        elif not path.is_absolute():
                            path = Path(meta["path"]).resolve()
                        if meta.get("sha256"):
                            fc = _check_file(
                                path,
                                meta.get("sha256"),
                                label=f"dataset_optional:c{cid}:{split_name}",
                            )
                            result.file_checks.append(fc)
                            if fc.status != "pass":
                                result.warnings.append(fc.detail)

                result.datasets_ok = len(result.errors) == ds_errors_before
    else:
        result.datasets_ok = True

    # --- Traces ---
    result.traces_evaluated = bool(req.require_traces)
    if req.require_traces:
        traces = manifest.get("traces")
        t_errors_before = len(result.errors)
        if not isinstance(traces, dict):
            result.errors.append("traces section missing or not an object")
            result.traces_ok = False
        else:
            try:
                _validate_resolution(req.resolution or traces.get("resolution") or "1h")
            except ValueError as exc:
                result.errors.append(str(exc))

            # Effective coverage: run requirements override, else per-client, else fail
            cov_start = req.coverage_utc_start or traces.get("coverage_utc_start")
            cov_end = req.coverage_utc_end or traces.get("coverage_utc_end")
            if req.require_coverage_bounds and (not cov_start or not cov_end):
                result.errors.append(
                    "traces: coverage_utc_start/coverage_utc_end required when "
                    "coverage is required for this profile/run"
                )

            lookback = int(req.forecast_lookback_hours or 0)
            coverage_pair: Optional[Tuple[datetime, datetime]] = None
            if cov_start and cov_end:
                try:
                    start_dt = _parse_utc_required(
                        cov_start, field_name="coverage_utc_start"
                    )
                    end_dt = _parse_utc_required(cov_end, field_name="coverage_utc_end")
                    if lookback:
                        start_dt = start_dt - timedelta(hours=lookback)
                    if end_dt < start_dt:
                        raise ValueError("coverage_utc_end precedes coverage_utc_start")
                    coverage_pair = (start_dt, end_dt)
                    result.evidence["effective_coverage_utc"] = {
                        "start": start_dt.isoformat(),
                        "end": end_dt.isoformat(),
                        "forecast_lookback_hours": lookback,
                    }
                except ValueError as exc:
                    result.errors.append(f"traces coverage: {exc}")

            trace_root = (
                Path(traces["path_root"]).expanduser()
                if traces.get("path_root")
                else None
            )
            trace_clients = traces.get("clients")
            if not isinstance(trace_clients, list) or not trace_clients:
                result.errors.append(
                    "traces.clients empty but traces required for profile/run"
                )
            else:
                seen_trace_ids: Dict[int, Dict[str, Any]] = {}
                for i, client in enumerate(trace_clients):
                    if not isinstance(client, dict):
                        result.errors.append(f"traces.clients[{i}] not an object")
                        continue
                    if "client_id" not in client:
                        result.errors.append(f"traces.clients[{i}].client_id missing")
                        continue
                    try:
                        cid = int(client["client_id"])
                    except (TypeError, ValueError):
                        result.errors.append(
                            f"traces.clients[{i}].client_id invalid"
                        )
                        continue
                    if cid in seen_trace_ids:
                        result.errors.append(f"traces: duplicate client_id {cid}")
                        continue
                    seen_trace_ids[cid] = client

                for cid in req.expected_client_ids:
                    if cid not in seen_trace_ids:
                        result.errors.append(
                            f"traces: required client_id {cid} missing from manifest"
                        )
                        continue
                    client = seen_trace_ids[cid]
                    region = client.get("region")
                    expected_region = req.expected_regions.get(cid)
                    if expected_region is not None and region != expected_region:
                        result.errors.append(
                            f"trace:c{cid}: region {region!r} does not match "
                            f"run expected region {expected_region!r}"
                        )
                    if not client.get("path"):
                        result.errors.append(f"traces client {cid}: path missing")
                        continue
                    path = Path(client["path"]).expanduser()
                    if not path.is_absolute() and trace_root is not None:
                        path = _resolve(trace_root, client["path"])
                    elif not path.is_absolute():
                        path = Path(client["path"]).resolve()
                    fc = _check_file(
                        path,
                        client.get("sha256"),
                        label=f"trace:c{cid}",
                    )
                    result.file_checks.append(fc)
                    if fc.status != "pass":
                        result.errors.append(fc.detail)
                        continue

                    schema = dict(client.get("schema") or {})
                    units = schema.get("units") or client.get("units")
                    if not units:
                        result.errors.append(f"trace:c{cid}: units missing")
                        continue
                    nu = _norm_unit(str(units)).replace("₂", "2")
                    if nu not in {"gco2eq/kwh", "gco2eq/kwh(direct)"}:
                        result.errors.append(
                            f"trace:c{cid}: unsupported units {units!r}"
                        )
                        continue

                    ts_col = schema.get("timestamp_column") or UTC_COL
                    ci_col = schema.get("intensity_column") or INTENSITY_COL
                    try:
                        df = pd.read_csv(path)
                    except Exception as exc:  # noqa: BLE001
                        result.errors.append(f"trace:c{cid}: failed to read CSV: {exc}")
                        continue
                    if ts_col not in df.columns or ci_col not in df.columns:
                        result.errors.append(
                            f"trace:c{cid}: required columns missing "
                            f"(need {ts_col!r}, {ci_col!r}; have {list(df.columns)})"
                        )
                        continue
                    # Map to canonical columns for shared validator
                    work = df.rename(
                        columns={ts_col: UTC_COL, ci_col: INTENSITY_COL}
                    )[[UTC_COL, INTENSITY_COL]].copy()

                    # Per-client coverage override only if run-level absent
                    local_coverage = coverage_pair
                    if local_coverage is None:
                        c_start = client.get("coverage_utc_start")
                        c_end = client.get("coverage_utc_end")
                        if req.require_coverage_bounds and (not c_start or not c_end):
                            result.errors.append(
                                f"trace:c{cid}: coverage boundaries missing"
                            )
                            continue
                        if c_start and c_end:
                            try:
                                sdt = _parse_utc_required(
                                    c_start, field_name=f"trace:c{cid}.coverage_utc_start"
                                )
                                edt = _parse_utc_required(
                                    c_end, field_name=f"trace:c{cid}.coverage_utc_end"
                                )
                                if lookback:
                                    sdt = sdt - timedelta(hours=lookback)
                                local_coverage = (sdt, edt)
                            except ValueError as exc:
                                result.errors.append(str(exc))
                                continue

                    try:
                        validate_carbon_dataframe(
                            work,
                            client_id=cid,
                            require_coverage=local_coverage,
                        )
                    except TraceValidationError as exc:
                        result.errors.append(f"trace:c{cid}: {exc}")

            result.traces_ok = len(result.errors) == t_errors_before
    else:
        result.traces_ok = True

    result.ok = len(result.errors) == 0
    result.evidence["file_check_counts"] = {
        "pass": sum(1 for f in result.file_checks if f.status == "pass"),
        "fail": sum(1 for f in result.file_checks if f.status == "fail"),
        "missing": sum(1 for f in result.file_checks if f.status == "missing"),
    }
    return result


def write_example_manifest_dict() -> Dict[str, Any]:
    """Template structure for contributors (paths/hashes are placeholders)."""
    return {
        "manifest_version": MANIFEST_VERSION,
        "provenance": {
            "class": "missing_original",
            "notes": (
                "Fill only with recovered or review-approved assets. "
                "Local sha256 verifies on-disk bytes only; it does not prove "
                "binding to a claimed upstream commit."
            ),
        },
        "run": {
            "profile": PROFILE_SINGLE,
            "expected_client_ids": [0],
            "required_splits": ["training", "eval"],
        },
        "model": {
            "model_id": "datajuicer/LLaMA-1B-dj-refine-150B",
            "immutable_revision": "<40-char-git-or-hub-commit-sha>",
            "local_snapshot_path": "<absolute-or-repo-relative-snapshot-dir>",
            "config_file": {"path": "config.json", "sha256": "<hex>"},
            "tokenizer_files": [
                {"path": "tokenizer.json", "sha256": "<hex>"},
                {"path": "tokenizer_config.json", "sha256": "<hex>"},
            ],
            "weight_index": {
                "path": "model.safetensors.index.json",
                "sha256": "<hex>",
            },
            "weight_files": [
                {"path": "model-00001-of-00002.safetensors", "sha256": "<hex>"},
                {"path": "model-00002-of-00002.safetensors", "sha256": "<hex>"},
            ],
        },
        "datasets": {
            "path_root": "<optional-root>",
            "clients": [
                {
                    "client_id": 0,
                    "splits": {
                        "training": {
                            "path": "0/local_training_0.json",
                            "sha256": "<hex>",
                        },
                        "eval": {"path": "0/local_eval_0.json", "sha256": "<hex>"},
                    },
                }
            ],
        },
        "traces": {
            "path_root": "<optional-root>",
            "resolution": "1h",
            "coverage_utc_start": "2024-07-10T18:00:00+00:00",
            "coverage_utc_end": "2024-07-10T19:00:00+00:00",
            "required_for_profiles": ["federated_carbon_policy"],
            "clients": [
                {
                    "client_id": 0,
                    "region": "AU-NSW",
                    "path": "0/AU-NSW_2025_hourly.csv",
                    "sha256": "<hex>",
                    "schema": {
                        "timestamp_column": "Datetime (UTC)",
                        "intensity_column": "Carbon intensity gCO₂eq/kWh (direct)",
                        "units": "gCO2eq/kWh",
                    },
                }
            ],
        },
    }

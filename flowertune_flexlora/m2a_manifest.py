"""Machine-readable M2A asset manifest load and filesystem validation.

Does not download files. Does not infer model readiness from path substrings.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


MANIFEST_VERSION = 1
HASH_CHUNK = 1024 * 1024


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
    # Preserve order while uniquifying
    seen = set()
    ordered: List[str] = []
    for shard in weight_map.values():
        if not isinstance(shard, str):
            raise ValueError(f"non-string shard name in weight_map of {index_path}")
        if shard not in seen:
            seen.add(shard)
            ordered.append(shard)
    return ordered


def validate_manifest(
    manifest: Dict[str, Any],
    *,
    require_traces: bool = False,
    require_datasets: bool = True,
    require_model: bool = True,
) -> ManifestValidationResult:
    """Validate local files against an explicit manifest.

    Paths in the manifest are resolved relative to ``model.local_snapshot_path``
    for model/tokenizer/weight entries, and as given (repo-relative or absolute)
    for dataset/trace entries unless ``path_root`` is set on those sections.
    """
    result = ManifestValidationResult(ok=True)
    result.provenance = dict(manifest.get("provenance") or {})

    model = dict(manifest.get("model") or {})
    result.model_id = model.get("model_id")
    result.immutable_revision = model.get("immutable_revision")
    snapshot_raw = model.get("local_snapshot_path")
    result.local_snapshot_path = snapshot_raw

    if require_model:
        if not result.model_id:
            result.errors.append("model.model_id missing")
        if not result.immutable_revision:
            result.errors.append("model.immutable_revision missing")
        if not snapshot_raw:
            result.errors.append("model.local_snapshot_path missing")

    snapshot = Path(snapshot_raw).expanduser() if snapshot_raw else None
    if require_model and snapshot is not None and not snapshot.is_dir():
        result.errors.append(f"model.local_snapshot_path is not a directory: {snapshot}")
        result.model_ok = False
    elif require_model and snapshot is not None:
        # Config
        cfg = model.get("config_file") or {}
        if not cfg.get("path"):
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

        # Tokenizer assets
        tok_files = model.get("tokenizer_files") or []
        if not tok_files:
            result.errors.append("model.tokenizer_files empty")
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

        # Weights: prefer index + all referenced shards; else explicit weight_files list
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

        # Build expected shard path -> sha256 from weight_files entries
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
                # Index referenced a shard not listed with a hash in weight_files
                result.errors.append(
                    f"weight shard referenced by index but missing from weight_files with sha256: {norm}"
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

        # Extra declared weights not in index are still checked if listed
        if shard_names_from_index:
            index_set = {s.replace("\\", "/") for s in shard_names_from_index}
            for norm, expected in declared.items():
                if norm in index_set:
                    continue
                fc = _check_file(
                    _resolve(snapshot, norm),
                    expected,
                    label=f"weight_extra:{norm}",
                )
                result.file_checks.append(fc)
                if fc.status != "pass":
                    result.warnings.append(fc.detail)

        model_labels = ("model.", "tokenizer:", "weight:", "weight shard", "weight_extra:")
        model_file_fail = any(
            fc.status != "pass"
            for fc in result.file_checks
            if fc.detail.startswith(model_labels)
        )
        model_msg_fail = any(
            e.startswith(model_labels)
            or e.startswith("model.model_id")
            or e.startswith("model.immutable_revision")
            or e.startswith("model.local_snapshot_path")
            or e.startswith("model.config_file")
            or e.startswith("model.tokenizer_files")
            or e.startswith("model.weight")
            or e.startswith("no weight shards")
            for e in result.errors
        )
        result.model_ok = (
            bool(result.model_id and result.immutable_revision and snapshot and snapshot.is_dir())
            and not model_file_fail
            and not model_msg_fail
        )
    else:
        result.model_ok = not require_model

    # Datasets
    datasets = dict(manifest.get("datasets") or {})
    data_root = Path(datasets["path_root"]).expanduser() if datasets.get("path_root") else None
    clients = datasets.get("clients") or []
    if require_datasets and not clients:
        result.errors.append("datasets.clients empty")
        result.datasets_ok = False
    elif require_datasets:
        ds_errors_before = len(result.errors)
        for client in clients:
            cid = client.get("client_id")
            splits = client.get("splits") or {}
            for split_name, meta in splits.items():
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
        result.datasets_ok = len(result.errors) == ds_errors_before
    else:
        result.datasets_ok = True

    # Traces
    traces = dict(manifest.get("traces") or {})
    trace_root = Path(traces["path_root"]).expanduser() if traces.get("path_root") else None
    trace_clients = traces.get("clients") or []
    result.traces_evaluated = bool(require_traces)
    if require_traces:
        if not trace_clients:
            result.errors.append("traces.clients empty but traces required for profile")
            result.traces_ok = False
        else:
            t_errors_before = len(result.errors)
            for client in trace_clients:
                cid = client.get("client_id")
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
                # Schema / coverage checks when file present
                schema = dict(client.get("schema") or {})
                ts_col = schema.get("timestamp_column")
                ci_col = schema.get("intensity_column")
                if not ts_col or not ci_col:
                    result.errors.append(
                        f"trace:c{cid}: schema timestamp_column/intensity_column required"
                    )
                    continue
                try:
                    import pandas as pd

                    df = pd.read_csv(path)
                    if ts_col not in df.columns or ci_col not in df.columns:
                        result.errors.append(
                            f"trace:c{cid}: required columns missing "
                            f"(need {ts_col!r}, {ci_col!r}; have {list(df.columns)})"
                        )
                        continue
                    if df.empty:
                        result.errors.append(f"trace:c{cid}: empty trace")
                        continue
                    start = client.get("coverage_utc_start")
                    end = client.get("coverage_utc_end")
                    if start and end:
                        # Lightweight coverage presence check (string compare on ISO-like stamps)
                        series = df[ts_col].astype(str)
                        if not ((series >= str(start)) & (series <= str(end))).any():
                            result.errors.append(
                                f"trace:c{cid}: no rows within declared coverage "
                                f"[{start}, {end}]"
                            )
                except Exception as exc:  # noqa: BLE001
                    result.errors.append(f"trace:c{cid}: schema/coverage check failed: {exc}")
            result.traces_ok = len(result.errors) == t_errors_before
    else:
        result.traces_ok = True

    result.ok = len(result.errors) == 0
    result.evidence = {
        "require_model": require_model,
        "require_datasets": require_datasets,
        "require_traces": require_traces,
        "file_check_counts": {
            "pass": sum(1 for f in result.file_checks if f.status == "pass"),
            "fail": sum(1 for f in result.file_checks if f.status == "fail"),
            "missing": sum(1 for f in result.file_checks if f.status == "missing"),
        },
    }
    return result


def write_example_manifest_dict() -> Dict[str, Any]:
    """Template structure for contributors (paths/hashes are placeholders)."""
    return {
        "manifest_version": MANIFEST_VERSION,
        "provenance": {
            "class": "missing_original",
            "notes": "Fill only with recovered or review-approved assets; never silent substitutes.",
        },
        "model": {
            "model_id": "datajuicer/LLaMA-1B-dj-refine-150B",
            "immutable_revision": "<hub-revision-or-commit-sha>",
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
                        "training": {"path": "0/local_training_0.json", "sha256": "<hex>"},
                        "eval": {"path": "0/local_eval_0.json", "sha256": "<hex>"},
                        "test": {"path": "0/local_test_0.json", "sha256": "<hex>"},
                    },
                }
            ],
        },
        "traces": {
            "path_root": "<optional-root>",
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
                    "coverage_utc_start": "2024-07-10T00:00:00+00:00",
                    "coverage_utc_end": "2024-07-11T00:00:00+00:00",
                }
            ],
        },
    }

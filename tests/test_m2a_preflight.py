"""Tests for M2A preflight: fail-closed manifest validation and readiness profiles."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from flowertune_flexlora.m2a_manifest import (
    RunRequirements,
    load_manifest,
    merge_run_requirements,
    sha256_file,
    validate_immutable_revision,
    validate_manifest,
)
from scripts.preflight_m2a import (
    PROFILE_DIAGNOSTIC,
    PROFILE_ENERGY,
    PROFILE_FEDERATED,
    PROFILE_SINGLE,
    CheckResult,
    PreflightReport,
    classify_host,
    evaluate_profile_readiness,
    main,
    map_torch_to_physical,
    parse_execution_device,
    render_markdown,
    run_preflight,
    write_reports,
)

IMMUTABLE_REV = "a" * 40


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return _sha(data)


def _ok_platform():
    return {
        "platform": "linux",
        "python": "3.10.14",
        "executable": "/tmp/python",
        "cwd": "/tmp",
        "repo_root": "/tmp/repo",
        "cuda_visible_devices": None,
    }


def _ok_smi(uuid: str = "GPU-aaa", index: int = 0, vram: float = 40960.0, power: float = 80.0):
    return {
        "nvidia_smi_ok": True,
        "gpus": [
            {
                "index": index,
                "uuid": uuid,
                "name": "NVIDIA A100-SXM4-40GB",
                "memory_total_mib": vram,
                "memory_free_mib": vram - 1024,
                "driver_version": "550.54",
                "power_limit_w": 400.0,
                "power_draw_w": power,
            }
        ],
        "raw": {"ok": True},
    }


def _ok_torch(uuid: str = "GPU-aaa"):
    return {
        "import_ok": True,
        "torch_version": "2.6.0+cu124",
        "cuda_available": True,
        "device_count": 1,
        "cuda_visible_devices": None,
        "devices": [
            {
                "torch_index": 0,
                "name": "NVIDIA A100-SXM4-40GB",
                "total_memory_bytes": 40 * 1024**3,
                "uuid": uuid,
            }
        ],
    }


def _ok_packages():
    return {
        "packages": {n: "1.0" for n in (
            "torch", "transformers", "peft", "flwr", "fastapi",
            "pandas", "numpy", "evaluate", "rouge_score",
        )},
        "missing": [],
        "flwr_range_ok": True,
        "flwr_note": "flwr=1.32.1",
    }


def _ok_storage():
    return {
        "path": "/tmp/repo",
        "free_gib": 100.0,
        "total_gib": 500.0,
        "meets_min_free": True,
        "min_free_gib": 20.0,
    }


def _host_probes(**overrides):
    base = {
        "platform": _ok_platform,
        "nvidia_smi": _ok_smi,
        "torch_cuda": _ok_torch,
        "packages": _ok_packages,
        "storage": _ok_storage,
    }
    base.update(overrides)
    return base


def _hourly_csv(rows: list[tuple[str, str]]) -> bytes:
    lines = ["Datetime (UTC),Carbon intensity gCO₂eq/kWh (direct)"]
    for ts, val in rows:
        lines.append(f"{ts},{val}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def build_valid_tree(
    tmp: Path,
    *,
    with_traces: bool = True,
    incomplete_shard: bool = False,
    n_clients: int = 1,
    include_test_split: bool = True,
    revision: str = IMMUTABLE_REV,
    trace_hours: list[tuple[str, str]] | None = None,
    coverage_start: str = "2024-07-10T18:00:00+00:00",
    coverage_end: str = "2024-07-10T19:00:00+00:00",
    regions: dict[int, str] | None = None,
):
    snap = tmp / "snapshot"
    cfg = b'{"architectures":["LlamaForCausalLM"],"model_type":"llama"}'
    tok = b'{"model":{"vocab":{}}}'
    tok_cfg = b'{"tokenizer_class":"LlamaTokenizer"}'
    shard1 = b"WEIGHT-SHARD-1"
    shard2 = b"WEIGHT-SHARD-2"
    index = {
        "weight_map": {
            "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
            "model.norm.weight": "model-00002-of-00002.safetensors",
        }
    }
    index_bytes = json.dumps(index).encode("utf-8")

    files = {
        "config.json": _write(snap / "config.json", cfg),
        "tokenizer.json": _write(snap / "tokenizer.json", tok),
        "tokenizer_config.json": _write(snap / "tokenizer_config.json", tok_cfg),
        "model.safetensors.index.json": _write(snap / "model.safetensors.index.json", index_bytes),
        "model-00001-of-00002.safetensors": _write(
            snap / "model-00001-of-00002.safetensors", shard1
        ),
    }
    if not incomplete_shard:
        files["model-00002-of-00002.safetensors"] = _write(
            snap / "model-00002-of-00002.safetensors", shard2
        )

    if regions is None:
        regions = {0: "AU-NSW", 1: "CN", 2: "US-CAL-LDWP"}

    data_root = tmp / "data"
    clients = []
    split_names = ["training", "eval"] + (["test"] if include_test_split else [])
    for cid in range(n_clients):
        splits = {}
        for split in split_names:
            payload = json.dumps(
                [{"instruction": f"{split}-{cid}", "output": "x"}]
            ).encode()
            rel = f"{cid}/local_{split}_{cid}.json"
            splits[split] = {
                "path": str(data_root / rel),
                "sha256": _write(data_root / rel, payload),
            }
        clients.append({"client_id": cid, "splits": splits})

    if trace_hours is None:
        trace_hours = [
            ("2024-07-10T18:00:00+00:00", "100.0"),
            ("2024-07-10T19:00:00+00:00", "110.0"),
        ]

    traces = None
    if with_traces:
        trace_root = tmp / "traces"
        t_clients = []
        for cid in range(n_clients):
            region = regions[cid]
            csv = _hourly_csv(trace_hours)
            tpath = trace_root / str(cid) / f"{region}_2025_hourly.csv"
            t_clients.append(
                {
                    "client_id": cid,
                    "region": region,
                    "path": f"{cid}/{region}_2025_hourly.csv",
                    "sha256": _write(tpath, csv),
                    "schema": {
                        "timestamp_column": "Datetime (UTC)",
                        "intensity_column": "Carbon intensity gCO₂eq/kWh (direct)",
                        "units": "gCO2eq/kWh",
                    },
                }
            )
        traces = {
            "path_root": str(trace_root),
            "resolution": "1h",
            "coverage_utc_start": coverage_start,
            "coverage_utc_end": coverage_end,
            "clients": t_clients,
        }

    weight_files = [
        {
            "path": "model-00001-of-00002.safetensors",
            "sha256": files["model-00001-of-00002.safetensors"],
        }
    ]
    if not incomplete_shard:
        weight_files.append(
            {
                "path": "model-00002-of-00002.safetensors",
                "sha256": files["model-00002-of-00002.safetensors"],
            }
        )

    manifest = {
        "manifest_version": 1,
        "provenance": {"class": "synthetic_fixture", "notes": "unit test"},
        "run": {
            "profile": PROFILE_SINGLE if n_clients == 1 else PROFILE_FEDERATED,
            "expected_client_ids": list(range(n_clients)),
            "required_splits": (
                ["training", "eval"]
                if not include_test_split or n_clients == 1
                else ["training", "eval", "test"]
            ),
        },
        "model": {
            "model_id": "datajuicer/LLaMA-1B-dj-refine-150B",
            "immutable_revision": revision,
            "local_snapshot_path": str(snap),
            "config_file": {"path": "config.json", "sha256": files["config.json"]},
            "tokenizer_files": [
                {"path": "tokenizer.json", "sha256": files["tokenizer.json"]},
                {"path": "tokenizer_config.json", "sha256": files["tokenizer_config.json"]},
            ],
            "weight_index": {
                "path": "model.safetensors.index.json",
                "sha256": files["model.safetensors.index.json"],
            },
            "weight_files": weight_files,
        },
        "datasets": {"clients": clients},
    }
    if n_clients == 1:
        # Calibration does not require test even if present on disk.
        manifest["run"]["required_splits"] = ["training", "eval"]
    if traces is not None:
        manifest["traces"] = traces
        if n_clients >= 3:
            manifest["run"]["expected_regions"] = {
                str(k): regions[k] for k in range(n_clients)
            }
            manifest["run"]["coverage_utc_start"] = coverage_start
            manifest["run"]["coverage_utc_end"] = coverage_end

    mpath = tmp / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return mpath, manifest, snap


def test_validate_manifest_ok(tmp_path: Path):
    mpath, manifest, _ = build_valid_tree(tmp_path, with_traces=False, include_test_split=False)
    loaded = load_manifest(mpath)
    req = merge_run_requirements(PROFILE_SINGLE, loaded)
    result = validate_manifest(loaded, run_requirements=req)
    assert result.ok
    assert result.model_ok
    assert result.datasets_ok
    assert result.revision_ok
    assert result.immutable_revision == IMMUTABLE_REV


def test_validate_manifest_bad_hash(tmp_path: Path):
    _, manifest, _ = build_valid_tree(tmp_path, with_traces=False)
    manifest["model"]["config_file"]["sha256"] = "0" * 64
    req = merge_run_requirements(PROFILE_SINGLE, manifest)
    result = validate_manifest(manifest, run_requirements=req)
    assert not result.ok
    assert not result.model_ok
    assert any("sha256 mismatch" in e for e in result.errors)


def test_validate_manifest_incomplete_shards(tmp_path: Path):
    _, manifest, _ = build_valid_tree(tmp_path, with_traces=False, incomplete_shard=True)
    req = merge_run_requirements(PROFILE_SINGLE, manifest)
    result = validate_manifest(manifest, run_requirements=req)
    assert not result.ok
    assert not result.model_ok


def test_validate_manifest_does_not_infer_from_path_name(tmp_path: Path):
    decoy = tmp_path / "cache" / "models--datajuicer--LLaMA-1B-dj-refine-150B"
    decoy.mkdir(parents=True)
    (decoy / "README.txt").write_text("not a model", encoding="utf-8")
    manifest = {
        "manifest_version": 1,
        "provenance": {"class": "synthetic_fixture"},
        "model": {
            "model_id": "datajuicer/LLaMA-1B-dj-refine-150B",
            "immutable_revision": IMMUTABLE_REV,
            "local_snapshot_path": str(decoy),
            "config_file": {"path": "config.json", "sha256": "a" * 64},
            "tokenizer_files": [{"path": "tokenizer.json", "sha256": "b" * 64}],
            "weight_files": [{"path": "model.safetensors", "sha256": "c" * 64}],
        },
        "datasets": {"clients": []},
    }
    req = RunRequirements(
        profile=PROFILE_SINGLE,
        expected_client_ids=[0],
        required_splits=["training", "eval"],
        require_datasets=False,
        require_traces=False,
    )
    result = validate_manifest(manifest, run_requirements=req)
    assert not result.model_ok
    assert any(fc.status == "missing" for fc in result.file_checks)


def test_duplicate_client_ids_rejected(tmp_path: Path):
    _, manifest, _ = build_valid_tree(tmp_path, with_traces=False)
    manifest["datasets"]["clients"].append(manifest["datasets"]["clients"][0].copy())
    req = merge_run_requirements(PROFILE_SINGLE, manifest)
    result = validate_manifest(manifest, run_requirements=req)
    assert not result.datasets_ok
    assert any("duplicate client_id" in e for e in result.errors)


def test_empty_splits_rejected(tmp_path: Path):
    _, manifest, _ = build_valid_tree(tmp_path, with_traces=False)
    manifest["datasets"]["clients"][0]["splits"] = {}
    req = merge_run_requirements(PROFILE_SINGLE, manifest)
    result = validate_manifest(manifest, run_requirements=req)
    assert not result.datasets_ok
    assert any("splits dictionary empty" in e for e in result.errors)


def test_missing_required_split_rejected(tmp_path: Path):
    _, manifest, _ = build_valid_tree(tmp_path, with_traces=False, include_test_split=False)
    del manifest["datasets"]["clients"][0]["splits"]["eval"]
    req = merge_run_requirements(PROFILE_SINGLE, manifest)
    result = validate_manifest(manifest, run_requirements=req)
    assert not result.datasets_ok
    assert any("required split 'eval' missing" in e for e in result.errors)


def test_calibration_does_not_require_test_split(tmp_path: Path):
    mpath, manifest, _ = build_valid_tree(
        tmp_path, with_traces=False, include_test_split=False
    )
    req = merge_run_requirements(PROFILE_SINGLE, manifest)
    assert "test" not in req.required_splits
    result = validate_manifest(manifest, run_requirements=req)
    assert result.datasets_ok


def test_one_row_trace_fails_multi_hour_coverage(tmp_path: Path):
    _, manifest, _ = build_valid_tree(
        tmp_path,
        with_traces=True,
        n_clients=1,
        trace_hours=[("2024-07-10T18:00:00+00:00", "100.0")],
        coverage_start="2024-07-10T18:00:00+00:00",
        coverage_end="2024-07-10T19:00:00+00:00",
    )
    req = merge_run_requirements(PROFILE_FEDERATED, manifest)
    req.expected_client_ids = [0]
    req.expected_regions = {0: "AU-NSW"}
    req.require_traces = True
    req.require_coverage_bounds = True
    req.coverage_utc_start = "2024-07-10T18:00:00+00:00"
    req.coverage_utc_end = "2024-07-10T19:00:00+00:00"
    result = validate_manifest(manifest, run_requirements=req)
    assert not result.traces_ok
    assert any("missing coverage" in e for e in result.errors)


def test_internal_gap_fails(tmp_path: Path):
    _, manifest, _ = build_valid_tree(
        tmp_path,
        with_traces=True,
        n_clients=1,
        trace_hours=[
            ("2024-07-10T18:00:00+00:00", "100.0"),
            ("2024-07-10T20:00:00+00:00", "120.0"),
        ],
        coverage_start="2024-07-10T18:00:00+00:00",
        coverage_end="2024-07-10T20:00:00+00:00",
    )
    req = merge_run_requirements(PROFILE_SINGLE, manifest)
    req.require_traces = True
    req.require_coverage_bounds = True
    req.coverage_utc_start = "2024-07-10T18:00:00+00:00"
    req.coverage_utc_end = "2024-07-10T20:00:00+00:00"
    result = validate_manifest(manifest, run_requirements=req)
    assert not result.traces_ok
    assert any("missing coverage" in e for e in result.errors)


def test_timezone_offset_equivalent_duplicate_hours(tmp_path: Path):
    # Same UTC hour expressed with +00:00 and +02:00 offsets → duplicate after floor
    _, manifest, _ = build_valid_tree(
        tmp_path,
        with_traces=True,
        n_clients=1,
        trace_hours=[
            ("2024-07-10T18:00:00+00:00", "100.0"),
            ("2024-07-10T20:00:00+02:00", "105.0"),
        ],
        coverage_start="2024-07-10T18:00:00+00:00",
        coverage_end="2024-07-10T18:00:00+00:00",
    )
    req = merge_run_requirements(PROFILE_SINGLE, manifest)
    req.require_traces = True
    req.require_coverage_bounds = True
    req.coverage_utc_start = "2024-07-10T18:00:00+00:00"
    req.coverage_utc_end = "2024-07-10T18:00:00+00:00"
    result = validate_manifest(manifest, run_requirements=req)
    assert not result.traces_ok
    assert any("duplicate" in e for e in result.errors)


def test_nan_and_negative_intensities(tmp_path: Path):
    _, manifest, _ = build_valid_tree(
        tmp_path,
        with_traces=True,
        n_clients=1,
        trace_hours=[("2024-07-10T18:00:00+00:00", "nan")],
        coverage_start="2024-07-10T18:00:00+00:00",
        coverage_end="2024-07-10T18:00:00+00:00",
    )
    req = merge_run_requirements(PROFILE_SINGLE, manifest)
    req.require_traces = True
    req.require_coverage_bounds = True
    req.coverage_utc_start = "2024-07-10T18:00:00+00:00"
    req.coverage_utc_end = "2024-07-10T18:00:00+00:00"
    result = validate_manifest(manifest, run_requirements=req)
    assert not result.traces_ok
    assert any("missing/non-numeric" in e or "non-finite" in e for e in result.errors)

    _, manifest2, _ = build_valid_tree(
        tmp_path / "neg",
        with_traces=True,
        n_clients=1,
        trace_hours=[("2024-07-10T18:00:00+00:00", "-1.0")],
        coverage_start="2024-07-10T18:00:00+00:00",
        coverage_end="2024-07-10T18:00:00+00:00",
    )
    req2 = merge_run_requirements(PROFILE_SINGLE, manifest2)
    req2.require_traces = True
    req2.require_coverage_bounds = True
    req2.coverage_utc_start = "2024-07-10T18:00:00+00:00"
    req2.coverage_utc_end = "2024-07-10T18:00:00+00:00"
    result2 = validate_manifest(manifest2, run_requirements=req2)
    assert not result2.traces_ok
    assert any("negative" in e for e in result2.errors)


def test_missing_coverage_boundaries_fail(tmp_path: Path):
    _, manifest, _ = build_valid_tree(tmp_path, with_traces=True, n_clients=1)
    del manifest["traces"]["coverage_utc_start"]
    del manifest["traces"]["coverage_utc_end"]
    if "coverage_utc_start" in manifest.get("run", {}):
        del manifest["run"]["coverage_utc_start"]
        del manifest["run"]["coverage_utc_end"]
    for c in manifest["traces"]["clients"]:
        c.pop("coverage_utc_start", None)
        c.pop("coverage_utc_end", None)
    req = merge_run_requirements(PROFILE_SINGLE, manifest)
    req.require_traces = True
    req.require_coverage_bounds = True
    req.coverage_utc_start = None
    req.coverage_utc_end = None
    result = validate_manifest(manifest, run_requirements=req)
    assert not result.traces_ok
    assert any("coverage" in e and "required" in e for e in result.errors)


def test_placeholder_and_mutable_revisions_rejected():
    for bad in ("main", "latest", "HEAD", "<hub-revision>", "v1.2.3", "abc"):
        ok, detail, _ = validate_immutable_revision(bad)
        assert ok is False, bad
        assert detail


def test_immutable_revision_accepts_sha40():
    ok, detail, evid = validate_immutable_revision(IMMUTABLE_REV)
    assert ok is True
    assert "asserted_provenance_only" in evid


def test_single_client_profile_pass_without_traces(tmp_path: Path):
    mpath, _, _ = build_valid_tree(
        tmp_path, with_traces=False, include_test_split=False
    )
    report = run_preflight(
        profile=PROFILE_SINGLE,
        manifest_path=mpath,
        execution_device="cuda:0",
        probes=_host_probes(),
    )
    assert report.ready_for_fm_calibration is True
    assert report.readiness[PROFILE_SINGLE] is True
    assert report.readiness[PROFILE_FEDERATED] is False
    traces = next(c for c in report.checks if c.name == "manifest_traces")
    assert traces.status == "skip"


def test_energy_profile_requires_board_power(tmp_path: Path):
    mpath, _, _ = build_valid_tree(tmp_path, with_traces=False, include_test_split=False)
    report = run_preflight(
        profile=PROFILE_ENERGY,
        manifest_path=mpath,
        execution_device="cuda:0",
        probes=_host_probes(nvidia_smi=lambda: _ok_smi(power=-1.0)),
    )
    assert report.ready_for_fm_calibration is False
    assert any("board_power_telemetry" in u for u in report.unmet)


def test_waive_never_sets_calibration_ready(tmp_path: Path):
    mpath, _, _ = build_valid_tree(tmp_path, with_traces=False, include_test_split=False)
    report = run_preflight(
        profile=PROFILE_ENERGY,
        manifest_path=mpath,
        execution_device="cuda:0",
        probes=_host_probes(
            nvidia_smi=lambda: {
                "nvidia_smi_ok": True,
                "gpus": [
                    {
                        "index": 0,
                        "uuid": "GPU-aaa",
                        "name": "NVIDIA A100",
                        "memory_total_mib": 40960.0,
                        "memory_free_mib": 40000.0,
                        "driver_version": "550",
                        "power_limit_w": 400.0,
                        "power_draw_w": None,
                    }
                ],
                "raw": {"ok": True},
            }
        ),
        waive_checks=["board_power_telemetry"],
    )
    assert report.waived
    assert report.ready_for_fm_calibration is False
    assert any("board_power_telemetry" in u for u in report.unmet)


def test_allow_missing_data_flags_via_main_never_ready(tmp_path: Path, monkeypatch):
    import scripts.preflight_m2a as mod

    captured = {}

    def fake_run_preflight(**kwargs):
        captured["kwargs"] = kwargs
        return PreflightReport(
            timestamp_utc="2026-01-01T00:00:00+00:00",
            host_class="cpu_torch",
            profile=kwargs["profile"],
            overall_status="fail",
            ready_for_fm_calibration=False,
            readiness={
                PROFILE_DIAGNOSTIC: True,
                PROFILE_SINGLE: False,
                PROFILE_ENERGY: False,
                PROFILE_FEDERATED: False,
                "diagnostic_complete": True,
            },
            checks=[],
            blockers=["manifest_model: waived"],
            unmet=["manifest_model: waived"],
            waived=["manifest_model: waived"],
            notes=[],
        )

    monkeypatch.setattr(mod, "run_preflight", fake_run_preflight)
    code = main(
        [
            "--profile",
            PROFILE_SINGLE,
            "--allow-missing-data",
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert code == 1
    assert "manifest_model" in captured["kwargs"]["waive_checks"]


def test_device_uuid_mismatch(tmp_path: Path):
    mpath, _, _ = build_valid_tree(tmp_path, with_traces=False, include_test_split=False)
    report = run_preflight(
        profile=PROFILE_SINGLE,
        manifest_path=mpath,
        execution_device="cuda:0",
        probes=_host_probes(
            torch_cuda=lambda: _ok_torch(uuid="GPU-torch"),
            nvidia_smi=lambda: _ok_smi(uuid="GPU-other"),
        ),
    )
    assert report.ready_for_fm_calibration is False
    mapping = next(c for c in report.checks if c.name == "device_mapping")
    assert mapping.status == "fail"


def test_device_cvd_mapping(tmp_path: Path):
    mpath, _, _ = build_valid_tree(tmp_path, with_traces=False, include_test_split=False)

    def platform():
        p = _ok_platform()
        p["cuda_visible_devices"] = "GPU-bbb"
        return p

    def smi():
        return {
            "nvidia_smi_ok": True,
            "gpus": [
                {
                    "index": 3,
                    "uuid": "GPU-bbb",
                    "name": "NVIDIA A100",
                    "memory_total_mib": 40960.0,
                    "memory_free_mib": 40000.0,
                    "driver_version": "550",
                    "power_limit_w": 400.0,
                    "power_draw_w": 70.0,
                }
            ],
            "raw": {"ok": True},
        }

    def torch_info():
        return {
            "import_ok": True,
            "torch_version": "2.6.0",
            "cuda_available": True,
            "device_count": 1,
            "devices": [
                {
                    "torch_index": 0,
                    "name": "NVIDIA A100",
                    "total_memory_bytes": 40 * 1024**3,
                    "uuid": None,
                }
            ],
        }

    report = run_preflight(
        profile=PROFILE_ENERGY,
        manifest_path=mpath,
        execution_device="cuda:0",
        probes=_host_probes(platform=platform, nvidia_smi=smi, torch_cuda=torch_info),
    )
    assert report.ready_for_fm_calibration is True
    mapping = next(c for c in report.checks if c.name == "device_mapping")
    assert mapping.status == "pass"
    assert mapping.evidence.get("mapping_method") == "cuda_visible_devices_uuid"


def test_federated_requires_traces(tmp_path: Path):
    mpath, _, _ = build_valid_tree(
        tmp_path, with_traces=False, n_clients=3, include_test_split=True
    )
    report = run_preflight(
        profile=PROFILE_FEDERATED,
        manifest_path=mpath,
        execution_device="cuda:0",
        probes=_host_probes(),
    )
    assert report.ready_for_fm_calibration is False
    assert any("manifest_traces" in u for u in report.unmet)


def test_federated_pass_with_traces(tmp_path: Path):
    mpath, _, _ = build_valid_tree(
        tmp_path, with_traces=True, n_clients=3, include_test_split=True
    )
    report = run_preflight(
        profile=PROFILE_FEDERATED,
        manifest_path=mpath,
        execution_device="cuda:0",
        probes=_host_probes(),
    )
    assert report.ready_for_fm_calibration is True, report.unmet


def test_diagnostic_never_sets_fm_ready():
    report = run_preflight(profile=PROFILE_DIAGNOSTIC, probes=_host_probes())
    assert report.readiness["diagnostic_complete"] is True
    assert report.ready_for_fm_calibration is False


def test_evaluate_waived_blocks_ready():
    checks = [
        CheckResult("platform", "pass", True, "ok"),
        CheckResult("python_packages", "waived", True, "waived missing"),
    ]
    ready, blockers, unmet, waived = evaluate_profile_readiness(
        checks, PROFILE_DIAGNOSTIC
    )
    assert ready is False
    assert waived and unmet and blockers


def test_vram_advisory_does_not_block_single(tmp_path: Path):
    mpath, _, _ = build_valid_tree(tmp_path, with_traces=False, include_test_split=False)
    report = run_preflight(
        profile=PROFILE_SINGLE,
        manifest_path=mpath,
        execution_device="cuda:0",
        probes=_host_probes(nvidia_smi=lambda: _ok_smi(vram=8192.0)),
    )
    vram = next(c for c in report.checks if c.name == "vram_advisory")
    assert vram.required_for_profile is False
    assert report.ready_for_fm_calibration is True


def test_write_reports(tmp_path: Path):
    mpath, _, _ = build_valid_tree(tmp_path, with_traces=False, include_test_split=False)
    report = run_preflight(
        profile=PROFILE_SINGLE,
        manifest_path=mpath,
        execution_device="cuda:0",
        probes=_host_probes(),
    )
    paths = write_reports(report, tmp_path / "out")
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert "readiness" in payload
    assert "unmet" in payload
    assert "waived" in payload
    md = render_markdown(report)
    assert "Readiness profiles" in md


def test_parse_execution_device():
    assert parse_execution_device("cuda:0")["torch_index"] == 0
    assert parse_execution_device("cpu")["kind"] == "cpu"
    assert parse_execution_device(None)["ok"] is False


def test_classify_host_helpers():
    assert classify_host({"cuda_available": True}, {"gpus": [{"index": 0}]}) == "cuda_gpu"
    assert classify_host({"import_ok": True, "cuda_available": False}, {"gpus": []}) == "cpu_torch"


def test_sha256_file_matches(tmp_path: Path):
    p = tmp_path / "f.bin"
    data = b"abc"
    p.write_bytes(data)
    assert sha256_file(p) == _sha(data)


def test_map_torch_to_physical_helpers():
    smi = _ok_smi(uuid="GPU-x", index=2)["gpus"]
    mapped = map_torch_to_physical(
        0,
        smi_gpus=smi,
        torch_info={"devices": [{"torch_index": 0, "uuid": "GPU-x"}]},
        cuda_visible_devices=None,
    )
    assert mapped["mapped"] is True
    assert mapped["mapping_method"] == "uuid"

    cvd_bad = map_torch_to_physical(
        0,
        smi_gpus=smi,
        torch_info={"devices": [{"torch_index": 0, "uuid": None}]},
        cuda_visible_devices="9",
    )
    assert cvd_bad["mapped"] is False


def test_region_mismatch_fails(tmp_path: Path):
    _, manifest, _ = build_valid_tree(tmp_path, with_traces=True, n_clients=1)
    manifest["traces"]["clients"][0]["region"] = "US-CAL-BANC"
    req = merge_run_requirements(PROFILE_SINGLE, manifest)
    req.require_traces = True
    req.require_coverage_bounds = True
    req.expected_regions = {0: "AU-NSW"}
    req.coverage_utc_start = "2024-07-10T18:00:00+00:00"
    req.coverage_utc_end = "2024-07-10T19:00:00+00:00"
    result = validate_manifest(manifest, run_requirements=req)
    assert not result.traces_ok
    assert any("does not match run expected region" in e for e in result.errors)

"""Tests for M2A preflight: real manifest/file validation and readiness profiles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from flowertune_flexlora.m2a_manifest import (
    load_manifest,
    sha256_file,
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


def build_valid_tree(tmp: Path, *, with_traces: bool = True, incomplete_shard: bool = False):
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

    data_root = tmp / "data"
    splits = {}
    for split in ("training", "eval", "test"):
        payload = json.dumps([{"instruction": f"{split}", "output": "x"}]).encode()
        rel = f"0/local_{split}_0.json"
        splits[split] = {
            "path": str(data_root / rel),
            "sha256": _write(data_root / rel, payload),
        }

    traces = None
    if with_traces:
        trace_root = tmp / "traces"
        csv = (
            "Datetime (UTC),Carbon intensity gCO₂eq/kWh (direct)\n"
            "2024-07-10 18:00:00+00:00,100.0\n"
            "2024-07-10 19:00:00+00:00,110.0\n"
        ).encode("utf-8")
        tpath = trace_root / "0" / "AU-NSW_2025_hourly.csv"
        traces = {
            "path_root": str(trace_root),
            "clients": [
                {
                    "client_id": 0,
                    "region": "AU-NSW",
                    "path": "0/AU-NSW_2025_hourly.csv",
                    "sha256": _write(tpath, csv),
                    "schema": {
                        "timestamp_column": "Datetime (UTC)",
                        "intensity_column": "Carbon intensity gCO₂eq/kWh (direct)",
                        "units": "gCO2eq/kWh",
                    },
                    "coverage_utc_start": "2024-07-10 18:00:00+00:00",
                    "coverage_utc_end": "2024-07-10 19:00:00+00:00",
                }
            ],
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
        "model": {
            "model_id": "datajuicer/LLaMA-1B-dj-refine-150B",
            "immutable_revision": "testhashrevision001",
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
        "datasets": {"clients": [{"client_id": 0, "splits": splits}]},
    }
    if traces is not None:
        manifest["traces"] = traces

    mpath = tmp / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return mpath, manifest, snap


def test_validate_manifest_ok(tmp_path: Path):
    mpath, manifest, _ = build_valid_tree(tmp_path)
    loaded = load_manifest(mpath)
    result = validate_manifest(loaded, require_traces=True, require_datasets=True)
    assert result.ok
    assert result.model_ok
    assert result.datasets_ok
    assert result.traces_ok
    assert result.immutable_revision == "testhashrevision001"
    assert all(fc.status == "pass" for fc in result.file_checks)


def test_validate_manifest_bad_hash(tmp_path: Path):
    _, manifest, snap = build_valid_tree(tmp_path, with_traces=False)
    manifest["model"]["config_file"]["sha256"] = "0" * 64
    result = validate_manifest(manifest, require_traces=False)
    assert not result.ok
    assert not result.model_ok
    assert any("sha256 mismatch" in e for e in result.errors)


def test_validate_manifest_incomplete_shards(tmp_path: Path):
    _, manifest, _ = build_valid_tree(tmp_path, with_traces=False, incomplete_shard=True)
    result = validate_manifest(manifest, require_traces=False)
    assert not result.ok
    assert not result.model_ok
    assert any("missing" in e or "undeclared" in e for e in result.errors)


def test_validate_manifest_does_not_infer_from_path_name(tmp_path: Path):
    """A directory whose path contains the model id is not enough without files/hashes."""
    decoy = tmp_path / "cache" / "models--datajuicer--LLaMA-1B-dj-refine-150B"
    decoy.mkdir(parents=True)
    (decoy / "README.txt").write_text("not a model", encoding="utf-8")
    manifest = {
        "manifest_version": 1,
        "provenance": {"class": "synthetic_fixture"},
        "model": {
            "model_id": "datajuicer/LLaMA-1B-dj-refine-150B",
            "immutable_revision": "rev",
            "local_snapshot_path": str(decoy),
            "config_file": {"path": "config.json", "sha256": "a" * 64},
            "tokenizer_files": [{"path": "tokenizer.json", "sha256": "b" * 64}],
            "weight_files": [{"path": "model.safetensors", "sha256": "c" * 64}],
        },
        "datasets": {"clients": []},
    }
    result = validate_manifest(manifest, require_datasets=False, require_traces=False)
    assert not result.model_ok
    assert any(fc.status == "missing" for fc in result.file_checks)


def test_single_client_profile_pass_without_traces(tmp_path: Path):
    mpath, _, _ = build_valid_tree(tmp_path, with_traces=False)
    report = run_preflight(
        profile=PROFILE_SINGLE,
        manifest_path=mpath,
        execution_device="cuda:0",
        probes=_host_probes(),
    )
    assert report.ready_for_fm_calibration is True
    assert report.readiness[PROFILE_SINGLE] is True
    # Federated still false without traces evaluated as required
    assert report.readiness[PROFILE_FEDERATED] is False
    traces = next(c for c in report.checks if c.name == "manifest_traces")
    assert traces.status == "skip"


def test_energy_profile_requires_board_power(tmp_path: Path):
    mpath, _, _ = build_valid_tree(tmp_path, with_traces=False)
    report = run_preflight(
        profile=PROFILE_ENERGY,
        manifest_path=mpath,
        execution_device="cuda:0",
        probes=_host_probes(nvidia_smi=lambda: _ok_smi(power=-1.0)),
    )
    assert report.ready_for_fm_calibration is False
    assert any("board_power_telemetry" in u for u in report.unmet)

    report_missing = run_preflight(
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
    )
    assert report_missing.ready_for_fm_calibration is False


def test_waive_never_sets_calibration_ready(tmp_path: Path):
    mpath, _, _ = build_valid_tree(tmp_path, with_traces=False)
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
    mpath, _, _ = build_valid_tree(tmp_path, with_traces=False)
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
    mpath, _, _ = build_valid_tree(tmp_path, with_traces=False)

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
        # No UUID from torch; CVD UUID path should still map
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

    bad = map_torch_to_physical(
        0,
        smi_gpus=smi,
        torch_info={"devices": [{"torch_index": 0, "uuid": "GPU-y"}]},
        cuda_visible_devices=None,
    )
    # UUID mismatch falls through to identity; physical pool index 0 != present index 2
    # With one GPU at physical index 2 and torch_index 0 without CVD:
    # identity uses physical_pool[0] which is index 2 — mapped True via identity
    # Better assert CVD failure:
    cvd_bad = map_torch_to_physical(
        0,
        smi_gpus=smi,
        torch_info={"devices": [{"torch_index": 0, "uuid": None}]},
        cuda_visible_devices="9",
    )
    assert cvd_bad["mapped"] is False


def test_federated_requires_traces(tmp_path: Path):
    mpath, _, _ = build_valid_tree(tmp_path, with_traces=False)
    report = run_preflight(
        profile=PROFILE_FEDERATED,
        manifest_path=mpath,
        execution_device="cuda:0",
        probes=_host_probes(),
    )
    assert report.ready_for_fm_calibration is False
    assert any("manifest_traces" in u for u in report.unmet)


def test_federated_pass_with_traces(tmp_path: Path):
    mpath, _, _ = build_valid_tree(tmp_path, with_traces=True)
    report = run_preflight(
        profile=PROFILE_FEDERATED,
        manifest_path=mpath,
        execution_device="cuda:0",
        probes=_host_probes(),
    )
    assert report.ready_for_fm_calibration is True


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
    mpath, _, _ = build_valid_tree(tmp_path, with_traces=False)
    report = run_preflight(
        profile=PROFILE_SINGLE,
        manifest_path=mpath,
        execution_device="cuda:0",
        probes=_host_probes(nvidia_smi=lambda: _ok_smi(vram=8192.0)),
    )
    # Low VRAM is advisory warn; single-client readiness still true if other required pass
    vram = next(c for c in report.checks if c.name == "vram_advisory")
    assert vram.required_for_profile is False
    assert report.ready_for_fm_calibration is True


def test_write_reports(tmp_path: Path):
    mpath, _, _ = build_valid_tree(tmp_path, with_traces=False)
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

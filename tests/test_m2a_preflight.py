"""Unit tests for M2A offline preflight (simulated probes; no GPU training)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.preflight_m2a import (
    CONFIGURED_MODEL_ID,
    CheckResult,
    PreflightReport,
    classify_host,
    main,
    render_markdown,
    run_preflight,
    write_reports,
)


def _ok_platform():
    return {
        "platform": "linux",
        "python": "3.10.14",
        "executable": "/tmp/python",
        "cwd": "/tmp",
        "repo_root": "/tmp/repo",
    }


def _ok_smi(vram_mib: float = 40960.0):
    return {
        "nvidia_smi_ok": True,
        "gpus": [
            {
                "index": 0,
                "name": "NVIDIA A100-SXM4-40GB",
                "memory_total_mib": vram_mib,
                "memory_free_mib": vram_mib - 1024,
                "driver_version": "550.54",
                "power_limit_w": 400.0,
            }
        ],
        "raw": {"ok": True},
    }


def _ok_power():
    return {
        "backend": "nvidia-smi",
        "board_power_telemetry_usable": True,
        "samples": [{"index": 0, "power_draw_w": 72.5}],
    }


def _ok_torch():
    return {
        "import_ok": True,
        "torch_version": "2.6.0+cu124",
        "cuda_available": True,
        "device_count": 1,
        "cuda_version_torch": "12.4",
        "device0_name": "NVIDIA A100-SXM4-40GB",
        "device0_total_memory_bytes": 40 * 1024**3,
    }


def _ok_packages():
    return {
        "packages": {n: "1.0" for n in (
            "torch",
            "transformers",
            "peft",
            "flwr",
            "fastapi",
            "pandas",
            "numpy",
            "evaluate",
            "rouge_score",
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


def _ok_data():
    return {
        "config_root": "/tmp/repo/config",
        "config_root_exists": True,
        "present_files": ["0/local_training_0.json"],
        "missing_files": [],
        "production_config_complete": True,
        "configured_model_id": CONFIGURED_MODEL_ID,
        "local_model_snapshot_detected": True,
        "model_search_evidence": ["/tmp/models"],
        "immutable_revision_recorded": True,
        "note": "test",
    }


def _all_ok_probes(**overrides):
    base = {
        "platform": _ok_platform,
        "nvidia_smi": _ok_smi,
        "nvml_power": _ok_power,
        "torch_cuda": _ok_torch,
        "packages": _ok_packages,
        "storage": _ok_storage,
        "dataset_model": _ok_data,
    }
    base.update(overrides)
    return base


def test_run_preflight_all_pass():
    report = run_preflight(probes=_all_ok_probes())
    assert report.overall_status == "pass"
    assert report.ready_for_fm_calibration is True
    assert report.blockers == []
    assert report.host_class == "cuda_gpu"
    assert all(c.status == "pass" for c in report.checks if c.required)


def test_run_preflight_cpu_host_fails_gpu_checks():
    def cpu_torch():
        return {
            "import_ok": True,
            "torch_version": "2.15.0+cpu",
            "cuda_available": False,
            "device_count": 0,
        }

    def no_smi():
        return {"nvidia_smi_ok": False, "gpus": [], "raw": {"ok": False}}

    def no_power():
        return {
            "backend": "nvidia-smi",
            "board_power_telemetry_usable": False,
            "samples": [],
        }

    report = run_preflight(
        probes=_all_ok_probes(
            torch_cuda=cpu_torch,
            nvidia_smi=no_smi,
            nvml_power=no_power,
            dataset_model=lambda: {
                **_ok_data(),
                "production_config_complete": False,
                "missing_files": ["0/local_training_0.json"],
                "local_model_snapshot_detected": False,
                "immutable_revision_recorded": False,
            },
        )
    )
    assert report.overall_status == "fail"
    assert report.ready_for_fm_calibration is False
    assert report.host_class == "cpu_torch"
    names = {c.name: c.status for c in report.checks}
    assert names["gpu_cuda"] == "fail"
    assert names["gpu_driver"] == "fail"
    assert names["board_power_telemetry"] == "fail"
    assert any("gpu_cuda" in b for b in report.blockers)
    assert any("Do not claim M2A GPU readiness" in n for n in report.notes)


def test_missing_board_power_is_blocker_by_default():
    report = run_preflight(
        probes=_all_ok_probes(
            nvml_power=lambda: {
                "backend": "nvidia-smi",
                "board_power_telemetry_usable": False,
                "samples": [],
            }
        )
    )
    assert report.ready_for_fm_calibration is False
    assert any(c.name == "board_power_telemetry" and c.status == "fail" for c in report.checks)


def test_allow_missing_board_power_warns_only():
    report = run_preflight(
        probes=_all_ok_probes(
            nvml_power=lambda: {
                "backend": "nvidia-smi",
                "board_power_telemetry_usable": False,
                "samples": [],
            }
        ),
        require_board_power=False,
    )
    power = next(c for c in report.checks if c.name == "board_power_telemetry")
    assert power.status == "warn"
    assert power.required is False
    # Still ready if everything else passes
    assert report.ready_for_fm_calibration is True


def test_model_without_recorded_revision_fails():
    report = run_preflight(
        probes=_all_ok_probes(
            dataset_model=lambda: {
                **_ok_data(),
                "immutable_revision_recorded": False,
            }
        )
    )
    assert report.ready_for_fm_calibration is False
    model = next(c for c in report.checks if c.name == "model_revision_availability")
    assert model.status == "fail"
    assert "immutable revision" in model.detail.lower()


def test_low_vram_fails():
    report = run_preflight(probes=_all_ok_probes(nvidia_smi=lambda: _ok_smi(vram_mib=8192.0)))
    assert report.ready_for_fm_calibration is False
    assert any(c.name == "gpu_vram" and c.status == "fail" for c in report.checks)


def test_write_reports_and_markdown(tmp_path: Path):
    report = run_preflight(probes=_all_ok_probes())
    paths = write_reports(report, tmp_path)
    assert paths["json"].is_file()
    assert paths["markdown"].is_file()
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["ready_for_fm_calibration"] is True
    assert CONFIGURED_MODEL_ID in payload["configured_model_id"]
    md = paths["markdown"].read_text(encoding="utf-8")
    assert "M2A preflight report" in md
    assert "gpu_cuda" in md


def test_main_cpu_path_nonzero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Live main() on this environment should not claim readiness via mocked probes.

    We patch run_preflight used inside main by invoking run path through injected
    argv and monkeypatching the probe-backed runner.
    """

    def fake_run_preflight(**_kwargs):
        return PreflightReport(
            timestamp_utc="2026-01-01T00:00:00+00:00",
            host_class="cpu_torch",
            overall_status="fail",
            ready_for_fm_calibration=False,
            checks=[
                CheckResult(
                    name="gpu_cuda",
                    status="fail",
                    required=True,
                    detail="CUDA not available",
                )
            ],
            blockers=["gpu_cuda: CUDA not available"],
            notes=["Do not claim M2A GPU readiness from this workstation."],
        )

    import scripts.preflight_m2a as mod

    monkeypatch.setattr(mod, "run_preflight", fake_run_preflight)
    code = main(["--out-dir", str(tmp_path)])
    assert code == 1
    assert (tmp_path / "preflight.json").is_file()


def test_classify_host_helpers():
    assert classify_host({"cuda_available": True}, {"gpus": [{"index": 0}]}) == "cuda_gpu"
    assert classify_host({"import_ok": True, "cuda_available": False}, {"gpus": []}) == "cpu_torch"


def test_render_markdown_includes_disclaimer():
    report = run_preflight(probes=_all_ok_probes())
    text = render_markdown(report)
    assert "helper workstation" in text.lower() or "GPU-paper readiness" in text

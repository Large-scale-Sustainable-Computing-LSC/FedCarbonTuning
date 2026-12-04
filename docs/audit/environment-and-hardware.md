# Environment and Hardware Notes (M0)

**Scope:** Environment expectations implied by the recovered code and associated experimental write-ups, plus limitations observed during the static audit.  
**Validation:** `py_compile` passed. Runtime and training validation were **not** performed.  
No credentials are recorded here.

---

## 1. Experimental environment reported in associated write-ups

The following table summarizes environment claims commonly associated with this work. Exact wording should be confirmed against a citable manuscript; values below are treated as **unverified for reproduction** until matched to committed artifacts and a successful runtime run.

| Item | Reported claim (unverified for reproduction) |
|------|-----------------------------------------------|
| Orchestration | Flower simulation |
| Clients | 3 (cross-region) |
| Accelerator | NVIDIA A100 40GB |
| OS | Ubuntu 22.04.x |
| Python | 3.10 |
| PyTorch | 2.6.0 |
| Topology | Single-node simulation |
| Power model | Fixed 100 W per client |

Historical carbon replay timestamp: see `claim-evidence-map.md` (sourced claim; **not implemented** in recovered code).

---

## 2. Audit-host capability class (anonymized)

During M0 static audit, the working environment was a **CPU-oriented workstation without a usable NVIDIA CUDA stack**:

| Capability | Observed class |
|------------|----------------|
| Discrete NVIDIA GPU / `nvidia-smi` | Not available |
| CUDA toolkit (`nvcc`) | Not available |
| System memory | On the order of tens of GB (sufficient for docs/static checks; not validated for FM training) |
| OS family | Windows |
| Default Python | 3.x newer than the reported experimental 3.10 stack |
| Project ML dependencies (`torch`, `transformers`, `peft`, `flwr`, `fastapi`, …) | Not installed at audit time |
| Present general packages | Included `numpy`, `scipy`, `pandas`, `requests` among others |

### Power / emissions telemetry

| Mechanism | Status |
|-----------|--------|
| GPU board power via NVIDIA tools | Unavailable on audit host |
| OS energy report tooling | Not used for M0 |
| In-repo hardware carbon trackers | Not present |
| Application model | Fixed `ENERGY_PROFILE_WATTS = 100.0` |

Implication: paper-comparable A100 timing and hardware-measured power cannot be obtained on a CUDA-less host. Emission numbers can only follow the fixed-power formula once legitimate traces and a running stack exist.

---

## 3. Software / configuration constraints in-repo

From `pyproject.toml` local simulation defaults:

- `num-supernodes = 3`
- `client-resources.num-cpus = 18`
- `client-resources.num-gpus = 0.3`

Fractional GPU sharing assumes CUDA devices. CPU counts in config may exceed smaller workstations.

Default model id: `datajuicer/LLaMA-1B-dj-refine-150B` (runtime download; not vendored).

Dependency pins: lower bounds only (`flwr`, `torch`, `transformers`, `peft`, `bitsandbytes`, …). Prefer a dedicated environment near Python 3.10 + matching CUDA/PyTorch before reproduction attempts.

---

## 4. On-disk assets expected vs present

| Asset | Expected location | Present in recovery? |
|-------|-------------------|----------------------|
| Carbon CSVs | `./config/{0..3}/*_2025_hourly.csv` | No |
| Per-client JSON splits | `./config/{id}/local_{training,eval,test}_{id}.json` | No |
| Optional local ROUGE metric script | `./evaluate/metrics/rouge/rouge.py` | No (Hub fallback in code) |
| Run outputs | `./results/` | No |

---

## 5. Fit assessment

| Goal | Fit on CUDA-less audit host |
|------|-----------------------------|
| Static audit / documentation | Suitable |
| CPU unit tests after installing deps | Possible in principle; not executed in M0 |
| Paper-comparable multi-client A100 runs | Not possible |
| Current aggregation path (`device='cuda'`) | Blocked without CUDA (static finding) |

Recommended reproduction class (future milestone): Linux host with NVIDIA GPU, Python/PyTorch aligned to a pinned environment file, plus legitimate Electricity Maps–style traces and instruction-tuning client splits under `./config/`.

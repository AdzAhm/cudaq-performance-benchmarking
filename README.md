# Heterogeneous Quantum Emulation Performance Benchmark

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![NVIDIA CUDA-Q](https://img.shields.io/badge/NVIDIA-CUDA--Q-76B900)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![CI](https://github.com/AdzAhm/cudaq-performance-benchmarking/actions/workflows/ci.yml/badge.svg)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AdzAhm/cudaq-performance-benchmarking/blob/main/notebooks/run_on_colab.ipynb)

This suite measures how circuit-simulation latency scales with qubit count on a CPU simulator and on NVIDIA GPU simulators, using the **NVIDIA CUDA-Q** framework.

> This is *quantum emulation*: the circuits run as simulations on classical hardware (x86 CPU or NVIDIA GPU), not on a physical QPU.

An *n*-qubit state vector holds 2ⁿ complex amplitudes, so memory and work grow **exponentially** (O(2ⁿ)): each extra qubit doubles both. This suite finds where a multithreaded CPU simulator breaks down and how far a GPU pushes that limit. It records every number needed to reproduce a run.

## Headline results (NVIDIA T4, Google Colab)

Measured with the [research experiments](#research-experiments). The full write-up, with every number computed from the data, is in **[docs/REPORT.md](docs/REPORT.md)**.

- **The GPU simulator is memory-bound.** With gate fusion limited to single qubits, CUDA-Q moves data at 233 GB/s: **100 % of the T4's measured copy bandwidth** (232 GB/s). Its default fusion lifts a hardware-efficient ansatz to an effective 734 GB/s (3.2× the copy bandwidth).
- **A two-parameter model predicts GPU runtime.** Fitted only on HEA circuits, it predicts GHZ within 3 % at memory-bound sizes (≥ 64 MiB states). The QFT runs 2.4× faster than predicted because its controlled phases are diagonal gates.
- **float32 costs almost nothing in accuracy and is 7× faster on a T4.** After 14,200 gates the infidelity is 1.6×10⁻¹¹. The visible error is a norm drift of 1.0×10⁻⁸ per gate, which cancels when probabilities are normalised. The 7× (not 2×) comes from the T4's weak float64 hardware.
- **CUDA-Q's default gate fusion isn't always best.** `CUDAQ_FUSION_MAX_QUBITS=2` is 2.27× faster than the default for GHZ and 1.38× for QFT at 26 qubits.
- **Tensor networks beat the state vector past its memory wall.** They win from 28 qubits on GHZ (2.1×) and HEA (3.6×) and reach 48 qubits. On the QFT the matrix-product-state backend is the *slowest* method, although the QFT barely entangles ([as proven by Chen, Stoudenmire & White](https://arxiv.org/abs/2210.08468)): its cost follows the long-range gates, not the entanglement.
- **CUDA-Q 0.15's CPU simulator reaches only 0.4–1.5 % of memory bandwidth on Colab, and 1–3 % on a 4-core runner.** Every gate copies the whole state and does generic index arithmetic per amplitude. On the same Colab VM the T4 evolves a 20-qubit, 4-layer HEA **3,259× faster** (34 ms vs 110 s). The analysis is in [NVIDIA/cuda-quantum#6014](https://github.com/NVIDIA/cuda-quantum/issues/6014). NVIDIA had independently fixed the same bottleneck on `main` in [#5993](https://github.com/NVIDIA/cuda-quantum/pull/5993), listing the same root causes; the fix isn't in a release yet. Their numbers: 155 ns → under 1 ns per amplitude per gate. Expect the CPU-vs-GPU gap to shrink a lot once it ships.

![float32 error decomposition](reports/experiments/precision_error_vs_gates.png)
![GPU roofline and fusion](reports/experiments/roofline_bandwidth_gpu.png)
![Simulation method crossover](reports/experiments/method_crossover.png)

---

## What it measures

### Circuits

| Circuit | Gates for *n* qubits | At 26 qubits | Why it is included |
|---|---|---|---|
| **GHZ** | 1 × H, (n−1) × CNOT | 26 gates | Shallow, maximally entangled baseline: mostly measures fixed overhead |
| **HEA** (hardware-efficient ansatz, *L* layers, default 4) | L × (2n rotations + (n−1) CNOT) | 308 gates | The building block of VQE/QAOA variational circuits |
| **QFT** (quantum Fourier transform) | n × RY, n × H, n(n−1)/2 × controlled phase | 377 gates | Deepest workload; gate count grows as n², with all-to-all two-qubit gates |

The QFT starts with a layer of RY rotations. On |0…0⟩ every controlled phase has its control in |0⟩, so the circuit would collapse to plain Hadamards and create no entanglement. That wouldn't change state-vector timings, but it would make tensor-network methods look far better than they are. The final bit-reversal swaps are left out, since they only relabel qubits. All angles are computed on the host and passed to the kernel. Every result point records its gate counts, so the dashboard can show **gates per second** as well as latency.

### Targets

| Target | Hardware | Precision | Notes |
|---|---|---|---|
| `qpp-cpu` | CPU (OpenMP) | always float64 | Ignores noise models, so it is skipped in noisy runs |
| `nvidia` | 1 GPU (cuStateVec) | float32 **or** float64 | Precision is passed explicitly: `set_target("nvidia", option="fp64")` |
| `nvidia-mqpu` | all GPUs | float32 or float64 | Runs a batch of circuits spread over GPUs with `sample_async` and reports **amortized time per circuit** |
| `density-matrix-cpu` | CPU | always float64 | Exact noise simulation; memory grows as 4ⁿ |

### Modes

- **Sampling** (default): `cudaq.sample`, which does state evolution plus measurement sampling.
- **Evolution only** (`--evolution-only`): `cudaq.get_state`, which applies the gates and skips sampling.
- **Noisy** (`--noise p`): depolarizing noise on every gate. The 1-qubit channel goes on H/RX/RZ and the 2-qubit channel on CNOT and the QFT's controlled phase. This runs on `density-matrix-cpu`, or on `nvidia` with trajectory simulation.

When both a sampling run and an evolution-only run exist, the plotter also draws a **sampling-overhead chart**: the time for `sample()` divided by the time for `get_state()`. Anything above 1× is time spent drawing shots rather than applying gates.

---

## Methodology

1. **Warm-up at every size.** Before timing *n* qubits, the circuit runs untimed at that exact size (`warmup_runs`). This keeps JIT compilation and memory allocation out of the measurement.
2. **Repeated trials.** Each point is timed `num_trials` times with `time.perf_counter`. Charts show the **median**, with the interquartile range shaded. Mean, std, min, max and every raw timing are kept in the JSON.
3. **The precision is checked, not assumed.** After `set_target`, the suite reads the precision back from the runtime (`cudaq.get_target().get_precision()`). It records that value per target and warns on any mismatch.
4. **Guard rails.** A target stops scaling when its median passes `time_budget_s`. A point is skipped when its state would not fit in memory (80 % of GPU memory, or 50 % of RAM for CPU targets). A runtime error such as out-of-memory ends that target's sweep and keeps the points measured so far.
5. **Reproducibility.** Every result file records the CUDA-Q version, the GPU model, memory and driver, the CPU model, the core count, `OMP_NUM_THREADS`, and the full sweep settings. The hostname is left out on purpose because result files get committed. To pin the CPU thread count, set it in the environment before starting, e.g. `OMP_NUM_THREADS=8 python benchmarks/run_all.py`.

State size per qubit count:

| Qubits | 20 | 24 | 26 | 28 | 30 | 32 |
|---|---|---|---|---|---|---|
| float64 state vector | 16 MiB | 256 MiB | 1 GiB | 4 GiB | 16 GiB | 64 GiB |
| float32 state vector | 8 MiB | 128 MiB | 512 MiB | 2 GiB | 8 GiB | 32 GiB |

---

## Earlier benchmark run (legacy data)

> **Read this first.** The `data/benchmark_results_*.json` files came from an earlier version of this suite, run on an NVIDIA T4. That version never actually changed the GPU precision. It set an environment variable that CUDA-Q does not read, so **both** files ran the GPU at CUDA-Q's default **float32**, while `qpp-cpu` always runs float64. That is why `benchmark_results_float32.json` and `benchmark_results_float64.json` match to within noise for the GPU. The sweep also stopped at 18 qubits, where the state is only 4 MiB. Re-run the current version (see [Quick start](#quick-start)) to get a like-for-like comparison at sizes where the GPU is actually loaded.

These runs predate the QFT circuit and the multi-layer HEA, so they only cover GHZ and a one-layer HEA.

**HEA circuit (1 layer), 500 shots, median of 3 trials**

![HEA scaling](./reports/benchmark_chart_hea_float64.png)
![HEA speedup](./reports/speedup_chart_hea_float64.png)

**GHZ circuit**

![GHZ scaling](./reports/benchmark_chart_ghz_float64.png)
![GHZ speedup](./reports/speedup_chart_ghz_float64.png)

| Qubits | HEA `qpp-cpu` | HEA `nvidia` | HEA speedup | GHZ `qpp-cpu` | GHZ `nvidia` | GHZ speedup |
|---|---|---|---|---|---|---|
| 4 | 0.73 ms | 0.81 ms | 0.9× | 0.60 ms | 0.96 ms | 0.6× |
| 10 | 8.9 ms | 1.4 ms | 6.5× | 3.1 ms | 0.97 ms | 3.2× |
| 14 | 224 ms | 1.9 ms | 120× | 75 ms | 1.1 ms | 68× |
| 18 | 5.8 s | 2.5 ms | 2,337× | 2.5 s | 1.5 ms | 1,678× |

### What the data does and does not show

- **Fixed overhead dominates small circuits.** At 4–6 qubits both backends take about 1 ms per `sample` call, and the CPU is sometimes slightly faster. Kernel launch and per-call costs swamp the actual math.
- **The GPU is barely working at these sizes.** From 4 to 18 qubits its latency only grows about 3×, while the state grows 16,384×. A 4 MiB state cannot load a GPU. Its scaling curve only starts somewhere past 20 qubits, which the current default sweep (up to 26, with deeper circuits) covers.
- **CPU latency grows faster than the state.** From 10 qubits on, `qpp-cpu` slows by 4–6× for every 2 qubits added. At 18 qubits a one-layer HEA takes about 6 s, far more than applying ~50 gates to 2¹⁸ amplitudes should cost. The source code points at gate application, not sampling. Sampling computes the probabilities once and then draws each shot with a binary search. But every gate goes through Quantum++'s generic `apply` ([QppCircuitSimulator.cpp:260](https://github.com/NVIDIA/cuda-quantum/blob/0.15.0/runtime/nvqir/qpp/QppCircuitSimulator.cpp#L260)), which copies the whole state and rebuilds multi-dimensional indices for every amplitude. The [research experiments](#research-experiments) measure both.
- **`nvidia-mqpu` matched `nvidia`** in the old data because a plain `cudaq.sample` call always runs on QPU 0. The current version measures multi-GPU batch throughput instead.

---

## Research experiments

Four experiments that go past "the GPU is faster". Each one saves data and charts, and `experiments/make_report.py` turns all of them into **[docs/REPORT.md](docs/REPORT.md)**, a write-up whose every number is computed from the result files.

| Experiment | Question it answers | How |
|---|---|---|
| **Precision** (`experiments/precision_accuracy.py`) | How much accuracy does float32 cost as circuits get deeper, and what speed does it buy? | Evolves each circuit in float32 and float64 and compares the states while sweeping depth up to thousands of gates. Separates the error into a norm drift (a harmless rescaling) and infidelity (what changes results), and fits how each grows with gate count. |
| **Roofline** (`experiments/roofline.py`) | How close does simulation get to the hardware's memory bandwidth? What does gate fusion buy? Can runtime be predicted? | Time per gate = slope of time vs gate count. Effective bandwidth = 2 × state ÷ time per gate, compared with the measured copy bandwidth. Sweeps `CUDAQ_FUSION_MAX_QUBITS` from 1 to 6 (CUDA-Q rejects 0). A two-parameter model fitted on HEA predicts GHZ/QFT times it never saw, judged at memory-bound sizes. |
| **Method crossover** (`experiments/method_crossover.py`) | When do tensor networks beat the state vector, and why? | Runs `nvidia`, `tensornet` and `tensornet-mps` up to 128 qubits, and measures each output's half-chain entanglement entropy to explain who wins. |
| **Sampling** (`experiments/sampling_scaling.py`) | Where does a `sample()` call spend its time? | Times shots from 1 to 100,000 against evolution alone. If the per-shot cost doubles with each qubit, sampling re-scans the state. |

Run them on a Colab GPU with [`notebooks/run_experiments_on_colab.ipynb`](https://colab.research.google.com/github/AdzAhm/cudaq-performance-benchmarking/blob/main/notebooks/run_experiments_on_colab.ipynb), or locally:

```bash
python experiments/run_experiments.py --quick   # a few minutes
python experiments/run_experiments.py           # about an hour on a T4, then docs/REPORT.md
python experiments/make_report.py --replot       # redraw charts and rewrite the report from saved results
```

**CPU simulator investigation.** The roofline and sampling experiments also run on `qpp-cpu`; a GitHub Actions workflow (`experiments.yml`) does this on every change to `experiments/`. They test a source-level finding about CUDA-Q's CPU backend:
- every gate is applied by `qpp::applyCTRL`, which copies the full state vector (`result = rstate`);
- it then computes each amplitude through generic qudit multi-index conversions;
- in the no-control path it computes each amplitude's coefficient twice.

Reported upstream as **[NVIDIA/cuda-quantum#6014](https://github.com/NVIDIA/cuda-quantum/issues/6014)**, built from those measurements (1–3 % of memory bandwidth on a 4-core GitHub runner, 0.4–1.5 % on Colab's 2 vCPUs). The filed text is kept in [docs/upstream_issue_draft.md](docs/upstream_issue_draft.md).

**Status upstream:**
- **CUDA-Q:** NVIDIA had already fixed this on `main` in [#5993](https://github.com/NVIDIA/cuda-quantum/pull/5993) (merged 26 November 2026, after the 0.15.1 release measured here). It updates state-vector amplitudes in place with bit masks, and lists the same four root causes. A Quantum++ upgrade to 7.1.1 is in progress in [#5989](https://github.com/NVIDIA/cuda-quantum/pull/5989). Quantum++ 7 routes `qpp::apply` through its optimized qubit kernels, which should also speed up the density-matrix simulator.
- **Quantum++:** the maintainer removed the double evaluation in the generic qudit path on the `dev` branch (`auto [coeff, index] = coeff_idx_ket(m, r);`).

The CPU numbers in this repository therefore describe CUDA-Q 0.15.x. Re-running the experiments on a release that includes #5993 should show a much faster `qpp-cpu`.

---

## Quick start

CUDA-Q runs on **Linux or WSL2** and has no native Windows build. GPU targets need an NVIDIA GPU and driver. CPU targets work anywhere CUDA-Q installs. No GPU machine? Use Google Colab.

### Google Colab (no local setup)

Open [`notebooks/run_on_colab.ipynb`](https://colab.research.google.com/github/AdzAhm/cudaq-performance-benchmarking/blob/main/notebooks/run_on_colab.ipynb) in Colab, choose **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**. The notebook:

1. clones the repo and installs CUDA-Q
2. runs a one-minute check
3. runs the full matrix up to 28 qubits, which takes about an hour on a free T4
4. shows the charts
5. downloads `results.zip` (and copies it to Google Drive if you allow it)

Unzip it into your clone so it overwrites `data/` and `reports/`, then commit.

If no GPU is attached, both notebooks stop at their first cell with instructions, rather than spending an hour on CPU-only runs. If Colab has no GPU to give you (free-tier limits), try again later. `run_all.py` and `run_experiments.py` likewise refuse to start GPU targets on a machine without a GPU, unless you pass `--allow-missing-gpu`.

Colab VMs have only 2 CPU cores, so the CPU baseline is slower there than on a desktop CPU, and speedups look larger. The core count is saved in every result file.

### Local

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python benchmarks/run_all.py --quick   # ~1 minute check that everything works
python benchmarks/run_all.py           # full matrix: fp64, fp32, evolution-only, noisy, then all charts
```

`run_all.py` runs each mode in turn, keeps going if one fails, and finishes by regenerating every chart in `reports/`. To run a single mode yourself:

```bash
python benchmarks/hybrid_scaling_test.py                      # config.yaml defaults (float64)
python benchmarks/hybrid_scaling_test.py --precision fp32     # GPU in single precision
python benchmarks/hybrid_scaling_test.py --evolution-only     # gate application only, no sampling
python benchmarks/hybrid_scaling_test.py --targets density-matrix-cpu nvidia --noise 0.01 --max-qubits 12
python benchmarks/hybrid_scaling_test.py --circuits qft --hea-layers 8 --max-qubits 28

python benchmarks/plot_results.py      # charts for every data/benchmark_results_*.json -> reports/
streamlit run dashboard/app.py         # interactive dashboard on http://localhost:8501
```

Each mode writes to its own file, so runs never overwrite each other: `benchmark_results_float64.json`, `benchmark_results_float32.json`, `benchmark_results_float64_evolution.json`, `benchmark_results_float64_noise0.01.json`.

### Docker

Requires the NVIDIA Container Toolkit. `--user` makes the output files belong to you, not to the container user.

```bash
docker build -t cudaq-bench .

# Benchmark (config.yaml defaults; append flags to override, e.g. --precision fp32)
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD/data:/app/data" cudaq-bench

# Charts
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/data:/app/data" -v "$PWD/reports:/app/reports" \
  --entrypoint python3 cudaq-bench benchmarks/plot_results.py

# Dashboard on http://localhost:8501
docker run --rm -p 8501:8501 -v "$PWD/data:/app/data" \
  --entrypoint streamlit cudaq-bench run dashboard/app.py --server.address=0.0.0.0
```

### Multi-GPU

Add `nvidia-mqpu` to `targets`. CUDA-Q creates one virtual QPU per visible GPU (`CUDAQ_MQPU_NGPUS` caps the count). Each point times a batch of `mqpu_batch_size` circuits dispatched round-robin with `sample_async` and divides the time by the batch size. On *k* GPUs the result should approach 1/*k* of the single-GPU latency. On a single-GPU machine the two match.

---

## Configuration

Set values in `config.yaml`. Any value can be overridden on the command line (`--help` lists every flag).

| Config key | CLI flag | Default | Description |
|---|---|---|---|
| `min_qubits` / `max_qubits` / `step` | `--min-qubits` / `--max-qubits` / `--step` | 4 / 26 / 2 | Qubit sweep |
| `shots` | `--shots` | 1000 | Measurement shots per trial |
| `num_trials` | `--num-trials` | 5 | Timed trials per point |
| `warmup_runs` | `--warmup-runs` | 1 | Untimed runs per point |
| `time_budget_s` | `--time-budget` | 30 | Stop a target once its median exceeds this (seconds) |
| `max_state_memory_gb` | — | auto | Largest state to attempt; auto = 80 % GPU memory / 50 % RAM |
| `targets` | `--targets` | `qpp-cpu nvidia` | See [Targets](#targets) |
| `circuits` | `--circuits` | `ghz hea qft` | Circuits to run |
| `hea_layers` | `--hea-layers` | 4 | Layers in the HEA circuit |
| `precision` | `--precision` | float64 | `float32`/`fp32` or `float64`/`fp64` (GPU targets) |
| `evolution_only` | `--evolution-only` | false | Time `get_state` instead of `sample` |
| `noise_probability` | `--noise` | 0.0 | Depolarizing probability per gate (0–0.75) |
| `mqpu_batch_size` | — | 8 | Circuits per batch for `nvidia-mqpu` |
| `output_file` | `--output` | `data/benchmark_results.json` | Base path; precision/mode suffix added |

## Output format

```jsonc
{
  "metadata": {
    "schema_version": 2,
    "precision": "float64", "shots": 1000, "num_trials": 5, "evolution_only": false, "noise_probability": 0.0,
    "circuits": ["ghz", "hea", "qft"], "hea_layers": 4,
    "targets": {                       // what actually ran, per target/circuit
      "nvidia_hea": {"precision": "float64", "precision_verified": true, "mode": "sample",
                     "num_qpus": 1, "stopped_early": null}
    },
    "skipped": [],                     // targets that could not run, with the reason
    "system": {"cudaq_version": "...", "gpus": [{"name": "...", "memory_bytes": 0, "driver": "..."}], "...": "..."}
  },
  "results": {
    "nvidia_hea": {
      "20": {"median": 0.0021, "mean": 0.0022, "std": 0.0001, "min": 0.0020, "max": 0.0024,
             "p25": 0.0021, "p75": 0.0022, "raw": [...], "state_bytes": 16777216,
             "gates": {"single_qubit": 160, "two_qubit": 76, "total": 236}}
    }
  }
}
```

The charts and dashboard also read older files (single floats, or multi-trial files without per-target precision) and flag them as legacy.

---

## Development

```bash
pip install -r requirements-dev.txt   # no CUDA-Q needed
ruff check .
pytest
```

The unit tests run the real benchmark code against a fake `cudaq` module (`tests/conftest.py`). The fake reproduces the behaviour that matters, including the `nvidia` target defaulting to fp32. CI also installs real CUDA-Q and runs `run_all.py --quick` on the CPU targets (all three circuits in sampling, evolution-only and noisy modes, plus every chart). That catches API mismatches the fake cannot.

```text
cudaq-performance-benchmarking/
├── benchmarks/
│   ├── hybrid_scaling_test.py   # CLI + CUDA-Q kernels (GHZ, HEA, QFT)
│   ├── bench_core.py            # Settings, target/precision handling, timing, noise (no CUDA-Q import)
│   ├── run_all.py               # One command: every mode, then every chart
│   └── plot_results.py          # Scaling, speedup and sampling-overhead charts
├── dashboard/app.py             # Streamlit dashboard
├── experiments/                 # Research experiments, report generator and runner
├── docs/REPORT.md               # Auto-generated research write-up
├── notebooks/run_on_colab.ipynb # Run the benchmark on a Colab GPU and download the results
├── notebooks/run_experiments_on_colab.ipynb  # Run the research experiments on a Colab GPU
├── utils.py                     # Result-reading helpers shared by charts and dashboard
├── data/                        # Result JSON files
├── reports/                     # Generated charts
├── tests/                       # pytest suite (fake cudaq, runner, plots, dashboard, utils)
├── .github/workflows/ci.yml     # Lint, tests (py3.10/3.12), CUDA-Q CPU smoke test, Docker build
├── config.yaml
├── Dockerfile
├── pyproject.toml               # ruff + pytest config
├── requirements.txt             # Runtime (includes cudaq)
└── requirements-dev.txt         # Tests and lint (no cudaq)
```

## License

Distributed under the MIT License. See [LICENSE](LICENSE).

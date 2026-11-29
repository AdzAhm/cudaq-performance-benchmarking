# Draft issue for NVIDIA/cuda-quantum

> **Status: draft, not filed.** Fill in the measurement table from your own run first (`python experiments/run_experiments.py --profile cpu --only roofline sampling`, or the `CPU experiments` GitHub Actions artifact). Then search the existing issues for "qpp" / "qpp-cpu performance" before filing. File it from your own GitHub account at https://github.com/NVIDIA/cuda-quantum/issues/new.

---

**Title:** `qpp-cpu`: gate application runs at a small fraction of memory bandwidth (full state copy + per-amplitude multi-index arithmetic in `qpp::applyCTRL`)

### Summary

On the `qpp-cpu` target, applying a single gate to an *n*-qubit state costs far more than one pass over the state vector. Measured as the slope of evolution time against gate count, gate application reaches only **{{FRACTION}} of the machine's measured memory-copy bandwidth** ({{BANDWIDTH}} GB/s vs {{PEAK}} GB/s at {{QUBITS}} qubits). Sampling is not the bottleneck: per-shot cost stays at {{PER_SHOT}} µs and barely grows with state size, as expected from `qpp::sample`'s single probability pass.

### Where the time goes (source, tag 0.15.0)

1. `runtime/nvqir/qpp/QppCircuitSimulator.cpp`, [L260](https://github.com/NVIDIA/cuda-quantum/blob/0.15.0/runtime/nvqir/qpp/QppCircuitSimulator.cpp#L260) and [L263](https://github.com/NVIDIA/cuda-quantum/blob/0.15.0/runtime/nvqir/qpp/QppCircuitSimulator.cpp#L263): every gate is `state = qpp::apply(state, matrix, targets)` or `qpp::applyCTRL(...)`, so each call returns a new `2^n` vector.
2. Quantum++ at the pinned commit (`304800611697e8abd8fd424bafa72a45f644f9ed`), `include/operations.hpp`:
   - `apply` delegates to `applyCTRL` with no controls (L537).
   - `applyCTRL` starts with `dyn_mat<...> result = rstate;` (L357), a full copy of the state per gate.
   - Every output amplitude is computed in `coeff_idx_ket` through `internal::n2multiidx` / `multiidx2n` conversions over all *n* subsystems, including a `% d` per index (L199–L230). That is O(*n*) integer work per amplitude for a 2×2 gate.
   - In the no-control branch (L367–L368) `coeff_idx_ket(1, m, r)` is evaluated **twice per amplitude**, once for `.second` and once for `.first`.

So a one-qubit gate costs O(*n*·2ⁿ) index arithmetic plus a 2ⁿ copy, instead of a streaming O(2ⁿ) update.

### Measurements

Machine: {{CPU_MODEL}}, {{CORES}} logical cores, CUDA-Q {{CUDAQ_VERSION}}.

| Qubits | State size | Time per gate | Effective bandwidth | Share of copy bandwidth |
|---|---|---|---|---|
| {{ROWS}} | | | | |

Time per gate is the slope of `cudaq.get_state` time against gate count (a hardware-efficient ansatz at 1–3 layers, same size), which cancels allocation and JIT costs. Effective bandwidth = 2 × state bytes ÷ time per gate.

### Reproduce

```bash
git clone https://github.com/AdzAhm/cudaq-performance-benchmarking
cd cudaq-performance-benchmarking && pip install -r requirements.txt
python experiments/roofline.py --profile cpu        # writes data/experiments/roofline_cpu.json
python experiments/sampling_scaling.py --profile cpu
```

### Possible directions

- Apply 1- and 2-qubit gates in place with a strided kernel (the approach of most state-vector simulators), keeping `qpp::applyCTRL` as the general qudit fallback.
- At minimum, evaluate `coeff_idx_ket` once per amplitude in the no-control branch of `applyCTRL`. That small fix belongs upstream in Quantum++ (softwareQinc/qpp).
- If `qpp-cpu` is meant as a reference backend, say so in the docs, so CPU-vs-GPU comparisons don't treat it as a tuned baseline.

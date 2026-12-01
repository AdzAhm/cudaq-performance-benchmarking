# NVIDIA/cuda-quantum#6014: qpp-cpu gate application

> **Status: filed on 2026-12-01 as [NVIDIA/cuda-quantum#6014](https://github.com/NVIDIA/cuda-quantum/issues/6014).** This file keeps the text as filed,
> section by section in the order of the 🐛 Bug Report form. Source lines were checked at the commit the measured
> `cudaq` 0.15.1 wheel was built from (`aca5853`); the minimal script below was run as-is on Google Colab.
>
> **Already fixed on `main`:** NVIDIA had merged [#5993](https://github.com/NVIDIA/cuda-quantum/pull/5993)
> ("Applying state-vector gates in place") on 2026-11-26, five days before this issue was filed but after the 0.15.1
> release measured here. It names the same root causes (per-digit indexing, double evaluation, the control-0 half,
> the state copies) and reports 155 ns → under 1 ns per amplitude per gate. A follow-up comment on #6014 points to
> it. The Quantum++ 7.1.1 upgrade in [#5989](https://github.com/NVIDIA/cuda-quantum/pull/5989) should also speed up
> the density-matrix simulator, and upstream Quantum++ removed the double evaluation on its `dev` branch.

---

**Title:** `qpp-cpu: gate application reaches only 1–3% of memory bandwidth (full state copy + per-amplitude index arithmetic in qpp::applyCTRL)`

### Describe the bug

On the qpp-cpu target, applying a single one- or two-qubit gate is roughly 30–220× slower than one pass over the state vector would take, so the CPU simulator reaches only 0.4–3% of the machine's measured memory bandwidth (two machines below). Sampling is not the cause: at 16 qubits drawing 1,000 shots is ~2% of a `sample()` call.

The cost seems to come from how gates are applied: every gate goes through Quantum++'s generic qudit routine `applyCTRL`, which copies the whole state and rebuilds multi-dimensional indices for every amplitude (details under Suggestions). This makes qpp-cpu a misleadingly slow baseline in CPU-vs-GPU comparisons.

### Steps to reproduce the bug

Minimal script (time per gate = slope of `get_state` time between 1 and 3 layers of the same circuit, which cancels allocation and JIT costs):

```python
import time
import cudaq

cudaq.set_target("qpp-cpu")


@cudaq.kernel
def layers(n: int, depth: int):
    q = cudaq.qvector(n)
    for layer in range(depth):
        for i in range(n):
            rx(1.57, q[i])
            rz(0.78, q[i])
        for i in range(n - 1):
            cx(q[i], q[i + 1])


def best_time(n, depth, reps=3):
    cudaq.get_state(layers, n, depth)  # warm-up (JIT)
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        cudaq.get_state(layers, n, depth)
        times.append(time.perf_counter() - start)
    return min(times)


for n in (12, 14, 16, 18):
    gates_per_layer = 3 * n - 1
    per_gate = (best_time(n, 3) - best_time(n, 1)) / (2 * gates_per_layer)
    state_bytes = 16 * 2**n
    print(f"{n} qubits: {per_gate * 1e6:8.1f} us/gate, "
          f"{per_gate / 2**n * 1e9:5.1f} ns/amplitude, "
          f"{2 * state_bytes / per_gate / 1e9:5.2f} GB/s effective")
```

Output on Google Colab (Intel Xeon @ 2.00 GHz, 2 vCPUs):

```
12 qubits:   1319.8 us/gate, 322.2 ns/amplitude,  0.10 GB/s effective
14 qubits:   5678.2 us/gate, 346.6 ns/amplitude,  0.09 GB/s effective
16 qubits:  25928.7 us/gate, 395.6 ns/amplitude,  0.08 GB/s effective
18 qubits: 126317.4 us/gate, 481.9 ns/amplitude,  0.07 GB/s effective
```

The cost *per amplitude* grows in proportion to the number of qubits: 322.2/12, 346.6/14, 395.6/16 and 481.9/18 are all 25–27 ns, i.e. about 26·n ns per amplitude per gate. A streaming update would cost the same per amplitude at every size; a cost that scales with n is consistent with the O(n) multi-index arithmetic per amplitude described under Suggestions (point 4).

Full measurements with the same method ([benchmark code](https://github.com/AdzAhm/cudaq-performance-benchmarking): `experiments/roofline.py`, `experiments/sampling_scaling.py`):

**GitHub Actions runner** (Intel Xeon 6973P-C, 4 logical cores, NumPy copy bandwidth 29.3 GB/s):

| Qubits | State size | Time per gate | ns per amplitude | Effective bandwidth | Share of copy bandwidth |
|---|---|---|---|---|---|
| 8 | 4 KiB | 14.3 µs | 56 | 0.57 GB/s | 2.0% |
| 10 | 16 KiB | 92.0 µs | 90 | 0.36 GB/s | 1.2% |
| 12 | 64 KiB | 138 µs | 34 | 0.95 GB/s | 3.2% |
| 14 | 256 KiB | 879 µs | 54 | 0.60 GB/s | 2.0% |
| 16 | 1 MiB | 3.99 ms | 61 | 0.52 GB/s | 1.8% |

**Google Colab** (Intel Xeon @ 2.00 GHz, 2 vCPUs, NumPy copy bandwidth 10.8 GB/s):

| Qubits | State size | Time per gate | ns per amplitude | Effective bandwidth | Share of copy bandwidth |
|---|---|---|---|---|---|
| 8 | 4 KiB | 49.4 µs | 193 | 0.17 GB/s | 1.5% |
| 10 | 16 KiB | 238 µs | 232 | 0.14 GB/s | 1.3% |
| 12 | 64 KiB | 1.12 ms | 272 | 0.12 GB/s | 1.1% |
| 14 | 256 KiB | 10.9 ms | 665 | 0.05 GB/s | 0.4% |
| 16 | 1 MiB | 21.5 ms | 329 | 0.10 GB/s | 0.9% |

Sampling, for comparison (GitHub runner):

| Qubits | Evolution | Cost per extra shot | Share of a 1,000-shot `sample()` call |
|---|---|---|---|
| 8 | 0.36 ms | 0.23 µs | 60% |
| 12 | 7.7 ms | 0.49 µs | 16% |
| 16 | 194 ms | 1.47 µs | 2% |

For scale: on the same Colab VM, the `nvidia` target (Tesla T4) runs a 20-qubit, 4-layer version of this circuit in 33.9 ms; qpp-cpu takes 110 s.

### Expected behavior

Applying a one- or two-qubit gate on qpp-cpu should be roughly memory-bound: one streaming pass over the state per gate, i.e. on the order of 1–3 ns per amplitude (a read + write pass at 29.3 GB/s is ~1.1 ns per complex128 amplitude; at 10.8 GB/s ~3 ns). Measured cost is 34–90 ns per amplitude on the 4-core runner and 190–670 ns on Colab.

### Is this a regression?

Not a regression

### Environment

- **CUDA-Q version**: 0.15.1 (pip wheel, built from aca5853)
- **Python version**: 3.13 (Google Colab) and 3.12 (GitHub Actions runner)
- **Operating system**: Linux. Google Colab (Intel Xeon @ 2.00 GHz, 2 vCPUs) and GitHub Actions ubuntu-latest (Intel Xeon 6973P-C, 4 logical cores)

### Suggestions

Where the time appears to go (CUDA-Q at aca5853, Quantum++ pinned at 3048006):

1. Every gate allocates a new state: `state = qpp::apply(state, matrix, targets)` / `qpp::applyCTRL(...)`
   https://github.com/NVIDIA/cuda-quantum/blob/aca5853a76d499ecc3d5f97c2e06163ae99d9c75/runtime/nvqir/qpp/QppCircuitSimulator.cpp#L260-L263
2. `qpp::apply` forwards to `applyCTRL` with no controls:
   https://github.com/softwareQinc/qpp/blob/304800611697e8abd8fd424bafa72a45f644f9ed/include/operations.hpp#L537
3. `applyCTRL` starts by copying the full state (`result = rstate`):
   https://github.com/softwareQinc/qpp/blob/304800611697e8abd8fd424bafa72a45f644f9ed/include/operations.hpp#L357
4. Each output amplitude is computed in `coeff_idx_ket` through `n2multiidx` / `multiidx2n` conversions over all n subsystems (with a `% d` per index), i.e. O(n) integer work per amplitude for a 2×2 gate:
   https://github.com/softwareQinc/qpp/blob/304800611697e8abd8fd424bafa72a45f644f9ed/include/operations.hpp#L199-L230
5. In the no-control branch, `coeff_idx_ket(1, m, r)` is evaluated twice per amplitude, once for `.second` and once for `.first`:
   https://github.com/softwareQinc/qpp/blob/304800611697e8abd8fd424bafa72a45f644f9ed/include/operations.hpp#L367-L368

Sampling looks fine by comparison: `qpp::sample` computes the probabilities once and draws each shot from a `std::discrete_distribution`:
https://github.com/softwareQinc/qpp/blob/304800611697e8abd8fd424bafa72a45f644f9ed/include/instruments.hpp#L982-L1008

Possible directions:
- Apply 1- and 2-qubit gates in place with a strided kernel (as most state-vector simulators do), keeping `qpp::applyCTRL` as the general qudit fallback.
- At minimum, evaluate `coeff_idx_ket` once per amplitude in the no-control branch (a small upstream fix in Quantum++).
- If qpp-cpu is intended only as a reference backend, saying so in the docs would help, since it is a natural CPU baseline in CPU-vs-GPU comparisons.

Happy to test a fix.

# Random Circuit Sampling Benchmarks

Timing of "simulate a random 1000-gate circuit on |0…0⟩ and draw 100 measurement shots" in SmoQ.jl and in
several Python frameworks.

<!-- AUDIT 2026-09-21: README rewritten so that every statement matches the scripts and the stored timing files.
     Removed: non-existent figure scripts, "all frameworks load the SAME circuits" (false for two SmoQ tiers),
     "Julia uses --threads=auto" as if SmoQ were threaded (no SmoQ script here is multithreaded). -->

## Configuration (as in the scripts)

- **Gates per circuit**: 1000 (70 % single-qubit from {H, X, Y, Z, S, T, RX, RY, RZ}, 30 % two-qubit from {CNOT, CZ})
- **Shots**: 100
- **Qubit range**: N = 2, 4, …, 20
- **Circuits**: `generate_circuits.py` (seed 42) writes `circuits/circuit_NXX.txt`. These shared files are loaded by
  `run_benchmark_smoq_Float64.jl` and by all four Python scripts.
  The two other SmoQ tiers do **not** use them. `run_benchmark_smoq_Float64_Re_Im.jl` and
  `run_benchmark_smoq_Float32_AVX_Re_Im.jl` generate their own unseeded random circuits in-script. The Float32 tier
  also has no S or T gates. Their timings are therefore for statistically similar circuits, not identical ones.
- **What is timed**:
  - SmoQ (all tiers): gate fusion, **one** statevector simulation, then Born-sampling of 100 bitstrings from |ψ|².
    One JIT warm-up run per N is discarded, then a single timed run (`@elapsed`).
  - Qiskit Aer, Cirq, PennyLane Lightning: the framework's own `run(..., shots=100)` / `repetitions=100` / `shots=100`
    call. Three warm-up runs per N are discarded, then a single timed run (`time.perf_counter`).
  - QiliSDK: one warm-up run per N, then a single timed run, for QiliSim (N ≤ 20) and QuTiP (N ≤ 10).
- **Threads**: `run_all_benchmarks.sh` exports `OMP_NUM_THREADS=4`, which the C++ backends of Qiskit Aer and
  PennyLane Lightning may use. It starts Julia with `--threads=auto`, but the SmoQ sampling scripts contain no
  threaded code: they run on one core.
- Each N is timed **once**. There are no repetitions and no error bars, so small-N numbers (sub-millisecond) are
  noisy.

## Stored results

The timing files in this directory come from a run on **2026-02-07** (dates are in the file headers).
They were produced with the same simulation code as the current scripts: the 2026-09-21 audit changed only comments
in the SmoQ scripts. They were **not** re-measured in the 2026-09-21 audit. The machine and load are not recorded in the files.

| N | SmoQ Float64 (`timings_smoq.txt`) | Qiskit Aer | Cirq | PennyLane Lightning | QiliSim | QuTiP (via QiliSDK) |
|---|---|---|---|---|---|---|
| 2  | 0.000102 | 0.019362 | 0.056334 | 0.032254 | 0.020983 | 0.141039 |
| 10 | 0.000730 | 0.022966 | 0.060747 | 0.032014 | 0.046237 | 60.787000 |
| 16 | 0.045555 | 0.053850 | 0.146310 | 0.051423 | 2.900358 | – |
| 18 | 0.176558 | 0.212337 | 0.476509 | 0.170245 | 14.727123 | – |
| 20 | 0.932729 | 0.753453 | 1.543623 | 0.629841 | 69.556978 | – |

Times are in seconds. At N = 20, single-threaded SmoQ Float64 is on par with Qiskit Aer and PennyLane Lightning
(0.93 s vs 0.75 s and 0.63 s); those two may use up to 4 OpenMP threads.
`timings_smoq_Float64.txt` is an earlier SmoQ Float64 run (2026-02-07 02:26; its header says "4 threads", but the code is
single-threaded). The Float64-Re_Im and Float32-AVX-Re_Im tiers have no stored timing files.

## Quick start

```bash
python generate_circuits.py        # only if circuits/ is missing (seed 42)
./run_all_benchmarks.sh            # all 7 benchmarks in sequence
julia get_figure_benchmark_random_circuit_sampling.jl   # log-scale time vs N -> fig_random_circuit_sampling_evaluation_vs_time.png
julia get_speedup_figure.jl                            # speedup bar chart   -> fig_random_circuit_sampling_speedup.png
```

Both figure scripts read `timings_smoq.txt` (SmoQ Float64) and the Python `timings_*.txt` files and write the PNG into
this directory. The copies shown in `../README.md` sit one level up (`../fig_random_circuit_sampling_*.png`).

## Scripts

### SmoQ.jl (three implementation tiers)

| Script | Tier | Description |
|--------|------|-------------|
| `run_benchmark_smoq_Float64.jl` | Float64 (baseline) | ComplexF64, gate fusion (1000 → 609–634 operations, measured on the shared N = 2, 4, 6 circuits), `@simd`; shared circuits |
| `run_benchmark_smoq_Float64_Re_Im.jl` | Float64-Re_Im | separated re/im arrays, `@simd`; own unseeded circuits |
| `run_benchmark_smoq_Float32_AVX_Re_Im.jl` | Float32-AVX-Re_Im | Float32, separated re/im, `@turbo`; own unseeded circuits without S/T; probabilities agree with Float64 to ≈ 3e-6 (TV distance ≈ 5e-6) |

### External frameworks

| Script | Framework | Backend |
|--------|-----------|---------|
| `run_benchmark_qiskit.py` | Qiskit Aer | C++ (`AerSimulator`, `run(..., shots=100)`) |
| `run_benchmark_cirq.py` | Cirq | `cirq.Simulator().run(..., repetitions=100)` |
| `run_benchmark_pennylane.py` | PennyLane Lightning | C++ (`lightning.qubit`, `shots=100`) |
| `run_benchmark_qilisdk.py` | QiliSDK | QiliSim (N ≤ 20) and QuTiP (N ≤ 10) backends |

## Requirements

```bash
pip install qiskit qiskit-aer cirq pennylane pennylane-lightning qilisdk
```
Julia: the scripts load the local `utils/` copy in this directory; `run_benchmark_smoq_Float32_AVX_Re_Im.jl` needs
LoopVectorization.jl.

## Output files

| File | Written by |
|------|------------|
| `timings_smoq.txt` | `run_benchmark_smoq_Float64.jl` |
| `timings_smoq_Float64_Re_Im.txt` | `run_benchmark_smoq_Float64_Re_Im.jl` (not stored) |
| `timings_smoq_Float32_AVX_Re_Im.txt` | `run_benchmark_smoq_Float32_AVX_Re_Im.jl` (not stored) |
| `timings_qiskit_aer.txt` | `run_benchmark_qiskit.py` |
| `timings_cirq.txt` | `run_benchmark_cirq.py` |
| `timings_pennylane.txt` | `run_benchmark_pennylane.py` |
| `timings_qilisdk_qilisim.txt`, `timings_qilisdk_qutip.txt` | `run_benchmark_qilisdk.py` |

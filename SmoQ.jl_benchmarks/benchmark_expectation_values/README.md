# Expectation Value Benchmark

Timing benchmark for state preparation plus exact observable computation across quantum simulation frameworks.

> AUDIT 2026-09-21: README rewritten after the timings were re-measured (old numbers and figures are kept in
> `SmoQ_main/versioning_story/2026-09-21_stale_outputs_before_regeneration/`). The previous SmoQ timings were ~10–15 % too
> low because the compiler removed the ⟨X⟩, ⟨Y⟩, ⟨Z⟩, ⟨ZZ⟩ loops whose results were discarded; `bench_smoq*.jl` now
> accumulate every observable into a printed checksum. Claims not supported by the code or the new data were removed.

## What is benchmarked

Each framework performs the same physics task:
1. **State preparation**: a deterministic 4-layer brickwork circuit applied to |00…0⟩;
2. **Observables**: exact ⟨X⟩, ⟨Y⟩, ⟨Z⟩ on every qubit and ⟨XX⟩, ⟨YY⟩, ⟨ZZ⟩ on every nearest-neighbour pair
   (QiliSDK: state preparation only, see below).

Expectation values are exact functions of the statevector; no sampling is involved.

### Circuit structure (per layer, 4 layers)

| Step | Operation |
|------|-----------|
| 1 | H on even qubits (1-indexed) |
| 2 | Ry(θ) on all qubits |
| 3 | CNOT on odd bonds |
| 4 | S on odd qubits |
| 5 | Rx(θ) on all qubits |
| 6 | CZ on even bonds |

The rotation angles are fixed and identical in all scripts.

## How the timing is done (read before comparing numbers)

- **One timed run per N**, no repetitions, wall clock (`time_ns` in Julia, `time.perf_counter` in Python). Expect
  run-to-run noise of order 10 % (e.g. SmoQ F64 N = 24: 11.05 s in the previous run, 12.32 s now).
- **What is inside the timer**:
  - SmoQ: circuit simulation + all observables. A JIT warm-up at N = 2 is done before timing.
  - Qiskit, Cirq: circuit construction + simulation + observables; no separate warm-up (the N = 2 point includes
    first-call overhead).
  - PennyLane Lightning: three separate QNodes (state, single-qubit expvals, nearest-neighbour expvals), so the circuit
    is **simulated three times** per N, against once for the other frameworks.
  - QiliSDK (QiliSim): circuit + simulation only; its digital API used here provides sampling, not exact expectation
    values, so it does **no observable work**. It is run for N ≤ 20 only (the script's `N_VALUES`).
- **Threads**: the SmoQ scripts are single-threaded (Julia started without `JULIA_NUM_THREADS`, 1 thread).
  The Python backends use their own default threading (Qiskit Aer / Lightning / NumPy may use several cores);
  no thread count was set.

## Results (measured 2026-09-21 23:56 – 2026-09-22 00:01)

Machine: laptop, 11th Gen Intel Core i7-11800H @ 2.30 GHz (8 cores / 16 hardware threads), 62 GB RAM, Linux.
Software: Julia 1.12.5 (1 thread); Python 3.13.5 (anaconda) with qiskit 2.1.2, cirq 1.6.1, qilisdk 0.1.8;
PennyLane 0.44.0 (Lightning) in `workshop/.venv` (Python 3.12.1).
System load: load average 1.2–1.5 during the SmoQ runs (another 2-thread job was running); up to ~14 during the
Python runs, mostly from the Python backends' own threads.

Times in seconds (`timing_<framework>.txt`, `timing_all.csv`):

```
  N    │  SmoQ F64  │  SmoQ AVX  │    Qiskit  │      Cirq  │  PennyLane │   QiliSDK
  ─────┼────────────┼────────────┼────────────┼────────────┼────────────┼───────────
   2   │   0.000005 │   0.000005 │   0.002137 │   0.005176 │   0.040646 │   0.015820
   4   │   0.000013 │   0.000009 │   0.003317 │   0.006972 │   0.080138 │   0.009024
   8   │   0.000047 │   0.000055 │   0.006724 │   0.014115 │   0.154332 │   0.014727
  12   │   0.000947 │   0.000987 │   0.013055 │   0.026506 │   0.234414 │   0.046291
  16   │   0.021195 │   0.017772 │   0.235826 │   0.449977 │   0.313080 │   2.255397
  20   │   0.479296 │   0.345347 │   3.465907 │   4.722471 │   1.067805 │  23.629972
  22   │   2.763835 │   1.730058 │  17.385102 │  17.633141 │   6.520965 │    not run
  24   │  12.323439 │   7.953494 │  67.607724 │  65.802200 │  30.036601 │    not run
```

Ratio (framework time / SmoQ F64 time), from the same data:

| N | SmoQ AVX | Qiskit | Cirq | PennyLane |
|---|---|---|---|---|
| 12 | 1.0 | 13.8 | 28.0 | 248 |
| 16 | 0.8 | 11.1 | 21.2 | 14.8 |
| 20 | 0.7 | 7.2 | 9.9 | 2.2 |
| 24 | 0.6 | 5.5 | 5.3 | 2.4 |

So at N = 20–24 SmoQ F64 is ~5–10× faster than Qiskit and Cirq and ~2.2–2.4× faster than PennyLane Lightning
(which simulates the circuit three times, see above); the Float32 AVX variant is a further ~1.4–1.6× faster than F64.
At small N the Python frameworks are dominated by per-call overhead (milliseconds), so the ratios there
(10²–10³) measure overhead, not simulation speed.

## Relation to the random-circuit-sampling benchmark

`../benchmark_random_circuit_sampling/` times a different workload (1000 random gates, then sampling); see its README.
The two sets of numbers are not directly comparable.

## Quick start

```bash
julia bench_smoq.jl
julia bench_smoq_avx.jl
python3 bench_qiskit.py
python3 bench_cirq.py
python3 bench_pennylane.py
python3 bench_qilisdk.py
julia plot_timing.jl     # prints the table, writes timing_all.csv and fig_observables_calculation_evaluation_vs_time.png
julia plot_speedup.jl    # reads timing_all.csv, writes fig_observables_calculation_speedup.png
```

## Scripts

| Script | Framework | Observable method |
|--------|-----------|-------------------|
| `bench_smoq.jl` | SmoQ.jl (ComplexF64) | bitwise matrix-free |
| `bench_smoq_avx.jl` | SmoQ.jl (Float32 Re/Im, SIMD) | bitwise matrix-free |
| `bench_qiskit.py` | Qiskit | `SparsePauliOp` + `Statevector.expectation_value()` |
| `bench_cirq.py` | Cirq | `PauliString.expectation_from_state_vector()` |
| `bench_pennylane.py` | PennyLane Lightning | `qml.expval(PauliX/Y/Z)` (3 QNodes) |
| `bench_qilisdk.py` | QiliSDK (QiliSim) | none (state preparation only) |
| `plot_timing.jl` | — | table, `timing_all.csv`, time-vs-N figure (QiliSDK is not in the CSV/figure) |
| `plot_speedup.jl` | — | speedup figure from `timing_all.csv` |

## Output

- `timing_<framework>.txt`: per-framework timing data
- `timing_all.csv`: SmoQ F64, SmoQ AVX, Qiskit, Cirq, PennyLane
- `fig_observables_calculation_evaluation_vs_time.png`: execution time vs N (log scale)
- `fig_observables_calculation_speedup.png`: speedup of SmoQ F64 over the other frameworks
- `timing_comparison.png`: an older duplicate of the time-vs-N figure (not written by any script); refreshed with the
  current figure on 2026-09-22.

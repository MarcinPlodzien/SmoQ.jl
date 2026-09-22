<p align="center">
  <img src="assets/smoq_logo.jpg" alt="SmoQ.jl logo" width="300">
</p>

<p align="center">
  <h1 align="center">SmoQ.jl</h1>
  <p align="center"><strong>Matrix-Free Quantum Simulator in Julia</strong></p>
</p>

---

**SmoQ.jl** is a Julia library for simulating **pure states and mixed states** of qubits without constructing explicit operator matrices on its fast paths. It handles both closed and open quantum systems using bitwise operations on state amplitudes.

> **Educational Purpose**
> This library is designed primarily for **educational and research purposes**: it is meant for learning how to build a quantum simulator from scratch, and for running numerical experiments in quantum information science. The guide below is written for self-learners: every topic comes with a short piece of code that runs as it is, and the printed output shown under it is what the code prints.

We provide a set of **numerical experiments** (ready-to-run demo scripts in [`scripts_quantum_information/`](scripts_quantum_information/), [`scripts_quantum_simulations/`](scripts_quantum_simulations/) and [`scripts_variational_quantum_circuits/`](scripts_variational_quantum_circuits/)) spanning:

| Category | Topics |
|----------|--------|
| **Quantum Information Protocols** | Teleportation, entanglement swapping, Bell states, CHSH inequality |
| **Many-Body Quantum Dynamics** | Spin chain evolution, Heisenberg/XXZ/TFIM models, OAT squeezing |
| **Open Quantum Systems** | Lindbladian dynamics, DM vs MCWF, noise channels (depolarizing, dephasing, amplitude damping, bit/phase flip) |
| **Variational Quantum Circuits** | VQE, quantum autoencoders, parametrized gates, optimizer comparisons (SPSA, Adam, Enzyme gradients) |
| **Quantum Metrology** | Quantum Fisher information, spin squeezing, standard quantum limit vs Heisenberg limit |
| **Classical Shadows** | Randomized measurements, observable estimation, state reconstruction |
| **Stabilizer Rényi Entropy** | Magic quantification, brute-force and Fast Walsh-Hadamard Transform (FWHT) algorithms |

Main capabilities:

- Hamiltonian time evolution (Trotter, Chebyshev, exact)
- Parametrized quantum circuits with noise
- Density matrix and Monte Carlo Wave Function (MCWF) representations
- Noise channels (depolarizing, dephasing, amplitude damping, bit flip, phase flip)
- Quantum Fisher information and spin squeezing
- Variational optimization (VQE, quantum autoencoders)

> **SmoQ** — from Polish *"Smok"* (pronounced "smock"), meaning *dragon*. In Polish legend, the [Dragon of Wawel Hill](https://en.wikipedia.org/wiki/Wawel_Dragon) (*Smok Wawelski*) made its home under Wawel Castle.

Author: Marcin Płodzień (Institute of Theoretical Physics, Jagiellonian University).
License: MIT (see [LICENSE](LICENSE)). How to cite: [CITATION.cff](CITATION.cff).

---

## Contents

- [Installation](#installation) · [Quickstart](#quickstart) · [Tests](#tests) · [Conventions](#conventions)
- [Matrix-free bitwise architecture](#matrix-free-bitwise-architecture) · [Features](#features) · [Library architecture](#library-architecture)
- **User Guide**: [1. Pure states](#1-pure-state-simulation-closed-systems) · [2. Time evolution](#2-analog-quantum-simulation-time-evolution) · [3. Open systems](#3-open-quantum-systems-dissipative-dynamics) · [4. Digital circuits](#4-digital-quantum-circuits-pure-and-noisy) · [5. Quantum information and metrology](#5-quantum-information--metrology) · [6. Protocols](#6-quantum-information-protocols) · [7. VQE](#7-variational-quantum-eigensolver-vqe) · [8. Autoencoder](#8-quantum-autoencoder-qae)
- [Demo scripts](#demo-scripts) · [Bit convention](#bit-convention) · [Benchmarks](#benchmarks) · [Previous version](#previous-version) · [License](#license) · [Citation](#citation)

---

## Installation

SmoQ.jl is a folder of Julia files, not a registered package: you download it and run the scripts inside it. It requires Julia ≥ 1.10.

```bash
git clone https://github.com/MarcinPlodzien/SmoQ.jl
cd SmoQ.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'    # one time: installs the dependencies listed in Project.toml
```

(Or download the ZIP from the GitHub page and unpack it.) `--project=.` tells Julia to use the environment of this folder, so always start Julia from the SmoQ.jl folder with that flag.

### How the library is loaded

The library lives in [`utils/cpu/`](utils/cpu/): one file per topic, and every file is a Julia module (`CPUQuantumChannelGates`, `CPUClassicalShadows`, ...). There are two ways to load it.

**In your own session or script: the whole library in one line.** The file [`smoq.jl`](smoq.jl) loads every module and collects them in a module called `SmoQ`:

```julia
include("smoq.jl")      # path relative to where Julia was started; use the full path from elsewhere
using .SmoQ
```

After that all functions of the guide below are available. Names that two modules export with different meanings (`get_stabilizer_renyi_entropy`, `reset`) are not merged; call them with their module, e.g. `SmoQ.CPUStabilizerRenyiEntropyFastWalshHadamardTransform.get_stabilizer_renyi_entropy` (see `SmoQ.AMBIGUOUS_NAMES`).

**In the demo scripts: only the files a script needs.** Each demo includes the library files it uses by hand, so you can see exactly where every function comes from:

```julia
include("../utils/cpu/cpuQuantumChannelGates.jl")
using .CPUQuantumChannelGates
```

### Dependencies

All dependencies are listed in [`Project.toml`](Project.toml) and installed by `Pkg.instantiate()`. The library itself needs only **LinearAlgebra**, **SparseArrays**, **Random**, **Printf**, **Statistics**, **ProgressMeter** and **SpecialFunctions** (Bessel functions for the Chebyshev propagator). The rest is used by the demos: **Plots**, **CairoMakie**, **LaTeXStrings** (figures), **CSV**, **DataFrames**, **JLD2** (data files), **Enzyme** (automatic differentiation), **Optimisers**, **Optim**, **BlackBoxOptim** (optimizers).

---

## Quickstart

Create a GHZ state, check its correlations, add noise, and compute the quantum Fisher information:

```julia
include("smoq.jl"); using .SmoQ

# 1. Prepare the 6-qubit GHZ state (|000000⟩ + |111111⟩)/√2
N = 6
ψ = make_ket("|0>", N)                   # |000000⟩
apply_hadamard_psi!(ψ, 1, N)             # H on qubit 1
for k in 2:N
    apply_cnot_psi!(ψ, 1, k, N)          # CNOT cascade: control 1, target k
end

# 2. Verify the GHZ correlations
println("⟨Z₁Z₂⟩ = ", round(expect_corr(ψ, 1, 2, N, :zz), digits=10))

# 3. Quantum Fisher information for U(θ) = exp(-iθJ_z), J_z = ½ Σᵢ Zᵢ
println("F_Q/N² (pure GHZ)        = ", round(get_qfi(ψ, N, collect(1:N), :z) / N^2, digits=4))

# 4. Depolarizing noise (p = 0.05 on every qubit) on the density matrix
ρ = ψ * ψ'
apply_channel_depolarizing!(ρ, 0.05, collect(1:N), N)
println("F_Q/N² (depolarized GHZ) = ", round(get_qfi(ρ, N, collect(1:N), :z) / N^2, digits=4))
```

```text
⟨Z₁Z₂⟩ = 1.0
F_Q/N² (pure GHZ)        = 1.0
F_Q/N² (depolarized GHZ) = 0.5355
```

F_Q/N² = 1 is the Heisenberg limit (see [QFI](#quantum-fisher-information-qfi) for the normalisation F_Q = Var(G) = 4 Var(J)).

### Running Demo Scripts

From the SmoQ.jl folder:

```bash
# run any demo, with multithreading:
julia --threads=auto --project=. scripts_quantum_information/demo_quantum_info_protocols.jl

# or with a fixed number of threads:
julia --threads=8 --project=. scripts_quantum_simulations/demo_one_axis_twisting.jl
```

Each demo writes its figures and data into a folder next to the script, named after it (e.g. `scripts_quantum_simulations/demo_one_axis_twisting/`); the results of the author's runs are included there. On a machine without a display set `GKSwstype=100` for headless plotting. Some demos use large sizes by default (large N, many trajectories); the parameters are set at the top of each script. See [Demo scripts](#demo-scripts) for the full list.

---

## Tests

```bash
julia --project=. tests/test_matrix_free_core.jl
julia --project=. tests/test_physics_algorithms.jl
```

The two suites check every routine of the library against independent dense `kron` references (178 + 150 checks: gates, observables, channels, time evolution, QFI, classical shadows, Lindblad dynamics, VQC tools). Each prints one line per check and a final PASS/FAIL summary.

## Conventions

[CONVENTIONS.md](CONVENTIONS.md) collects qubit ordering (little-endian), Pauli/spin normalisation, QFI normalisation, Kraus and Lindblad conventions. Read it before comparing numbers with another code.

---

## Matrix-Free Bitwise Architecture

**On its fast paths SmoQ never constructs operator matrices.** Gates, Kraus channels, observables and correlators are computed directly on state amplitudes using bitwise index manipulation. Memory is O(2^N) for state vectors and MCWF trajectories and O(4^N) for density matrices.

```
Gate on qubit k:    Flip bit k in index, mix corresponding amplitude pairs
Observable ⟨Z⟩:     Sum |ψᵢ|² weighted by sign(bit_k(i))
Correlator ⟨XX⟩:    Process amplitude quartets via XOR bit patterns

Memory (ComplexF64 = 16 bytes per amplitude):
                    O(2^N) for pure states     → N=26: 1 GiB,  N=28: 4 GiB
                    O(4^N) for density matrices → N=13: 1 GiB
                    O(2^N) for MCWF trajectories (open systems at pure-state memory cost)
```

These are memory requirements of one state; run times depend on the machine and are not quoted here (see [Benchmarks](#benchmarks)).

**Key design choices:**
- **No matrix allocation**: gates act in place on amplitude pairs identified by bit flips
- **Bitwise XOR patterns**: qubit indexing for multi-qubit gates and correlators
- **Multithreading** (`Threads.@threads`) in selected kernels: the Chebyshev H|ψ⟩, the stabilizer Rényi entropy, local-Clifford shadow reconstruction and batched MCWF trajectories. Start Julia with `--threads=auto` to use it.

Where a dense or sparse matrix *is* built, the function says so: the exact propagator (`precompute_exact_propagator_cpu`, dense `exp(-iHt)`), `construct_sparse_hamiltonian` (sparse H for exact diagonalisation and reference checks), `random_unitary(n)` (a dense Haar unitary on n qubits) and global-Clifford shadows (dense N-qubit Clifford matrices, small N only).

### Monte Carlo Wave Function for Open Systems

For dissipative dynamics, SmoQ supports two complementary approaches:

1. **Density Matrix (DM)**: Evolve the full ρ matrix — deterministic, O(4^N) memory
2. **Monte Carlo Wave Function (MCWF)**: Evolve pure-state trajectories with stochastic quantum jumps — O(2^N) memory per trajectory

MCWF allows simulation of **open quantum systems at the same memory cost per trajectory as closed systems**, making it possible to study dissipation and decoherence in larger systems. The price is statistical: averages over M trajectories carry an error ∝ 1/√M.

---

## Features

Simulator for digital and analog quantum computing written in Julia with a matrix-free implementation of operators, observables and gates. Supports open and closed quantum systems, unitary and Lindbladian dynamics, and noisy quantum circuits. Open systems can be simulated via density matrices or Monte Carlo wave function (MCWF) trajectories. Focus on quantum information, quantum metrology, and quantum simulation. See the `scripts_*` folders for complete demos.

<p align="center">
  <img src="assets/smoq_desk.jpg" alt="SmoQ.jl" width="600">
</p>

### State Representations
- **Pure states** |ψ⟩ ∈ ℂ^(2^N) — state vector
- **Mixed states** ρ ∈ ℂ^(2^N × 2^N) — density matrix
- **Stochastic trajectories** — MCWF for mixed states without storing ρ

### Quantum Operations (All Matrix-Free)
| Category | Operations |
|----------|------------|
| **Single-qubit gates** | Rx, Ry, Rz, H, X, Y, Z, S, S†, T, T† |
| **Two-qubit gates** | CZ, CNOT, CRy, Rxx, Ryy, Rzz, arbitrary 4×4 unitaries |
| **Three-qubit gates** | CCZ, Toffoli (state vectors) |
| **Observables** | ⟨X⟩, ⟨Y⟩, ⟨Z⟩, ⟨XX⟩, ⟨YY⟩, ⟨ZZ⟩, arbitrary Pauli strings, collective spin moments |
| **Noise channels** | Depolarizing, dephasing, amplitude damping, bit flip, phase flip |
| **Measurements** | Projective (X, Y, Z basis), sampling without collapse, reset, state collapse |

### Time Evolution (Analog Simulation)
- **Trotter decomposition** — first-order product of precomputed local gates, applied matrix-free
- **Chebyshev polynomials** — expansion of exp(-iHt) with matrix-free H|ψ⟩, truncated at a tolerance (no Trotter error)
- **Exact propagation** — dense exp(-iHt) for small systems (reference dynamics)

### Variational Quantum Circuits (Digital Simulation)
- **Ansätze** — hardware-efficient, strongly-entangling, custom operation lists
- **Optimizers** — SPSA (gradient-free), Adam, gradient descent; L-BFGS and others through Optim.jl
- **Gradients** — parameter-shift rule, SPSA estimates, finite differences, and reverse-mode automatic differentiation with Enzyme.jl
- **Noisy circuits** — add decoherence to any circuit via DM or MCWF
- **Applications** — VQE, quantum autoencoders

### Quantum Information & Metrology
- **Quantum Fisher Information (QFI)** — variance formula for pure states, symmetric logarithmic derivative (SLD) for mixed states and subsystems
- **Spin squeezing** — Wineland parameter ξ²
- **State characterization** — purity, von Neumann entropy, entanglement entropy (Schmidt decomposition), negativity, pure-state fidelity
- **Partial trace** — reduced density matrices for any subset of qubits
- **Many-body Bell correlators** — Q_bell, Q_ent with optimisation over local measurement bases
- **Stabilizer Rényi entropy** — brute force and fast Walsh–Hadamard transform

### Classical Shadows (Quantum State Tomography)
Randomized measurement protocol (Huang, Kueng, Preskill, Nature Physics 16, 1050 (2020)) for estimating properties of a quantum state:
- **Shadow collection** — random Pauli, local-Clifford or global-Clifford measurements with classical post-processing
- **Density matrix reconstruction** — tomographic reconstruction from shadow snapshots (the estimate ρ* is unbiased but not positive semidefinite)
- **Observable estimation** — ⟨X⟩, ⟨Y⟩, ⟨Z⟩, two- and three-body correlators, arbitrary Pauli strings, purity, fidelity
- **Mixed state support** — works with both pure and noisy states
- **Sample complexity** — a k-local Pauli observable needs M ~ 3^k/ε² Pauli snapshots for accuracy ε; many observables can be estimated from the same snapshots (the number needed grows only logarithmically with the number of observables)

---

## Library Architecture

```
SmoQ.jl/
├── smoq.jl                               # loads the whole library: include("smoq.jl"); using .SmoQ
├── utils/
│   ├── cpu/                              # core simulation modules (32 files)
│   └── helpers/                          # data, plotting, task-evaluation helpers
├── scripts_quantum_information/          # Bell states, shadows, metrology, entropy
├── scripts_quantum_simulations/          # time evolution, Lindbladian, channels
├── scripts_variational_quantum_circuits/ # VQE, autoencoders, optimizers
├── tests/                                # regression suites against dense references
├── SmoQ.jl_benchmarks/                   # benchmark scripts and figures
├── assets/                               # logo, images
├── CONVENTIONS.md
└── Project.toml, Manifest.toml           # dependencies
```

### Core Modules (`utils/cpu/`)

| Category | Files (module) | Description |
|----------|-------------------|-------------|
| **State Preparation** | `cpuQuantumStatePreparation.jl` | Product states from strings, GHZ, W, Bell, tensor products, resets |
| **Gates & Observables** | `cpuQuantumChannelGates.jl`, `cpuQuantumStateObservables.jl` | Single/two/three-qubit gates, Pauli expectations and strings, collective spin |
| **Measurements** | `cpuQuantumStateMeasurements.jl`, `cpuQuantumStatePartialTrace.jl`, `cpuQuantumStateTomography.jl` | Projective measurements, resets, partial trace, ρ from MCWF trajectories |
| **Noise Channels** | `cpuQuantumChannelKrausOperators.jl` (`CPUQuantumChannelKraus`) | Depolarizing, dephasing, amplitude damping, bit/phase flip |
| **Unitary Evolution** | `cpuQuantumChannelUnitaryEvolution{Trotter,Chebyshev,Exact}.jl` | Three integrators for Hamiltonian dynamics |
| **Lindbladian** | `cpuQuantumChannelLindbladianEvolution{,DensityMatrix,MonteCarloWaveFunction}.jl` | Open-system dynamics: density matrix or trajectories |
| **Hamiltonians** | `cpuHamiltonianBuilder.jl`, `cpuQuantumStateLanczos.jl` | Heisenberg, XXZ, TFIM, XX couplings on chains and ladders; ground states |
| **Random circuits** | `cpuQuantumChannelRandomUnitaries.jl` | Haar-random unitaries, arbitrary 1- and 2-qubit gates, brick-wall circuits |
| **VQC** | `cpuVariationalQuantumCircuit{Builder,Executor,CostFunctions,Gradients,Optimizers}.jl` | Parametrized circuits, SPSA, Adam, parameter shift |
| **Metrology** | `cpuQuantumFisherInformation.jl`, `cpuQuantumStateCharacteristic.jl` | QFI, purity, entropies, negativity |
| **Shadows** | `cpuClassicalShadows.jl` | Pauli / local-Clifford / global-Clifford shadows, observable estimation |
| **Bell Correlators** | `cpuQuantumStateManyBodyBellCorrelator.jl` | Q_ent, Q_bell entanglement witnesses |
| **Magic** | `cpuStabilizerRenyiEntropy{BruteForce,FastWalshHadamardTransform}.jl` | Stabilizer Rényi entropy |
| **Autodiff** | `cpuVQCEnzymeWrapper.jl` | Enzyme-compatible circuit representation (needs `using Enzyme`) |
| **Reservoir computing** | `cpuQRCstep.jl`, `cpuQRCSimulation{DensityMatrix,MonteCarloWaveFunction}.jl` | Quantum reservoir computing steps and drivers |

---

# User Guide

Every code block below is self-contained: paste it into a Julia session started in the SmoQ.jl folder with `julia --project=.`. The `text` block under a code block is the output it prints. Where random numbers are involved the block fixes a seed, so you should see the same numbers (up to the last digit on a different platform).

## 1. Pure State Simulation (Closed Systems)

### State Preparation

```julia
include("smoq.jl"); using .SmoQ

N = 4  # qubits

# Computational basis and product states (character k of the string describes qubit k)
ψ0   = make_ket("|0>", N)          # |0000⟩
ψp   = make_ket("|+>", N)          # |++++⟩ = (|0⟩+|1⟩)^⊗N / 2^(N/2)
ψmix = make_ket("|01+-0>")         # per-qubit specification: 5 qubits

# Entangled states
ψ_ghz  = make_ghz(N)               # (|0000⟩ + |1111⟩)/√2
ψ_w    = make_w(N)                 # W state: one excitation shared by all qubits
ψ_bell = make_bell(:phi_plus)      # Bell pair (|00⟩ + |11⟩)/√2

# 1D cluster state: |+⟩^⊗N followed by CZ on every nearest-neighbour bond
ψ_cluster = make_ket("|+>", N)
for k in 1:N-1
    apply_cz_psi!(ψ_cluster, k, k + 1, N)
end

println("qubits in ψmix       : ", Int(log2(length(ψmix))))
println("⟨Z₁⟩ of the W state  : ", expect_local(ψ_w, 1, N, :z))            # 1 - 2/N
println("⟨X₁Z₂⟩ of the cluster: ", round(get_expectation_pauli_string(ψ_cluster, [:X, :Z], [1, 2], N), digits=10))  # a stabilizer
```

```text
qubits in ψmix       : 5
⟨Z₁⟩ of the W state  : 0.5
⟨X₁Z₂⟩ of the cluster: 1.0
```

### Matrix-Free Gate Application

All gates operate **in place** on the state vector without constructing matrices. Rotations follow R_P(θ) = exp(-iθP/2).

```julia
include("smoq.jl"); using .SmoQ
using Printf

N = 3
θ = 0.7
ψ = make_ket("|0>", N)

# Single-qubit rotations (no Ry matrix is constructed)
apply_ry_psi!(ψ, 1, θ, N)          # Ry(θ) on qubit 1
apply_rx_psi!(ψ, 2, θ, N)
apply_rz_psi!(ψ, 2, θ, N)

# Clifford gates
apply_hadamard_psi!(ψ, 3, N)       # |0⟩ → |+⟩
apply_s_psi!(ψ, 3, N)              # |+⟩ → |+i⟩
apply_pauli_x_psi!(ψ, 2, N)
apply_pauli_z_psi!(ψ, 2, N)

# Two-qubit entangling gates (no 4×4 or 2^N×2^N matrices)
apply_cnot_psi!(ψ, 1, 2, N)        # control 1, target 2
apply_cz_psi!(ψ, 2, 3, N)
apply_rzz_psi!(ψ, 1, 3, 0.3, N)    # Rzz(θ) = exp(-iθ Z⊗Z/2)

@printf("norm = %.12f\n", sum(abs2, ψ))
@printf("⟨Z₁⟩ = %.6f   (cos θ = %.6f: nothing after Ry acts on Z₁)\n", expect_local(ψ, 1, N, :z), cos(θ))
```

```text
norm = 1.000000000000
⟨Z₁⟩ = 0.764842   (cos θ = 0.764842: nothing after Ry acts on Z₁)
```

### Bitwise Observable Computation

Expectation values are computed directly from amplitudes — no operator matrices. They are expectation values of **Pauli** operators (eigenvalues ±1), not of spin-½ operators.

```julia
include("smoq.jl"); using .SmoQ
using Printf

N = 3
ψ = make_ket("|+0->")                    # qubit 1 in |+⟩, qubit 2 in |0⟩, qubit 3 in |−⟩

# Single-qubit observables
@printf("⟨X₁⟩ = %+.3f   ⟨Y₁⟩ = %+.3f   ⟨Z₂⟩ = %+.3f   ⟨X₃⟩ = %+.3f\n",
        expect_local(ψ, 1, N, :x), expect_local(ψ, 1, N, :y),
        expect_local(ψ, 2, N, :z), expect_local(ψ, 3, N, :x))

# Two-body correlators
ψ = make_ghz(N)
@printf("GHZ: ⟨Z₁Z₂⟩ = %+.3f   ⟨X₁X₂⟩ = %+.3f   ⟨Y₁Y₂⟩ = %+.3f\n",
        expect_corr(ψ, 1, 2, N, :zz), expect_corr(ψ, 1, 2, N, :xx), expect_corr(ψ, 1, 2, N, :yy))

# Arbitrary Pauli strings (operators, then the qubits they act on)
@printf("GHZ: ⟨X₁X₂X₃⟩ = %+.3f   ⟨X₁Y₂Y₃⟩ = %+.3f\n",
        get_expectation_pauli_string(ψ, [:X, :X, :X], [1, 2, 3], N),
        get_expectation_pauli_string(ψ, [:X, :Y, :Y], [1, 2, 3], N))

# The same functions accept a density matrix
ρ = ψ * ψ'
@printf("from ρ: ⟨Z₁Z₃⟩ = %+.3f\n", expect_corr(ρ, 1, 3, N, :zz))
```

```text
⟨X₁⟩ = +1.000   ⟨Y₁⟩ = +0.000   ⟨Z₂⟩ = +1.000   ⟨X₃⟩ = -1.000
GHZ: ⟨Z₁Z₂⟩ = +1.000   ⟨X₁X₂⟩ = +0.000   ⟨Y₁Y₂⟩ = +0.000
GHZ: ⟨X₁X₂X₃⟩ = +1.000   ⟨X₁Y₂Y₃⟩ = -1.000
from ρ: ⟨Z₁Z₃⟩ = +1.000
```

---

## 2. Analog Quantum Simulation (Time Evolution)

For Hamiltonian evolution |ψ(t)⟩ = exp(-iHt)|ψ(0)⟩. Hamiltonians are written in **Pauli units** (no factors ½):

H = Σ_bonds (Jxx XX + Jyy YY + Jzz ZZ) + Σ_sites (hx X + hy Y + hz Z).

### Trotter Decomposition (Matrix-Free)

```julia
include("smoq.jl"); using .SmoQ
using LinearAlgebra, Printf

N = 6
# Heisenberg chain with a transverse field: H = Σᵢ (XᵢXᵢ₊₁ + YᵢYᵢ₊₁ + ZᵢZᵢ₊₁) + 0.5 Σᵢ Xᵢ
H_params = build_hamiltonian_parameters(N, 1;          # Nx = N sites, Ny = 1 row (a chain)
    J_x_direction = (1.0, 1.0, 1.0),                   # (Jxx, Jyy, Jzz) on the chain bonds
    J_y_direction = (0.0, 0.0, 0.0),                   # couplings between rows (none here)
    h_field       = (0.5, 0.0, 0.0))                   # (hx, hy, hz) on every site

dt, n_steps = 0.01, 100                                 # evolve to t = 1
gates = precompute_trotter_gates_bitwise_cpu(H_params, dt)   # exp(-i h_local dt) for each bond and site

ψ0 = make_ket("|010101>")                              # Néel state
ψ  = copy(ψ0)
evolve_trotter_psi_cpu!(ψ, gates, N, n_steps)          # n_steps first-order Trotter steps — no exp(-iHt) matrix

# Check against the dense propagator (possible only for small N)
H = Matrix(construct_sparse_hamiltonian(H_params))
ψ_exact = exp(-im * H * (dt * n_steps)) * ψ0
@printf("gates per step          = %d\n", length(gates))
@printf("1 - |⟨ψ_exact|ψ_Trotter⟩|² = %.2e\n", 1 - abs2(dot(ψ_exact, ψ)))
```

```text
gates per step          = 11
1 - |⟨ψ_exact|ψ_Trotter⟩|² = 1.78e-03
```

The error of a first-order Trotter step is O(dt²) per step, hence O(dt) in the state at a fixed final time: halving `dt` to 0.005 reduces the infidelity about four times (4.47e-04 in the same setting).

### Chebyshev Expansion

For evolution without Trotter error, exp(-iHt) is expanded in Chebyshev polynomials of the rescaled Hamiltonian; H|ψ⟩ is applied matrix-free and the series is truncated when the Bessel-function coefficients fall below a tolerance:

```julia
include("smoq.jl"); using .SmoQ
using LinearAlgebra, Printf

N = 6
H_params = build_hamiltonian_parameters(N, 1, :heisenberg; J=1.0, h=0.5)   # same H as above
ψ0 = make_ket("|010101>")
t  = 1.0

ψ_cheb, n_terms, a, b = chebyshev_evolve_psi(ψ0, H_params, t)   # (state, number of terms, rescaling a, b)

H = Matrix(construct_sparse_hamiltonian(H_params))
ψ_exact = exp(-im * H * t) * ψ0
@printf("Chebyshev terms used = %d\n", n_terms)
@printf("‖ψ_cheb - ψ_exact‖  = %.1e\n", norm(ψ_cheb - ψ_exact))
```

```text
Chebyshev terms used = 30
‖ψ_cheb - ψ_exact‖  = 2.0e-13
```

### Built-in Hamiltonians

Several test Hamiltonians are implemented for 1D chains and ladder/grid geometries (Nx sites per row, Ny rows):

```julia
include("smoq.jl"); using .SmoQ
using Printf

# Pre-defined coupling types (Pauli units):
# :heisenberg   - Jxx = Jyy = Jzz = J, field hx = h
# :TFIM_ZZ_X    - transverse-field Ising: Jzz = J, hx = h
# :XX_X         - XX model: Jxx = Jyy = J, hx = h
# :XXX_0        - Heisenberg without field

H_ladder = build_hamiltonian_parameters(4, 2, :heisenberg; J=1.0, h=0.5)  # 4×2 ladder, 8 qubits
H_chain  = build_hamiltonian_parameters(8, 1, :TFIM_ZZ_X; J=1.0, h=1.0)   # 8-site chain

@printf("ladder: N = %d, %d bonds along x, %d bonds along y\n",
        H_ladder.N, length(H_ladder.x_bonds), length(H_ladder.y_bonds))

# Ground state of the chain by exact diagonalisation of the sparse H
using LinearAlgebra
E0 = eigmin(Hermitian(Matrix(construct_sparse_hamiltonian(H_chain))))
@printf("TFIM chain (J = h = 1, N = 8): E₀ = %.6f\n", E0)
```

```text
ladder: N = 8, 6 bonds along x, 4 bonds along y
TFIM chain (J = h = 1, N = 8): E₀ = -9.837951
```

The sign convention is explicit: with H = +J Σ ZZ, **J > 0 is antiferromagnetic and J < 0 is ferromagnetic**.

### One-Axis Twisting and Spin Squeezing

The one-axis-twisting (OAT) Hamiltonian H = χ Σ_{i<j} ZᵢZⱼ = 2χ J_z² − χN/2 (with J_z = ½ Σ Zᵢ) consists of commuting ZZ terms, so exp(-iHt) is a product of Rzz gates with no Trotter error. Starting from the coherent spin state |+⟩^⊗N it first squeezes the spin and at χt = π/4 produces a GHZ-like cat state:

```julia
include("smoq.jl"); using .SmoQ
using Printf

N = 8
function oat_state(N, χt)
    ψ = make_ket("|+>", N)                   # coherent spin state along +x
    for i in 1:N-1, j in i+1:N
        apply_rzz_psi!(ψ, i, j, 2χt, N)      # exp(-iχt ZᵢZⱼ) = Rzz(2χt)
    end
    return ψ
end

for χt in (0.0, 0.05, 0.1, 0.15, π/4)
    ψ = oat_state(N, χt)
    ξ², _, _, _ = spin_squeezing_wineland(ψ, N)      # Wineland parameter, mean spin along x
    dB  = round(10 * log10(ξ²), digits=2) + 0.0       # squeezing in dB (+ 0.0 turns -0.0 into 0.0)
    F_x = get_qfi(ψ, N, collect(1:N), :x)             # QFI for rotations about x
    @printf("χt = %.3f   ξ² = %.4f (%6.2f dB)   F_Q(J_x)/N² = %.4f\n", χt, ξ², dB, F_x / N^2)
end
```

```text
χt = 0.000   ξ² = 1.0000 (  0.00 dB)   F_Q(J_x)/N² = 0.0000
χt = 0.050   ξ² = 0.5281 ( -2.77 dB)   F_Q(J_x)/N² = 0.0179
χt = 0.100   ξ² = 0.3622 ( -4.41 dB)   F_Q(J_x)/N² = 0.0753
χt = 0.150   ξ² = 0.4182 ( -3.79 dB)   F_Q(J_x)/N² = 0.1733
χt = 0.785   ξ² = 1.0000 (  0.00 dB)   F_Q(J_x)/N² = 1.0000
```

ξ² < 1 means squeezing below the standard quantum limit. At χt = π/4 the mean spin vanishes (ξ² is then undefined and the function returns 1) while F_Q = N²: the state is a GHZ state along x. The full study, with the Kitagawa–Ueda and Wineland parameters and the QFI maximised over all rotation axes, is [`scripts_quantum_simulations/demo_one_axis_twisting.jl`](scripts_quantum_simulations/demo_one_axis_twisting.jl).

---

## 3. Open Quantum Systems (Dissipative Dynamics)

### Lindbladian Master Equation

For systems coupled to an environment (ħ = 1):

$$\frac{d\rho}{dt} = -i[H,\rho] + \sum_j \gamma_j \left( L_j \rho L_j^\dagger - \frac{1}{2}\{L_j^\dagger L_j, \rho\} \right)$$

Jump operators are created with `create_jump_operator(type; qubit, γ)`, with `type` one of `:sigma_minus` (σ⁻ = |0⟩⟨1|, decay |1⟩ → |0⟩: population ∝ e^{−γt}, T1 = 1/γ), `:sigma_plus`, `:sigma_z` (pure dephasing: coherences ∝ e^{−2γt}), `:sigma_x`, or `:custom` with a 2×2 `matrix`.

### Approach 1: Density Matrix

Full ρ evolution — deterministic, O(4^N) memory. Each step applies the coherent propagator and a first-order (Euler) dissipator step, so the result approaches the exact Lindblad solution as dt → 0. The density-matrix stepper uses the exact coherent propagator (`integrator=:exact`):

```julia
include("smoq.jl"); using .SmoQ
using Printf

N = 4
H_params = build_hamiltonian_parameters(N, 1, :heisenberg; J=1.0, h=0.5)
jump_ops = [
    create_jump_operator(:sigma_minus; qubit=1, γ=0.2),   # decay of qubit 1
    create_jump_operator(:sigma_z;     qubit=2, γ=0.1),   # dephasing of qubit 2
]
dt, n_steps = 0.01, 200                                     # t = 2
evolver = create_lindbladian_evolver(H_params, dt, jump_ops; integrator=:exact)

ψ0 = make_ket("|1111>")
ρ = ψ0 * ψ0'
for _ in 1:n_steps
    lindbladian_evolve_dm!(ρ, evolver)
end
@printf("⟨Z₁⟩(t=2) = %.4f   Tr ρ = %.6f   purity = %.4f\n",
        expect_local(ρ, 1, N, :z), real(sum(ρ[i, i] for i in 1:2^N)), purity(ρ))
```

```text
⟨Z₁⟩(t=2) = 0.4473   Tr ρ = 1.000000   purity = 0.5470
```

### Approach 2: Monte Carlo Wave Function (Scalable)

Stochastic trajectories with O(2^N) memory per trajectory: each step applies the coherent evolution, the non-Hermitian no-jump damping H_eff = H − (i/2) Σ γ_k L_k†L_k, and a quantum jump with probability γ dt ⟨L†L⟩. The ensemble average recovers the density-matrix result. The coherent part can use Trotter gates, so no 2^N × 2^N matrix is needed:

```julia
include("smoq.jl"); using .SmoQ
using Random, Printf

Random.seed!(1234)
N = 4
H_params = build_hamiltonian_parameters(N, 1, :heisenberg; J=1.0, h=0.5)
jump_ops = [create_jump_operator(:sigma_minus; qubit=1, γ=0.2),
            create_jump_operator(:sigma_z;     qubit=2, γ=0.1)]
dt, n_steps = 0.01, 200
evolver = create_lindbladian_evolver(H_params, dt, jump_ops; integrator=:trotter)

function run_trajectory(ψ0, evolver, n_steps)
    ψ = copy(ψ0)
    for _ in 1:n_steps
        lindbladian_evolve_mcwf!(ψ, evolver)    # one step of a single trajectory, with quantum jumps
    end
    return ψ
end

ψ0 = make_ket("|1111>")
n_traj = 1000
trajectories = [run_trajectory(ψ0, evolver, n_steps) for _ in 1:n_traj]

# Ensemble average recovers the density-matrix physics: ρ ≈ (1/M) Σₘ |ψₘ⟩⟨ψₘ|
ρ_mcwf = reconstruct_density_matrix(trajectories)
Z1 = [expect_local(ψ, 1, N, :z) for ψ in trajectories]
mean_Z1 = sum(Z1) / n_traj
std_err = sqrt((sum(abs2, Z1) / n_traj - mean_Z1^2) / n_traj)   # standard error of the mean
@printf("⟨Z₁⟩(t=2) = %.4f ± %.4f  (MCWF, %d trajectories)\n", mean_Z1, std_err, n_traj)
@printf("Tr ρ_mcwf = %.6f\n", real(sum(ρ_mcwf[i, i] for i in 1:2^N)))
```

```text
⟨Z₁⟩(t=2) = 0.4478 ± 0.0055  (MCWF, 1000 trajectories)
Tr ρ_mcwf = 1.000000
```

The MCWF value agrees with the density-matrix value above within its statistical error, which falls as 1/√M (the two runs also differ by the O(dt) Trotter splitting of the coherent part). Nonlinear quantities such as the purity Tr ρ² converge more slowly: the purity of an average of M trajectories is biased upward at finite M.

### Noise Channels

Apply decoherence via Kraus operators. The same functions act on a density matrix (the exact channel) and on a state vector (one stochastic Kraus branch — the MCWF unravelling). Each single-qubit channel is applied independently to every qubit in the list. What each channel does to one qubit, exactly as implemented:

| Function | Action on a qubit | Kraus operators |
|----------|-------------------|-----------------|
| `apply_channel_dephasing!(state, p, qubits, N)` | ρ₀₁ → √(1−p) ρ₀₁, populations unchanged (phase damping) | K₀ = diag(1, √(1−p)), K₁ = diag(0, √p) |
| `apply_channel_phase_flip!(state, p, qubits, N)` | ρ → (1−p)ρ + p ZρZ, so ρ₀₁ → (1−2p) ρ₀₁ | √(1−p) 1, √p Z |
| `apply_channel_depolarizing!(state, p, qubits, N)` | ρ → (1−p)ρ + (p/3)(XρX + YρY + ZρZ) | √(1−p) 1, √(p/3) X, Y, Z |
| `apply_channel_amplitude_damping!(state, γ, qubits, N)` | ρ₁₁ → (1−γ)ρ₁₁, ρ₀₀ → ρ₀₀ + γρ₁₁, ρ₀₁ → √(1−γ) ρ₀₁ | [1 0; 0 √(1−γ)], [0 √γ; 0 0] |
| `apply_channel_bit_flip!(state, p, qubits, N)` | ρ → (1−p)ρ + p XρX | √(1−p) 1, √p X |

Note the two dephasing conventions: `dephasing` multiplies the coherence by √(1−p), `phase_flip` by 1−2p (they coincide for p_phase_flip = (1 − √(1−p))/2). Check the table on |+⟩⟨+| (ρ₀₁ = ρ₁₁ = 0.5) with p = 0.1:

```julia
include("smoq.jl"); using .SmoQ
using Printf

p = 0.1
channels = ["dephasing"         => apply_channel_dephasing!,
            "phase_flip"        => apply_channel_phase_flip!,
            "depolarizing"      => apply_channel_depolarizing!,
            "amplitude_damping" => apply_channel_amplitude_damping!,
            "bit_flip"          => apply_channel_bit_flip!]

for (name, channel!) in channels
    ρ = make_rho("|+>", 1)              # |+⟩⟨+| on one qubit
    channel!(ρ, p, [1], 1)              # (state, p, qubits, N)
    @printf("%-18s ρ₀₁ = %.4f   ρ₁₁ = %.4f\n", name, real(ρ[1, 2]), real(ρ[2, 2]))
end
```

```text
dephasing          ρ₀₁ = 0.4743   ρ₁₁ = 0.5000
phase_flip         ρ₀₁ = 0.4000   ρ₁₁ = 0.5000
depolarizing       ρ₀₁ = 0.4333   ρ₁₁ = 0.5000
amplitude_damping  ρ₀₁ = 0.4743   ρ₁₁ = 0.4500
bit_flip           ρ₀₁ = 0.5000   ρ₁₁ = 0.5000
```

On a state vector the channel picks one Kraus branch at random; the average over many trajectories reproduces the density-matrix result:

```julia
include("smoq.jl"); using .SmoQ
using Random, Printf

Random.seed!(7)
M = 20_000
ρ_avg = sum(1:M) do _
    ψ = make_ket("|+>", 1)
    apply_channel_dephasing!(ψ, 0.1, [1], 1)   # one stochastic Kraus branch
    ψ * ψ'
end / M
@printf("MCWF average ρ₀₁ = %.4f   (exact √0.9/2 = %.4f)\n", real(ρ_avg[1, 2]), sqrt(0.9) / 2)
```

```text
MCWF average ρ₀₁ = 0.4751   (exact √0.9/2 = 0.4743)
```

### Projective Measurements

Bitwise projective measurements with state collapse. `projective_measurement!` returns the outcomes (0 or 1 per measured qubit) and the collapsed state; an unknown basis is an error.

```julia
include("smoq.jl"); using .SmoQ
using Random

Random.seed!(2026)
N = 5

# Measure a single qubit of a GHZ state in the Z basis (collapses the state)
ψ = make_ghz(N)
outcomes, ψ = projective_measurement!(ψ, [1], :z, N)
println("Z outcome of qubit 1: ", outcomes, "  → ⟨Z₅⟩ afterwards = ", expect_local(ψ, 5, N, :z))

# Measure several qubits in the X or Y basis
ψ = make_ket("|+>", N)
outcomes, ψ = projective_measurement!(ψ, [1, 3, 5], :x, N)
println("X outcomes of |+⟩ qubits: ", outcomes)          # |+⟩ always gives outcome 0
outcomes, ψ = projective_measurement!(ψ, [2, 4], :y, N)
println("Y outcomes: ", outcomes)

# Measure ALL qubits in the Z basis at once (one sample from |ψ|²)
ψ = make_ghz(N)
bitstring, ψ = projective_measurement_all!(ψ, N)
println("all-qubit Z sample of GHZ: ", bitstring)

# Sample without collapsing the state
println("samples of qubits 1,2 of GHZ: ", [sample_state(make_ghz(N), [1, 2], :z, N) for _ in 1:4])

# Reset qubits to given states (other qubits keep their conditional state)
ψ = make_ghz(N)
reset_state!(ψ, [1, 2], [:zero, :plus], N)       # q1 → |0⟩, q2 → |+⟩
println("after reset: ⟨Z₁⟩ = ", round(expect_local(ψ, 1, N, :z), digits=10), ", ⟨X₂⟩ = ", round(expect_local(ψ, 2, N, :x), digits=10))
reset_state!(ψ, :zero, N)                         # reset all qubits to |0⟩
println("after full reset: ψ == |00000⟩ ? ", ψ ≈ make_ket("|0>", N))
```

```text
Z outcome of qubit 1: [1]  → ⟨Z₅⟩ afterwards = -1.0
X outcomes of |+⟩ qubits: [0, 0, 0]
Y outcomes: [0, 0]
all-qubit Z sample of GHZ: [1, 1, 1, 1, 1]
samples of qubits 1,2 of GHZ: [[1, 1], [1, 1], [1, 1], [0, 0]]
after reset: ⟨Z₁⟩ = 1.0, ⟨X₂⟩ = 1.0
after full reset: ψ == |00000⟩ ? true
```

### Random Unitaries and Brick-Wall Circuits

Haar-random unitaries and random circuits. The 4×4 two-qubit gate acts on the basis |q1 q2⟩ = |00⟩, |10⟩, |01⟩, |11⟩ (q1 is the lower bit; see the docstring of `apply_2qubit_gate!`).

```julia
include("smoq.jl"); using .SmoQ
using Random, Printf

Random.seed!(11)
N = 10

# Haar-random unitaries (dense 2^n × 2^n matrices: keep n small)
U_1q = random_unitary(1)   # 2×2
U_2q = random_unitary(2)   # 4×4

ψ = make_ket("|0>", N)
apply_gate!(ψ, U_1q, 3, N)               # arbitrary single-qubit gate (matrix-free)
apply_2qubit_gate!(ψ, U_2q, 1, 2, N)     # arbitrary two-qubit gate (matrix-free)

# One brick-wall layer: gates on (1,2),(3,4),... then on (2,3),(4,5),...
gates_even = [random_unitary(2) for _ in 1:N÷2]
gates_odd  = [random_unitary(2) for _ in 1:(N-1)÷2]
apply_brickwall_layer!(ψ, gates_even, gates_odd, N)

# Full-depth brick-wall circuit: one set of gates per layer
depth = 10
even_gates = [[random_unitary(2) for _ in 1:N÷2]     for _ in 1:depth]
odd_gates  = [[random_unitary(2) for _ in 1:(N-1)÷2] for _ in 1:depth]
apply_brickwall!(ψ, depth, even_gates, odd_gates, N)

# Half-chain entanglement entropy (natural log) vs the Page value for a random state
d = 2^(N ÷ 2)
S = entanglement_entropy_schmidt(ψ, d, d)
@printf("S(half chain) = %.4f   Page value ≈ ln d - 1/2 = %.4f\n", S, log(d) - 0.5)
```

```text
S(half chain) = 2.9279   Page value ≈ ln d - 1/2 = 2.9657
```

`random_brickwall!(ψ, depth, N)` does the same with fresh gates in every layer. Random circuits of this kind are the standard model of information scrambling.

---

## 4. Digital Quantum Circuits (Pure and Noisy)

SmoQ supports simulation of both ideal and noisy quantum circuits. Noise can be incorporated using either exact density matrix evolution or Monte Carlo Wave Function (MCWF) trajectories.

### Supported Noise Models

The following noise channels are available in circuits (`noise(type, qubits; p)`); they are the same Kraus maps as in [Noise Channels](#noise-channels):

| Channel | Physical Process | Effect on State |
|---------|-----------------|----------------|
| **Depolarizing** (`:depolarizing`) | Uniform random Pauli errors | ρ → (1-p)ρ + (p/3)(XρX + YρY + ZρZ) |
| **Dephasing** (`:dephasing`, also `:phase_damping`) | T₂-type phase randomization | Off-diagonal elements decay: ρ₀₁ → √(1-p)·ρ₀₁ |
| **Amplitude Damping** (`:amplitude_damping`) | T₁ relaxation, spontaneous emission | \|1⟩ → \|0⟩ with probability γ = p; ρ₀₁ → √(1-γ)·ρ₀₁ |
| **Bit Flip** (`:bit_flip`) | Classical bit error | X applied with probability p |

(The Pauli-Z channel is available as `apply_channel_phase_flip!`.) All noise channels work with both density matrices (exact) and state vectors (MCWF stochastic sampling).

### Building Circuits

```julia
include("smoq.jl"); using .SmoQ

N = 4
# Hardware-efficient ansatz: n_layers × (rotation layer + CZ chain) + final rotation layer
circuit = hardware_efficient_ansatz(N, 2;
    rotations = [:ry, :rz],
    entangler = :cz,
    topology  = :chain)
println("HEA: ", circuit.n_params, " parameters")      # 2N(n_layers + 1)

# Custom circuit with noise and a measurement
ops = [
    gate(:ry, [1], param_idx=1),
    gate(:ry, [2], param_idx=2),
    gate(:cz, [1, 2]),
    noise(:depolarizing, [1, 2], p=0.01),   # depolarizing after the entangling gate
    gate(:rz, [1], param_idx=3),
    noise(:dephasing, [1], p=0.005),        # dephasing, ρ₀₁ → √(1-p) ρ₀₁
    measure([1, 2], basis=:z),
]
custom = ParameterizedCircuit(N, ops)
println("custom circuit: ", custom.n_params, " parameters, ", length(custom.operations), " operations")
```

```text
HEA: 24 parameters
custom circuit: 3 parameters, 7 operations
```

### Pure Circuit Execution

For ideal (noise-free) circuits:

```julia
include("smoq.jl"); using .SmoQ
using Random, Printf

Random.seed!(3)
N = 4
circuit = hardware_efficient_ansatz(N, 2; rotations=[:ry, :rz])
θ = 0.1 * randn(circuit.n_params)

ψ = make_ket("|0>", N)
result = apply_circuit!(ψ, circuit, θ)     # ψ is updated in place; result.outcomes holds measurement outcomes
@printf("⟨Z₁⟩ = %.6f   norm = %.12f\n", expect_local(ψ, 1, N, :z), sum(abs2, ψ))
```

```text
⟨Z₁⟩ = 0.984820   norm = 1.000000000000
```

### Noisy Circuit Execution with MCWF

For circuits with decoherence, two approaches are available:

```julia
include("smoq.jl"); using .SmoQ
using Random, Printf, LinearAlgebra

Random.seed!(5)
N = 4
circuit = hardware_efficient_ansatz(N, 2; rotations=[:ry, :rz],
                                    noise_type=:depolarizing, noise_p=0.02)
θ = 0.5 * randn(circuit.n_params)
dim = 2^N

# Approach 1: density matrix (exact, O(4^N) memory)
ρ_dm = make_rho("|0>", N)
apply_circuit!(ρ_dm, circuit, θ)

# Approach 2: MCWF trajectories (O(2^N) memory per trajectory)
function trajectory(circuit, θ, N)
    ψ = make_ket("|0>", N)
    apply_circuit!(ψ, circuit, θ)              # noise = random Kraus branches (quantum jumps)
    return ψ
end
n_trajectories = 2000
ρ_avg = sum(ψ * ψ' for ψ in (trajectory(circuit, θ, N) for _ in 1:n_trajectories)) / n_trajectories

@printf("⟨Z₁⟩: DM = %.4f   MCWF = %.4f   (M = %d)\n",
        expect_local(ρ_dm, 1, N, :z), expect_local(ρ_avg, 1, N, :z), n_trajectories)
@printf("largest eigenvalue of |ρ_MCWF - ρ_DM| = %.4f   (decreases as 1/√M)\n", opnorm(ρ_avg - ρ_dm))
```

```text
⟨Z₁⟩: DM = 0.8309   MCWF = 0.8336   (M = 2000)
largest eigenvalue of |ρ_MCWF - ρ_DM| = 0.0093   (decreases as 1/√M)
```

MCWF enables simulation of noisy circuits for larger qubit counts by avoiding explicit density matrix storage.

### Variational Quantum Circuit Training

Training variational circuits on a simulator has its own trade-offs. Exact gradients (automatic differentiation or the parameter-shift rule) need extra memory or O(p) circuit evaluations for p parameters, and with MCWF trajectories the cost function itself is noisy. SmoQ provides gradient-free and gradient-based methods.

---

#### Hybrid Adam+SPSA Optimization

The **Adam+SPSA** combination used in the VQE demos and in the Bell-correlator optimizer (`get_bell_correlator(method=:spsa_adam)`, the default) addresses these issues:

**Why Hybrid?**

| Challenge | Approach |
|-----------|----------|
| **Gradient cost**: exact gradients need O(p) evaluations (parameter shift) or reverse-mode AD | SPSA estimates the gradient from 2 cost evaluations |
| **Noisy landscapes**: MCWF cost functions fluctuate from trajectory sampling | Adam's moving averages smooth the stochastic gradient estimates |
| **High dimensionality**: parameter shift costs 2p evaluations per gradient | SPSA costs 2 evaluations regardless of the parameter count |

**The Approach:**

1. **SPSA** estimates the gradient using simultaneous random perturbations:
   ```
   g_k ≈ [f(θ + c_k·Δ) - f(θ - c_k·Δ)] / (2·c_k) · Δ⁻¹     (Δ⁻¹ taken elementwise)
   ```
   where Δ is a random direction vector (±1 for each component)

2. **Adam** smooths the noisy SPSA gradient using momentum:
   - First moment (mean): keeps the optimizer moving consistently
   - Second moment (variance): scales the learning rate per parameter

| Feature | Vanilla SPSA | Exact Gradient (parameter shift) | **Adam+SPSA** |
|---------|-------------|----------------|---------------|
| Cost evaluations per step | 2 | 2p | **2** |
| Gradient information | stochastic estimate | exact | stochastic estimate, averaged by Adam |
| Extra memory | none | none (AD: stores intermediate states) | two moment vectors of length p |

How the methods compare on a concrete problem is measured by [`demo_VQC_optimizers.jl`](scripts_variational_quantum_circuits/demo_VQC_optimizers.jl) and [`demo_VQC_pure_states_optimizers_benchmark.jl`](scripts_variational_quantum_circuits/demo_VQC_pure_states_optimizers_benchmark.jl) on your machine.

**Reference**: J. C. Spall, "Multivariate stochastic approximation using a simultaneous perturbation gradient approximation," *IEEE Transactions on Automatic Control*, 37(3):332-341, 1992.

---

#### SPSA Optimizer

Gradient-free optimization suitable for noisy cost functions:

```julia
include("smoq.jl"); using .SmoQ
using Random, Printf

Random.seed!(42)
N = 2
circuit = hardware_efficient_ansatz(N, 1; rotations=[:ry])

# Cost: ⟨Z₁⟩ + ⟨Z₂⟩, minimal (-2) for |11⟩
function cost(θ)
    ψ = make_ket("|0>", N)
    apply_circuit!(ψ, circuit, θ)
    return expect_local(ψ, 1, N, :z) + expect_local(ψ, 2, N, :z)
end

opt = SPSAOptimizer(
    a = 0.2,      # initial step size
    c = 0.1,      # initial perturbation magnitude
    A = 10.0,     # stability constant
    α = 0.602,    # step decay exponent
    γ = 0.101     # perturbation decay exponent
)
θ_init = π * rand(circuit.n_params)
θ_opt, history = optimize!(cost, θ_init, opt; max_iter=300, tol=1e-12)   # tol: stop when the cost changes less than this
@printf("SPSA: cost %.4f → %.4f after %d iterations\n", cost(θ_init), cost(θ_opt), length(history))
```

```text
SPSA: cost 0.0507 → -1.9994 after 300 iterations
```

---

#### Adam Optimizer

Momentum-based gradient optimizer with adaptive learning rates. The gradient function has the signature `grad_fn(cost, θ)`; here the parameter-shift rule, which is exact because every parameter enters one Pauli rotation and the cost is linear in the state:

```julia
include("smoq.jl"); using .SmoQ
using Random, Printf

Random.seed!(42)
N = 2
circuit = hardware_efficient_ansatz(N, 1; rotations=[:ry])
function cost(θ)
    ψ = make_ket("|0>", N)
    apply_circuit!(ψ, circuit, θ)
    return expect_local(ψ, 1, N, :z) + expect_local(ψ, 2, N, :z)
end

opt = AdamOptimizer(
    lr = 0.05,    # learning rate
    β1 = 0.9,     # first moment decay
    β2 = 0.999,   # second moment decay
)
θ_init = 0.1 * randn(circuit.n_params)
θ_opt, history = optimize!(cost, θ_init, opt;
                           grad_fn = calculate_gradients_parameter_shift, max_iter=300)
@printf("Adam + parameter shift: cost %.4f → %.4f after %d iterations\n",
        cost(θ_init), cost(θ_opt), length(history))
```

```text
Adam + parameter shift: cost 1.9870 → -1.9997 after 104 iterations
```

The parameter-shift rule [C(θₖ+π/2) − C(θₖ−π/2)]/2 is exact only when θₖ enters exactly one Pauli rotation and the cost is linear in the state. For nonlinear costs (MSE, cross entropy) or shared parameters use automatic differentiation or finite differences.

---

#### Automatic Differentiation with Enzyme

SmoQ can use **Enzyme.jl** for reverse-mode automatic differentiation of quantum circuits. Enzyme differentiates at the LLVM level, through the bitwise gate kernels themselves. Enzyme is listed in `Project.toml`; the library loads it automatically. `EnzymeCircuitWrapper` stores a circuit in a flat, Enzyme-friendly form:

```julia
include("smoq.jl"); using .SmoQ
using Enzyme, Printf

N = 2
circuit = hardware_efficient_ansatz(N, 1; rotations=[:ry, :rz])
wrapper = build_enzyme_wrapper(circuit)

energy(ψ) = expect_local(ψ, 1, N, :z) + expect_local(ψ, 2, N, :z)
cost = make_cost_pure(wrapper, energy)               # θ -> energy of the circuit output

θ = [0.3, -0.2, 0.5, 0.1, 0.7, -0.4, 0.2, 0.9]
g_ad = gradient_enzyme(cost, θ)                     # Enzyme reverse mode
g_ps = calculate_gradients_parameter_shift(cost, θ) # reference
@printf("max |g_Enzyme - g_shift| = %.1e\n", maximum(abs.(g_ad .- g_ps)))

# Enzyme gradients inside the Adam loop (grad_fn has the signature grad_fn(cost, θ))
θ_opt, history = optimize!(cost, θ, AdamOptimizer(lr=0.05);
                           grad_fn = gradient_enzyme, max_iter=200)
@printf("Adam + Enzyme: cost %.4f → %.4f\n", cost(θ), cost(θ_opt))
```

```text
max |g_Enzyme - g_shift| = 3.6e-16
Adam + Enzyme: cost 1.3961 → -2.0000
```

`gradient_enzyme` treats the cost closure as a constant, which is what the closures built by `make_cost_pure`/`make_cost_dm` need. The generic `calculate_gradients(cost, θ)` also uses Enzyme and works for plain functions of θ. If Enzyme is not installed or fails on a given function, `calculate_gradients` prints a warning and falls back to central finite differences.

---

#### Additional Optimizers

```julia
include("smoq.jl"); using .SmoQ
using Printf

cost(θ) = sum(abs2, θ .- 1.0)                           # any smooth function of θ

# Gradient descent with learning-rate decay lr_k = lr / (1 + decay·k)
opt = GradientDescentOptimizer(lr=0.2, decay=0.01)
θ_opt, history = optimize!(cost, zeros(3), opt;
                           grad_fn = calculate_gradients_finite_difference, max_iter=100)
@printf("gradient descent: cost = %.2e after %d iterations\n", cost(θ_opt), length(history))
```

```text
gradient descent: cost = 5.05e-07 after 17 iterations
```

With `using Optim`, `optimize_optim(cost, grad, θ_init; method=:LBFGS)` runs the quasi-Newton methods of Optim.jl.

---

## 5. Quantum Information & Metrology

SmoQ provides tools for quantum metrology, entanglement characterization, and correlation analysis.

### Quantum Fisher Information (QFI)

The quantum Fisher information quantifies the sensitivity of a quantum state to a parameter change and sets the ultimate precision limit for quantum sensing (quantum Cramér–Rao bound, M repetitions):

$$\Delta\theta \geq \frac{1}{\sqrt{M F_Q}}$$

**Convention.** The parameter is encoded as U(θ) = exp(−iθG/2) = exp(−iθJ) with G = Σ_{k∈S} σ_a^(k) on the chosen qubits S and J = G/2. For a pure state SmoQ returns

**F_Q = Var(G) = 4 Var(J)**,

and for mixed states the SLD formula F_Q = Σ_{mn} 2|⟨m|∂_θρ|n⟩|²/(λ_m + λ_n). Hence a product state |+⟩^⊗N with J_z gives F_Q = N (standard quantum limit) and the GHZ state gives F_Q = N² (Heisenberg limit). SmoQ computes the QFI with matrix-free generator application:

```julia
include("smoq.jl"); using .SmoQ
using Printf

N = 6
ψ_ghz  = make_ghz(N)
ψ_prod = make_ket("|+>", N)

# Pure states: F_Q = Var(G), G = Σᵢ σᵢᶻ
@printf("GHZ     , J_z: F_Q = %.4f   (N² = %d)\n", get_qfi(ψ_ghz,  N, collect(1:N), :z), N^2)
@printf("|+⟩^⊗N , J_z: F_Q = %.4f   (N  = %d)\n", get_qfi(ψ_prod, N, collect(1:N), :z), N)

# X, Y, Z generators, also on part of the qubits
@printf("GHZ, generator X on qubits 1-3: F_Q = %.4f\n", get_qfi(ψ_ghz, N, [1, 2, 3], :x))

# Mixed state: symmetric logarithmic derivative (the default method for matrices)
ρ = ψ_ghz * ψ_ghz'
apply_channel_dephasing!(ρ, 0.2, collect(1:N), N)
@printf("GHZ + dephasing p = 0.2: F_Q/N² = %.4f   ((1-p)^N = %.4f)\n",
        get_qfi(ρ, N, collect(1:N), :z) / N^2, 0.8^N)
```

```text
GHZ     , J_z: F_Q = 36.0000   (N² = 36)
|+⟩^⊗N , J_z: F_Q = 6.0000   (N  = 6)
GHZ, generator X on qubits 1-3: F_Q = 3.0000
GHZ + dephasing p = 0.2: F_Q/N² = 0.2621   ((1-p)^N = 0.2621)
```

#### Subsystem QFI

`subsystem_qubits` lists the qubits that are **kept** (any subset, any order); the generator acts on the full state, then the other qubits are traced out and the SLD formula is applied to the reduced state. When the kept part is larger than the traced part, the computation is carried out in the at most 2^(N−|S|)-dimensional support of the reduced state (its rank is bounded by the Schmidt rank):

```julia
include("smoq.jl"); using .SmoQ
using Printf

N = 8
ψ_ghz  = make_ghz(N)
ψ_prod = make_ket("|+>", N)
for kept in ([1, 2], [1, 2, 3, 4], collect(1:N))
    F_ghz  = get_qfi(ψ_ghz,  N, collect(1:N), :z; subsystem_qubits=kept)
    F_prod = get_qfi(ψ_prod, N, collect(1:N), :z; subsystem_qubits=kept)
    @printf("keep %d qubits:  GHZ F_Q = %6.3f   |+⟩^⊗N F_Q = %6.3f\n", length(kept), F_ghz, F_prod)
end
```

```text
keep 2 qubits:  GHZ F_Q =  0.000   |+⟩^⊗N F_Q =  2.000
keep 4 qubits:  GHZ F_Q =  0.000   |+⟩^⊗N F_Q =  4.000
keep 8 qubits:  GHZ F_Q = 64.000   |+⟩^⊗N F_Q =  8.000
```

For the product state the QFI is additive (one unit per kept qubit). For the GHZ state the reduced state of any proper subset is a classical mixture of |0…0⟩ and |1…1⟩, which is insensitive to a z rotation: all the phase information sits in the global coherence.

**Metrological scaling** (with F_Q = Var(G)):
- Standard Quantum Limit (SQL): F_Q = N (product states)
- Heisenberg Limit: F_Q = N² (e.g. GHZ)
- Metrological gain: F_Q / N (values > 1 indicate quantum enhancement; F_Q/N > 1 certifies entanglement)

---

### Spin Squeezing

Spin squeezing characterizes metrologically useful entanglement in collective spin systems. Collective spins use **J_a = ½ Σᵢ σ_a^(i)**:

```julia
include("smoq.jl"); using .SmoQ
using Printf

N = 6
ψ = make_ket("|+>", N)                                  # coherent spin state along +x

Jx, Jy, Jz = collective_spin(ψ, N)                      # ⟨J_x⟩, ⟨J_y⟩, ⟨J_z⟩
JxJx, JyJy, JzJz = collective_spin_second_moment(ψ, N)  # ⟨J_x²⟩, ⟨J_y²⟩, ⟨J_z²⟩
@printf("⟨J⟩ = (%.3f, %.3f, %.3f)   Var(J_z) = %.3f\n", Jx, Jy, Jz, collective_spin_variance(ψ, N, :z))

# Wineland parameter ξ² = N · min Var(J_⊥) / ⟨J_x⟩² (mean spin along x)
ξ², _, _, _ = spin_squeezing_wineland(ψ, N)
@printf("ξ² = %.4f  (%.2f dB)\n", ξ², round(10 * log10(ξ²), digits=2) + 0.0)
```

```text
⟨J⟩ = (3.000, 0.000, 0.000)   Var(J_z) = 1.500
ξ² = 1.0000  (0.00 dB)
```

For an OAT-squeezed state see [One-Axis Twisting](#one-axis-twisting-and-spin-squeezing) above.

**Physical Interpretation:**
- ξ² < 1: the state is squeezed (reduced variance in a spin component orthogonal to the mean spin)
- ξ² < 1 implies entanglement (Sørensen, Duan, Cirac & Zoller, Nature 409, 63 (2001))
- Metrological gain: the phase variance in Ramsey spectroscopy is reduced by the factor ξ² relative to a coherent spin state; in dB, 10·log₁₀ ξ² < 0

---

### State Characterization

```julia
include("smoq.jl"); using .SmoQ
using Printf

N = 4
ψ = make_ghz(N)
ρ = ψ * ψ'
apply_channel_depolarizing!(ρ, 0.1, collect(1:N), N)

# Purity: Tr(ρ²) ∈ [1/d, 1]
@printf("purity            = %.4f\n", purity(ρ))

# Von Neumann entropy: S = -Tr(ρ log ρ)   (natural logarithm)
@printf("S(ρ)              = %.4f\n", von_neumann_entropy(ρ))

# Entanglement entropy of a pure state across the cut (qubits 1-2 | 3-4), via Schmidt decomposition
@printf("S(half), GHZ      = %.4f   (ln 2 = %.4f)\n", entanglement_entropy_schmidt(ψ, 4, 4), log(2))

# Fidelity of pure states: |⟨φ|ψ⟩|²
@printf("F(GHZ, |0000⟩)    = %.4f\n", fidelity(ψ, make_ket("|0>", N)))
```

```text
purity            = 0.4531
S(ρ)              = 1.4143
S(half), GHZ      = 0.6931   (ln 2 = 0.6931)
F(GHZ, |0000⟩)    = 0.5000
```

For mixed-state fidelity or trace distance use the density matrices directly with `LinearAlgebra` (e.g. `sqrt`, `svdvals`); negativities of chains and ladders are in `SmoQ.CPUQuantumStateCharacteristic` (`negativity_1d_chain`, `negativity_horizontal`, ...).

---

### Partial Trace (Reduced States)

Compute reduced density matrices for subsystem analysis. The second argument lists the qubits to **trace out**:

```julia
include("smoq.jl"); using .SmoQ
using Printf

N = 5
ψ = make_ghz(N)
ρ = ψ * ψ'

qubits_to_trace = [3, 4, 5]                    # trace out qubits 3, 4, 5
ρ_reduced = partial_trace(ρ, qubits_to_trace, N)
@printf("size of ρ_12 = %s\n", size(ρ_reduced))

# Entanglement entropy of the subsystem
@printf("S(ρ_12) = %.4f   (ln 2 = %.4f)\n", von_neumann_entropy(ρ_reduced), log(2))

# The same directly from the state vector
@printf("same from ψ: %s\n", partial_trace(ψ, qubits_to_trace, N) ≈ ρ_reduced)
```

```text
size of ρ_12 = (4, 4)
S(ρ_12) = 0.6931   (ln 2 = 0.6931)
same from ψ: true
```

---

### Classical Shadows

Randomized Pauli measurements with classical post-processing; a Pauli string is given as a vector with entries 0 = I, 1 = X, 2 = Y, 3 = Z (entry k is qubit k):

```julia
include("smoq.jl"); using .SmoQ
using Random, Printf

Random.seed!(42)
N = 4
ψ = make_ghz(N)
M = 5000
snapshots = collect_shadows(ψ, N, M)                  # M random-Pauli snapshots

ZZ = get_expectation_value_from_shadows(snapshots, [3, 3, 0, 0], N)   # ⟨Z₁Z₂⟩, exact 1
XXXX = get_expectation_value_from_shadows(snapshots, [1, 1, 1, 1], N) # ⟨X₁X₂X₃X₄⟩, exact 1
X1 = get_expectation_value_from_shadows(snapshots, [1, 0, 0, 0], N)   # ⟨X₁⟩, exact 0
@printf("⟨Z₁Z₂⟩ ≈ %.3f   ⟨XXXX⟩ ≈ %.3f   ⟨X₁⟩ ≈ %.3f   (M = %d)\n", ZZ, XXXX, X1, M)
@printf("fidelity with GHZ ≈ %.3f\n", estimate_fidelity_shadows(snapshots, ψ, N))
```

```text
⟨Z₁Z₂⟩ ≈ 1.071   ⟨XXXX⟩ ≈ 0.826   ⟨X₁⟩ ≈ 0.011   (M = 5000)
fidelity with GHZ ≈ 0.962
```

Shadow estimates are unbiased but not confined to [−1, 1]; their statistical error grows with the weight k of the Pauli string (variance bound 3^k), so ⟨XXXX⟩ is less accurate than ⟨Z₁Z₂⟩ at the same M. Local-Clifford shadows (`ShadowConfig(...; measurement_group=:local_clifford)`) are statistically identical to Pauli shadows; global-Clifford shadows use dense N-qubit Cliffords from a layered approximation of a unitary 2-design (small N only).

---

### Many-Body Bell Correlator and Magic

```julia
include("smoq.jl"); using .SmoQ
using Random, Printf

Random.seed!(1)
N = 4
ψ = make_ghz(N)

# Many-body Bell correlator, optimised over local measurement bases (SPSA + Adam by default)
Q_bell, Q_ent, θ_opt = get_bell_correlator(ψ)
@printf("GHZ, N = %d: Q_bell = %.3f (N-2 = %d), Q_ent = %.3f (N-1 = %d)\n", N, Q_bell, N - 2, Q_ent, N - 1)

# Stabilizer Rényi entropy M₂ ("magic", base-2 logarithm)
ψT = make_ket("|+>", N)
for k in 1:N
    apply_t_psi!(ψT, k, N)                 # T^⊗N |+⟩^⊗N
end
@printf("M₂(GHZ)          = %.4f   (stabilizer state)\n", magic(ψ, N))
@printf("M₂(T^⊗N|+⟩^⊗N)  = %.4f   (N·log₂(4/3) = %.4f; FWHT: %.4f)\n",
        magic(ψT, N), N * log2(4 / 3), magic_fwht(ψT, N))
```

```text
GHZ, N = 4: Q_bell = 2.000 (N-2 = 2), Q_ent = 3.000 (N-1 = 3)
M₂(GHZ)          = 0.0000   (stabilizer state)
M₂(T^⊗N|+⟩^⊗N)  = 1.6601   (N·log₂(4/3) = 1.6601; FWHT: 1.6601)
```

Q_bell > 0 (ℰ > 2^−N) cannot be reached by local hidden-variable models and Q_ent > 0 (ℰ > 4^−N) certifies entanglement; the GHZ state attains Q_bell = N − 2 and Q_ent = N − 1, the maximum over all states. The brute-force M₂ (`magic`) costs O(8^N); the fast Walsh–Hadamard version (`magic_fwht`, `stabilizer_renyi_entropy_fwht`) sums exactly over all 4^N Pauli strings in O(N·4^N).

---

## 6. Quantum Information Protocols

SmoQ supports mid-circuit measurements for quantum information protocols:

| Protocol | Key Functions | Demo |
|----------|--------------|------|
| Teleportation | `projective_measurement!`, `apply_pauli_x_psi!`, `apply_pauli_z_psi!` | `demo_quantum_info_protocols.jl` |
| Entanglement Swapping | `projective_measurement!`, `partial_trace`, `expect_corr` | `demo_quantum_info_protocols.jl` |
| GHZ/Bell States | `apply_hadamard_psi!`, `apply_cnot_psi!` | `demo_quantum_info_protocols.jl` |
| CHSH Inequality | `expect_corr`, measurement statistics | `demo_quantum_info_protocols.jl` |

A compact version of teleportation, with the mid-circuit measurement and the classically controlled corrections:

```julia
include("smoq.jl"); using .SmoQ
using Random, Printf

Random.seed!(9)
N = 3
# qubit 1: the state to send, Ry(0.8)|0⟩; qubits 2, 3: Bell pair shared by Alice (2) and Bob (3)
ψ = make_ket("|0>", N)
apply_ry_psi!(ψ, 1, 0.8, N)
apply_hadamard_psi!(ψ, 2, N)
apply_cnot_psi!(ψ, 2, 3, N)

# Alice: Bell-basis measurement of qubits 1, 2
apply_cnot_psi!(ψ, 1, 2, N)
apply_hadamard_psi!(ψ, 1, N)
(m1, m2), ψ = projective_measurement!(ψ, [1, 2], :z, N)

# Bob: corrections conditioned on the two classical bits
m2 == 1 && apply_pauli_x_psi!(ψ, 3, N)
m1 == 1 && apply_pauli_z_psi!(ψ, 3, N)

@printf("outcomes (%d, %d):  Bob ⟨Z⟩ = %.4f, ⟨X⟩ = %.4f   (target cos 0.8 = %.4f, sin 0.8 = %.4f)\n",
        m1, m2, expect_local(ψ, 3, N, :z), expect_local(ψ, 3, N, :x), cos(0.8), sin(0.8))
```

```text
outcomes (0, 0):  Bob ⟨Z⟩ = 0.6967, ⟨X⟩ = 0.7174   (target cos 0.8 = 0.6967, sin 0.8 = 0.7174)
```

See [`scripts_quantum_information/demo_quantum_info_protocols.jl`](scripts_quantum_information/demo_quantum_info_protocols.jl) for complete working examples, including noisy Bell pairs and the CHSH value.

---

## 7. Variational Quantum Eigensolver (VQE)

VQE finds ground states of spin Hamiltonians by variationally minimizing energy:

```
|0...0⟩ → [Ansatz U(θ)] → |ψ(θ)⟩ → minimize E(θ) = ⟨ψ(θ)|H|ψ(θ)⟩
```

### Hamiltonian Convention

**All positive signs in the formula** — coupling signs are explicit in parameters:

```julia
# H = Jxx∑XX + Jyy∑YY + Jzz∑ZZ + hx∑X
# Use negative J for FERROmagnetic coupling (positive J is antiferromagnetic)

HAMILTONIAN_CONFIGS = [
    # (name,   Jxx,  Jyy,  Jzz,  hx,  hy,  hz)   hy, hz are not used by the demo
    ("XXZ",  -1.0, -1.0, -0.5,  1.0, 0.0, 0.0),  # Ferromagnetic XXZ + transverse field
    ("XY",   -1.0, -1.0,  0.0,  1.0, 0.0, 0.0),  # XY model
    ("TFIM",  0.0,  0.0, -1.0,  1.0, 0.0, 0.0),  # Transverse Field Ising (ferromagnetic)
]
```

You can check the sign convention with the exact ground state (`ground_state_xxz(N, Jxx, Jyy, Jzz, hx)`, exact diagonalisation for N ≤ 12, Lanczos above): negative couplings give **positive** nearest-neighbour correlations.

```julia
include("smoq.jl"); using .SmoQ
using Printf

N = 6
for (name, Jxx, Jyy, Jzz, hx) in (("XXZ", -1.0, -1.0, -0.5, 1.0), ("XY", -1.0, -1.0, 0.0, 1.0))
    E0, ψ0 = ground_state_xxz(N, Jxx, Jyy, Jzz, hx)
    @printf("%-3s: E₀ = %.6f   ⟨X₃X₄⟩ = %+.3f\n", name, E0, expect_corr(ψ0, 3, 4, N, :xx))
end
```

```text
XXZ: E₀ = -11.192715   ⟨X₃X₄⟩ = +0.977
XY : E₀ = -11.706937   ⟨X₃X₄⟩ = +0.937
```

### Tracked Metrics (3×3 Grid)

| Row | Metrics |
|-----|--------|
| **1** | Energy E(θ), Entropy Sᵥₙ, Fidelity F with exact GS |
| **2** | Local observables ⟨X⟩, ⟨Y⟩, ⟨Z⟩ (mean over qubits) |
| **3** | Correlators ⟨XX⟩, ⟨YY⟩, ⟨ZZ⟩ (mean over nearest-neighbour bonds) |

### Key Components

| Component | Function | Where |
|-----------|----------|--------|
| Ansatz | `build_ansatz_spec(N, L, ansatz, entangler)` | VQE script |
| Energy | `compute_energy(ψ, N, Jxx, Jyy, Jzz, hx)` | VQE script |
| Exact ground state | `ground_state_xxz(N, Jxx, Jyy, Jzz, hx)` | `SmoQ.CPUQuantumStateLanczos` |
| Optimizer | SPSA gradient + Adam update | VQE script (Adam from `Optimisers.jl`) |

### Optimizer: SPSA + Adam

The main optimizer of the VQE demo is **SPSA + Adam** (Simultaneous Perturbation Stochastic Approximation with Adam momentum). SPSA estimates gradients using only 2 function evaluations per step, regardless of parameter count:

```
g_k ≈ [f(θ + c·Δ) - f(θ - c·Δ)] / (2c) · Δ⁻¹
```

where Δ is a random ±1 perturbation vector. Adam smooths the noisy SPSA gradient with momentum.

**Reference**: J. C. Spall, "Multivariate stochastic approximation using a simultaneous perturbation gradient approximation," *IEEE Transactions on Automatic Control*, 37(3):332-341, 1992.

See [`scripts_variational_quantum_circuits/demo_variational_quantum_eigensolver.jl`](scripts_variational_quantum_circuits/demo_variational_quantum_eigensolver.jl) for the full implementation.

---

## 8. Quantum Autoencoder (QAE)

Compress N-qubit states to an (N−k)-qubit latent representation:

```
|ψ_in⟩ → [Encoder U(θ)] → [Trace/Measure k qubits] → [Decoder U†(θ)] → |ψ_out⟩
```

### Representations

| Mode | Compression | Memory | Noise |
|------|-------------|--------|-------|
| **DM** | Exact partial trace + reset of the trash qubits | O(4^N) | Deterministic |
| **MCWF** | Measure + reset | O(2^N) | Stochastic |

### Schmidt Rank and Compressibility

The Schmidt rank across a cut counts how many product terms are needed to write the state:

| State | Schmidt rank across any cut | Scaling with N |
|-------|-----------------------------|----------------|
| GHZ | 2 | constant |
| W | 2 | constant |
| Dicke \|D_N^k⟩ (k excitations) | min(k, n_A) − max(0, k − n_B) + 1 for a cut n_A \| n_B | grows linearly: N/2 + 1 for k = N/2 at the half cut (4 for N = 6, k = 3) |

> **Key insight**: for a **single** input state, compressibility is not limited by its entanglement. An unrestricted encoder can map any state to |0…0⟩, so every single state can be compressed perfectly; what matters in practice is whether the chosen ansatz (depth, connectivity) can find that encoder. Schmidt ranks become the relevant bound when one encoder must compress a whole **family** of states. "Maximally correlated" is therefore not the same as "hard to compress": GHZ has maximal correlations but lives in a 2-dimensional subspace.

See [`scripts_variational_quantum_circuits/demo_quantum_autoencoder.jl`](scripts_variational_quantum_circuits/demo_quantum_autoencoder.jl) for the DM vs MCWF comparison.

---

## Demo Scripts

The `scripts_*` folders contain numerical experiments organized by topic. Each demo is a self-contained script that writes figures and data to a folder next to it, named after the script.

**How to run** (from the SmoQ.jl folder):

```bash
julia --threads=auto --project=. scripts_<topic>/<script>.jl
```

### Simulation Overview

SmoQ provides a complete quantum simulation pipeline:

**1. State Preparation**
- Pure states: computational basis and product states, GHZ, W, Bell pairs, Dicke and cluster states (built in the demos)
- Mixed states: maximally mixed, or pure states evolved under noise
- Random states: Haar-random unitaries, brick-wall circuits

**2. Time Evolution**

| Mode | Description |
|------|-------------|
| **Digital (gates)** | Parametrized circuits: Rx, Ry, Rz, CNOT, CZ, etc. |
| **Analog (Hamiltonian)** | Continuous evolution under H: Heisenberg, XXZ, TFIM, OAT |

**3. Open vs Closed Systems**

| System | Representation | Memory | Method |
|--------|---------------|--------|--------|
| **Closed** | Pure state \|ψ⟩ | O(2^N) | Unitary evolution |
| **Open (deterministic)** | Density matrix ρ | O(4^N) | Lindblad master equation |
| **Open (stochastic)** | MCWF trajectories | O(2^N) | Quantum jump unraveling |

**4. Time Integrators**

| Integrator | Use case |
|------------|----------|
| **Exact** | Dense matrix exponential, reference accuracy for small N |
| **Trotter** | Product formula decomposition, controllable O(dt) error |
| **Chebyshev** | Polynomial expansion, accuracy set by a tolerance, no time-step error |

### Quantum Information (`scripts_quantum_information/`)

| Script | What it teaches |
|--------|-----------------|
| `demo_quantum_info_protocols.jl` | Step-by-step protocols with bitwise gates: Bell state preparation and its correlations (ZZ, XX) and reduced state; GHZ creation via H + CNOT cascade; noisy GHZ sampling with DM (exact Kraus) vs MCWF trajectories and the 1/√M convergence; ⟨Z₁Z₂⟩ decay under depolarizing noise; quantum teleportation with mid-circuit Z measurements and conditional X/Z corrections for several input states, and with noisy Bell pairs; entanglement measures (entropy, negativity); CHSH inequality; entanglement swapping |
| `demo_many_body_bell_correlator.jl` | Many-body entanglement witnesses with optimisation over local bases: ℰ = max_θ \|Tr[ρ 𝓑(θ)]\|², Q_bell and Q_ent for \|+⟩^⊗N, GHZ (Z and random local bases), star-graph states and star graph + T gates; optimizer comparison (SPSA+Adam, L-BFGS, Enzyme+Adam); Q_bell vs noise strength for dephasing, depolarizing and amplitude damping; DM vs MCWF with bootstrap error bars |
| `demo_quantum_fisher_information.jl` | QFI with the F_Q = Var(G) convention: product and GHZ states (variance formula vs SLD with finite differences), the SQL (F = N) vs Heisenberg (F = N²) table, GHZ under depolarizing, dephasing and amplitude-damping noise (e.g. dephasing gives F/N² = (1−p)^N), method comparison, subsystem QFI |
| `run_heisenberg_scaling.jl` | Phase estimation from a Haar-scrambled GHZ state with classical shadows: phase encoding, global Haar scrambling, dense Pauli decomposition of the scrambled parity, shadow estimation of θ. The number of shadows grows as 3^N, and the script prints a per-measurement figure of merit next to σ_θ·N so that the two can be compared |
| `demo_classical_shadows.jl` | Pauli, local-Clifford and global-Clifford shadows of GHZ and W states (Haar-random and depolarized W states can be switched on in `STATE_TYPES`): observables ⟨X₁⟩, ⟨Z₁Z₂⟩, ⟨X₁X₂X₃⟩, fidelity, purity, density-matrix reconstruction and its Hilbert–Schmidt error vs the number of shadows (100 → 10⁶) |
| `demo_classical_shadows_system_size_scaling.jl` | Time to collect M Pauli shadows of a GHZ state vs N and M, measured on your machine and written to a CSV (N up to 18) |
| `demo_state_preparation.jl` | `make_ket` string API, `make_ghz`/`make_w`/`make_bell` in different bases, tensor products, partial traces and connected regions, each checked against explicit `kron` constructions |
| `demo_random_unitaries.jl` | Haar-random unitaries (unitarity), single- and two-qubit gate application (with a dense check for a reversed, non-adjacent pair), brick-wall layers and circuits |
| `demo_measurements.jl` | Projective measurements in the X, Y and Z bases and the Born rule, all-qubit sampling, sampling without collapse, resets |
| `demo_negativity.jl` | Entanglement negativity of pure states: partial transpose explained step by step (reshape–transpose–reshape), Schmidt-decomposition method vs explicit partial transpose, a worked GHZ example and W/Dicke/random-state tables |
| `demo_stabilizer_renyi_entropy.jl` | Stabilizer Rényi entropy M₂ ("magic"): brute force O(8^N) vs fast Walsh–Hadamard O(N·4^N) on stabilizer states (M₂ = 0), T^⊗N\|+⟩^⊗N (M₂ = N·log₂(4/3)) and star-graph states, accuracy and timing |

### Quantum Simulations (`scripts_quantum_simulations/`)

| Script | What it teaches |
|--------|-----------------|
| `demo_pure_state_time_evolution.jl` | Pure-state Trotter evolution of an XXZ chain with a transverse field (4N−3 gates per step), exact evolution for small N as a baseline, all local observables and nearest-neighbour correlators, entanglement entropy and negativity vs time, run time vs N |
| `demo_unitary_evolution_trotter_vs_chebyshev.jl` | Trotter vs Chebyshev propagation of the same chain: fidelity between the two and run time vs N |
| `demo_one_axis_twisting.jl` | OAT with H = χ Σ_{i<j} ZᵢZⱼ = 2χJ_z² − χN/2 (commuting gates, zero Trotter error) from \|+⟩^⊗N: Kitagawa–Ueda ξ²_S and Wineland ξ²_R squeezing, the QFI maximised over all rotation axes, F_Q/N² reaching ≈ 1 at the cat time χt = π/4 for every N (the production list of N goes up to 26) |
| `demo_OAT_plus_Haar.jl` | OAT states vs the same states after a global Haar-random unitary: many-body Bell correlator, stabilizer Rényi entropy and QFI along the OAT trajectory. A global Haar unitary maps any input to a Haar-random state, so the Haar-averaged Bell and SRE values do not depend on the OAT time; see the note in the script on which QFI is reported for the scrambled states |
| `demo_lidbladian_dm_exact_trotter_mcwf_exact_trotter_comparison.jl` | Lindblad dynamics with σ_z dephasing on every qubit: the 2×2 comparison DM vs MCWF × exact vs Trotter coherent step, trajectory convergence, purity decay; all four agree up to the O(dt) splitting error and MCWF error bars |
| `demo_quantum_channels.jl` | All five Kraus channels on density matrices vs MCWF unravelling: the Kraus formalism, the two dephasing conventions, convergence of the trajectory average, memory scaling |
| `demo_random_circuit_sampling.jl` | Random circuit sampling (1000 random gates, then a measurement) with SmoQ gates; timings are measured on your machine |

### Variational Quantum Circuits (`scripts_variational_quantum_circuits/`)

Full support for parametrized quantum circuits in both **pure state** and **noisy** (density matrix / MCWF) settings.

**Noise models:**
- Depolarizing, dephasing, amplitude damping, bit-flip channels
- Per-gate or layer-wise noise injection
- Noiseless vs noisy optimization trajectories

**Gradient methods:**
- **Parameter-shift rule**: exact gradients via ±π/2 shifts when each parameter enters one Pauli rotation and the cost is linear in the state
- **SPSA**: stochastic gradient approximation, robust to noise
- **Automatic differentiation**: Enzyme.jl backend
- **Hybrid optimizers**: SPSA+Adam combination for noisy landscapes

| Script | What it teaches |
|--------|-----------------|
| `demo_VQC_base_test.jl` | Walkthrough of the circuit builder, executor, gradients (parameter shift vs finite differences) and SPSA/Adam on a one-line problem: minimise ⟨Z₁⟩ to prepare \|1⟩ |
| `demo_parametrized_gates.jl` | Every rotation gate (Rx, Ry, Rz, Rxx, Ryy, Rzz, ...) on state vectors and density matrices, gate sequences, noise channels DM vs MCWF and the 1/√M trajectory error, large-N timing, partial traces, measurement and reset. Most tests are ψ-vs-ρ consistency checks; the independent dense checks are in `tests/` |
| `demo_variational_quantum_eigensolver.jl` | VQE for XXZ, XY and TFIM chains (ferromagnetic couplings, see [§7](#7-variational-quantum-eigensolver-vqe)) with HEA, all-to-all and brick ansätze, trained with SPSA gradients + Adam; energy, entanglement entropy, fidelity with the exact ground state, local observables and correlators (3×3 figure) |
| `demo_variational_quantum_eigensolver_and_classical_shadow.jl` | VQE followed by classical-shadow estimation of the trained state's observables and energy, compared with the exact values, vs the number of shadows |
| `demo_vqe_dm_vs_mcwf.jl` | Noisy VQE (depolarizing noise in the hardware-efficient ansatz) trained with parameter-shift gradients and Adam: density matrix vs MCWF trajectories |
| `demo_VQC_noisy_benchmark.jl` | How noise model, noise strength and representation (DM vs MCWF) affect the training of H = −(J Σ … + h Σ X) |
| `demo_VQC_optimizers.jl` | Optimizer comparison on a noiseless VQE: Adam + Enzyme gradients, SPSA, Adam-SPSA (convergence and time per epoch) |
| `demo_VQC_pure_states_optimizers_benchmark.jl` | The same optimizers on pure states for N = 6 … 12 |
| `demo_quantum_autoencoder.jl` | Quantum autoencoder: compress Hamiltonian ground states and the W state (GHZ, Dicke, product and custom states can be switched on in `INPUT_STATES`) into fewer qubits; ansätze `:full` and `:hea` (brick, chain, ring, butterfly, xxz selectable); DM (trace and reset) vs MCWF (measure and reset); fidelity, trash entropy and Hamming loss |

---

## Bit Convention

SmoQ uses **little-endian** ordering:

```
Qubit:        1    2    3   ...   N
Bit position: 0    1    2   ...  N-1  (LSB to MSB)

Basis index i = Σₖ bₖ 2^(k-1), i.e. bₖ = (i >> (k-1)) & 1; Julia array index = i + 1
Full operator = kron(op_N, ..., op_2, op_1)   (qubit 1 is the rightmost kron factor)
```

In the strings of `make_ket`/`make_rho`, **character k describes qubit k**:

```julia
include("smoq.jl"); using .SmoQ

ψ = make_ket("|00>")
apply_pauli_x_psi!(ψ, 1, 2)              # flip qubit 1 of 2
println("basis index after X₁: ", findfirst(!iszero, ψ) - 1)   # bit 0 set → index 1
println("equals make_ket(\"|10>\"): ", ψ == make_ket("|10>"))   # character 1 = qubit 1
println("equals kron(|0⟩, |1⟩):   ", ψ == kron(ComplexF64[1, 0], ComplexF64[0, 1]))
```

```text
basis index after X₁: 1
equals make_ket("|10>"): true
equals kron(|0⟩, |1⟩):   true
```

All conventions (gates, Y = [0 −i; i 0], Pauli units, QFI, Kraus and Lindblad forms) are collected in [CONVENTIONS.md](CONVENTIONS.md).

---

## Benchmarks

[`SmoQ.jl_benchmarks/`](SmoQ.jl_benchmarks/) contains BenchmarkTools-based scripts for expectation values and random circuit sampling, kernel variants, and comparison scripts for other simulators on the same circuits, with the figures from the author's machine. Performance numbers depend on the machine: rerun the scripts to get yours. See [SmoQ.jl_benchmarks/README.md](SmoQ.jl_benchmarks/README.md).

---

## Previous version

An earlier version of this code was previously published under the same name. It contained bugs that are fixed here (wrong results in several gates, observables, QFI, classical-shadow and Lindblad routines); the test suites in `tests/` check the corrected behaviour.

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## Citation

If you use SmoQ.jl, please cite it (metadata in [CITATION.cff](CITATION.cff)):

```bibtex
@software{smoq2026,
  author = {Płodzień, Marcin},
  title  = {SmoQ.jl: Matrix-Free Quantum Simulator in Julia},
  year   = {2026},
  url    = {https://github.com/MarcinPlodzien/SmoQ.jl}
}
```

---

<p align="center">
  <strong>SmoQ.jl</strong><br>
  <em>Matrix-free quantum simulation for closed and open systems</em><br>
  <em>Analog evolution • Digital circuits • Pure and noisy</em>
</p>

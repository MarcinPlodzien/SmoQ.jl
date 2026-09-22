# Conventions used by SmoQ.jl

Every statement below is what the code in `utils/cpu/` implements; it is asserted
by the test suites in `tests/` ("core suite" = `test_matrix_free_core.jl`,
"physics suite" = `test_physics_algorithms.jl`) or was checked numerically.
When you compare with another code, check these first.

## Qubit ordering (endianness)

- Qubits are numbered `1..N`. **Little-endian**: qubit `k` is bit `k-1` of the
  0-based basis index, `i = Σ_k b_k 2^(k-1)`; Julia array index = `i + 1`.
- A full operator is therefore `kron(op_N, …, op_2, op_1)` — **qubit 1 is the
  rightmost `kron` factor**. [core suite §11
  "endianness probes" checks every module.]
- Example: `apply_pauli_x_psi!(ψ, 1, 2)` on `|00⟩` (index 1) gives index 2 (`|q1=1, q2=0⟩`).
- String states: in `make_ket("01")` / `make_rho("0+")` **character k describes
  qubit k** (so `make_ket("01") == kron([0,1], [1,0])`).
- `tensor_product_ket(ψ_A, ψ_B, N_A, N_B)` puts A on the LOW qubits `1..N_A`:
  result `== kron(ψ_B, ψ_A)`; likewise `tensor_product_rho(ρ_a, ρ_b) == kron(ρ_b, ρ_a)`.
- Two-qubit gates given as a 4×4 matrix (`apply_2qubit_gate!`, Trotter gates): see the
  docstrings; the core suite (§4, `refG2`) fixes which argument is the high slot.

## Single-qubit matrices and gates

- `X = [0 1; 1 0]`, `Y = [0 -i; i 0]` (so `Y|0⟩ = i|1⟩`, `⟨Y⟩(|+i⟩) = +1`),
  `Z = diag(1, -1)`, `H = [1 1; 1 -1]/√2`, `S = diag(1, i)`, `T = diag(1, e^{iπ/4})`.
- Rotations: `R_P(θ) = exp(-iθP/2)`, `P ∈ {X, Y, Z}`; two-qubit
  `R_PP(θ) = exp(-iθ P⊗P/2)` (`apply_rxx/ryy/rzz_*!`).
- `CNOT(c, t)`, `CZ`, `CRy(c, t, θ)` (Ry on t if c = 1), `CCZ`, `Toffoli`.
- `σ⁻ = |0⟩⟨1|` (lowers `|1⟩ → |0⟩`), `σ⁺ = |1⟩⟨0|`; `|1⟩` is the "excited" state
  (`population_excited_*` = P(|1⟩)).
- Density-matrix versions implement `U ρ U†` (core suite §1, §9 full gate sweep N = 1..6).

## Observables and spins

- `expect_local`, `expect_corr`, `get_expectation_pauli_string` return expectation
  values of **Pauli** operators (eigenvalues ±1), not spin-½ operators.
- Collective spin uses **S = σ/2**: `collective_spin(ψ, N)` returns
  `(⟨J_x⟩, ⟨J_y⟩, ⟨J_z⟩)` with `J_a = ½ Σ_k σ_a^(k)`; `collective_spin_second_moment`
  returns `⟨J_a²⟩`.
- Hamiltonians (`CouplingTerm(i, j, Jxx, Jyy, Jzz)`, `FieldTerm(k, hx, hy, hz)`,
  `construct_sparse_hamiltonian`, Trotter/Chebyshev kernels) are in **Pauli units**:
  `H = Σ_bonds (Jxx XX + Jyy YY + Jzz ZZ) + Σ_sites (hx X + hy Y + hz Z)`.
  [core suite §6: the `hy` field is `+σʸ`]

## Quantum Fisher information

- Generator on the chosen qubits: `G = Σ_{k∈S} σ_a^(k)` (Pauli), `J = G/2`.
- Encoding: `encode_parameter!(ψ, θ, N, S, a)` applies `U(θ) = exp(-iθG/2) = exp(-iθJ)`.
- Normalisation: **`F_Q = Var(G) = 4 Var(J)`** for pure states; for mixed states the
  SLD formula `F = Σ_{mn} 2|⟨m|∂ρ|n⟩|²/(λ_m+λ_n)` (default `method=:sld`).
  Hence **GHZ with J_z gives F_Q = N², a product state |+⟩^N gives F_Q = N** (SQL).
  [physics suite F-2, F-3]
- `subsystem_qubits` = the qubits KEPT (any subset, any order); the generator acts on
  the full state before the partial trace. [physics suite F-1]

## Kraus channels (`apply_channel_*!`, VQC `noise(...)`)

Single-qubit channels, applied independently to each listed qubit:

| channel | action on a qubit | Kraus operators |
|---|---|---|
| `dephasing` (= VQC `:dephasing` and `:phase_damping`) | `ρ₀₁ → √(1−p) ρ₀₁`, populations unchanged | `K₀ = diag(1, √(1−p))`, `K₁ = diag(0, √p)` |
| `phase_flip` | `ρ → (1−p)ρ + p ZρZ` (`ρ₀₁ → (1−2p)ρ₀₁`) | `√(1−p) I`, `√p Z` |
| `depolarizing` | `ρ → (1−p)ρ + (p/3)(XρX + YρY + ZρZ)` | `√(1−p) I`, `√(p/3) X, Y, Z` |
| `amplitude_damping` (γ) | `ρ₁₁ → (1−γ)ρ₁₁`, `ρ₀₀ → ρ₀₀ + γρ₁₁`, `ρ₀₁ → √(1−γ)ρ₀₁` | `[1 0; 0 √(1−γ)]`, `[0 √γ; 0 0]` |
| `bit_flip` | `ρ → (1−p)ρ + p XρX` | `√(1−p) I`, `√p X` |

Values checked numerically on `|+⟩⟨+|` with p = 0.1 for the `apply_channel_*!`
functions, the VQC executor and the Enzyme wrapper (all three agree). Note the two
dephasing conventions: `dephasing` is the phase-damping channel (coherence factor
√(1−p)); `phase_flip` is the Pauli-Z channel (factor 1−2p). They coincide for
p_phase_flip = (1 − √(1−p))/2.

On a **state vector** (`ψ::Vector`) the same functions apply one stochastic Kraus
branch (Monte-Carlo wave-function unravelling); the trajectory average reproduces the
channel (e.g. dephasing p = 0.1: MCWF average ρ₀₁ = 0.4737 over 2·10⁵ trajectories vs
0.4743 exact).

## Lindblad dynamics

- Master equation `dρ/dt = −i[H, ρ] + Σ_k γ_k D[L_k]ρ`,
  `D[L]ρ = LρL† − ½{L†L, ρ}` (ħ = 1).
- `lindblad_dm_step!` / `apply_sigma_z_dissipator!`: `L_k = σ_z^(k)`, first-order
  Euler step `ρ ← UρU† + γ dt Σ_k D[σ_z^(k)]ρ`, which multiplies coherences of qubit k
  by `1 − 2γ dt`; hence coherence `∝ exp(−2γt)`. [physics suite "dephasing law"]
- `L = σ⁻` with rate γ: population `P(|1⟩) ∝ exp(−γt)` (T1 = 1/γ) and coherence
  `∝ exp(−γt/2)` (T2 = 2/γ), in both the density-matrix and the MCWF evolvers.
  [physics suite F-10]
- MCWF: non-Hermitian no-jump evolution with `H_eff = H − (i/2) Σ γ_k L_k†L_k`,
  jump probability `γ dt ⟨L†L⟩` per step; averages converge to the DM result
  (physics suite, batched and unbatched MCWF vs `exp(T𝓛)`).

## Classical shadows

- Random Pauli basis per qubit; the Y basis is measured as `H S†` then Z.
- Single-qubit snapshot `3 V†|s⟩⟨s|V − I`; estimators are unbiased (physics suite
  F-5…F-9 and the "shadows:" block). Outcomes and reconstructions are little-endian.

## Stabilizer Rényi entropy

- `M_n = log₂[ (1/d) Σ_P |⟨P⟩|^{2n} ] / (1 − n)`, `d = 2^N`, sum over all `4^N` Pauli
  strings (base-2 logarithm; `M₂(T|+⟩) = log₂(4/3)`). The ρ overloads use the
  pure-state formula (see their docstring for the mixed-state caveat).

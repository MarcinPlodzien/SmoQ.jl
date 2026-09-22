#!/usr/bin/env julia
#=
================================================================================
    test_physics_algorithms.jl - regression suite for the 2026-09-20 physics audit
================================================================================

One test per defect fixed in that audit. Every expected value is produced by an
INDEPENDENT dense reference built in this file from `kron` / `eigen` / `exp` -
never by another library function. Statistical tests use a fixed seed and state
their tolerance explicitly.

Run:    julia SmoQ_main/tests/test_physics_algorithms.jl
Exits non-zero if any check fails. stdlib (LinearAlgebra, Random, Printf,
Statistics, SparseArrays) plus the globally installed packages the library itself
loads (Enzyme via the VQC modules, ProgressMeter via the QRC modules).
AUDIT 2026-09-21 (L2) sections appended before SUMMARY: classical shadows, QFI/SRE/Bell,
Lindblad/QRC, VQC; Page formula updated to the exact Haar average.

CONVENTIONS ASSERTED HERE
  - little-endian: qubit q is bit q-1 of the state index
  - QFI: F_Q = 4 Var(J) with J = (1/2) sum_j sigma^(j), encoding U = exp(-i*th*G/2)
    => GHZ with J_z gives F_Q = N^2, product states give F_Q = N
================================================================================
=#

using LinearAlgebra, Random, Printf, Statistics, SparseArrays

const UTILS = normpath(joinpath(@__DIR__, "..", "utils", "cpu"))

# ==============================================================================
# 0. TEST HARNESS
# ==============================================================================
const NPASS = Ref(0); const NFAIL = Ref(0)

function check(name::AbstractString, err::Real, tol::Real; note::AbstractString="")
    ok = isfinite(err) && err <= tol
    ok ? NPASS[] += 1 : NFAIL[] += 1
    @printf("[%s] %-62s err=%10.3e  tol=%8.1e %s\n",
            ok ? "PASS" : "FAIL", name, err, tol, note)
    return ok
end

function check_true(name::AbstractString, ok::Bool; note::AbstractString="")
    ok ? NPASS[] += 1 : NFAIL[] += 1
    @printf("[%s] %-62s %s\n", ok ? "PASS" : "FAIL", name, note)
    return ok
end

section(s) = (println(); println("="^104); println("  ", s); println("="^104))

# ==============================================================================
# 1. INDEPENDENT DENSE REFERENCE (kron / eigen only)
# ==============================================================================
const I2R = ComplexF64[1 0; 0 1]
const SXR = ComplexF64[0 1; 1 0]
const SYR = ComplexF64[0 -im; im 0]
const SZR = ComplexF64[1 0; 0 -1]
paulir(s::Symbol) = s === :x ? SXR : s === :y ? SYR : s === :z ? SZR : I2R

"Single-qubit operator P on qubit q of N, LITTLE-ENDIAN (qubit 1 = LSB)."
function op_on(P::Matrix{ComplexF64}, q::Int, N::Int)
    M = ComplexF64[1;;]
    for k in N:-1:1
        M = kron(M, k == q ? P : I2R)
    end
    M
end

"G = sum_{j in qubits} sigma_s^(j)   (Pauli, no 1/2)"
function gen_sum(N::Int, qubits, s::Symbol)
    G = zeros(ComplexF64, 2^N, 2^N)
    for q in qubits; G .+= op_on(paulir(s), q, N); end
    G
end

"Dense partial trace keeping `keep` (1-indexed, little-endian)."
function ptrace_dense(rho::Matrix{ComplexF64}, keep::Vector{Int}, N::Int)
    tq = sort(setdiff(1:N, keep)); kp = sort(keep)
    dk, dt = 2^length(kp), 2^length(tq)
    idx(b, qs) = isempty(qs) ? 0 : sum(((b >> (i-1)) & 1) << (qs[i]-1) for i in 1:length(qs))
    out = zeros(ComplexF64, dk, dk)
    for a in 0:dk-1, b in 0:dk-1
        ia, ib = idx(a, kp), idx(b, kp); s = zero(ComplexF64)
        for t in 0:dt-1
            it = idx(t, tq); s += rho[(ia|it)+1, (ib|it)+1]
        end
        out[a+1, b+1] = s
    end
    out
end

"SLD quantum Fisher information  F = sum_mn 2|<m|drho|n>|^2/(lam_m+lam_n)."
function qfi_sld_ref(rho::Matrix{ComplexF64}, drho::Matrix{ComplexF64}; tol=1e-10)
    F = eigen(Hermitian((rho + rho')/2)); lam, V = F.values, F.vectors
    D = V' * drho * V; q = 0.0
    for m in 1:length(lam), n in 1:length(lam)
        s = lam[m] + lam[n]
        s > tol && (q += 2*abs2(D[m,n])/s)
    end
    q
end

"Reference subsystem QFI for U(th)=exp(-i*th*G/2) i.e. F = 4 Var(J)."
function ref_sub_qfi(psi::Vector{ComplexF64}, N::Int, genq, s::Symbol, keep::Vector{Int})
    J = gen_sum(N, genq, s) / 2
    rho = psi * psi'; drho = -im * (J*rho - rho*J)
    qfi_sld_ref(ptrace_dense(Matrix{ComplexF64}(rho), sort(keep), N),
                Matrix{ComplexF64}(ptrace_dense(Matrix{ComplexF64}(drho), sort(keep), N)))
end

haar_state(d::Int, rng) = (v = randn(rng, ComplexF64, d); v ./ norm(v))

"Qubit-reversal permutation matrix (big-endian <-> little-endian)."
function revperm(N::Int)
    P = zeros(ComplexF64, 2^N, 2^N)
    for i in 0:2^N-1
        r = sum(((i >> (k-1)) & 1) << (N-k) for k in 1:N)
        P[r+1, i+1] = 1
    end
    P
end

"Exact <psi|P|psi> for a Pauli string given as 0=I,1=X,2=Y,3=Z per qubit."
function exact_pauli(psi::Vector{ComplexF64}, N::Int, ps::Vector{Int})
    O = ComplexF64[1;;]
    for k in N:-1:1
        O = kron(O, ps[k] == 0 ? I2R : ps[k] == 1 ? SXR : ps[k] == 2 ? SYR : SZR)
    end
    real(psi' * O * psi)
end

# ==============================================================================
# 2. LOAD THE LIBRARY
# ==============================================================================
include(joinpath(UTILS, "cpuQuantumChannelGates.jl"));                using .CPUQuantumChannelGates
include(joinpath(UTILS, "cpuQuantumStateMeasurements.jl"))
include(joinpath(UTILS, "cpuClassicalShadows.jl"));                   using .CPUClassicalShadows
include(joinpath(UTILS, "cpuQuantumChannelLindbladianEvolutionDensityMatrix.jl"))
using .CPUQuantumChannelLindbladianEvolutionDensityMatrix
include(joinpath(UTILS, "cpuVariationalQuantumCircuitCostFunctions.jl"))
using .CPUVariationalQuantumCircuitCostFunctions
include(joinpath(UTILS, "cpuVariationalQuantumCircuitGradients.jl"))
using .CPUVariationalQuantumCircuitGradients

module QFIMOD; include(joinpath(normpath(joinpath(@__DIR__, "..", "utils", "cpu")),
                                "cpuQuantumFisherInformation.jl")); end
const QFI = QFIMOD.CPUQuantumFisherInformation

module SREBF; include(joinpath(normpath(joinpath(@__DIR__, "..", "utils", "cpu")),
                               "cpuStabilizerRenyiEntropyBruteForce.jl")); end
module SREFW; include(joinpath(normpath(joinpath(@__DIR__, "..", "utils", "cpu")),
                               "cpuStabilizerRenyiEntropyFastWalshHadamardTransform.jl")); end
const BF = SREBF.CPUStabilizerRenyiEntropyBruteForce
const FW = SREFW.CPUStabilizerRenyiEntropyFastWalshHadamardTransform

module MCWFMOD; include(joinpath(normpath(joinpath(@__DIR__, "..", "utils", "cpu")),
              "cpuQuantumChannelLindbladianEvolutionMonteCarloWaveFunction.jl")); end
const MCWF = MCWFMOD.CPUQuantumChannelLindbladianEvolutionMonteCarloWaveFunction

module BELLMOD
  include(joinpath(normpath(joinpath(@__DIR__, "..", "utils", "cpu")), "cpuQuantumChannelGates.jl"))
  include(joinpath(normpath(joinpath(@__DIR__, "..", "utils", "cpu")), "cpuQuantumStateManyBodyBellCorrelator.jl"))
end
const BELL = BELLMOD.CPUQuantumStateManyBodyBellCorrelator

# The Lindbladian evolver needs the coherent-evolution modules in Main.
include(joinpath(UTILS, "cpuHamiltonianBuilder.jl"));                        using .CPUHamiltonianBuilder
include(joinpath(UTILS, "cpuQuantumChannelUnitaryEvolutionExact.jl"))
include(joinpath(UTILS, "cpuQuantumChannelUnitaryEvolutionTrotter.jl"))
include(joinpath(UTILS, "cpuQuantumChannelUnitaryEvolutionChebyshev.jl"))
include(joinpath(UTILS, "cpuQuantumChannelLindbladianEvolution.jl"))
using .CPUQuantumChannelLindbladianEvolution

# ==============================================================================
# 3. QUANTUM FISHER INFORMATION
# ==============================================================================
section("QFI - convention, full state, subsystems, mixed states  (findings F-1..F-4)")

# F-2: convention. GHZ with J_z must give N^2, product states N.
let
    emax_g = 0.0; emax_p = 0.0
    for N in 2:6
        d = 2^N
        ghz = zeros(ComplexF64, d); ghz[1] = 1/sqrt(2); ghz[d] = 1/sqrt(2)
        pr = ComplexF64[1.0+0im]; for _ in 1:N; pr = kron(pr, ComplexF64[1,1]/sqrt(2)); end
        emax_g = max(emax_g, abs(QFI.get_qfi(ghz, N, collect(1:N), :z) - N^2))
        emax_p = max(emax_p, abs(QFI.get_qfi(pr,  N, collect(1:N), :z) - N))
    end
    check("F-2 GHZ with collective J_z gives F_Q = N^2 (N=2..6)", emax_g, 1e-12)
    check("F-2 product |+>^N gives F_Q = N   (SQL, N=2..6)",      emax_p, 1e-12)
end

# F-2: pure full-state QFI equals the dense 4 Var(J)
let
    rng = MersenneTwister(1001); emax = 0.0
    for N in 1:5, s in (:x, :y, :z)
        psi = haar_state(2^N, rng); J = gen_sum(N, 1:N, s)/2
        want = 4*real(psi'*J*J*psi - (psi'*J*psi)^2)
        emax = max(emax, abs(QFI.get_qfi(psi, N, collect(1:N), s) - want))
    end
    check("F-2 get_qfi(psi) == dense 4 Var(J), N=1..5, x/y/z", emax, 1e-12)
end

# F-2: encode_parameter really is exp(-i th G/2) (the convention F=4Var(J) assumes)
let
    rng = MersenneTwister(1002); emax = 0.0
    for N in 1:3, s in (:x, :y, :z)
        psi = haar_state(2^N, rng); th = 0.37; G = gen_sum(N, 1:N, s)
        out = QFI.encode_parameter(psi, th, N, collect(1:N), s)
        emax = max(emax, norm(out - exp(-im*th*G/2)*psi))
    end
    check("F-2 encode_parameter == exp(-i*th*G/2) (dense matrix exp)", emax, 1e-13)
end

# F-1: subsystem QFI for EVERY subset (non-prefix, non-contiguous included)
let
    rng = MersenneTwister(1003)
    for N in (4, 5)
        psi = haar_state(2^N, rng); emax = 0.0; nsub = 0
        for m in 1:(2^N - 2)
            keep = [q for q in 1:N if (m >> (q-1)) & 1 == 1]
            length(keep) == N && continue
            lib = QFI.get_qfi(psi, N, keep, :z; subsystem_qubits = keep)
            emax = max(emax, abs(lib - ref_sub_qfi(psi, N, keep, :z, keep))); nsub += 1
        end
        check("F-1 subsystem QFI vs dense SLD, ALL $nsub subsets at N=$N", emax, 1e-11)
    end
end

# F-1: generator on ALL qubits while keeping an arbitrary subset
let
    rng = MersenneTwister(1004); N = 4; psi = haar_state(2^N, rng); emax = 0.0
    for keep in ([1,3], [2,4], [1,4], [2,3], [1,2,4], [1,3,4])
        lib = QFI.get_qfi(psi, N, collect(1:N), :z; subsystem_qubits = keep)
        emax = max(emax, abs(lib - ref_sub_qfi(psi, N, collect(1:N), :z, keep)))
    end
    check("F-1 subsystem QFI, generator on all N, scattered kept sets", emax, 1e-11)
end

# F-3: get_qfi(rho) default must be the exact SLD, not a purified :variance
let
    rng = MersenneTwister(1005); emax_d = 0.0; emax_s = 0.0; emax_f = 0.0
    for N in 2:4
        p1 = haar_state(2^N, rng); p2 = haar_state(2^N, rng)
        rho = Matrix{ComplexF64}(0.6*(p1*p1') + 0.4*(p2*p2')); rho = (rho + rho')/2
        J = gen_sum(N, 1:N, :z)/2
        want = qfi_sld_ref(rho, Matrix{ComplexF64}(-im*(J*rho - rho*J)))
        emax_d = max(emax_d, abs(QFI.get_qfi(rho, N, collect(1:N), :z) - want))
        emax_s = max(emax_s, abs(QFI.get_qfi(rho, N, collect(1:N), :z; method=:sld) - want))
        emax_f = max(emax_f, abs(QFI.get_qfi_finite_diff(rho, N, collect(1:N), :z) - want))
    end
    check("F-3 get_qfi(rho) DEFAULT == dense SLD (mixed states)", emax_d, 1e-12)
    check("F-3 get_qfi(rho, method=:sld) == dense SLD",           emax_s, 1e-12)
    check("F-2 get_qfi_finite_diff(rho) == dense SLD (dth=1e-6)", emax_f, 1e-9)
end

# kernel handling: a pure rho has a huge kernel; SLD must still reduce to 4 Var(J)
let
    rng = MersenneTwister(1006); emax = 0.0
    for N in 2:4
        psi = haar_state(2^N, rng); J = gen_sum(N, 1:N, :z)/2
        want = 4*real(psi'*J*J*psi - (psi'*J*psi)^2)
        emax = max(emax, abs(QFI.get_qfi(Matrix{ComplexF64}(psi*psi'), N, collect(1:N), :z; method=:sld) - want))
    end
    check("SLD kernel handling: pure rho through :sld == 4 Var(J)", emax, 1e-11)
end

# F-4: the active-subspace fast path traces the LAST k qubits (docstring now says so)
let
    rng = MersenneTwister(1007); emax = 0.0; dth = 1e-6
    for N in 3:6, k in 1:N-1
        psi = haar_state(2^N, rng); gq = collect(1:N)
        pp = QFI.encode_parameter(psi,  dth, N, gq, :z)
        pm = QFI.encode_parameter(psi, -dth, N, gq, :z)
        fast = QFI.qfi_sld_active_subspace_finite_difference(psi, pp, pm, k, N; dθ=dth)
        emax = max(emax, abs(fast - ref_sub_qfi(psi, N, gq, :z, collect(1:(N-k)))))
    end
    check("F-4 active subspace traces LAST k qubits, vs dense SLD", emax, 1e-8,
          note="(finite-difference limited)")
end

# get_qfi and the active-subspace path must be in the SAME convention
let
    rng = MersenneTwister(1008); emax = 0.0; dth = 1e-6
    for N in 3:5
        psi = haar_state(2^N, rng); gq = collect(1:N)
        pp = QFI.encode_parameter(psi,  dth, N, gq, :z)
        pm = QFI.encode_parameter(psi, -dth, N, gq, :z)
        J = gen_sum(N, 1:N, :z)/2
        want = 4*real(psi'*J*J*psi - (psi'*J*psi)^2)
        emax = max(emax, abs(QFI.qfi_sld_active_subspace_finite_difference(psi, pp, pm, 0, N; dθ=dth) - want))
    end
    check("F-2 active subspace k=0 == dense 4 Var(J) (same convention)", emax, 1e-8)
end

# ==============================================================================
# 4. CLASSICAL SHADOWS
# ==============================================================================
section("Classical shadows - channel, estimator, reconstruction, purity  (F-5..F-9)")

let  # inverse measurement channel and the twirl identity
    emax = 0.0
    for b in 1:3, s in 0:1
        P = b == 1 ? SXR : b == 2 ? SYR : SZR
        emax = max(emax, norm(single_qubit_shadow(b, s) - (0.5*I2R + 1.5*(1-2s)*P)))
    end
    check("shadow inverse channel == 3|b><b| - I == I/2 + (3/2) e P", emax, 1e-13)

    rho1 = ComplexF64[0.6 0.2-0.1im; 0.2+0.1im 0.4]
    acc = zeros(ComplexF64, 2, 2)
    for b in 1:3, s in 0:1
        P = b == 1 ? SXR : b == 2 ? SYR : SZR
        acc .+= (1/3)*real(tr((I2R + (1-2s)*P)/2 * rho1)) .* single_qubit_shadow(b, s)
    end
    check("shadow twirl identity (1/3)sum_b,s p |S> == rho", norm(acc - rho1), 1e-13)
end

let  # unbiasedness + measured 3^k variance   (statistical: seed 20260920, M=200000)
    Random.seed!(20260920)
    rng = MersenneTwister(2001); N = 4; psi = haar_state(2^N, rng)
    M = 200_000; snaps = collect_shadows(psi, N, M)
    worst_sigma = 0.0
    for ps in ([3,0,0,0], [1,0,0,0], [0,0,0,2], [3,3,0,0], [1,2,0,0], [1,2,3,0], [1,1,2,3])
        k = count(!=(0), ps)
        est = get_expectation_value_from_shadows(snaps, ps, N)
        dev = abs(est - exact_pauli(psi, N, ps)) / sqrt(3.0^k / M)
        worst_sigma = max(worst_sigma, dev)
    end
    check("shadow estimator unbiased, |bias| in units of sqrt(3^k/M)", worst_sigma, 5.0,
          note="(M=200000, seed 20260920, 5-sigma)")

    relerr = 0.0
    for ps in ([3,0,0,0], [3,3,0,0], [3,3,3,0], [3,3,3,3])
        k = count(!=(0), ps)
        vals = Float64[]
        for s in snaps
            v = 1.0; ok = true
            for q in 1:N
                ps[q] == 0 && continue
                if s.bases[q] != ps[q]; ok = false; break; end
                v *= 3.0*(1 - 2*s.outcomes[q])
            end
            push!(vals, ok ? v : 0.0)
        end
        relerr = max(relerr, abs(var(vals) - 3.0^k)/3.0^k)
    end
    check("shadow single-snapshot variance == 3^k, k=1..4 (rel.)", relerr, 0.10,
          note="(M=200000, 10% tolerance)")
end

let  # F-5: reconstruction must NOT be qubit-reversed
    Random.seed!(20260920); N = 3
    psi = zeros(ComplexF64, 8); psi[2] = 1.0        # |q1=1,q2=0,q3=0>, little-endian
    rho_ex = psi*psi'; P = revperm(N); rho_rev = P*rho_ex*P'
    sn = collect_shadows(psi, N, 200_000)
    rk = reconstruct_density_matrix_shadows_kron(sn, N)
    rb = reconstruct_density_matrix_shadows_bitwise(sn, N)
    check("F-5 reconstruct_..._kron    == exact rho (asymmetric state)", norm(rk - rho_ex), 0.05,
          note="(M=200000; reversed would give 1.41)")
    check("F-5 reconstruct_..._bitwise == exact rho (asymmetric state)", norm(rb - rho_ex), 0.05)
    check_true("F-5 kron reconstruction is NOT the qubit-reversed rho",
               norm(rk - rho_ex) < norm(rk - rho_rev))

    # F-6: fidelity estimator on the same (non-symmetric) Haar state
    rng = MersenneTwister(2002); ph = haar_state(8, rng)
    snh = collect_shadows(ph, N, 200_000)
    check("F-6 estimate_fidelity_shadows(self) == 1", abs(estimate_fidelity_shadows(snh, ph, N) - 1.0), 0.05,
          note="(M=200000; reversed would give ~1/d=0.125)")
end

let  # F-7: purity constants
    Random.seed!(20260920)
    rng = MersenneTwister(2003); emax_pure = 0.0; emax_mixed = 0.0
    for N in 1:3
        pt = haar_state(2^N, rng)
        emax_pure = max(emax_pure, abs(estimate_purity_shadows(collect_shadows(pt, N, 4000), N) - 1.0))
        rm = Matrix{ComplexF64}(0.5*(pt*pt') + 0.5*Matrix{ComplexF64}(I, 2^N, 2^N)/2^N)
        emax_mixed = max(emax_mixed, abs(estimate_purity_shadows(collect_shadows(rm, N, 4000), N) - real(tr(rm*rm))))
    end
    check("F-7 estimate_purity_shadows, pure states (exact 1.0)", emax_pure, 0.10,
          note="(M=4000; old constants gave 3.8 at N=3)")
    check("F-7 estimate_purity_shadows, mixed states vs dense tr(rho^2)", emax_mixed, 0.12, note="(M=4000)")
end

let  # F-8: the mixed-state sampler must agree with the pure-state sampler
    Random.seed!(20260920); N = 3
    psi = zeros(ComplexF64, 8); psi[2] = 1.0       # |q1=1,q2=0,q3=0>
    sr = collect_shadows(Matrix{ComplexF64}(psi*psi'), N, 60_000)
    want = [1.0, 0.0, 0.0]; emax = 0.0
    for q in 1:3
        got = mean([s.outcomes[q] for s in sr if s.bases[q] == 3])
        emax = max(emax, abs(got - want[q]))
    end
    check("F-8 classical_shadow_snapshot(rho) marginals P(s=1|Z)", emax, 1e-12,
          note="(deterministic state; bug gave 0.67/0.00/0.33)")
end

let  # F-9: correlators must run and be unbiased
    Random.seed!(20260920)
    rng = MersenneTwister(2004); N = 4; psi = haar_state(2^N, rng)
    sn = collect_shadows(psi, N, 200_000)
    ok = true; means = (0.0,0.0,0.0)
    try; means, _ = shadow_mean_correlators(sn, N); catch; ok = false; end
    check_true("F-9 shadow_mean_correlators(PauliSnapshot) runs at all", ok)
    if ok
        want = Float64[]
        for (pi_, code) in ((:x,1), (:y,2), (:z,3))
            acc = 0.0
            for j in 1:N-1
                ps = zeros(Int, N); ps[j] = code; ps[j+1] = code
                acc += exact_pauli(psi, N, ps)
            end
            push!(want, acc/(N-1))
        end
        check("F-9 shadow_mean_correlators unbiased vs dense <PP>",
              maximum(abs.(collect(means) .- want)), 0.05, note="(M=200000)")
    end
end

# ==============================================================================
# 5. STABILIZER RENYI ENTROPY
# ==============================================================================
section("Stabilizer Renyi entropy - brute force and FWHT vs dense 4^N  (verified correct)")

let
    "Independent dense SRE: enumerate all 4^N Pauli strings with kron."
    function sre_ref(psi::Vector{ComplexF64}, N::Int, n::Int)
        s = 0.0
        for t in 0:(4^N - 1)
            tt = t; ls = Int[]
            for _ in 1:N; push!(ls, tt % 4); tt ÷= 4; end
            O = ComplexF64[1;;]
            for k in N:-1:1
                O = kron(O, ls[k] == 0 ? I2R : ls[k] == 1 ? SXR : ls[k] == 2 ? SYR : SZR)
            end
            s += abs2(real(psi' * O * psi))^n
        end
        log2(s / 2^N) / (1 - n)
    end
    rng = MersenneTwister(3001); eb = 0.0; ef = 0.0
    for N in 1:4, n in (2, 3, 4)
        psi = haar_state(2^N, rng); r = sre_ref(psi, N, n)
        eb = max(eb, abs(BF.get_stabilizer_renyi_entropy(psi; n=n) - r))
        ef = max(ef, abs(FW.get_stabilizer_renyi_entropy(psi; n=n) - r))
    end
    check("SRE brute force == dense 4^N enumeration (N=1..4, n=2,3,4)", eb, 1e-12)
    check("SRE FWHT        == dense 4^N enumeration (N=1..4, n=2,3,4)", ef, 1e-12)

    emax = 0.0
    for N in 1:5
        d = 2^N
        z = zeros(ComplexF64, d); z[1] = 1
        p = ones(ComplexF64, d)/sqrt(d)
        g = zeros(ComplexF64, d); g[1] = 1/sqrt(2); g[d] = 1/sqrt(2)
        for st in (z, p, g)
            emax = max(emax, abs(BF.get_stabilizer_renyi_entropy(st; n=2)),
                             abs(FW.get_stabilizer_renyi_entropy(st; n=2)))
        end
    end
    check("SRE of stabilizer states (|0..0>,|+..+>,GHZ) is exactly 0", emax, 1e-12)

    tp = ComplexF64[1, exp(im*pi/4)]/sqrt(2)
    check("SRE log base: M2(T|+>) == log2(4/3) (brute force)",
          abs(BF.get_stabilizer_renyi_entropy(tp; n=2) - log2(4/3)), 1e-13)
    check("SRE log base: M2(T|+>) == log2(4/3) (FWHT)",
          abs(FW.get_stabilizer_renyi_entropy(tp; n=2) - log2(4/3)), 1e-13)
end

# ==============================================================================
# 6. LINDBLAD
# ==============================================================================
section("Lindblad - dephasing law, trace/hermiticity/positivity, MCWF vs DM  (F-10)")

let  # density-matrix pure dephasing: coherence must decay as exp(-2 gamma t)
    g = 0.3; T = 2.0; dt = 1e-4; nst = Int(round(T/dt))
    rho = ComplexF64[0.5 0.5; 0.5 0.5]; U = Matrix{ComplexF64}(I, 2, 2)
    for _ in 1:nst; lindblad_dm_step!(rho, U, 1, g, dt); end
    check("Lindblad DM dephasing coherence == 0.5*exp(-2*gamma*T)",
          abs(real(rho[1,2]) - 0.5*exp(-2g*T)), 5e-5, note="(dt=1e-4, first-order Euler)")
    check("Lindblad DM preserves trace", abs(real(tr(rho)) - 1.0), 1e-12)
    check("Lindblad DM preserves hermiticity", norm(rho - rho'), 1e-14)
    check_true("Lindblad DM stays positive semidefinite",
               minimum(eigvals(Hermitian((rho + rho')/2))) > -1e-12)
end

let  # sigma_z MCWF module vs the analytic dephasing law (statistical, seed fixed)
    Random.seed!(20260920)
    g = 0.2; dt = 1e-3; T = 2.0; nst = Int(T/dt); N = 2; ntraj = 4000
    psi0 = ComplexF64[1,1,1,1]/2; U = Matrix{ComplexF64}(I, 4, 4)
    acc = zeros(ComplexF64, 4, 4)
    for _ in 1:ntraj
        psi = copy(psi0)
        for _ in 1:nst; MCWF.lindblad_mcwf_step!(psi, U, N, g, dt); end
        acc .+= psi*psi'
    end
    got = real(acc[1,2]/ntraj); want = 0.25*exp(-2g*T)
    check("MCWF(sigma_z) coherence == analytic 0.25*exp(-2*gamma*T)", abs(got - want), 0.012,
          note="(4000 traj, ~3.5 sigma)")
end

let  # F-10: sigma^- MCWF must reproduce BOTH the T1 and the T2 law
    hp = HamiltonianParams(1, CouplingTerm[], CouplingTerm[], FieldTerm[])
    g = 0.5; dt = 1e-3; T = 2.0; nst = Int(T/dt); ntraj = 20_000
    ev = CPUQuantumChannelLindbladianEvolution.LindbladianEvolver(
        1, dt, [create_jump_operator(:sigma_minus; qubit=1, γ=g)], :exact,
        nothing, Matrix{ComplexF64}(I,2,2), hp, nothing,
        Union{SparseMatrixCSC{ComplexF64},Nothing}[nothing],
        Union{SparseMatrixCSC{ComplexF64},Nothing}[nothing])
    Random.seed!(20260920)
    p1 = 0.0; coh = 0.0
    for _ in 1:ntraj
        psi = ComplexF64[1,1]/sqrt(2)
        for _ in 1:nst; lindbladian_evolve_mcwf!(psi, ev); end
        p1 += abs2(psi[2]); coh += real(psi[1]*conj(psi[2]))
    end
    p1 /= ntraj; coh /= ntraj
    check("F-10 MCWF(sigma^-) T1: p1(T) == 0.5*exp(-gamma*T)", abs(p1 - 0.5*exp(-g*T)), 0.012,
          note="(20000 traj, ~4 sigma; bug gave 0.3013)")
    check("F-10 MCWF(sigma^-) T2: coherence == 0.5*exp(-gamma*T/2)", abs(coh - 0.5*exp(-g*T/2)), 0.012,
          note="(20000 traj)")

    rho = ComplexF64[0.5 0.5; 0.5 0.5]
    for _ in 1:nst; lindbladian_evolve_dm!(rho, ev); end
    check("F-10 DM(sigma^-) T1 == analytic", abs(real(rho[2,2]) - 0.5*exp(-g*T)), 5e-4)
    check("F-10 DM(sigma^-) T2 == analytic", abs(real(rho[1,2]) - 0.5*exp(-g*T/2)), 5e-4)
    check("F-10 MCWF and DM agree on p1 (within MC error)", abs(p1 - real(rho[2,2])), 0.012)
end

let  # F-12: :custom jump operators must not throw, and must match sigma^-
    hp = HamiltonianParams(1, CouplingTerm[], CouplingTerm[], FieldTerm[])
    g = 0.5; dt = 1e-3
    mk(op) = CPUQuantumChannelLindbladianEvolution.LindbladianEvolver(
        1, dt, [op], :exact, nothing, Matrix{ComplexF64}(I,2,2), hp, nothing,
        Union{SparseMatrixCSC{ComplexF64},Nothing}[nothing],
        Union{SparseMatrixCSC{ComplexF64},Nothing}[nothing])
    ok = true; err = Inf
    try
        evc = mk(create_jump_operator(:custom; qubit=1, γ=g, matrix=ComplexF64[0 1; 0 0]))
        evm = mk(create_jump_operator(:sigma_minus; qubit=1, γ=g))
        rc = ComplexF64[0.5 0.5; 0.5 0.5]; rm = ComplexF64[0.5 0.5; 0.5 0.5]
        for _ in 1:500; lindbladian_evolve_dm!(rc, evc); lindbladian_evolve_dm!(rm, evm); end
        err = norm(rc - rm)
        psic = ComplexF64[1,1]/sqrt(2)
        for _ in 1:10; lindbladian_evolve_mcwf!(psic, evc); end
        ok = isfinite(norm(psic)) && abs(norm(psic) - 1) < 1e-12
    catch; ok = false; end
    check_true("F-12 :custom jump operator runs (was UndefVarError)", ok)
    check("F-12 :custom L=[0 1;0 0] DM == :sigma_minus DM", err, 1e-13)
end

let  # F-11: _embed_operator must be little-endian
    N = 3
    emb = CPUQuantumChannelLindbladianEvolution._embed_operator(SZR, 1, N)
    check("F-11 _embed_operator(sigma_z, qubit 1, N=3) is LITTLE-endian",
          norm(Matrix(emb) - op_on(SZR, 1, N)), 1e-14)
end

# ==============================================================================
# 7. VARIATIONAL QUANTUM CIRCUITS
# ==============================================================================
section("VQC - gate conventions, parameter shift, autodiff fallback, costs  (F-13)")

let  # every parameterised gate must be exp(-i th P / 2)
    rng = MersenneTwister(4001); N = 3; th = 0.41; emax = 0.0
    psi = haar_state(2^N, rng)
    for (f, P) in ((v -> apply_rx_psi!(v,2,th,N),      op_on(SXR,2,N)),
                   (v -> apply_ry_psi!(v,2,th,N),      op_on(SYR,2,N)),
                   (v -> apply_rz_psi!(v,2,th,N),      op_on(SZR,2,N)),
                   (v -> apply_rxx_psi!(v,1,3,th,N),   op_on(SXR,1,N)*op_on(SXR,3,N)),
                   (v -> apply_ryy_psi!(v,1,3,th,N),   op_on(SYR,1,N)*op_on(SYR,3,N)),
                   (v -> apply_rzz_psi!(v,1,3,th,N),   op_on(SZR,1,N)*op_on(SZR,3,N)))
        v = copy(psi); f(v); emax = max(emax, norm(v - exp(-im*th*P/2)*psi))
    end
    check("VQC rx/ry/rz/rxx/ryy/rzz == dense exp(-i*th*P/2)", emax, 1e-13)
end

let  # parameter shift vs an ANALYTIC dense gradient (product rule, no finite differences)
    rng = MersenneTwister(4002); N = 3; psi0 = haar_state(2^N, rng)
    O = op_on(SZR,1,N)*op_on(SZR,3,N)
    gens = [op_on(SYR,1,N), op_on(SZR,2,N), op_on(SZR,1,N)*op_on(SZR,2,N),
            op_on(SXR,3,N), op_on(SYR,2,N)*op_on(SYR,3,N), op_on(SZR,1,N)]
    cost(th) = (v = copy(psi0);
        apply_ry_psi!(v,1,th[1],N); apply_rz_psi!(v,2,th[2],N); apply_rzz_psi!(v,1,2,th[3],N);
        apply_rx_psi!(v,3,th[4],N); apply_ryy_psi!(v,2,3,th[5],N); apply_rz_psi!(v,1,th[6],N);
        real(v'*O*v))
    function grad_exact(th)
        Us = [exp(-im*th[k]*gens[k]/2) for k in 1:6]
        g = zeros(6)
        for k in 1:6
            v = copy(psi0)
            for j in 1:6
                v = Us[j]*v
                j == k && (v = (-im*gens[k]/2)*v)   # d/dth of the k-th factor
            end
            w = copy(psi0); for j in 1:6; w = Us[j]*w; end
            g[k] = 2*real(w'*O*v)
        end
        g
    end
    th = randn(MersenneTwister(4003), 6)
    ge = grad_exact(th)
    gps = calculate_gradients_parameter_shift(cost, th)
    check("VQC parameter shift == analytic dense gradient", maximum(abs.(gps - ge)), 1e-10)

    emax = 0.0
    for s in (pi/2, pi/3, pi/4, 0.7)
        emax = max(emax, maximum(abs.(calculate_gradients_parameter_shift(cost, th; shift=s) - ge)))
    end
    check("VQC parameter-shift prefactor 1/(2 sin s) exact for any s", emax, 1e-10)

    # F-13: the default entry point must return a gradient, not throw
    ok = true; ed = Inf
    try; ed = maximum(abs.(calculate_gradients(cost, th) - ge)); catch; ok = false; end
    check_true("F-13 calculate_gradients (default) does not throw", ok)
    ok && check("F-13 calculate_gradients (default) == analytic gradient", ed, 1e-10)

    check("VQC central finite differences == analytic gradient",
          maximum(abs.(calculate_gradients_finite_difference(cost, th; ε=1e-5) - ge)), 1e-9)
end

let  # cost functions
    rng = MersenneTwister(4004); e1 = 0.0; e2 = 0.0
    for N in 2:4
        psi = haar_state(2^N, rng)
        for (p, P) in ((:x,SXR), (:y,SYR), (:z,SZR))
            for k in 1:N
                e1 = max(e1, abs(local_observable_cost(psi, k, N, p) - real(psi'*op_on(P,k,N)*psi)))
            end
            for i in 1:N, j in 1:N
                i == j && continue
                got = expectation_cost(psi, [1.0], [[p,p]], [[i,j]], N)
                e2 = max(e2, abs(got - real(psi'*(op_on(P,i,N)*op_on(P,j,N))*psi)))
            end
        end
    end
    check("VQC local_observable_cost == dense <sigma_k>", e1, 1e-13)
    check("VQC expectation_cost 2-body == dense <P_i P_j>", e2, 1e-13)
end

# ==============================================================================
# 8. MANY-BODY BELL CORRELATOR
# ==============================================================================
section("Bell correlator - fast path vs dense operator, GHZ limit")

let
    rng = MersenneTwister(5001); emax = 0.0
    for N in 2:4
        psi = haar_state(2^N, rng); ang = randn(rng, 2N)
        # dense reference: B = prod_j U_j sigma^+_j U_j^dag, U = Rz(phi)Ry(theta)
        B = ComplexF64[1;;]
        for k in N:-1:1
            th, ph = ang[2k-1], ang[2k]
            U = exp(-im*ph*SZR/2) * exp(-im*th*SYR/2)
            B = kron(B, U * ComplexF64[0 0; 1 0] * U')
        end
        emax = max(emax, abs(BELL.bell_expectation_fast(psi, ang) - (psi'*B*psi)))
    end
    check("Bell bell_expectation_fast == dense tensor-product operator", emax, 1e-12)

    emax2 = 0.0
    for N in 3:5
        d = 2^N; ghz = zeros(ComplexF64, d); ghz[1] = 1/sqrt(2); ghz[d] = 1/sqrt(2)
        E = abs2(BELL.bell_expectation_fast(ghz, zeros(2N)))
        emax2 = max(emax2, abs(BELL.compute_Q_bell(E, N) - (N - 2)))
    end
    check("Bell Q_bell(GHZ) == N - 2 (max), N=3..5", emax2, 1e-12)
end

# ==============================================================================
# 9. PAGE FORMULA FOR F_A / F_0
# ==============================================================================
section("Page formula F_A/F_0 - exact closed form vs Haar numerics")

#=
 Protocol behind these numbers (the one the scrambler demo runs):
   psi0 ~ Haar on C^{2^N};  phi0 = G psi0;  F0 = 4 Var(G);
   (psi,phi) <- evolve_subspace_haar(psi0,phi0)  [Haar scrambler on state AND generator]
   A = qubits 1..K (rows of reshape(psi, 2^K, 2^(N-K))), F_A = SLD QFI of rho_A.
 The ratio is then independent of the generator. Stored values below were measured
 with an independent dense SLD implementation over M realizations (se quoted).
 CAVEAT: without the scrambler the ratio IS generator dependent - do not reuse
 these numbers for a fixed-support generator.
=#
const PAGE_N8 = (M = 6000,
    K  = [1, 2, 3, 4, 5, 6, 7, 8],
    R  = [0.00595209, 0.02959865, 0.12380052, 0.50013248, 0.87652688, 0.97055727, 0.99415949, 1.0],
    SE = [6.3e-5, 1.4e-4, 2.7e-4, 4.0e-4, 2.7e-4, 1.4e-4, 6.0e-5, 0.0])
const PAGE_N10 = (M = 1500,
    K  = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    R  = [0.00151524, 0.00744397, 0.03081262, 0.12466821, 0.50044735,
          0.87581243, 0.96930309, 0.99274663, 0.99856996, 1.0],
    SE = [3.2e-5, 6.9e-5, 1.4e-4, 2.6e-4, 4.0e-4, 2.7e-4, 1.4e-4, 6.8e-5, 3.2e-5, 0.0])

# AUDIT 2026-09-21: the 2026-09-20 "corrected" form d(dA^2-1)/(2(d^2-1)) was itself off by the
# factor d/(d+1) (50 sigma at N=4). Exact Haar average (confirmed by independent numerics at
# N=2..6, 4e5 realizations, all K within 1.6 sigma; AUDIT_04 and AUDIT_05):
#   R = (dA^2-1)/(2(d-1))            if dA <= dB
#   R = 1 - (dB^2-1)/(2(d-1))        if dA >  dB        (d = dA*dB, dA = 2^K kept)
# It is exactly 1/2 at dA = dB and satisfies R(K) + R(N-K) = 1 exactly.
const PAGE_SMALL = (M = 400_000,    # AUDIT 2026-09-21: fresh independent numerics (N=4: 4e5, N=5,6: 1e5)
    NK = [(4,1), (4,2), (4,3), (5,1), (5,2), (5,3), (5,4), (6,1), (6,2), (6,3), (6,4), (6,5)],
    R  = [0.10008, 0.49973, 0.89995, 0.04843, 0.24170, 0.75808, 0.95167,
          0.02391, 0.11907, 0.49987, 0.88082, 0.97620],
    SE = [1.2e-4, 2.0e-4, 1.2e-4, 1.2e-4, 2.4e-4, 2.4e-4, 1.2e-4,
          6e-5, 1.3e-4, 2.0e-4, 1.3e-4, 6e-5])
page_small(dA, dB) = (dA^2 - 1)/(2*(dA*dB - 1))
function page_ratio(N::Int, K::Int)
    K == 0 && return 0.0
    K == N && return 1.0
    dK = BigFloat(2)^K; dR = BigFloat(2)^(N - K)
    Float64(dK <= dR ? page_small(dK, dR) : 1 - page_small(dR, dK))
end
# the superseded 2026-09-20 form (f_small = d(dA^2-1)/(2(d^2-1))), kept only to prove it fails
f_small_old(dA, dB) = 0.5*(dA*dB*(dA^2 - 1))/(dA^2*dB^2 - 1)
page_ratio_old(N, K) = (dK = 2.0^K; dR = 2.0^(N-K); dK <= dR ? f_small_old(dK, dR) : 1 - f_small_old(dR, dK))
# the superseded published branch, kept here only to prove it is the one that fails
function g_large_old(dA, dB)
    d = dA*dB
    Float64((dA^3*(dB^2-1)*(dB*(2d+9) + dA*(-3dA^2 + d + 15)))/(2*(d^2-1)*(d+2)*(d+3)))
end

let  # small N: the only regime where the d/(d+1) factor is resolvable
    zmax = 0.0; zold = 0.0
    for (i, (N, K)) in enumerate(PAGE_SMALL.NK)
        zmax = max(zmax, abs(page_ratio(N, K) - PAGE_SMALL.R[i]) / PAGE_SMALL.SE[i])
        zold = max(zold, abs(page_ratio_old(N, K) - PAGE_SMALL.R[i]) / PAGE_SMALL.SE[i])
    end
    check("Page exact form vs fresh Haar numerics N=4..6 (max |z|)", zmax, 3.0)
    check_true("Page 2026-09-20 form d(dA^2-1)/(2(d^2-1)) REALLY fails at small N (max |z| = $(round(zold, digits=1)))",
               zold > 10.0)
end

for (N, T) in ((8, PAGE_N8), (10, PAGE_N10))
    zmax = 0.0
    for (i, K) in enumerate(T.K)
        T.SE[i] > 0 || continue
        zmax = max(zmax, abs(page_ratio(N, K) - T.R[i]) / T.SE[i])
    end
    check("Page exact form vs stored Haar numerics, N=$N (max |z|)", zmax, 3.0, note="(M=$(T.M))")

    tol = N == 8 ? 3.0e-3 : 1.5e-3
    eold = 0.0
    for (i, K) in enumerate(T.K)
        K <= N - K && continue
        K == N && continue
        eold = max(eold, abs(g_large_old(Float64(2)^(N-K), Float64(2)^K) - T.R[i]))
    end
    check_true("Page superseded g_large REALLY does not fit, N=$N (max dev $(round(eold, digits=4)))",
               eold > 10*tol)
end

let  # complementarity R(K) + R(N-K) == 1 and the exact midpoint 1/2
    emax = 0.0
    for N in (4, 6, 8, 10, 12, 16, 20), K in 1:(N-1)
        emax = max(emax, abs(page_ratio(N, K) + page_ratio(N, N-K) - 1))
    end
    check("Page exact form: R(K) + R(N-K) = 1 exactly (all K)", emax, 1e-12)
    emid = maximum(abs(page_ratio(N, N÷2) - 0.5) for N in (4, 6, 8, 10, 12, 16, 20))
    check("Page exact form at K = N/2 is exactly 1/2", emid, 1e-12)
end

let  # large-N asymptote 1 - 2^(N-2K-1), which the repo's stored numerics converge to
    emax = 0.0
    for (N, K, want) in ((20, 11, 0.875), (20, 12, 0.96875), (20, 13, 0.9921875),
                         (16,  9, 0.875), (16, 10, 0.96875))
        emax = max(emax, abs(page_ratio(N, K) - want))
    end
    check("Page exact form -> 1 - 2^(N-2K-1) at large N", emax, 2e-4)
end

# ==============================================================================
# AUDIT 2026-09-21 (L2): classical shadows - full re-check (Pauli, local & global Clifford)
# relies on check, check_true, section, haar_state, I2R/SXR/SYR/SZR and CPUClassicalShadows
# ==============================================================================
section("AUDIT 2026-09-21 - classical shadows: Y basis, samplers, purity U-statistic, Clifford ordering")

const SH_H  = ComplexF64[1 1; 1 -1] / sqrt(2)
const SH_SD = ComplexF64[1 0; 0 -im]
sh_lek(ops) = (M = ComplexF64[1;;]; for k in length(ops):-1:1; M = kron(M, ops[k]); end; M)  # qubit 1 = LSB
sh_pauli(ps) = sh_lek([p == 0 ? I2R : p == 1 ? SXR : p == 2 ? SYR : SZR for p in ps])
sh_ket(s) = s == 0 ? ComplexF64[1, 0] : ComplexF64[0, 1]
"measurement rotation for basis b (1=X: H, 2=Y: H S', 3=Z: I)"
sh_rot(b) = b == 1 ? SH_H : b == 2 ? SH_H * SH_SD : I2R
"first-principles single-qubit shadow 3 V'|s><s|V - I"
sh_1q(b, s) = (V = sh_rot(b); 3 * (V' * (sh_ket(s) * sh_ket(s)') * V) - I2R)
sh_snap(bs, ss) = sh_lek([sh_1q(bs[k], ss[k]) for k in eachindex(bs)])
sh_randrho(d, rng) = (A = randn(rng, ComplexF64, d, d); R = A * A'; Matrix{ComplexF64}(R / tr(R)))

let  # Y convention: |+i> measured in the Y basis must always give s = 0 (psi and rho samplers)
    Random.seed!(2101)
    psi = vec(sh_lek([sh_ket(0), ComplexF64[1, im] / sqrt(2), sh_ket(1)]))   # q1=|0>, q2=|+i>, q3=|1>
    sp = collect_shadows(psi, 3, 6000); sr = collect_shadows(Matrix(psi * psi'), 3, 6000)
    f(sn, q, b) = mean(s.outcomes[q] for s in sn if s.bases[q] == b)
    err = max(f(sp, 2, 2), f(sr, 2, 2), f(sp, 1, 3), f(sr, 1, 3), 1 - f(sp, 3, 3), 1 - f(sr, 3, 3))
    check("shadows: |+i> in Y basis -> s=0, |0>,|1> in Z basis (psi & rho)", err, 0.0)
    check("shadows: single_qubit_shadow == 3 V'|s><s|V - I, V = H S' for Y",
          maximum(norm(single_qubit_shadow(b, s) - sh_1q(b, s)) for b in 1:3, s in 0:1), 1e-14)
end

let  # sampler: conditional outcome frequencies P(s|b) vs exact, psi AND full-rank rho, N=3
    rng = MersenneTwister(2102); Random.seed!(2102); zmax = 0.0
    for kind in (:psi, :rho)
        st = kind == :psi ? haar_state(8, rng) : sh_randrho(8, rng)
        R = kind == :psi ? st * st' : st
        sn = collect_shadows(st, 3, 120_000)
        cnt = Dict{Tuple{Vector{Int},Vector{Int}},Int}(); nb = Dict{Vector{Int},Int}()
        for s in sn
            cnt[(s.bases, s.outcomes)] = get(cnt, (s.bases, s.outcomes), 0) + 1
            nb[s.bases] = get(nb, s.bases, 0) + 1
        end
        for (bs, n) in nb, idx in 0:7
            ss = [(idx >> (k-1)) & 1 for k in 1:3]
            P = sh_lek([sh_rot(bs[k])' * (sh_ket(ss[k]) * sh_ket(ss[k])') * sh_rot(bs[k]) for k in 1:3])
            p = real(tr(R * P)); c = get(cnt, (bs, ss), 0)
            zmax = max(zmax, abs(c - n * p) / sqrt(max(n * p * (1 - p), 1e-12)))
        end
    end
    check("shadows: sampler P(s|b) vs exact, psi & rho, N=3 (max |z| over 432 cells)", zmax, 4.0)
end

let  # deterministic identities of every Pauli-shadow estimator vs dense snapshot matrices
    rng = MersenneTwister(2103); ek = 0.0; eb = 0.0; ep = 0.0; ef = 0.0; ee = 0.0
    for N in 1:4
        M = 30
        sn = [PauliSnapshot(rand(rng, 1:3, N), rand(rng, 0:1, N)) for _ in 1:M]
        mats = [sh_snap(s.bases, s.outcomes) for s in sn]; ref = sum(mats) / M
        ek = max(ek, norm(reconstruct_density_matrix_shadows_kron(sn, N) - ref))
        eb = max(eb, norm(reconstruct_density_matrix_shadows_bitwise(sn, N) - ref))
        u = 0.0; for i in 1:M-1, j in i+1:M; u += real(tr(mats[i] * mats[j])); end
        ep = max(ep, abs(estimate_purity_shadows(sn, N) - u / (M * (M - 1) / 2)))
        psi = haar_state(2^N, rng)
        ef = max(ef, abs(estimate_fidelity_shadows(sn, psi, N) - real(psi' * ref * psi)))
        for _ in 1:10
            ps = rand(rng, 0:3, N)
            ee = max(ee, abs(get_expectation_value_from_shadows(sn, ps, N) - real(tr(ref * sh_pauli(ps)))))
        end
    end
    check("shadows: reconstruct_kron    == dense (1/M) sum of snapshots, N=1..4", ek, 1e-13)
    check("shadows: reconstruct_bitwise == dense (1/M) sum of snapshots, N=1..4", eb, 1e-13)
    check("shadows: estimate_purity == U-statistic over distinct pairs of dense snapshots", ep, 1e-12)
    check("shadows: estimate_fidelity == <psi|rho*|psi> (dense)", ef, 1e-13)
    check("shadows: <P> estimator == tr(rho* P), random X/Y/Z strings", ee, 1e-13)
end

let  # purity estimator is UNBIASED for pure and mixed states, N = 1..4; old constants are not
    rng = MersenneTwister(2104); Random.seed!(2104); zmax = 0.0; zold = 0.0
    old(sn, N) = (t = 0.0; n = 0; for a in 1:length(sn)-1, b in a+1:length(sn)
                    p = 1.0
                    for j in 1:N
                        p *= sn[a].bases[j] == sn[b].bases[j] ?
                             (sn[a].outcomes[j] == sn[b].outcomes[j] ? 6.0 : -3.0) : 1.0
                    end
                    t += p; n += 1
                  end; t / n)
    for N in 1:4, kind in (:pure, :mixed)
        st = kind == :pure ? haar_state(2^N, rng) : sh_randrho(2^N, rng)
        R = kind == :pure ? st * st' : st; ex = real(tr(R * R))
        B = 300; e = zeros(B); eo = zeros(B)
        for r in 1:B
            sn = collect_shadows(st, N, 150)
            e[r] = estimate_purity_shadows(sn, N); eo[r] = old(sn, N)
        end
        zmax = max(zmax, abs(mean(e) - ex) / (std(e) / sqrt(B)))
        zold = max(zold, abs(mean(eo) - ex) / (std(eo) / sqrt(B)))
    end
    check("shadows: purity U-statistic unbiased, pure & mixed, N=1..4 (max |bias|/se)", zmax, 3.5)
    check_true("shadows: old constants 6/-3/1 REALLY biased (max |bias|/se = $(round(zold, digits=1)))", zold > 10)
end

let  # correlator helpers: diagonal of two-point matrix, three-body statistical errors
    rng = MersenneTwister(2105); N = 4; M = 60
    sn = [PauliSnapshot(rand(rng, 1:3, N), rand(rng, 0:1, N)) for _ in 1:M]
    C = estimate_two_point_correlators(sn, N; pauli=:Y)
    ref = sum(sh_snap(s.bases, s.outcomes) for s in sn) / M
    eoff = maximum(abs(C[i, j] - real(tr(ref * sh_pauli([k in (i, j) ? 2 : 0 for k in 1:N]))))
                   for i in 1:N, j in 1:N if i != j)
    check("shadows: two-point <Y_i Y_j> off-diagonal == dense", eoff, 1e-13)
    check("shadows: two-point diagonal == <P_i^2> = 1 (was <P_i>)", maximum(abs(C[i, i] - 1) for i in 1:N), 0.0)
    (m3, s3) = shadow_mean_three_body_correlators(sn, N)
    per = [mean(real(tr(sh_snap(s.bases, s.outcomes) * sh_pauli([k in (i, i+1, i+2) ? 3 : 0 for k in 1:N])))
                for i in 1:N-2) for s in sn]
    check("shadows: three-body mean <ZZZ> and its statistical s.e. == dense per-snapshot values",
          max(abs(m3[3] - mean(per)), abs(s3[3] - std(per) / sqrt(M))), 1e-13)
    sn3 = [PauliSnapshot(s.bases[1:3], s.outcomes[1:3]) for s in sn]
    check_true("shadows: three-body stds finite at N=3 (was NaN)", all(isfinite, shadow_mean_three_body_correlators(sn3, 3)[2]))
end

let  # local-Clifford & global-Clifford paths are LITTLE-endian (were qubit-reversed)
    rng = MersenneTwister(2106); Random.seed!(2106); C24 = SINGLE_QUBIT_CLIFFORDS
    shc(c, b) = 3 * (C24[c]' * (sh_ket(b) * sh_ket(b)') * C24[c]) - I2R
    erec = 0.0; eobs = 0.0; eU = 0.0; egobs = 0.0
    for N in 2:4
        sn = [CliffordSnapshot(rand(rng, 1:24, N), rand(rng, 0:1, N)) for _ in 1:20]
        ref = sum(sh_lek([shc(s.clifford_indices[k], s.outcomes[k]) for k in 1:N]) for s in sn) / 20
        erec = max(erec, norm(reconstruct_density_matrix_clifford(sn, N) - ref))
        o = estimate_local_observables(sn, N)
        eobs = max(eobs, maximum(abs(o.Y[j] - real(tr(ref * sh_pauli([k == j ? 2 : 0 for k in 1:N])))) for j in 1:N))
        circ = sample_random_global_clifford(N)
        U = Matrix{ComplexF64}(I, 2^N, 2^N)
        for g in circ.gates
            if g[1] == :CNOT
                G = zeros(ComplexF64, 2^N, 2^N)
                for i in 0:2^N-1; j = ((i >> (g[2]-1)) & 1) == 1 ? i ⊻ (1 << (g[3]-1)) : i; G[j+1, i+1] = 1; end
            else
                G = sh_lek([k == g[2] ? (g[1] == :H ? SH_H : ComplexF64[1 0; 0 im]) : I2R for k in 1:N])
            end
            U = G * U
        end
        eU = max(eU, norm(build_global_clifford_unitary(circ) - U))
        gs = [GlobalCliffordSnapshot(sample_random_global_clifford(N), rand(rng, 0:1, N)) for _ in 1:10]
        gref = reconstruct_density_matrix_global_clifford(gs, N)
        og = estimate_local_observables(gs, N)
        egobs = max(egobs, maximum(abs(og.X[j] - real(tr(gref * sh_pauli([k == j ? 1 : 0 for k in 1:N])))) for j in 1:N))
    end
    check("shadows: reconstruct_density_matrix_clifford little-endian (was reversed)", erec, 1e-13)
    check("shadows: estimate_local_observables(CliffordSnapshot) == tr(rho* Y_j)", eobs, 1e-13)
    check("shadows: build_global_clifford_unitary H/S/CNOT all little-endian", eU, 1e-12)
    check("shadows: estimate_local_observables(GlobalClifford) == tr(rho* X_j) (was X_{N+1-j})", egobs, 1e-12)
end

let  # global-Clifford ensemble ~ 2-design: measurement channel M(P) = P/(d+1), N = 1, 2
    Random.seed!(2107); zmax = 0.0
    for N in 1:2, ps in ([1, 0], [2, 0], [3, 3], [2, 1])
        pp = ps[1:N]; all(pp .== 0) && continue
        d = 2^N; P = sh_pauli(pp); K = 8000; acc = zeros(ComplexF64, d, d); acc2 = zeros(d, d)
        for _ in 1:K
            U = build_global_clifford_unitary(sample_random_global_clifford(N))
            Φ = zeros(ComplexF64, d, d)
            for b in 1:d; v = conj(U[b, :]); Φ += real(v' * P * v) * (v * v'); end
            acc += Φ; acc2 += abs2.(Φ - P / (d + 1))
        end
        acc /= K; se = sqrt.(acc2 / K) / sqrt(K)
        zmax = max(zmax, maximum(abs.(acc - P / (d + 1)) ./ max.(se, 1e-12)))
    end
    check("shadows: global-Clifford measurement channel == P/(d+1), N=1,2 (max |z|; old sampler: 33)", zmax, 4.0)
end

# ==============================================================================
# AUDIT 2026-09-21 (L2): QFI / SRE / Bell / trajectory-averaging regression checks
# (to be pasted into tests/test_physics_algorithms.jl after the Page-formula section;
#  relies on check, check_true, section, op_on, gen_sum, ptrace_dense, qfi_sld_ref,
#  haar_state and the module aliases QFI, BF, FW, BELL defined there)
# ==============================================================================
section("AUDIT 2026-09-21 - QFI API paths, SRE non-integer n, Bell optimiser/citations, trajectory averaging")

# (move these two lines to the LOAD section of the suite if preferred)
module TOMOMOD; include(joinpath(normpath(joinpath(@__DIR__, "..", "utils", "cpu")), "cpuQuantumStateTomography.jl")); end
const TOMO = TOMOMOD.CPUQuantumStateTomography

rand_mixed_rho(d, rng) = (A = randn(rng, ComplexF64, d, d); r = A * A'; Matrix{ComplexF64}(r / tr(r)))

let  # QFI rho path: non-contiguous / unsorted subsystems, generator partly or wholly traced out
    rng = MersenneTwister(2109); emax = 0.0; crashed = false
    for N in (3, 4), s in (:x, :y, :z)
        rho = rand_mixed_rho(2^N, rng)
        q = sort(randperm(rng, N)[1:rand(rng, 1:N)]); J = gen_sum(N, q, s) / 2
        drho = Matrix{ComplexF64}(-im * (J * rho - rho * J))
        for mask in 1:(2^N - 2)
            keep = [k for k in 1:N if (mask >> (k-1)) & 1 == 1]
            want = qfi_sld_ref(ptrace_dense(rho, keep, N), ptrace_dense(drho, keep, N))
            try
                emax = max(emax, abs(QFI.get_qfi(rho, N, q, s; subsystem_qubits=reverse(keep)) - want))
            catch
                crashed = true
            end
        end
    end
    check_true("QFI rho subsystem: generator entirely traced out does not crash (was MethodError)", !crashed)
    check("QFI rho subsystem (all subsets, unsorted) == dense SLD of Tr_B", emax, 1e-12)
end

let  # QFI: UnitRange subsystem accepted (docstring example); equals Vector call
    rng = MersenneTwister(7); psi = haar_state(2^5, rng)
    a = QFI.get_qfi(psi, 5, [1, 4], :y; subsystem_qubits=[1, 2, 3])
    b = try QFI.get_qfi(psi, 5, [1, 4], :y; subsystem_qubits=1:3) catch; NaN end
    check("QFI subsystem_qubits=1:3 (range) == [1,2,3] (was MethodError)", abs(a - b), 1e-14)
end

let  # Y convention of the QFI encoders: must match exp(-i th G/2) and FAIL for G -> -G
    rng = MersenneTwister(11); e = 0.0; ewrong = 0.0
    for N in 2:4
        psi = haar_state(2^N, rng); rho = rand_mixed_rho(2^N, rng); q = [1, N]; G = gen_sum(N, q, :y); th = 0.731
        U = exp(-im * th * G / 2); Uw = exp(+im * th * G / 2)
        e = max(e, norm(QFI.encode_parameter(psi, th, N, q, :y) - U * psi),
                   norm(QFI.encode_parameter(rho, th, N, q, :y) - U * rho * U'),
                   norm(QFI.apply_generator(psi, N, q, :y) - G * psi))
        ewrong = max(ewrong, norm(QFI.encode_parameter(psi, th, N, q, :y) - Uw * psi))
    end
    check("QFI encode/apply_generator with Y == dense exp(-i th G/2), G psi", e, 1e-13)
    check_true("  ... and the check is Y-sign sensitive (G -> -G gives $(round(ewrong, digits=3)))", ewrong > 0.1)
end

let  # SRE: non-integer Renyi index, pure (BF and FWHT) and rho (BF), vs dense 4^N enumeration
    P1 = (I2R, SXR, SYR, SZR)
    pstr(idx, N) = (M = ComplexF64[1;;]; for k in N:-1:1; M = kron(M, P1[((idx >> (2(k-1))) & 3) + 1]); end; M)
    rng = MersenneTwister(5); eb = 0.0; ef = 0.0; er = 0.0; threw = false
    for N in 1:3, n in (2.5, 3.7)
        psi = haar_state(2^N, rng); rho = rand_mixed_rho(2^N, rng)
        ref(x) = log2(sum(abs(x(i))^(2n) for i in 0:4^N-1) / 2^N) / (1 - n)
        rp = ref(i -> psi' * pstr(i, N) * psi); rr = ref(i -> tr(rho * pstr(i, N)))
        try
            eb = max(eb, abs(BF.get_stabilizer_renyi_entropy(psi; n=n) - rp))
            ef = max(ef, abs(FW.get_stabilizer_renyi_entropy(psi; n=n) - rp))
            er = max(er, abs(BF.get_stabilizer_renyi_entropy(rho; n=n) - rr))
        catch
            threw = true
        end
    end
    check_true("SRE accepts non-integer n (was TypeError)", !threw)
    check("SRE BF   non-integer n == dense (N=1..3, n=2.5,3.7)", eb, 1e-12)
    check("SRE FWHT non-integer n == dense (N=1..3, n=2.5,3.7)", ef, 1e-12)
    check("SRE BF rho overload (pure-state formula) == dense, mixed rho", er, 1e-12)
    # docstring claims for the rho overload
    m2 = BF.get_stabilizer_renyi_entropy(ComplexF64[0.8 0; 0 0.2])
    check("SRE rho docstring: M2 - S2 of 0.8|0><0|+0.2|1><1| = 0.268 (not faithful)",
          abs(m2 + log2(0.8^2 + 0.2^2) - 0.2677946577538839), 1e-12)
end

let  # Bell: every expectation path vs dense operator, psi / rho / trajectories, N=1..4
    Ry(t) = ComplexF64[cos(t/2) -sin(t/2); sin(t/2) cos(t/2)]
    Rz(p) = ComplexF64[exp(-im*p/2) 0; 0 exp(im*p/2)]
    sp = ComplexF64[0 0; 1 0]                        # sigma^+ = |1><0|
    Bd(a, N) = (M = ComplexF64[1;;]; for k in N:-1:1; U = Rz(a[2k]) * Ry(a[2k-1]); M = kron(M, U*sp*U'); end; M)
    rng = MersenneTwister(3); e = 0.0
    for N in 1:4
        a = 2pi * rand(rng, 2N); B = Bd(a, N); psi = haar_state(2^N, rng); rho = rand_mixed_rho(2^N, rng)
        trj = [haar_state(2^N, rng) for _ in 1:3]; tb = sum(x' * B * x for x in trj) / 3
        e = max(e, abs(BELL.bell_expectation(psi, a) - psi'*B*psi), abs(BELL.bell_expectation_fast(psi, a) - psi'*B*psi),
                   abs(BELL.bell_expectation(rho, a) - tr(rho*B)), abs(BELL.bell_expectation_fast(rho, a) - tr(rho*B)),
                   abs(BELL.bell_expectation(trj, a) - tb), abs(BELL.bell_expectation_fast(trj, a) - tb))
    end
    check("Bell all expectation paths (psi/rho/traj, slow/fast) == dense", e, 1e-13)
end

let  # Bell default optimiser (SPSA+Adam) must not stop at iteration 1 for N >= 6
    N = 6; g = zeros(ComplexF64, 2^N); g[1] = g[end] = 1/sqrt(2)
    Random.seed!(1)
    r = BELL.get_bell_correlator(g; return_full=true)
    check("Bell SPSA GHZ N=6: Q_bell reaches N-2 = 4 (bug: -11.0 after 1 iter)", abs(r.Q_bell - (N - 2)), 0.05,
          note="(iters=$(r.iterations))")
    check("Bell GHZ N=6: Q_ent = N-1 (header claim)", abs(r.Q_ent - (N - 1)), 0.05)
end

let  # Bell header citations
    src = read(joinpath(UTILS, "cpuQuantumStateManyBodyBellCorrelator.jl"), String)
    check_true("Bell citations: 2109.15156, 2306.06173, Rep. Prog. Phys. 88, 077601",
               occursin("arXiv: 2109.15156", src) && occursin("arXiv: 2306.06173", src) &&
               occursin("88, 077601", src) && !occursin("arXiv: 2203.02545", src) &&
               !occursin("arXiv: 2306.03163", src))
end

let  # trajectory averaging ("tomography" module): full and reduced rho vs dense, purity
    rng = MersenneTwister(9); e = 0.0
    for N in 2:4
        trj = [haar_state(2^N, rng) for _ in 1:5]; rho = Matrix{ComplexF64}(sum(x*x' for x in trj) / 5)
        e = max(e, norm(TOMO.reconstruct_density_matrix(trj) - rho),
                   abs(TOMO.analyze_mcwf_trajectories(trj).purity - real(tr(rho*rho))))
        for mask in 1:(2^N - 2)
            to = [k for k in 1:N if (mask >> (k-1)) & 1 == 1]
            e = max(e, norm(TOMO.reconstruct_reduced_density_matrix(trj, reverse(to), N) -
                            ptrace_dense(rho, setdiff(1:N, to), N)))
        end
    end
    check("Trajectory rho / reduced rho (all subsets) / purity == dense", e, 1e-13)
end

# ==============================================================================
# LINDBLAD (generic / DM / MCWF) and QRC - 2026-09-21 re-audit (reviewer L2)
# Requires the suite preamble (check, check_true, section, op_on, haar_state,
# ptrace_dense, SXR/SYR/SZR, the Lindblad modules, CPUHamiltonianBuilder, Trotter).
# ==============================================================================
section("Lindblad 2026-09-21 - dense Liouvillian with Y parts, DM<->MCWF at 3-4 sigma, QRC")

"Dense Lindblad superoperator, column-major vec: vec(A rho B) = kron(transpose(B), A) vec(rho)."
function lq_superop(H, Ls, gs)
    d = size(H, 1); Id = Matrix{ComplexF64}(I, d, d)
    S = -im * (kron(Id, H) - kron(transpose(H), Id))
    for (L, g) in zip(Ls, gs)
        LdL = L' * L
        S += g * (kron(conj(L), L) - 0.5 * kron(Id, LdL) - 0.5 * kron(transpose(LdL), Id))
    end
    S
end
lq_dis(L, r) = L * r * L' - 0.5 * (L' * L * r + r * L' * L)
lq_randrho(rng, d) = (A = randn(rng, ComplexF64, d, d); R = A * A'; R / tr(R))
"max_ij |m - ref| / (se + sys): Monte-Carlo z-score with a systematic (dt) allowance."
function lq_zmax(Ps, ref; sys = 1e-3)
    n = length(Ps); m = sum(Ps) / n
    se = sqrt.(sum(abs2.(P - m) for P in Ps) / n / n)
    maximum(abs.(m - ref) ./ (se .+ sys)), maximum(abs.(m - ref))
end
"Dense 2-qubit gate on qubits (a, b); 4x4 index = bit(a) + 2 bit(b) (library convention)."
function lq_gate2(U4, a, b, N)
    d = 2^N; M = zeros(ComplexF64, d, d); mk = (1 << (a-1)) | (1 << (b-1))
    for x in 0:d-1, y in 0:d-1
        (x & ~mk) == (y & ~mk) || continue
        M[x+1, y+1] = U4[((x>>(a-1))&1) + 2((x>>(b-1))&1) + 1, ((y>>(a-1))&1) + 2((y>>(b-1))&1) + 1]
    end
    M
end
const LQ_TR = CPUQuantumChannelUnitaryEvolutionTrotter
const LQ_LC = ComplexF64[0.3+0.2im 0.7-0.4im; -0.1+0.5im 0.2im]   # non-Hermitian, complex custom L

let  # generic DM: every jump type incl. custom sigma_y and complex L, H with h_y, J_yy != 0
    rng = MersenneTwister(11); N = 3
    hp = HamiltonianParams(N, [CouplingTerm(1,2,0.3,0.7,-0.4), CouplingTerm(3,2,0.2,-0.5,0.6)], CouplingTerm[],
         [FieldTerm(1,0.3,0.8,-0.2), FieldTerm(2,0.0,-0.6,0.4), FieldTerm(3,0.5,0.9,0.1)])
    H = zeros(ComplexF64, 8, 8)
    for b in hp.x_bonds
        H .+= b.Jxx*op_on(SXR,b.i,N)*op_on(SXR,b.j,N) .+ b.Jyy*op_on(SYR,b.i,N)*op_on(SYR,b.j,N) .+
              b.Jzz*op_on(SZR,b.i,N)*op_on(SZR,b.j,N)
    end
    for f in hp.fields; H .+= f.hx*op_on(SXR,f.idx,N) .+ f.hy*op_on(SYR,f.idx,N) .+ f.hz*op_on(SZR,f.idx,N); end
    ops = [create_jump_operator(:sigma_minus; qubit=1, γ=0.4), create_jump_operator(:sigma_plus; qubit=3, γ=0.15),
           create_jump_operator(:sigma_z; qubit=2, γ=0.25),    create_jump_operator(:sigma_x; qubit=3, γ=0.1),
           create_jump_operator(:custom; qubit=2, γ=0.3, matrix=SYR),
           create_jump_operator(:custom; qubit=1, γ=0.2, matrix=LQ_LC)]
    Ls = [op_on(op.L, op.qubit, N) for op in ops]; gs = [op.γ for op in ops]
    r0 = lq_randrho(rng, 8)
    dt = 1e-3; ev = create_lindbladian_evolver(hp, dt, ops; integrator=:exact)
    r = copy(r0); lindbladian_evolve_dm!(r, ev)
    U = exp(-im*H*dt); ref = U*r0*U'
    for (L, g) in zip(Ls, gs); ref = ref + g*dt*lq_dis(L, ref); end
    check("Lindblad generic DM one step == dense sequential map (Y, complex L)", norm(r - ref), 1e-13)
    S = lq_superop(H, Ls, gs)
    check("dense superoperator vec convention == direct RHS (reference self-test)",
          norm(reshape(S*vec(r0), 8, 8) - (-im*(H*r0 - r0*H) + sum(g*lq_dis(L, r0) for (L, g) in zip(Ls, gs)))), 1e-13)
    rex = reshape(exp(S*1.0)*vec(r0), 8, 8)
    Sw = S - sum(g*(kron(conj(L), L) - kron(transpose(L), L)) for (L, g) in zip(Ls, gs))
    check_true("Y-sign trap: transpose-instead-of-conj superoperator is distinguishable",
               norm(reshape(exp(Sw)*vec(r0), 8, 8) - rex) > 0.05)
    r = copy(r0); for _ in 1:1000; lindbladian_evolve_dm!(r, ev); end
    check("Lindblad generic DM (dt=1e-3, T=1) == exp(T*L) rho0, O(dt)", norm(r - rex), 2e-4, note="(measured 1.03e-4; 1.03e-3 at dt=1e-2)")
end

let  # generic MCWF == exact Liouvillian (same op set, N=2, exact integrator)
    N = 2
    hp = HamiltonianParams(N, [CouplingTerm(1,2,0.3,0.7,-0.4)], CouplingTerm[], [FieldTerm(1,0.3,0.8,-0.2), FieldTerm(2,0.0,-0.6,0.4)])
    H = Matrix{ComplexF64}(construct_sparse_hamiltonian(hp))
    ops = [create_jump_operator(:sigma_minus; qubit=1, γ=0.4), create_jump_operator(:sigma_plus; qubit=2, γ=0.15),
           create_jump_operator(:sigma_z; qubit=2, γ=0.25),    create_jump_operator(:sigma_x; qubit=1, γ=0.1),
           create_jump_operator(:custom; qubit=2, γ=0.3, matrix=SYR),
           create_jump_operator(:custom; qubit=1, γ=0.5, matrix=LQ_LC)]
    Ls = [op_on(op.L, op.qubit, N) for op in ops]; gs = [op.γ for op in ops]
    T = 0.6; dt = 2e-3; ev = create_lindbladian_evolver(hp, dt, ops; integrator=:exact)
    psi0 = normalize(ComplexF64[1, 0.3im, -0.5+0.2im, 0.7])
    rex = reshape(exp(lq_superop(H, Ls, gs)*T)*vec(psi0*psi0'), 4, 4)
    Random.seed!(20260921); Ps = Matrix{ComplexF64}[]
    for _ in 1:3000
        p = copy(psi0); for _ in 1:round(Int, T/dt); lindbladian_evolve_mcwf!(p, ev); end
        push!(Ps, p*p')
    end
    z, d = lq_zmax(Ps, rex)
    check("Lindblad generic MCWF (Y, complex L) == exp(T*L), max z-score", z, 4.5, note=@sprintf("(3000 traj, max|diff|=%.2e)", d))
end

let  # NEW: lindblad_dm_step_trotter! with reversed-index, non-symmetric 2-qubit gates
    rng = MersenneTwister(3); N = 3
    rU(d) = Matrix(qr(randn(rng, ComplexF64, d, d)).Q)
    gates = [LQ_TR.FastTrotterGate([3,1], rU(4)), LQ_TR.FastTrotterGate([2], rU(2)),
             LQ_TR.FastTrotterGate([1,2], rU(4)), LQ_TR.FastTrotterGate([3,2], rU(4))]
    Ud = Matrix{ComplexF64}(I, 8, 8)
    for g in gates
        Ud = (length(g.indices) == 2 ? lq_gate2(g.U, g.indices..., N) : op_on(g.U, g.indices[1], N)) * Ud
    end
    r0 = lq_randrho(rng, 8); r = copy(r0); lindblad_dm_step_trotter!(r, gates, N, 0.0, 0.01)
    check("lindblad_dm_step_trotter! gate [j,i], j>i, non-symmetric U == U rho U'", norm(r - Ud*r0*Ud'), 1e-13,
          note="(bug gave 0.54)")
    g = 0.3; dt = 0.01; r = copy(r0); lindblad_dm_step_trotter!(r, gates, N, g, dt)
    ref = Ud*r0*Ud'; for k in 1:N; Z = op_on(SZR, k, N); ref = ref + g*dt*(Z*ref*Z - ref); end
    check("lindblad_dm_step_trotter! one step (with dephasing) == dense", norm(r - ref), 1e-13)
end

let  # sigma_z MCWF (lindblad_mcwf_step! / _trotter!) with h_y != 0 vs exact Liouvillian and DM
    N = 2
    hp = HamiltonianParams(N, [CouplingTerm(1,2,0.0,0.5,0.0)], CouplingTerm[], [FieldTerm(1,0.5,0.7,0.0), FieldTerm(2,0.0,-0.4,0.3)])
    H = Matrix{ComplexF64}(construct_sparse_hamiltonian(hp))
    g = 0.3; T = 1.0; dt = 1e-3; U = exp(-im*H*dt); gates = LQ_TR.precompute_trotter_gates_bitwise_cpu(hp, dt)
    psi0 = normalize(ComplexF64[0.5, 0.2+0.6im, -0.3im, 0.4])
    rex = reshape(exp(lq_superop(H, [op_on(SZR, k, N) for k in 1:N], fill(g, N))*T)*vec(psi0*psi0'), 4, 4)
    r = psi0*psi0'; for _ in 1:round(Int, T/dt); lindblad_dm_step!(r, U, N, g, dt); end
    check("sigma_z DM (h_y, J_yy != 0) == exp(T*L)", norm(r - rex), 3e-4)
    Random.seed!(20260922); Pe = Matrix{ComplexF64}[]; Pt = Matrix{ComplexF64}[]
    for _ in 1:2000
        p = copy(psi0); q = copy(psi0)
        for _ in 1:round(Int, T/dt)
            MCWF.lindblad_mcwf_step!(p, U, N, g, dt)
            MCWF.lindblad_mcwf_step_trotter!(q, gates, LQ_TR.apply_fast_trotter_step_cpu!, N, g, dt)
        end
        push!(Pe, p*p'); push!(Pt, q*q')
    end
    z, d = lq_zmax(Pe, rex); check("sigma_z MCWF exact (h_y != 0) == exp(T*L), max z", z, 4.5, note=@sprintf("(2000 traj, %.2e)", d))
    z, d = lq_zmax(Pt, rex); check("sigma_z MCWF Trotter (h_y != 0) == exp(T*L), max z", z, 4.5, note=@sprintf("(2000 traj, %.2e)", d))
end

let  # NEW (F-17): batched sigma^- MCWF - no fall-through to qubit 1 (NaN), and == exact Liouvillian
    N = 2; ntraj = 2000
    psi0 = normalize(ComplexF64[1, 0, 1, 0])      # qubit 1 in |0>, qubit 2 in |+>
    Random.seed!(5); Psi = repeat(psi0, 1, ntraj)
    for _ in 1:5
        MCWF.lindblad_mcwf_batched_step!(Psi, LQ_TR.FastTrotterGate[], LQ_TR.apply_fast_trotter_step_cpu!, N, ntraj, 1.0, 0.1)
    end
    nnan = count(j -> any(isnan, view(Psi, :, j)), 1:ntraj)
    check("F-17 batched MCWF: NaN trajectories (gamma*dt=0.1)", Float64(nnan), 0.0, note="(bug: 19/2000)")
    hp = HamiltonianParams(N, [CouplingTerm(1,2,0.3,0.7,-0.4)], CouplingTerm[], [FieldTerm(1,0.3,0.8,-0.2), FieldTerm(2,0.0,-0.6,0.4)])
    H = Matrix{ComplexF64}(construct_sparse_hamiltonian(hp))
    g = 0.4; T = 1.0; dt = 1e-3; gates = LQ_TR.precompute_trotter_gates_bitwise_cpu(hp, dt)
    psi0 = normalize(ComplexF64[0.5, 0.2+0.6im, -0.3im, 0.4])
    rex = reshape(exp(lq_superop(H, [op_on(ComplexF64[0 1; 0 0], k, N) for k in 1:N], fill(g, N))*T)*vec(psi0*psi0'), 4, 4)
    Random.seed!(6); Psi = repeat(psi0, 1, ntraj)
    for _ in 1:round(Int, T/dt)
        MCWF.lindblad_mcwf_batched_step!(Psi, gates, LQ_TR.apply_fast_trotter_step_cpu!, N, ntraj, g, dt)
    end
    z, d = lq_zmax([Psi[:, j]*Psi[:, j]' for j in 1:ntraj], rex)
    check("batched sigma^- MCWF (h_y != 0) == exp(T*L), max z", z, 4.5, note=@sprintf("(2000 traj, %.2e)", d))
end

# ------------------------------------------------------------------------------
# QRC
# ------------------------------------------------------------------------------
module LQ_QRC
    const U_ = normpath(joinpath(@__DIR__, "..", "utils", "cpu"))
    for f in ("cpuHamiltonianBuilder.jl", "cpuQuantumStatePartialTrace.jl", "cpuQuantumStatePreparation.jl",
              "cpuQuantumChannelGates.jl", "cpuQuantumStateObservables.jl", "cpuQuantumStateCharacteristic.jl",
              "cpuQuantumChannelUnitaryEvolutionExact.jl", "cpuQuantumChannelUnitaryEvolutionTrotter.jl",
              "cpuQRCstep.jl", "cpuQRCSimulationDensityMatrix.jl", "cpuQRCSimulationMonteCarloWaveFunction.jl")
        include(joinpath(U_, f))
    end
end
const LQS = LQ_QRC.CPUQRCstep
lq_ry0(t) = ComplexF64[cos(t/2), sin(t/2)]          # Ry(t)|0>, Ry = exp(-i t Y/2)
function lq_feats(rho, L, nr)
    N = L*nr; f = Float64[]
    for q in 1:N, P in (SXR, SYR, SZR); push!(f, real(tr(op_on(P, q, N)*rho))); end
    for r in 1:nr, s in 1:L-1, P in (SXR, SYR, SZR)
        i = (r-1)*L + s; push!(f, real(tr(op_on(P, i, N)*op_on(P, i+1, N)*rho)))
    end
    for r in 1:nr-1, s in 1:L, P in (SXR, SYR, SZR)
        i = (r-1)*L + s; push!(f, real(tr(op_on(P, i, N)*op_on(P, r*L + s, N)*rho)))
    end
    f
end
function lq_dense_qrc(rho0, Ud, padded, L, T, prot)
    N = 2L; rho = copy(rho0); F = zeros(T, 3N + 6(L-1) + 3L)
    for k in 1:T
        psi = ComplexF64[1]; for q in L:-1:1; psi = kron(psi, lq_ry0(pi*padded[k+q])); end
        keep = prot == :traceout_rail_1 ? collect(L+1:N) : collect(1:L)
        rho = kron(ptrace_dense(rho, keep, N), psi*psi')          # input rail = low bits
        rho = Ud*rho*Ud'; F[k, :] = lq_feats(rho, L, 2)
    end
    F
end

let  # encoding and resets
    rng = MersenneTwister(9); L = 3; u = [0.13, 0.71, 0.42]
    ref = ComplexF64[1]; for k in L:-1:1; ref = kron(ref, lq_ry0(pi*u[k])); end
    b = zeros(ComplexF64, 8); LQS.encode_input_ry_psi!(b, u, L)
    check("QRC encode_input_ry_psi / ! / _rho == kron Ry(pi u_q)|0>, little-endian",
          max(norm(LQS.encode_input_ry_psi(u, L) - ref), norm(b - ref), norm(LQS.encode_input_ry_rho(u, L) - ref*ref')), 1e-14)
    L = 2; N = 4; rho = lq_randrho(rng, 16); rin = lq_randrho(rng, 4)
    e1 = norm(LQS.qrc_reset_rho(rho, rin, L, 2, :traceout_rail_1) - kron(ptrace_dense(rho, [3,4], N), rin))
    e2 = norm(LQS.qrc_reset_rho(rho, rin, L, 2, :traceout_rail_2) - kron(ptrace_dense(rho, [1,2], N), rin))
    check("QRC qrc_reset_rho (both protocols) == rho_in (x) Tr_rail(rho)", max(e1, e2), 1e-14)
    psi = haar_state(16, rng); pin = haar_state(4, rng)
    for prot in (:traceout_rail_1, :traceout_rail_2)
        rr = LQS.qrc_reset_rho(psi*psi', pin*pin', L, 2, prot)
        Random.seed!(4); Ps = Matrix{ComplexF64}[]; ok = true
        out = zeros(ComplexF64, 16); buf = zeros(ComplexF64, 4)
        try
            for s in 1:10_000
                p = isodd(s) ? LQS.qrc_reset_psi(psi, pin, L, L, prot) :
                    (LQS.qrc_reset_psi!(out, psi, pin, buf, L, L, prot); copy(out))
                push!(Ps, p*p')
            end
        catch; ok = false; end
        check_true("QRC qrc_reset_psi! runs for $prot", ok, note=prot == :traceout_rail_2 ? "(was MethodError)" : "")
        ok && (zd = lq_zmax(Ps, rr; sys=1e-4);
               check("QRC reset_psi/psi! ensemble == qrc_reset_rho, $prot, max z", zd[1], 4.5, note=@sprintf("(1e4 samples, %.1e)", zd[2])))
    end
end

let  # full engines: DM exact == dense loop; MCWF bitwise ensemble == DM; purity diagnostic
    L = 2; N = 4; T = 4; Tev = 0.8
    HB = LQ_QRC.CPUHamiltonianBuilder
    hp = HB.HamiltonianParams(N, [HB.CouplingTerm(1,2,0.3,0.7,-0.4), HB.CouplingTerm(3,4,0.5,-0.2,0.3)],
                                 [HB.CouplingTerm(1,3,0.2,0.6,0.1), HB.CouplingTerm(2,4,-0.3,0.4,0.2)],
                                 [HB.FieldTerm(q, 0.2q, 0.5-0.3q, 0.1) for q in 1:N])
    Hs = HB.construct_sparse_hamiltonian(hp); Ud = exp(-im*Matrix(Hs)*Tev)
    padded = vcat(zeros(L), rand(MersenneTwister(1), T))
    rho0 = zeros(ComplexF64, 16, 16); rho0[1, 1] = 1; psi0 = ComplexF64[i == 1 for i in 1:16]
    for prot in (:traceout_rail_1, :traceout_rail_2)
        Fref = lq_dense_qrc(rho0, Ud, padded, L, T, prot)
        Fdm, dg = redirect_stdout(devnull) do
            LQ_QRC.CPUQRCSimulationDensityMatrix.run_dm_simulation(rho0, Hs, hp, padded, L, 2, T, :exact_cpu, Tev,
                                                                   :batch_causal, prot, 10; calculate_purity=true)
        end
        check("QRC run_dm_simulation (exact) == dense QRC loop, $prot", maximum(abs.(Fdm - Fref)), 1e-12)
        # purity diagnostic: tr(rho_T^2) of the final state vs dense
        rT = copy(rho0)
        for k in 1:T
            psi = ComplexF64[1]; for q in L:-1:1; psi = kron(psi, lq_ry0(pi*padded[k+q])); end
            rT = Ud*kron(ptrace_dense(rT, prot == :traceout_rail_1 ? [3,4] : [1,2], N), psi*psi')*Ud'
        end
        check("QRC purity diagnostic == dense tr(rho^2), $prot", abs(dg.purity[end] - real(tr(rT*rT))), 1e-12)
        Random.seed!(8)
        Xs = redirect_stdout(devnull) do
            [LQ_QRC.CPUQRCSimulationMonteCarloWaveFunction.run_mcwf_simulation(psi0, hp, nothing, padded, L, 2, T, 1,
                 :exact_cpu, Tev, :batch_causal, prot, 10, Hs; batch_size=1) for _ in 1:1500]
        end
        z, d = lq_zmax(Xs, Fref; sys=1e-4)
        check("QRC MCWF bitwise ensemble == DM features, $prot, max z", z, 4.5, note=@sprintf("(1500 traj, %.2e)", d))
    end
end

let  # qrc_step_modular_psi!/_rho! run (psi path had undefined helpers) and agree in ensemble
    L = 2; N = 4; rng = MersenneTwister(12)
    H = Matrix(Hermitian(randn(rng, ComplexF64, 16, 16))); U = exp(-im*H*0.5)
    ev = (integrator=:exact, U=U, U_adj=Matrix(U')); geo = (L=L, n_rails=2, N=N, reset_type=:traceout_rail_1)
    meas(x::Vector, L, nr) = x*x'; meas(x::Matrix, L, nr) = x
    psi = haar_state(16, rng); u = [0.3, 0.8]
    rr = LQS.qrc_step_modular_rho!(psi*psi', u, ev, geo, nothing, meas)[2]
    ok = true; Ps = Matrix{ComplexF64}[]
    Random.seed!(13)
    try
        for _ in 1:5000; push!(Ps, LQS.qrc_step_modular_psi!(copy(psi), u, ev, geo, nothing, meas)[2]); end
    catch; ok = false; end
    check_true("QRC qrc_step_modular_psi! runs (was UndefVarError sample_outcome)", ok)
    ok && (zd = lq_zmax(Ps, rr; sys=1e-4); check("QRC modular psi step ensemble == modular rho step, max z", zd[1], 4.5))
end

# ==============================================================================
# VQC executor / Enzyme wrapper / gradients / costs / optimizers  (AUDIT 2026-09-21, L2)
# ==============================================================================
module VQCEXEC; include(joinpath(normpath(joinpath(@__DIR__, "..", "utils", "cpu")),
                                 "cpuVariationalQuantumCircuitExecutor.jl")); end
module VQCWRAP; include(joinpath(normpath(joinpath(@__DIR__, "..", "utils", "cpu")),
                                 "cpuVQCEnzymeWrapper.jl")); end
module VQCOPT;  include(joinpath(normpath(joinpath(@__DIR__, "..", "utils", "cpu")),
                                 "cpuVariationalQuantumCircuitOptimizers.jl")); end
const VEX = VQCEXEC.CPUVariationalQuantumCircuitExecutor
const VB  = VEX.CPUVariationalQuantumCircuitBuilder
const VW  = VQCWRAP.CPUVQCEnzymeWrapper
const VO  = VQCOPT.CPUVariationalQuantumCircuitOptimizers

section("VQC executor (psi & rho), Enzyme wrapper, gradients, costs  (AUDIT 2026-09-21)")

"Dense gate for the VQC op set: rotations exp(-i a P/2), little-endian."
function vqc_dense_gate(t::Symbol, q::Vector{Int}, a::Float64, N::Int)
    P1 = ComplexF64[1 0; 0 0]; P2 = ComplexF64[0 0; 0 1]
    two(A, B) = (M = ComplexF64[1;;]; for k in N:-1:1; M = kron(M, k == q[1] ? A : k == q[2] ? B : I2R); end; M)
    t === :rx  && return exp(-im*a/2*op_on(SXR, q[1], N))
    t === :ry  && return exp(-im*a/2*op_on(SYR, q[1], N))
    t === :rz  && return exp(-im*a/2*op_on(SZR, q[1], N))
    t === :h   && return op_on(ComplexF64[1 1; 1 -1]/sqrt(2), q[1], N)
    t === :x   && return op_on(SXR, q[1], N)
    t === :y   && return op_on(SYR, q[1], N)
    t === :z   && return op_on(SZR, q[1], N)
    t === :s   && return op_on(ComplexF64[1 0; 0 im], q[1], N)
    t === :t   && return op_on(ComplexF64[1 0; 0 cis(pi/4)], q[1], N)
    t === :cz  && return I(2^N) - 2*two(P2, P2)
    t === :cnot && return two(P1, I2R) + two(P2, SXR)
    t === :rxx && return exp(-im*a/2*two(SXR, SXR))
    t === :ryy && return exp(-im*a/2*two(SYR, SYR))
    t === :rzz && return exp(-im*a/2*two(SZR, SZR))
    error("?")
end
vqc_randrho(d, rng) = (A = randn(rng, ComplexF64, d, d); R = A*A'; R / tr(R))
vqc_chan(ρ, Ks, q, N) = sum(op_on(K, q, N) * ρ * op_on(K, q, N)' for K in Ks)
function vqc_kraus(t::Symbol, p::Float64)
    t === :depolarizing      && return [sqrt(1-p)*I2R, sqrt(p/3)*SXR, sqrt(p/3)*SYR, sqrt(p/3)*SZR]
    t === :amplitude_damping && return [ComplexF64[1 0; 0 sqrt(1-p)], ComplexF64[0 sqrt(p); 0 0]]
    t === :bit_flip          && return [sqrt(1-p)*I2R, sqrt(p)*SXR]
    # library-wide dephasing convention (cpuQuantumChannelKrausOperators): rho_01 -> sqrt(1-p) rho_01
    return [ComplexF64[1 0; 0 sqrt(1-p)], ComplexF64[0 0; 0 sqrt(p)]]
end

let  # every gate on psi AND rho vs dense U / U rho U^dag; variational and fixed angle; reversed & non-adjacent pairs
    rng = MersenneTwister(2109); N = 4; ep = 0.0; er = 0.0
    pairs = ([1,2], [2,1], [1,4], [4,2], [3,1])
    for t in (:rx, :ry, :rz, :h, :x, :y, :z, :s, :t, :cz, :cnot, :rxx, :ryy, :rzz), trial in 1:3, fixed in (false, true)
        q = t in (:cz, :cnot, :rxx, :ryy, :rzz) ? pairs[rand(rng, 1:5)] : [rand(rng, 1:N)]
        a = 2pi*rand(rng)
        op = fixed ? VB.gate(t, q, angle=a) : VB.gate(t, q, param_idx=1)
        c = VB.ParameterizedCircuit(N, [op]); θ = fixed ? Float64[] : [a]
        G = vqc_dense_gate(t, q, a, N)
        ψ = haar_state(2^N, rng); ψ0 = copy(ψ); VEX.apply_circuit!(ψ, c, θ); ep = max(ep, norm(ψ - G*ψ0))
        ρ = vqc_randrho(2^N, rng); ρ0 = copy(ρ); VEX.apply_circuit!(ρ, c, θ); er = max(er, norm(ρ - G*ρ0*G'))
    end
    check("VQC executor psi: all 14 gates == dense (N=4, Haar)", ep, 1e-13)
    check("VQC executor rho: all 14 gates == dense U rho U^dag (full-rank rho)", er, 1e-13,
          note="(:y/:s/:t were no-ops, err 0.26/0.19/0.10)")
end

let  # rho-path noise channels == dense Kraus; unknown channel errors
    rng = MersenneTwister(7); N = 3; p = 0.3; emax = 0.0
    for t in (:depolarizing, :amplitude_damping, :bit_flip, :dephasing, :phase_damping)
        ρ0 = vqc_randrho(2^N, rng); ρ = copy(ρ0)
        VEX.apply_circuit!(ρ, VB.ParameterizedCircuit(N, [VB.noise(t, [3, 1], p=p)]), Float64[])
        Ks = vqc_kraus(t, p); emax = max(emax, norm(ρ - vqc_chan(vqc_chan(ρ0, Ks, 3, N), Ks, 1, N)))
    end
    check("VQC executor rho noise (depol/AD/bitflip/dephasing/phase_damping) == Kraus", emax, 1e-13,
          note="(AD err was 3.5e-3, dephasing used a different channel)")
    ok = try; VEX.apply_circuit!(zeros(ComplexF64, 2, 2), VB.ParameterizedCircuit(1, [VB.noise(:thermal_relaxation, [1], p=0.1)]), Float64[]); false; catch; true; end
    check_true("VQC :thermal_relaxation raises instead of silently doing nothing", ok)
end

let  # DM path and MCWF (psi) path of the SAME circuit agree (ensemble average), N=2
    rng = MersenneTwister(11); N = 2; p = 0.3; M = 20000; worst = 0.0
    for t in (:depolarizing, :amplitude_damping, :bit_flip, :dephasing)
        c = VB.ParameterizedCircuit(N, [VB.gate(:ry, [2], param_idx=1), VB.gate(:cnot, [2, 1]), VB.noise(t, [1, 2], p=p)])
        ψ0 = haar_state(2^N, rng); θ = [0.9]
        ρ = ψ0 * ψ0'; VEX.apply_circuit!(ρ, c, θ)
        acc = zeros(ComplexF64, 2^N, 2^N)
        for m in 1:M; ψ = copy(ψ0); VEX.apply_circuit!(ψ, c, θ); acc .+= ψ * ψ'; end
        worst = max(worst, maximum(abs.(acc ./ M .- ρ)))
    end
    check("VQC DM path == MCWF average, 4 channels (max |entry|, M=20000)", worst, 0.015,
          note="(~3 sigma; dephasing was off by 0.04, AD by O(p^2))")
end

let  # non-selective measurement in X/Y/Z on rho; psi-path Y measurement convention
    rng = MersenneTwister(5); N = 3; emax = 0.0
    for (b, P) in ((:z, SZR), (:x, SXR), (:y, SYR)), q in 1:N
        ρ0 = vqc_randrho(2^N, rng); ρ = copy(ρ0)
        VEX.apply_circuit!(ρ, VB.ParameterizedCircuit(N, [VB.measure([q], basis=b)]), Float64[])
        Pp = op_on((I2R + P)/2, q, N); Pm = op_on((I2R - P)/2, q, N)
        emax = max(emax, norm(ρ - (Pp*ρ0*Pp + Pm*ρ0*Pm)))
    end
    check("VQC rho measure_x/y/z == sum_s P_s rho P_s in that basis", emax, 1e-13,
          note="(X/Y used to dephase in Z: err 0.26/0.21)")
    ok = true
    for trial in 1:20   # |+i> on qubit 2 of |0,+i,1>: Y-measurement must return 0 deterministically
        ψ = kron(ComplexF64[0, 1], ComplexF64[1, im]/sqrt(2), ComplexF64[1, 0])
        r = VEX.apply_circuit!(ψ, VB.ParameterizedCircuit(3, [VB.measure([2], basis=:y)]), Float64[])
        ok &= r.outcomes == [0]
    end
    check_true("VQC psi measure_y on |+i> gives outcome 0 (Y convention)", ok)
end

let  # reset on rho == |t><t| (x) Tr_k rho ; DM == MCWF for reset to |+>
    rng = MersenneTwister(8); N = 3; emax = 0.0
    for ts in (:zero, :one, :plus, :minus), q in (1, 3)
        v = ts === :zero ? ComplexF64[1, 0] : ts === :one ? ComplexF64[0, 1] :
            ts === :plus ? ComplexF64[1, 1]/sqrt(2) : ComplexF64[1, -1]/sqrt(2)
        Ks = [v * ComplexF64[1 0], v * ComplexF64[0 1]]
        ρ0 = vqc_randrho(2^N, rng); ρ = copy(ρ0)
        VEX.apply_circuit!(ρ, VB.ParameterizedCircuit(N, [VB.reset([q], target_state=ts)]), Float64[])
        emax = max(emax, norm(ρ - vqc_chan(ρ0, Ks, q, N)))
    end
    check("VQC rho reset == |t><t| (x) Tr_k rho, all 4 targets", emax, 1e-13, note="(old code only dephased: err 0.48)")
    ψ0 = haar_state(4, rng); c = VB.ParameterizedCircuit(2, [VB.reset([2], target_state=:plus)])
    ρ = ψ0 * ψ0'; VEX.apply_circuit!(ρ, c, Float64[]); acc = zeros(ComplexF64, 4, 4); M = 20000
    for m in 1:M; ψ = copy(ψ0); VEX.apply_circuit!(ψ, c, Float64[]); acc .+= ψ * ψ'; end
    check("VQC reset: DM path == MCWF average (M=20000)", maximum(abs.(acc ./ M .- ρ)), 0.015)
    ok = try; VEX.apply_circuit!(zeros(ComplexF64, 2, 2), VB.ParameterizedCircuit(1, [VB.gate(:x, [1], if_outcome=1)]), Float64[]); false; catch; true; end
    check_true("VQC rho path refuses if_outcome (was applied unconditionally)", ok)
end

# Enzyme-compatible bitwise energy on rho:  -<Z_1> - 0.5 <Y_1 Y_3> + 0.3 <Y_2>  (odd and even Y counts)
function vqc_energy_rho(ρ::Matrix{ComplexF64})
    d = size(ρ, 1); E = 0.0
    for i in 0:(d-1)
        E -= real(ρ[i+1, i+1]) * (1 - 2*(i & 1))
        j = xor(i, 0b101)                                     # <Y1 Y3> = sum_i rho[i,j] (YY)[j,i]
        f = (((i >> 0) & 1) == 0 ? im : -im) * (((i >> 2) & 1) == 0 ? im : -im)
        E -= 0.5 * real(ρ[i+1, j+1] * f)
        j2 = xor(i, 0b010)
        E += 0.3 * real(ρ[i+1, j2+1] * (((i >> 1) & 1) == 0 ? im : -im))
    end
    return E
end

let  # Enzyme wrapper: all gates incl. fixed angles and y/s/t, all noise on several qubits, unsupported ops refused
    rng = MersenneTwister(21); N = 4
    ops = [VB.gate(:ry, [1], param_idx=1), VB.gate(:rx, [2], param_idx=2), VB.gate(:rz, [3], angle=0.7),
           VB.gate(:ryy, [4, 1], param_idx=3), VB.gate(:y, [2]), VB.gate(:cnot, [2, 4]), VB.gate(:rzz, [1, 3], param_idx=4),
           VB.gate(:s, [1]), VB.gate(:t, [3]), VB.gate(:h, [4]), VB.gate(:rxx, [3, 1], param_idx=5),
           VB.gate(:cz, [4, 2]), VB.gate(:ry, [4], angle=-1.1), VB.gate(:x, [1]), VB.gate(:z, [2])]
    θ = randn(rng, 5); w = VW.build_enzyme_wrapper(VB.ParameterizedCircuit(N, ops))
    Ud = Matrix{ComplexF64}(I, 2^N, 2^N)
    for op in ops; Ud = vqc_dense_gate(op.type, op.qubits, op.param_idx > 0 ? θ[op.param_idx] : op.fixed_angle, N) * Ud; end
    ψ = zeros(ComplexF64, 2^N); ψ[1] = 1; VW.apply_circuit_enzyme!(ψ, w, θ)
    ρ0 = vqc_randrho(2^N, rng); ρ = copy(ρ0); VW.apply_circuit_enzyme!(ρ, w, θ)
    check("VQC Enzyme wrapper psi == dense (fixed angles, y/s/t)", norm(ψ - Ud[:, 1]), 1e-13,
          note="(fixed angles were dropped: err 1.03)")
    check("VQC Enzyme wrapper rho == dense U rho U^dag", norm(ρ - Ud*ρ0*Ud'), 1e-13)
    emax = 0.0; p = 0.3
    for t in (:depolarizing, :amplitude_damping, :bit_flip, :dephasing, :phase_damping)
        ρ = copy(ρ0); VW.apply_circuit_enzyme!(ρ, VW.build_enzyme_wrapper(VB.ParameterizedCircuit(N, [VB.noise(t, [3, 1], p=p)])), Float64[])
        Ks = vqc_kraus(t, p); emax = max(emax, norm(ρ - vqc_chan(vqc_chan(ρ0, Ks, 3, N), Ks, 1, N)))
    end
    check("VQC Enzyme wrapper DM noise on 2 qubits == Kraus (5 channels)", emax, 1e-13,
          note="(AD/bit flip were skipped, only qubits[1] was hit)")
    nref = 0
    for bad in (VB.measure([1]), VB.reset([1]), VB.gate(:x, [1], if_outcome=1))
        nref += try; VW.build_enzyme_wrapper(VB.ParameterizedCircuit(N, [bad])); 0; catch; 1; end
    end
    check_true("VQC Enzyme wrapper refuses measure/reset/if_outcome (were skipped)", nref == 3)
end

let  # gradient_enzyme through a noisy DM circuit (AD + dephasing + bit flip, y, s, fixed rz) vs central FD
    rng = MersenneTwister(4)
    cc = VB.hardware_efficient_ansatz(3, 1; rotations=[:ry, :rz], noise_type=:amplitude_damping, noise_p=0.1)
    ops = vcat(cc.operations, [VB.noise(:dephasing, [2], p=0.2), VB.noise(:bit_flip, [3], p=0.1),
                               VB.gate(:y, [1]), VB.gate(:s, [2]), VB.gate(:rz, [3], angle=0.4), VB.gate(:ryy, [3, 1], param_idx=1)])
    c = VB.ParameterizedCircuit(3, ops); θ = randn(rng, c.n_params); n = length(θ)
    cf = VW.make_cost_dm(VW.build_enzyme_wrapper(c), vqc_energy_rho)
    gfd = [(cf(θ .+ 1e-6 .* (1:n .== k)) - cf(θ .- 1e-6 .* (1:n .== k))) / 2e-6 for k in 1:n]
    g = try; VW.gradient_enzyme(cf, θ); catch err; fill(NaN, n); end
    check("VQC gradient_enzyme (noisy DM, Y terms) == central FD", maximum(abs.(g .- gfd)), 1e-8)
end

let  # calculate_gradients default is right for NONLINEAR costs and SHARED parameters (parameter shift is not)
    N = 2; ψin = ComplexF64[1, 0, 0, 0]
    Yd = op_on(SYR, 1, N); Xd = op_on(SXR, 2, N); YY = op_on(SYR, 1, N) * op_on(SYR, 2, N); Zd = op_on(SZR, 1, N)
    st(θ) = exp(-im*θ[2]/2*YY) * exp(-im*θ[1]/2*Yd) * exp(-im*θ[1]/2*Xd) * ψin      # θ1 used by TWO gates
    shared(θ) = (v = st(θ); real(v'*(Zd + YY)*v))
    mse(θ) = (v = exp(-im*θ[2]/2*YY) * exp(-im*θ[1]/2*Yd) * ψin; (real(v'*Zd*v) - 0.3)^2)
    # analytic-quality reference: 4th-order central differences with a large step
    ref(f, θ) = [(-f(θ .+ 2h(k)) + 8f(θ .+ h(k)) - 8f(θ .- h(k)) + f(θ .- 2h(k))) / (12*1e-3) for k in 1:2]
    h(k) = 1e-3 .* (1:2 .== k)
    θ = [0.37, -1.21]
    e1 = maximum(abs.(calculate_gradients(shared, θ) .- ref(shared, θ)))
    e2 = maximum(abs.(calculate_gradients(mse, θ) .- ref(mse, θ)))
    eps = maximum(abs.(calculate_gradients_parameter_shift(mse, θ) .- ref(mse, θ)))
    check("VQC calculate_gradients, shared parameter", e1, 1e-8, note="(old parameter-shift fallback: err 0.41)")
    check("VQC calculate_gradients, nonlinear (MSE) cost", e2, 1e-8)
    check_true("VQC parameter shift really is invalid for an MSE cost (sanity)", eps > 0.05, note=@sprintf("(err %.3f)", eps))
    g1 = calculate_gradients_spsa(mse, θ, 0.1; rng=MersenneTwister(3))
    g2 = calculate_gradients_spsa(mse, θ, 0.1; rng=MersenneTwister(3))
    check_true("VQC SPSA reproducible with an explicit rng (F-16)", g1 == g2)
end

let  # cost functions: crash fixes, Y conventions, optimizers
    ce = CPUVariationalQuantumCircuitCostFunctions.cross_entropy_cost([0.2, 0.9], [0.0, 1.0])
    check("VQC cross_entropy_cost == -(log 0.8 + log 0.9)/2 (was UndefVarError)", abs(ce + (log(0.8) + log(0.9))/2), 1e-15)
    check_true("VQC encode_angle is exported and returns pi*x",
               CPUVariationalQuantumCircuitCostFunctions.encode_angle([0.5]) ≈ [pi/2] &&
               :encode_angle in names(CPUVariationalQuantumCircuitCostFunctions))
    check("VQC <Y> on |+i> == +1", abs(local_observable_cost(ComplexF64[1, im]/sqrt(2), 1, 1, :y) - 1), 1e-15)
    ok = try; expectation_cost(ComplexF64[0, 1, 0, 0], [1.0], [[:x, :x]], [[1, 1]], 2); false; catch; true; end
    check_true("VQC expectation_cost refuses i == j (XX gave 0 instead of 1)", ok)
    f(x) = sum((x .- 1).^2); gf(cf, x) = 2 .* (x .- 1)
    r = try; VO.Optim.minimizer(VO.optimize_optim(f, gf, [0.0, 0.0]; iterations=50)); catch; [NaN, NaN]; end
    check("VQC optimize_optim forwards kwargs to Optim.Options (was MethodError)", norm(r .- 1), 1e-8)
    opt = VO.AdamOptimizer(lr=0.1); θ = [1.0, -2.0]; g1 = [0.3, -0.5]; g2 = [0.1, 0.2]
    θ2 = VO.step!(opt, VO.step!(opt, θ, g1), g2)
    m = 0.9*0.1*g1 + 0.1*g2; v = 0.999*0.001*g1.^2 + 0.001*g2.^2
    θ1 = θ .- 0.1 .* (0.1*g1/0.1) ./ (sqrt.(0.001*g1.^2/0.001) .+ 1e-8)
    θ2r = θ1 .- 0.1 .* (m/(1-0.81)) ./ (sqrt.(v/(1-0.999^2)) .+ 1e-8)
    check("VQC Adam two steps == Kingma-Ba update (bias-corrected)", norm(θ2 - θ2r), 1e-14)
    check_true("VQC builder reset(...) callable after `using` (Base.reset clash)",
               VB.reset([1], target_state=:plus).target_state === :plus &&
               Base.reset === VB.reset)
    ops, nxt = VB.repeat_layer(VB.single_qubit_rotation_layer, 2, 3)
    check_true("VQC repeat_layer accepts a CircuitLayer-returning layer_fn", length(ops) == 6 && nxt == 7)
end

# ==============================================================================
section("SUMMARY")
@printf("  passed: %d\n  failed: %d\n", NPASS[], NFAIL[])
if NFAIL[] > 0
    println("\n  RESULT: FAILURE")
    exit(1)
else
    println("\n  RESULT: ALL CHECKS PASSED")
    exit(0)
end

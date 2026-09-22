#!/usr/bin/env julia
# Date: 2026
#
#=
================================================================================
    test_matrix_free_core.jl - Regression suite for the matrix-free engine core
================================================================================

WHAT THIS IS
------------
A standalone, stdlib-only regression suite (LinearAlgebra, Random, Printf only).
It guards the findings of _audit/AUDIT_01_matrix_free_core.md and
_audit/AUDIT_03_core_recheck.md (section 14).

HOW TO RUN
----------
    julia tests/test_matrix_free_core.jl

Prints one line per check with the measured error. Exits 0 if everything
passes, 1 if anything fails.

GROUND RULE
-----------
Every check compares the library against an INDEPENDENT dense reference built
here from `kron` chains of 2x2 matrices and plain LinearAlgebra. No library
function is ever used to validate another library function - that would be
circular.

REFERENCE CONVENTION (the one the library actually implements)
--------------------------------------------------------------
LITTLE-ENDIAN: qubit k <-> bit (k-1) of the 0-based flat index,
    i = sum_k b_k * 2^(k-1)
so a full operator equals kron(op_N, op_{N-1}, ..., op_1) - op_1 is the
RIGHTMOST kron factor. Section 10 tests this explicitly rather than assuming it.

================================================================================
=#

using LinearAlgebra
using Random
using Printf

const UTILS = joinpath(dirname(@__DIR__), "utils", "cpu")

# Load in dependency order (some modules reference their siblings via Main).
include(joinpath(UTILS, "cpuQuantumChannelGates.jl"))
include(joinpath(UTILS, "cpuHamiltonianBuilder.jl"))
include(joinpath(UTILS, "cpuQuantumStatePartialTrace.jl"))
include(joinpath(UTILS, "cpuQuantumStatePreparation.jl"))
include(joinpath(UTILS, "cpuQuantumStateObservables.jl"))
include(joinpath(UTILS, "cpuQuantumStateMeasurements.jl"))
include(joinpath(UTILS, "cpuQuantumChannelKrausOperators.jl"))
include(joinpath(UTILS, "cpuQuantumChannelUnitaryEvolutionTrotter.jl"))
include(joinpath(UTILS, "cpuQuantumChannelUnitaryEvolutionChebyshev.jl"))
include(joinpath(UTILS, "cpuQuantumChannelUnitaryEvolutionExact.jl"))
include(joinpath(UTILS, "cpuQuantumStateLanczos.jl"))
include(joinpath(UTILS, "cpuQuantumChannelRandomUnitaries.jl"))
include(joinpath(UTILS, "cpuQuantumStateCharacteristic.jl"))
include(joinpath(dirname(@__DIR__), "utils", "helpers", "TaskEvaluationHelper.jl"))  # AUDIT_03 N-9

using .CPUQuantumChannelGates
using .CPUHamiltonianBuilder
using .CPUQuantumStatePartialTrace
using .CPUQuantumStatePreparation
using .CPUQuantumStateObservables
using .CPUQuantumStateMeasurements
using .CPUQuantumChannelKraus
using .CPUQuantumChannelUnitaryEvolutionTrotter
using .CPUQuantumChannelUnitaryEvolutionChebyshev
using .CPUQuantumChannelUnitaryEvolutionExact
using .CPUQuantumStateLanczos
using .CPUQuantumChannelRandomUnitaries
using .CPUQuantumStateCharacteristic

# ==============================================================================
# INDEPENDENT DENSE REFERENCE (kron chains + LinearAlgebra ONLY)
# ==============================================================================

const I2 = ComplexF64[1 0; 0 1]
const PX = ComplexF64[0 1; 1 0]
const PY = ComplexF64[0 -im; im 0]
const PZ = ComplexF64[1 0; 0 -1]
const P0 = ComplexF64[1 0; 0 0]          # |0><0|
const P1 = ComplexF64[0 0; 0 1]          # |1><1|
const HH = ComplexF64[1 1; 1 -1] / sqrt(2)
const SS = ComplexF64[1 0; 0 im]
const TT = ComplexF64[1 0; 0 exp(im * pi / 4)]

"Elementary matrix |a><b| (0-based a,b)."
Eab(a, b) = (M = zeros(ComplexF64, 2, 2); M[a+1, b+1] = 1.0; M)

"LITTLE-ENDIAN embedding: kron(op_N, ..., op_1)."
function embedLE(ops::Dict{Int,Matrix{ComplexF64}}, N::Int)
    M = get(ops, N, I2)
    for q in (N-1):-1:1
        M = kron(M, get(ops, q, I2))
    end
    return M
end

"BIG-ENDIAN embedding: kron(op_1, ..., op_N). Used only as the endianness foil."
function embedBE(ops::Dict{Int,Matrix{ComplexF64}}, N::Int)
    M = get(ops, 1, I2)
    for q in 2:N
        M = kron(M, get(ops, q, I2))
    end
    return M
end

op1(U::Matrix{ComplexF64}, k::Int, N::Int) = embedLE(Dict(k => U), N)
op2(U::Matrix{ComplexF64}, V::Matrix{ComplexF64}, i::Int, j::Int, N::Int) =
    embedLE(Dict(i => U, j => V), N)
Id(N) = Matrix{ComplexF64}(I, 1 << N, 1 << N)

# reference gates, all built from kron chains
refRx(k, th, N) = cos(th / 2) * Id(N) - im * sin(th / 2) * op1(PX, k, N)
refRy(k, th, N) = cos(th / 2) * Id(N) - im * sin(th / 2) * op1(PY, k, N)
refRz(k, th, N) = cos(th / 2) * Id(N) - im * sin(th / 2) * op1(PZ, k, N)
refH(k, N)      = op1(HH, k, N)
refX(k, N)      = op1(PX, k, N)
refY(k, N)      = op1(PY, k, N)
refZ(k, N)      = op1(PZ, k, N)
refS(k, N)      = op1(SS, k, N)
refSdg(k, N)    = op1(Matrix(SS'), k, N)
refT(k, N)      = op1(TT, k, N)
refTdg(k, N)    = op1(Matrix(TT'), k, N)
refSm(k, N)     = op1(Eab(0, 1), k, N)        # sigma^-
refSp(k, N)     = op1(Eab(1, 0), k, N)        # sigma^+
refCNOT(c, t, N)     = op1(P0, c, N) + op2(P1, PX, c, t, N)
refCZ(i, j, N)       = Id(N) - 2 * op2(P1, P1, i, j, N)
refCRy(c, t, th, N)  = op1(P0, c, N) +
                       op2(P1, cos(th / 2) * I2 - im * sin(th / 2) * PY, c, t, N)
refRxx(i, j, th, N)  = cos(th / 2) * Id(N) - im * sin(th / 2) * op2(PX, PX, i, j, N)
refRyy(i, j, th, N)  = cos(th / 2) * Id(N) - im * sin(th / 2) * op2(PY, PY, i, j, N)
refRzz(i, j, th, N)  = cos(th / 2) * Id(N) - im * sin(th / 2) * op2(PZ, PZ, i, j, N)
refCCZ(a, b, c, N)   = Id(N) - 2 * embedLE(Dict(a => P1, b => P1, c => P1), N)
refToffoli(a, b, t, N) = Id(N) - embedLE(Dict(a => P1, b => P1), N) +
                                 embedLE(Dict(a => P1, b => P1, t => PX), N)

"""
General 4x4 gate G embedded with slot-high = qa, slot-low = qb,
i.e. G is read as kron(A_qa, B_qb). Built from kron chains of |a><b|.
"""
function refG2(G::Matrix{ComplexF64}, qa::Int, qb::Int, N::Int)
    M = zeros(ComplexF64, 1 << N, 1 << N)
    for a in 0:3, b in 0:3
        G[a+1, b+1] == 0 && continue
        M += G[a+1, b+1] *
             embedLE(Dict(qa => Eab(a >> 1, b >> 1), qb => Eab(a & 1, b & 1)), N)
    end
    return M
end

randpsi(N) = (v = randn(ComplexF64, 1 << N); v ./ norm(v))
randrho(N) = (A = randn(ComplexF64, 1 << N, 1 << N); R = A * A'; R ./ tr(R))

"Materialise a state-vector gate routine as a dense matrix, column by column."
function as_matrix(f!, N::Int)
    d = 1 << N
    M = zeros(ComplexF64, d, d)
    for c in 1:d
        e = zeros(ComplexF64, d); e[c] = 1.0
        f!(e)
        M[:, c] = e
    end
    return M
end

# ==============================================================================
# TEST HARNESS
# ==============================================================================

const FAILURES = String[]
const NCHECKS  = Ref(0)

"Record a check: passes when `err <= tol`."
function check(name::AbstractString, err::Real; tol::Real = 1e-12)
    NCHECKS[] += 1
    ok = isfinite(err) && err <= tol
    @printf("  %-64s err=%.3e  tol=%.0e  %s\n", name, err, tol, ok ? "ok" : "FAIL")
    ok || push!(FAILURES, name)
    return ok
end

"Record a check that requires a quantity to be LARGER than `lo` (a must-differ test)."
function check_gt(name::AbstractString, val::Real; lo::Real = 1e-6)
    NCHECKS[] += 1
    ok = isfinite(val) && val > lo
    @printf("  %-64s val=%.3e  >%.0e   %s\n", name, val, lo, ok ? "ok" : "FAIL")
    ok || push!(FAILURES, name)
    return ok
end

section(t) = (println(); println("="^96); println("  ", t); println("="^96))

"Run a block of checks; if it THROWS, record one failure instead of aborting the suite."
function guarded(f, name::AbstractString)
    try
        f()
    catch err
        NCHECKS[] += 1
        @printf("  %-64s THREW %s  FAIL\n", name, sprint(showerror, err)[1:min(end, 60)])
        push!(FAILURES, name * " (threw)")
    end
    return nothing
end

Random.seed!(20260920)

println("="^96)
println("  SmoQ matrix-free core - regression suite")
println("  references: kron chains + LinearAlgebra only (no library cross-validation)")
println("  julia ", VERSION, " | threads = ", Threads.nthreads())
println("="^96)

# ==============================================================================
section("1. REGRESSION: F-01  apply_cry_rho! must compute U rho U^dag (was U rho U)")
# ==============================================================================
let
    # Minimal reproducer from the audit: N=2, control=1, target=2, theta=pi/2,
    # rho = |q1=1,q2=0><...| . The broken version returned tr=0, non-Hermitian,
    # with eigenvalues [-0.5, 0, 0, 0.5].
    N, th = 2, pi / 2
    Uc = refCRy(1, 2, th, N)
    psi = ComplexF64[0, 1, 0, 0]
    rho = psi * psi'
    r = copy(rho); apply_cry_rho!(r, 1, 2, th, N)
    check("F-01 apply_cry_rho! == U rho U^dag  (minimal reproducer)", norm(r - Uc * rho * Uc'))
    check("F-01 apply_cry_rho! trace preserved", abs(real(tr(r)) - 1))
    check("F-01 apply_cry_rho! hermiticity", norm(r - r'))
    check("F-01 apply_cry_rho! no negative eigenvalue",
          max(0.0, -minimum(real.(eigvals(Hermitian((r + r') / 2))))))
    # it must NOT be U rho U any more
    check_gt("F-01 apply_cry_rho! is NOT U rho U", norm(r - Uc * rho * Uc))

    # full sweep over N and every ordered pair, random mixed states
    mx = 0.0
    for Nq in 2:5, i in 1:Nq, j in 1:Nq
        i == j && continue
        rr = randrho(Nq); rc = copy(rr)
        apply_cry_rho!(rc, i, j, 0.7123, Nq)
        U = refCRy(i, j, 0.7123, Nq)
        mx = max(mx, maximum(abs.(rc - U * rr * U')))
    end
    check("F-01 apply_cry_rho! all ordered pairs N=2..5 (incl. reversed)", mx)
end

# ==============================================================================
section("2. REGRESSION: F-02  get_expectation_pauli_string(psi,...) with X/Y")
# ==============================================================================
let
    # The broken version restricted the bra to states with all X/Y bits zero:
    # it halved the (00,11) sector and dropped the (01,10) sector entirely.
    psi1 = ComplexF64[0.6, 0.8]
    check("F-02 <X> on [0.6,0.8]  (was 0.480000, true 0.960000)",
          abs(get_expectation_pauli_string(psi1, [:X], [1], 1) - real(psi1' * PX * psi1)))

    psiy = ComplexF64[1, im] / sqrt(2)
    check("F-02 <Y> on |+i>       (true +1.0)",
          abs(get_expectation_pauli_string(psiy, [:Y], [1], 1) - real(psiy' * PY * psiy)))

    # the sector the broken version dropped completely
    pbell = ComplexF64[0, 1, 1, 0] / sqrt(2)
    Oxx = op2(PX, PX, 1, 2, 2)
    check("F-02 <X1X2> on (|01>+|10>)/sqrt2  (was 0.000000, true 1.0)",
          abs(get_expectation_pauli_string(pbell, [:X, :X], [1, 2], 2) - real(pbell' * Oxx * pbell)))

    # broad sweep: 1-, 2- and 3-body strings over every Pauli combination
    D = Dict(:X => PX, :Y => PY, :Z => PZ)
    mx1 = 0.0; mx2 = 0.0; mx3 = 0.0
    for N in 1:5
        psi = randpsi(N)
        for k in 1:N, s in (:X, :Y, :Z)
            O = op1(D[s], k, N)
            mx1 = max(mx1, abs(get_expectation_pauli_string(psi, [s], [k], N) - real(psi' * O * psi)))
        end
        for i in 1:N, j in 1:N
            i == j && continue
            for s in (:X, :Y, :Z)
                O = op2(D[s], D[s], i, j, N)
                mx2 = max(mx2, abs(get_expectation_pauli_string(psi, [s, s], [i, j], N) - real(psi' * O * psi)))
            end
        end
        if N >= 3
            for ops in [[:X, :Y, :Z], [:Z, :Z, :Z], [:X, :X, :X], [:Y, :Y, :Y], [:X, :Z, :Y], [:Y, :Z, :Z]]
                O = embedLE(Dict(t => D[ops[t]] for t in 1:3), N)
                mx3 = max(mx3, abs(get_expectation_pauli_string(psi, ops, [1, 2, 3], N) - real(psi' * O * psi)))
            end
        end
    end
    check("F-02 pauli string (psi) 1-body, N=1..5, all sites/Paulis", mx1; tol = 1e-11)
    check("F-02 pauli string (psi) 2-body, N=2..5, all ordered pairs", mx2; tol = 1e-11)
    check("F-02 pauli string (psi) 3-body mixed, N=3..5", mx3; tol = 1e-11)
end

# ==============================================================================
section("3. REGRESSION: F-03  get_expectation_pauli_string(rho,...) odd number of Y")
# ==============================================================================
let
    # The broken version used P[bra,ket] instead of P[ket,bra], flipping the sign
    # whenever the number of Y operators was odd.
    psiy = ComplexF64[1, im] / sqrt(2); rho1 = psiy * psiy'
    check("F-03 Tr(rho Y) on |+i><+i|  (was -1.000000, true +1.0)",
          abs(get_expectation_pauli_string(rho1, [:Y], [1], 1) - real(tr(rho1 * PY))))

    D = Dict(:X => PX, :Y => PY, :Z => PZ)
    mx = zeros(4)   # indexed by number of Y operators + 1
    for nY in 0:3, _ in 1:8
        N = 3
        rho = randrho(N)
        ops = Symbol[t <= nY ? :Y : :X for t in 1:3]
        O = embedLE(Dict(t => D[ops[t]] for t in 1:3), N)
        mx[nY+1] = max(mx[nY+1],
                       abs(get_expectation_pauli_string(rho, ops, [1, 2, 3], N) - real(tr(rho * O))))
    end
    for nY in 0:3
        check("F-03 pauli string (rho) 3-body with #Y = $nY", mx[nY+1]; tol = 1e-11)
    end

    # 1- and 2-body sweep
    mx1 = 0.0; mx2 = 0.0
    for N in 1:4
        rho = randrho(N)
        for k in 1:N, s in (:X, :Y, :Z)
            O = op1(D[s], k, N)
            mx1 = max(mx1, abs(get_expectation_pauli_string(rho, [s], [k], N) - real(tr(rho * O))))
        end
        for i in 1:N, j in 1:N
            i == j && continue
            for s in (:X, :Y, :Z)
                O = op2(D[s], D[s], i, j, N)
                mx2 = max(mx2, abs(get_expectation_pauli_string(rho, [s, s], [i, j], N) - real(tr(rho * O))))
            end
        end
    end
    check("F-03 pauli string (rho) 1-body, N=1..4, all sites/Paulis", mx1; tol = 1e-11)
    check("F-03 pauli string (rho) 2-body, N=2..4, all ordered pairs", mx2; tol = 1e-11)
end

# ==============================================================================
section("4. REGRESSION: F-04  Trotter 2-qubit routines must honour the argument order")
# ==============================================================================
let
    # Before: apply_two_qubit_gate_bitwise_cpu! silently sorted (q1,q2) without
    # conjugating U by SWAP, so f(U,q1,q2) == f(U,q2,q1); and the density-matrix
    # row routine did NOT sort, so evolve_trotter_rho_cpu! produced tr(rho)=0.087.
    G = random_unitary(2)            # non-symmetric 4x4

    mx = 0.0
    for N in 3:5, q1 in 1:N, q2 in 1:N
        q1 == q2 && continue
        ps = randpsi(N)
        p = copy(ps); apply_two_qubit_gate_bitwise_cpu!(p, G, q1, q2, N)
        mx = max(mx, norm(p - refG2(G, q2, q1, N) * ps))   # slot-low = q1 as PASSED
    end
    check("F-04 apply_two_qubit_gate_bitwise_cpu! == kron ref, N=3..5, all ordered pairs", mx)

    ps = randpsi(3)
    a = copy(ps); apply_two_qubit_gate_bitwise_cpu!(a, G, 1, 3, 3)
    b = copy(ps); apply_two_qubit_gate_bitwise_cpu!(b, G, 3, 1, 3)
    check_gt("F-04 argument order is honoured: f(U,1,3) != f(U,3,1)", norm(a - b))

    # density-matrix path, including reversed index pairs
    mxr = 0.0; mxtr = 0.0; mxh = 0.0
    for N in 3:4, q1 in 1:N, q2 in 1:N
        q1 == q2 && continue
        rho = randrho(N)
        U = refG2(G, q2, q1, N)
        r = copy(rho); evolve_trotter_rho_cpu!(r, [FastTrotterGate([q1, q2], G)], N, 1)
        mxr  = max(mxr, norm(r - U * rho * U'))
        mxtr = max(mxtr, abs(real(tr(r)) - 1))
        mxh  = max(mxh, norm(r - r'))
    end
    check("F-04 evolve_trotter_rho_cpu! == U rho U^dag, all ordered pairs", mxr; tol = 1e-11)
    check("F-04 evolve_trotter_rho_cpu! trace preserved (was 0.0867 for reversed)", mxtr; tol = 1e-11)
    check("F-04 evolve_trotter_rho_cpu! hermiticity (was 0.561 for reversed)", mxh; tol = 1e-11)

    # the two Trotter routines must agree with each other's convention
    mxc = 0.0
    for N in 3:4, q1 in 1:N, q2 in 1:N
        q1 == q2 && continue
        ps = randpsi(N); rp = ps * ps'
        p = copy(ps); apply_two_qubit_gate_bitwise_cpu!(p, G, q1, q2, N)
        r = copy(rp); evolve_trotter_rho_cpu!(r, [FastTrotterGate([q1, q2], G)], N, 1)
        mxc = max(mxc, norm(r - p * p'))
    end
    check("F-04 rho path and psi path agree (vector vs row routine)", mxc; tol = 1e-11)
end

# ==============================================================================
section("5. REGRESSION: F-05  precompute_exact_propagator_cpu returns a real Matrix")
# ==============================================================================
let
    pars = build_hamiltonian_parameters(4, 1;
        J_x_direction = (1.0, 1.0, 0.5), J_y_direction = (0.0, 0.0, 0.0),
        h_field = (1.0, 0.2, 0.3))
    H = Matrix(construct_sparse_hamiltonian(pars)); N = 4
    U, U_adj = precompute_exact_propagator_cpu(H, 1.0)

    NCHECKS[] += 1
    okty = U_adj isa Matrix{ComplexF64}
    @printf("  %-64s %s        %s\n", "F-05 U_adj isa Matrix{ComplexF64} (was lazy Adjoint)",
            string(typeof(U_adj)), okty ? "ok" : "FAIL")
    okty || push!(FAILURES, "F-05 U_adj type")

    # the documented pairing must not throw
    NCHECKS[] += 1
    okcall = true
    try
        rr = randrho(N); evolve_exact_rho_cpu!(rr, U, U_adj)
    catch
        okcall = false
    end
    @printf("  %-64s %s                          %s\n",
            "F-05 documented call evolve_exact_rho_cpu!(rho,U,U_adj)",
            okcall ? "runs" : "THROWS", okcall ? "ok" : "FAIL")
    okcall || push!(FAILURES, "F-05 documented API pairing")

    check("F-05 U == exp(-i H T)", norm(U - exp(-im * H * 1.0)))
    check("F-05 U_adj == U' (adjoint, i.e. conjugated)", norm(U_adj - U'))
    check_gt("F-05 U' differs from transpose(U) (conjugation applied)", norm(U' - transpose(U)))
    rho = randrho(N); r = copy(rho); evolve_exact_rho_cpu!(r, U, U_adj)
    check("F-05 evolve_exact_rho_cpu! == U rho U^dag", norm(r - U * rho * U'))
    check("F-05 evolve_exact_rho_cpu! trace preserved", abs(real(tr(r)) - 1))
    # sign of the exponent
    p1 = HamiltonianParams(1, CouplingTerm[], CouplingTerm[], [FieldTerm(1, 0.0, 0.0, 1.0)])
    U1, _ = precompute_exact_propagator_cpu(Matrix(construct_sparse_hamiltonian(p1)), 0.3)
    check("F-05 exp(-iHt) sign: H=Z gives U[1,1]=e^{-0.3i}", abs(U1[1, 1] - exp(-im * 0.3)))
end

# ==============================================================================
section("6. REGRESSION: F-06  apply_hamiltonian_bitwise! Y field must be +sigma^y")
# ==============================================================================
let
    # Before: the Y field was implemented as -sigma^y (the transpose), so
    # Chebyshev evolved exp(-i H[hy -> -hy] t) with no warning. Spectra are
    # unchanged by the bug, so only a STATE-level check can catch it.
    function Hbit(pars, N)
        d = 1 << N; M = zeros(ComplexF64, d, d); w = zeros(ComplexF64, d)
        for c in 1:d
            e = zeros(ComplexF64, d); e[c] = 1.0
            apply_hamiltonian_bitwise!(w, e, pars)
            M[:, c] = w
        end
        return M
    end
    for (nm, f, P) in [("hx", FieldTerm(1, 1.0, 0.0, 0.0), PX),
                       ("hy", FieldTerm(1, 0.0, 1.0, 0.0), PY),
                       ("hz", FieldTerm(1, 0.0, 0.0, 1.0), PZ)]
        pars = HamiltonianParams(1, CouplingTerm[], CouplingTerm[], [f])
        check("F-06 apply_hamiltonian_bitwise! single-site field $nm == Pauli", norm(Hbit(pars, 1) - P))
    end
    # and it must NOT be the transpose
    pary = HamiltonianParams(1, CouplingTerm[], CouplingTerm[], [FieldTerm(1, 0.0, 1.0, 0.0)])
    check_gt("F-06 Y field is NOT -sigma^y / transpose", norm(Hbit(pary, 1) - transpose(PY)))

    # full operator, every coupling and field non-zero, several geometries
    mx = 0.0
    for (Nx, Ny) in [(2, 1), (3, 1), (4, 1), (2, 2), (3, 2)]
        N = Nx * Ny
        pars = build_hamiltonian_parameters(Nx, Ny;
            J_x_direction = (0.7, -0.4, 1.3), J_y_direction = (0.2, 0.9, -0.6),
            h_field = (0.31, -0.52, 0.77))
        Href = zeros(ComplexF64, 1 << N, 1 << N)
        for c in vcat(pars.x_bonds, pars.y_bonds)
            Href += c.Jxx * op2(PX, PX, c.i, c.j, N) +
                    c.Jyy * op2(PY, PY, c.i, c.j, N) +
                    c.Jzz * op2(PZ, PZ, c.i, c.j, N)
        end
        for fl in pars.fields
            Href += fl.hx * op1(PX, fl.idx, N) + fl.hy * op1(PY, fl.idx, N) + fl.hz * op1(PZ, fl.idx, N)
        end
        v = randpsi(N); w = similar(v); apply_hamiltonian_bitwise!(w, v, pars)
        mx = max(mx, norm(w - Href * v))
        # the sparse builder must agree with the same kron reference
        check("F-06 construct_sparse_hamiltonian == kron ref (Nx=$Nx,Ny=$Ny)",
              maximum(abs.(Matrix(construct_sparse_hamiltonian(pars)) - Href)))
    end
    check("F-06 apply_hamiltonian_bitwise! == dense kron H (hy != 0)", mx; tol = 1e-12)

    # end-to-end: Chebyshev must reproduce exp(-iHt) with hy != 0
    N = 4
    pars = build_hamiltonian_parameters(N, 1;
        J_x_direction = (1.0, 1.0, 0.5), J_y_direction = (0.0, 0.0, 0.0),
        h_field = (0.5, 0.8, 0.3))
    H = Matrix(construct_sparse_hamiltonian(pars))
    psi0 = randpsi(N)
    for t in (0.5, 1.0, 2.0)
        out, _, _, _ = chebyshev_evolve_psi(psi0, pars, t)
        check("F-06 chebyshev_evolve_psi == exp(-iHt) at t=$t  (hy=0.8)",
              norm(out - exp(-im * H * t) * psi0); tol = 1e-10)
    end
end

# ==============================================================================
section("7. REGRESSION: F-09/F-10/F-13  minor fixes")
# ==============================================================================
let
    # F-09: a duplicated trace index used to shrink the output by a factor of 2.
    N = 3; rho = randrho(N)
    r = partial_trace(rho, [2, 2], N)
    check("F-09 partial_trace(rho,[2,2],3) dimension (was 2x2)", abs(size(r, 1) - 4))
    check("F-09 partial_trace(rho,[2,2],3) trace == 1 (was 1.1228)", abs(real(tr(r)) - 1))
    check("F-09 partial_trace(rho,[2,2],3) == partial_trace(rho,[2],3) by index sum",
          maximum(abs.(r - partial_trace(rho, [2], N))))

    # F-10: a short odd-gate list used to drop the whole odd sub-layer.
    N2 = 6
    ge = [random_unitary(2) for _ in 1:3]
    go = [random_unitary(2) for _ in 1:2]
    ps = randpsi(N2)
    b = copy(ps); apply_brickwall_layer!(b, ge, go[1:1], N2)
    c = copy(ps); apply_brickwall_layer!(c, ge, Matrix{ComplexF64}[], N2)
    check_gt("F-10 short odd-gate list still applies the gates supplied", norm(b - c))
    # and the gate it does apply is the right one, on the right pair
    d = copy(ps)
    for k in 1:3
        apply_2qubit_gate!(d, ge[k], 2k - 1, 2k, N2)
    end
    apply_2qubit_gate!(d, go[1], 2, 3, N2)
    check("F-10 short layer == even gates + first odd gate on (2,3)", norm(b - d); tol = 1e-12)

    # F-13: removing the dead loop must not change the numbers.
    function Hxxz(N, Jx, Jy, Jz, h)
        M = zeros(ComplexF64, 1 << N, 1 << N)
        for i in 1:(N-1)
            M += Jx * op2(PX, PX, i, i + 1, N) + Jy * op2(PY, PY, i, i + 1, N) +
                 Jz * op2(PZ, PZ, i, i + 1, N)
        end
        for i in 1:N
            M += h * op1(PX, i, N)
        end
        return M
    end
    mx = 0.0
    for (N3, Jx, Jy, Jz, h) in [(4, 1.0, 1.0, 1.0, 0.0), (6, 1.0, 1.0, 0.5, 0.3), (5, 0.0, 0.0, 1.0, 0.7)]
        v = randpsi(N3); w = zeros(ComplexF64, 1 << N3)
        apply_H_xxz!(v, w, N3, Jx, Jy, Jz, h)
        mx = max(mx, norm(w - Hxxz(N3, Jx, Jy, Jz, h) * v))
    end
    check("F-13 apply_H_xxz! == dense kron XXZ (after dead-loop removal)", mx; tol = 1e-13)
end

# ==============================================================================
section("8. DOC-VS-CODE: F-08 / F-12 - the formulas the docstrings now claim")
# ==============================================================================
let
    # F-08: the docstring now says <Y_k> = +2 Im(psi_i^* psi_{i+step}); check the code agrees.
    mx = 0.0
    for N in 1:4, k in 1:N
        psi = randpsi(N)
        step = 1 << (k - 1)
        manual = 0.0
        for i in 0:(1 << N - 1)
            if ((i >> (k - 1)) & 1) == 0
                manual += 2 * imag(conj(psi[i+1]) * psi[i+step+1])
            end
        end
        mx = max(mx, abs(expect_local(psi, k, N, :y) - manual),
                     abs(real(psi' * op1(PY, k, N) * psi) - manual))
    end
    check("F-08 <Y_k> == +2 Im(psi_i* psi_{i+step}) == kron reference", mx; tol = 1e-12)

    # F-12: the docstring now says J>0 is antiferromagnetic. Verify on the dense H.
    N = 6
    Hf = zeros(ComplexF64, 1 << N, 1 << N)
    for i in 1:(N-1); Hf += (-1.0) * op2(PZ, PZ, i, i + 1, N); end
    gf = eigen(Hermitian(Hf)).vectors[:, 1]
    zz_ferro = real(gf' * op2(PZ, PZ, 1, 2, N) * gf)
    Ha = zeros(ComplexF64, 1 << N, 1 << N)
    for i in 1:(N-1); Ha += (1.0) * op2(PZ, PZ, i, i + 1, N); end
    ga = eigen(Hermitian(Ha)).vectors[:, 1]
    zz_anti = real(ga' * op2(PZ, PZ, 1, 2, N) * ga)
    check("F-12 J = -1 ground state is FERROMAGNETIC (<Z1Z2> = +1)", abs(zz_ferro - 1.0); tol = 1e-10)
    check("F-12 J = +1 ground state is ANTIFERROMAGNETIC (<Z1Z2> = -1)", abs(zz_anti + 1.0); tol = 1e-10)
end

# ==============================================================================
section("9. FULL GATE SWEEP: N = 1..6, every qubit index and every ordered pair")
# ==============================================================================
let
    res = Dict{String,Float64}()
    note(k, e) = (res[k] = max(get(res, k, 0.0), e))
    cpsi(name, f!, Uref, N) = (psi = randpsi(N); p = copy(psi); f!(p);
                               note(name, maximum(abs.(p .- Uref * psi))))
    crho(name, f!, Uref, N) = (r = randrho(N); rr = copy(r); f!(rr);
                               note(name, maximum(abs.(rr .- Uref * r * Uref'))))
    th = 0.7123
    for N in 1:6
        for k in 1:N
            cpsi("apply_rx_psi!",       p -> apply_rx_psi!(p, k, th, N), refRx(k, th, N), N)
            cpsi("apply_ry_psi!",       p -> apply_ry_psi!(p, k, th, N), refRy(k, th, N), N)
            cpsi("apply_rz_psi!",       p -> apply_rz_psi!(p, k, th, N), refRz(k, th, N), N)
            cpsi("apply_hadamard_psi!", p -> apply_hadamard_psi!(p, k, N), refH(k, N), N)
            cpsi("apply_pauli_x_psi!",  p -> apply_pauli_x_psi!(p, k, N), refX(k, N), N)
            cpsi("apply_pauli_y_psi!",  p -> apply_pauli_y_psi!(p, k, N), refY(k, N), N)
            cpsi("apply_pauli_z_psi!",  p -> apply_pauli_z_psi!(p, k, N), refZ(k, N), N)
            cpsi("apply_s_psi!",        p -> apply_s_psi!(p, k, N), refS(k, N), N)
            cpsi("apply_sdagger_psi!",  p -> apply_sdagger_psi!(p, k, N), refSdg(k, N), N)
            cpsi("apply_t_psi!",        p -> apply_t_psi!(p, k, N), refT(k, N), N)
            cpsi("apply_tdagger_psi!",  p -> apply_tdagger_psi!(p, k, N), refTdg(k, N), N)
            cpsi("apply_sigma_minus_psi!", p -> apply_sigma_minus_psi!(p, k, N), refSm(k, N), N)
            cpsi("apply_sigma_plus_psi!",  p -> apply_sigma_plus_psi!(p, k, N), refSp(k, N), N)
            crho("apply_rx_rho!",       r -> apply_rx_rho!(r, k, th, N), refRx(k, th, N), N)
            crho("apply_ry_rho!",       r -> apply_ry_rho!(r, k, th, N), refRy(k, th, N), N)
            crho("apply_rz_rho!",       r -> apply_rz_rho!(r, k, th, N), refRz(k, th, N), N)
            crho("apply_hadamard_rho!", r -> apply_hadamard_rho!(r, k, N), refH(k, N), N)
            crho("apply_pauli_x_rho!",  r -> apply_pauli_x_rho!(r, k, N), refX(k, N), N)
            crho("apply_pauli_z_rho!",  r -> apply_pauli_z_rho!(r, k, N), refZ(k, N), N)
            crho("apply_t_rho!",        r -> apply_t_rho!(r, k, N), refT(k, N), N)
            crho("apply_tdagger_rho!",  r -> apply_tdagger_rho!(r, k, N), refTdg(k, N), N)
            ps = randpsi(N)
            note("population_excited_psi", abs(population_excited_psi(ps, k, N) - real(ps' * op1(P1, k, N) * ps)))
            note("population_ground_psi",  abs(population_ground_psi(ps, k, N)  - real(ps' * op1(P0, k, N) * ps)))
        end
        # EVERY ordered pair, including reversed (j < i) and non-adjacent
        for i in 1:N, j in 1:N
            i == j && continue
            cpsi("apply_cnot_psi!", p -> apply_cnot_psi!(p, i, j, N), refCNOT(i, j, N), N)
            cpsi("apply_cz_psi!",   p -> apply_cz_psi!(p, i, j, N),   refCZ(i, j, N), N)
            cpsi("apply_cry_psi!",  p -> apply_cry_psi!(p, i, j, th, N), refCRy(i, j, th, N), N)
            cpsi("apply_rxx_psi!",  p -> apply_rxx_psi!(p, i, j, th, N), refRxx(i, j, th, N), N)
            cpsi("apply_ryy_psi!",  p -> apply_ryy_psi!(p, i, j, th, N), refRyy(i, j, th, N), N)
            cpsi("apply_rzz_psi!",  p -> apply_rzz_psi!(p, i, j, th, N), refRzz(i, j, th, N), N)
            crho("apply_cnot_rho!", r -> apply_cnot_rho!(r, i, j, N), refCNOT(i, j, N), N)
            crho("apply_cz_rho!",   r -> apply_cz_rho!(r, i, j, N),   refCZ(i, j, N), N)
            crho("apply_cry_rho!",  r -> apply_cry_rho!(r, i, j, th, N), refCRy(i, j, th, N), N)
            crho("apply_rxx_rho!",  r -> apply_rxx_rho!(r, i, j, th, N), refRxx(i, j, th, N), N)
            crho("apply_ryy_rho!",  r -> apply_ryy_rho!(r, i, j, th, N), refRyy(i, j, th, N), N)
            crho("apply_rzz_rho!",  r -> apply_rzz_rho!(r, i, j, th, N), refRzz(i, j, th, N), N)
        end
        if N >= 3
            for a in 1:N, b in 1:N, c in 1:N
                (a == b || b == c || a == c) && continue
                cpsi("apply_ccz_psi!",     p -> apply_ccz_psi!(p, a, b, c, N), refCCZ(a, b, c, N), N)
                cpsi("apply_toffoli_psi!", p -> apply_toffoli_psi!(p, a, b, c, N), refToffoli(a, b, c, N), N)
            end
        end
    end
    for k in sort(collect(keys(res)))
        check("gate sweep  $k", res[k]; tol = 1e-12)
    end
end

# ==============================================================================
section("10. ALGEBRAIC IDENTITIES")
# ==============================================================================
let
    N = 4
    for (nm, f) in [("Rx", p -> apply_rx_psi!(p, 2, 0.83, N)),
                    ("Ry", p -> apply_ry_psi!(p, 2, 0.83, N)),
                    ("Rz", p -> apply_rz_psi!(p, 2, 0.83, N)),
                    ("H",  p -> apply_hadamard_psi!(p, 3, N)),
                    ("X",  p -> apply_pauli_x_psi!(p, 3, N)),
                    ("Y",  p -> apply_pauli_y_psi!(p, 3, N)),
                    ("Z",  p -> apply_pauli_z_psi!(p, 3, N)),
                    ("S",  p -> apply_s_psi!(p, 1, N)),
                    ("T",  p -> apply_t_psi!(p, 1, N)),
                    ("CNOT(4,1)", p -> apply_cnot_psi!(p, 4, 1, N)),
                    ("CZ(1,4)",   p -> apply_cz_psi!(p, 1, 4, N)),
                    ("CRy(3,1)",  p -> apply_cry_psi!(p, 3, 1, 0.4, N)),
                    ("Rxx(4,2)",  p -> apply_rxx_psi!(p, 4, 2, 0.4, N)),
                    ("Ryy(4,2)",  p -> apply_ryy_psi!(p, 4, 2, 0.4, N)),
                    ("Rzz(4,2)",  p -> apply_rzz_psi!(p, 4, 2, 0.4, N)),
                    ("CCZ(1,3,4)",     p -> apply_ccz_psi!(p, 1, 3, 4, N)),
                    ("Toffoli(4,2,1)", p -> apply_toffoli_psi!(p, 4, 2, 1, N))]
        M = as_matrix(f, N)
        check("unitarity  U U^dag == I   [$nm]", norm(M * M' - I))
    end
    check("H Z H == X  (qubit 2)",
          norm(as_matrix(p -> (apply_hadamard_psi!(p, 2, N); apply_pauli_z_psi!(p, 2, N);
                               apply_hadamard_psi!(p, 2, N)), N) - refX(2, N)))
    let e = 0.0
        for c in 1:N, t in 1:N
            c == t && continue
            e = max(e, norm(as_matrix(p -> (apply_cnot_psi!(p, c, t, N); apply_cnot_psi!(p, c, t, N)), N) - I))
        end
        check("(CNOT)^2 == I  for every ordered pair", e)
    end
    let e = 0.0
        for c in 1:N, t in 1:N
            c == t && continue
            M = as_matrix(p -> (apply_hadamard_psi!(p, t, N); apply_cz_psi!(p, c, t, N);
                                apply_hadamard_psi!(p, t, N)), N)
            e = max(e, norm(M - refCNOT(c, t, N)))
        end
        check("H_t CZ H_t == CNOT(c,t)  for every ordered pair", e)
    end
    let e = 0.0
        SW = ComplexF64[1 0 0 0; 0 0 1 0; 0 1 0 0; 0 0 0 1]
        for a in 1:N, b in 1:N
            a == b && continue
            M = as_matrix(p -> (apply_cnot_psi!(p, a, b, N); apply_cnot_psi!(p, b, a, N);
                                apply_cnot_psi!(p, a, b, N)), N)
            e = max(e, norm(M - refG2(SW, a, b, N)))
        end
        check("CNOT(a,b) CNOT(b,a) CNOT(a,b) == SWAP", e)
    end
    let e = 0.0
        for a in 1:N, b in 1:N, t in 1:N
            (a == b || b == t || a == t) && continue
            M = as_matrix(p -> (apply_hadamard_psi!(p, t, N); apply_ccz_psi!(p, a, b, t, N);
                                apply_hadamard_psi!(p, t, N)), N)
            e = max(e, norm(M - refToffoli(a, b, t, N)))
        end
        check("H_t CCZ H_t == Toffoli(a,b,t)", e)
    end
    check("S S == Z", norm(as_matrix(p -> (apply_s_psi!(p, 2, N); apply_s_psi!(p, 2, N)), N) - refZ(2, N)))
    check("T T == S", norm(as_matrix(p -> (apply_t_psi!(p, 2, N); apply_t_psi!(p, 2, N)), N) - refS(2, N)))
    check("T Tdag == I", norm(as_matrix(p -> (apply_t_psi!(p, 2, N); apply_tdagger_psi!(p, 2, N)), N) - I))
    # a controlled gate with control/target swapped must NOT be the same operator
    check_gt("CNOT(1,2) != CNOT(2,1)",
             norm(as_matrix(p -> apply_cnot_psi!(p, 1, 2, N), N) -
                  as_matrix(p -> apply_cnot_psi!(p, 2, 1, N), N)); lo = 0.1)
    check_gt("CRy(1,2) != CRy(2,1)",
             norm(as_matrix(p -> apply_cry_psi!(p, 1, 2, 0.9, N), N) -
                  as_matrix(p -> apply_cry_psi!(p, 2, 1, 0.9, N), N)); lo = 0.1)
end

# ==============================================================================
section("11. ENDIANNESS PROBES: qubit 1 must be the LSB in EVERY module")
# ==============================================================================
let
    # Each probe touches ONLY site 1 (or an asymmetric site), so little-endian
    # and big-endian give demonstrably different answers.
    N = 4
    Random.seed!(2026)
    psi = randpsi(N)

    "Pass when the LE reference matches AND the BE reference does not."
    function endian(name, got, LE, BE)
        eL = norm(got - LE); eB = norm(got - BE)
        check("LE  $name", eL)
        check_gt("not BE  $name", eB; lo = 1e-6)
    end

    p = copy(psi); apply_pauli_x_psi!(p, 1, N)
    endian("gates apply_pauli_x_psi!(k=1)", p, embedLE(Dict(1 => PX), N) * psi, embedBE(Dict(1 => PX), N) * psi)
    p = copy(psi); apply_cnot_psi!(p, 1, 4, N)
    endian("gates apply_cnot_psi!(c=1,t=4)", p,
           (embedLE(Dict(1 => P0), N) + embedLE(Dict(1 => P1, 4 => PX), N)) * psi,
           (embedBE(Dict(1 => P0), N) + embedBE(Dict(1 => P1, 4 => PX), N)) * psi)

    pars = HamiltonianParams(N, CouplingTerm[], CouplingTerm[], [FieldTerm(1, 0.0, 0.0, 1.0)])
    endian("builder construct_sparse_hamiltonian (hz on site 1)",
           Matrix(construct_sparse_hamiltonian(pars)), embedLE(Dict(1 => PZ), N), embedBE(Dict(1 => PZ), N))
    w = zeros(ComplexF64, 1 << N); apply_hamiltonian_bitwise!(w, psi, pars)
    endian("chebyshev apply_hamiltonian_bitwise! (hz on site 1)", w,
           embedLE(Dict(1 => PZ), N) * psi, embedBE(Dict(1 => PZ), N) * psi)

    o = zeros(ComplexF64, 1 << N); CPUQuantumStateLanczos.apply_Z!(psi, o, 1)
    endian("lanczos apply_Z!(k=1)", o, embedLE(Dict(1 => PZ), N) * psi, embedBE(Dict(1 => PZ), N) * psi)
    o = zeros(ComplexF64, 1 << N); CPUQuantumStateLanczos.apply_Y!(psi, o, 2)
    check("lanczos apply_Y!(k=2) == +sigma^y (not its transpose)",
          norm(o - embedLE(Dict(2 => PY), N) * psi))

    check("observables expect_local(:z,k=1) == kron ref",
          abs(expect_local(psi, 1, N, :z) - real(psi' * embedLE(Dict(1 => PZ), N) * psi)))
    check_gt("observables expect_local(:z,k=1) != big-endian value",
             abs(expect_local(psi, 1, N, :z) - real(psi' * embedBE(Dict(1 => PZ), N) * psi)); lo = 1e-6)

    rho = randrho(N); r = copy(rho); apply_channel_phase_flip!(r, 0.3, [1], N)
    KL = [sqrt(0.7) * Id(N), sqrt(0.3) * embedLE(Dict(1 => PZ), N)]
    KB = [sqrt(0.7) * Id(N), sqrt(0.3) * embedBE(Dict(1 => PZ), N)]
    endian("kraus apply_channel_phase_flip!(q=1)", r,
           sum(K * rho * K' for K in KL), sum(K * rho * K' for K in KB))

    G1 = ComplexF64[1 0; 0 exp(im * 0.3)]
    p = copy(psi); apply_one_qubit_gate_bitwise_cpu!(p, G1, 1, N)
    endian("trotter apply_one_qubit_gate_bitwise_cpu!(q=1)", p,
           embedLE(Dict(1 => G1), N) * psi, embedBE(Dict(1 => G1), N) * psi)
    p = copy(psi); apply_gate!(p, Matrix{ComplexF64}(PX), 1, N)
    endian("randunitaries apply_gate!(q=1)", p,
           embedLE(Dict(1 => PX), N) * psi, embedBE(Dict(1 => PX), N) * psi)

    # partial trace: which qubit is kept, and in which bit position?
    sA = ComplexF64[1, 0]; sB = ComplexF64[0, 1]
    sC = ComplexF64[1, 1] / sqrt(2); sD = ComplexF64[1, im] / sqrt(2)
    prod = kron(sD, kron(sC, kron(sB, sA)))       # site1=sA, site2=sB, site3=sC, site4=sD
    check("ptrace keep {1} returns rho of SITE 1 (the LSB factor)",
          norm(partial_trace(prod, [2, 3, 4], N) - sA * sA'))
    check("ptrace keep {1,3} ordered with site 1 as the LSB",
          norm(partial_trace(prod, [2, 4], N) - kron(sC * sC', sA * sA')))

    # measurement bit-string labelling
    pv = zeros(ComplexF64, 1 << N); pv[1 + 1] = 1.0      # flat index 1 => only the LSB is set
    bstr, _ = projective_measurement_all!(copy(pv), N)
    check("measurements bitstring[k] is bit (k-1) of the flat index",
          maximum(abs.(bstr .- [1, 0, 0, 0])))

    # reshape-based routines must use the same cut as partial_trace
    b12 = zeros(ComplexF64, 1 << N); b12[1] = 1 / sqrt(2); b12[1 + 1 + 2] = 1 / sqrt(2)
    check("characteristic reshape cut is {1,2}|{3,4}: S(Bell(q1,q2)) == 0",
          abs(entanglement_entropy_1d_chain(b12, N)); tol = 1e-12)
    b13 = zeros(ComplexF64, 1 << N); b13[1] = 1 / sqrt(2); b13[1 + 1 + 4] = 1 / sqrt(2)
    check("characteristic reshape cut is {1,2}|{3,4}: S(Bell(q1,q3)) == log 2",
          abs(entanglement_entropy_1d_chain(b13, N) - log(2)); tol = 1e-12)

    # state preparation kron order
    ang = [0.3, 0.9, 1.4]
    refp = kron(ComplexF64[cos(ang[3]), sin(ang[3])],
            kron(ComplexF64[cos(ang[2]), sin(ang[2])], ComplexF64[cos(ang[1]), sin(ang[1])]))
    check("preparation make_product_state == kron(q3,q2,q1)", norm(make_product_state(3, ang) - refp))
end

# ==============================================================================
section("12. CROSS-CODEBASE: JAX port convention (stored expected values, no JAX needed)")
# ==============================================================================
let
    # Reference values produced ONCE by 00_Smoq_in_jax_port/quantum_engine.py
    # (jax 0.11.0, JAX_PLATFORMS=cpu) for this exact experiment:
    #
    #   N = 4, amplitude of the basis state with SITE bits (b1,b2,b3,b4):
    #       amp(b1,b2,b3,b4) = (1+2*b1+5*b3) + i*(3-4*b2+7*b4+b1),  normalised
    #   then CNOT with control on the FIRST site and target on the LAST site
    #       JAX : qe.apply_gate(psi, qe.CNOT, (0, 3))
    #       Julia: apply_cnot_psi!(psi, 1, 4, 4)
    #
    # The JAX engine is C-ordered with qubit 0 as the MOST significant bit, so
    # its flat index is the BIT REVERSAL of the Julia (little-endian) one, while
    # the physical SITE labelling is identical: Julia site k == JAX qubit k-1.
    jax_flat = ComplexF64[
        3.00964632714422996e-02 + 9.02893898143268953e-02im,
        3.00964632714422996e-02 + 3.00964632714422975e-01im,
        1.80578779628653791e-01 + 9.02893898143268953e-02im,
        1.80578779628653791e-01 + 3.00964632714422975e-01im,
        3.00964632714422996e-02 - 3.00964632714422996e-02im,
        3.00964632714422996e-02 + 1.80578779628653791e-01im,
        1.80578779628653791e-01 - 3.00964632714422996e-02im,
        1.80578779628653791e-01 + 1.80578779628653791e-01im,
        9.02893898143268953e-02 + 3.31061095985865306e-01im,
        9.02893898143268953e-02 + 1.20385853085769198e-01im,
        2.40771706171538397e-01 + 3.31061095985865306e-01im,
        2.40771706171538397e-01 + 1.20385853085769198e-01im,
        9.02893898143268953e-02 + 2.10675242900096094e-01im,
        9.02893898143268953e-02 + 0.00000000000000000e+00im,
        2.40771706171538397e-01 + 2.10675242900096094e-01im,
        2.40771706171538397e-01 + 0.00000000000000000e+00im]

    N = 4
    bitrev(i, n) = sum(((i >> k) & 1) << (n - 1 - k) for k in 0:(n-1))
    amp(b1, b2, b3, b4) = ComplexF64(1 + 2b1 + 5b3, 3 - 4b2 + 7b4 + b1)

    psi = zeros(ComplexF64, 1 << N)
    for i in 0:(1 << N - 1)
        b = [(i >> (k - 1)) & 1 for k in 1:N]
        psi[i+1] = amp(b[1], b[2], b[3], b[4])
    end
    psi ./= norm(psi)
    p = copy(psi); apply_cnot_psi!(p, 1, 4, N)     # control = first site, target = last site

    mx = 0.0
    for i in 0:(1 << N - 1)
        mx = max(mx, abs(p[i+1] - jax_flat[bitrev(i, N) + 1]))
    end
    check("JAX cross-check: psi_julia[i] == psi_jax[bitrev_N(i)]", mx; tol = 1e-13)

    # the naive element-wise comparison MUST fail - that is the whole point
    check_gt("JAX cross-check: naive element-wise comparison differs (bit reversal required)",
             maximum(abs.(p .- jax_flat)); lo = 1e-3)

    # site labelling is identical (not mirrored): <Z> per physical site must agree
    mz = 0.0
    for k in 1:N
        zj = sum(abs2(p[i+1]) * (1 - 2 * ((i >> (k - 1)) & 1)) for i in 0:(1 << N - 1))
        zp = sum(abs2(jax_flat[i+1]) * (1 - 2 * ((i >> (N - k)) & 1)) for i in 0:(1 << N - 1))
        mz = max(mz, abs(zj - zp))
    end
    check("JAX cross-check: <Z> per PHYSICAL site agrees (labelling not mirrored)", mz; tol = 1e-13)

    # reduced density matrix: Julia packs the smallest kept site in the LSB,
    # JAX packs keep[0] in the MSB => the two differ by a 2-bit reversal.
    jax_rdm = ComplexF64[
        0.264493+0.0im       0.170290+0.050725im  0.224638+0.034420im  0.130435+0.085145im
        0.170290-0.050725im  0.134058+0.0im       0.115942-0.045290im  0.079710+0.005435im
        0.224638-0.034420im  0.115942+0.045290im  0.380435+0.0im       0.271739+0.079710im
        0.130435-0.085145im  0.079710-0.005435im  0.271739-0.079710im  0.221014+0.0im]
    perm2 = [bitrev(a, 2) + 1 for a in 0:3]        # [1,3,2,4]
    rjl = partial_trace(p, [3, 4], N)              # keep sites {1,2}
    check("JAX cross-check: rdm_julia == rdm_jax[perm2,perm2]  (perm2 = bitrev_2)",
          maximum(abs.(rjl - jax_rdm[perm2, perm2])); tol = 1e-6)
end

# ==============================================================================
section("13. SANITY: things the fixes must NOT have broken")
# ==============================================================================
let
    # partial trace against explicit index summation, every subset
    function ptrace_ref(rho, tq, N)
        tqs = sort(unique(collect(tq)))
        kq = [q for q in 1:N if !(q in tqs)]
        dk = 1 << length(kq); dt = 1 << length(tqs)
        out = zeros(ComplexF64, dk, dk)
        emb(bits, qs) = (idx = 0; for (b, q) in enumerate(qs)
                             ((bits >> (b - 1)) & 1) == 1 && (idx |= 1 << (q - 1))
                         end; idx)
        for a in 0:dk-1, b in 0:dk-1
            ia = emb(a, kq); ib = emb(b, kq); s = zero(ComplexF64)
            for t in 0:dt-1
                tt = emb(t, tqs); s += rho[(ia | tt) + 1, (ib | tt) + 1]
            end
            out[a+1, b+1] = s
        end
        out
    end
    mxp = 0.0; mxr = 0.0; mxt = 0.0
    for N in 2:5
        psi = randpsi(N); rho = psi * psi'; rr = randrho(N)
        for m in 1:(2^N - 2)
            tq = [q for q in 1:N if ((m >> (q - 1)) & 1) == 1]
            a = partial_trace(psi, tq, N); mxp = max(mxp, maximum(abs.(a - ptrace_ref(rho, tq, N))))
            c = partial_trace(rr, tq, N);  mxr = max(mxr, maximum(abs.(c - ptrace_ref(rr, tq, N))))
            mxt = max(mxt, abs(real(tr(a)) - 1), abs(real(tr(c)) - 1))
        end
    end
    check("partial_trace(psi) == explicit index summation, every subset N=2..5", mxp)
    check("partial_trace(rho) == explicit index summation, every subset N=2..5", mxr)
    check("Tr(rho_reduced) == 1, every subset", mxt; tol = 1e-11)

    # Kraus channels against explicit Kraus operator sets
    chan(Ks, rho) = sum(K * rho * K' for K in Ks)
    mxk = Dict{String,Float64}(); nk(k, v) = (mxk[k] = max(get(mxk, k, 0.0), v))
    for N in 1:3, k in 1:N
        rho = randrho(N); pp = 0.23; g = 0.31
        r = copy(rho); apply_channel_dephasing!(r, pp, [k], N)
        nk("dephasing", norm(r - chan([op1(ComplexF64[1 0; 0 sqrt(1-pp)], k, N),
                                       op1(ComplexF64[0 0; 0 sqrt(pp)], k, N)], rho)))
        r = copy(rho); apply_channel_depolarizing!(r, pp, [k], N)
        nk("depolarizing", norm(r - chan([sqrt(1-pp)*Id(N), sqrt(pp/3)*op1(PX,k,N),
                                          sqrt(pp/3)*op1(PY,k,N), sqrt(pp/3)*op1(PZ,k,N)], rho)))
        r = copy(rho); apply_channel_amplitude_damping!(r, g, [k], N)
        nk("amplitude damping", norm(r - chan([op1(ComplexF64[1 0; 0 sqrt(1-g)], k, N),
                                               op1(ComplexF64[0 sqrt(g); 0 0], k, N)], rho)))
        r = copy(rho); apply_channel_bit_flip!(r, pp, [k], N)
        nk("bit flip", norm(r - chan([sqrt(1-pp)*Id(N), sqrt(pp)*op1(PX,k,N)], rho)))
        r = copy(rho); apply_channel_phase_flip!(r, pp, [k], N)
        nk("phase flip", norm(r - chan([sqrt(1-pp)*Id(N), sqrt(pp)*op1(PZ,k,N)], rho)))
    end
    for k in sort(collect(keys(mxk)))
        check("kraus channel  $k  == explicit Kraus set", mxk[k]; tol = 1e-13)
    end

    # sigma^- dissipator (first-order Euler) against the explicit Lindbladian
    mxd = 0.0
    for N in 1:3, k in 1:N
        rho = randrho(N); gdt = 0.037
        L = op1(Eab(0, 1), k, N)
        D = L * rho * L' - 0.5 * (L' * L * rho + rho * L' * L)
        r = copy(rho); apply_sigma_minus_dissipator_rho!(r, k, gdt, N)
        mxd = max(mxd, norm(r - (rho + gdt * D)))
    end
    check("sigma^- dissipator == rho + gdt*D[sigma^-]rho", mxd; tol = 1e-13)

    # local observables and two-body correlators
    mxo = 0.0
    for N in 1:4
        psi = randpsi(N); rho = randrho(N)
        for k in 1:N, (s, P) in [(:x, PX), (:y, PY), (:z, PZ)]
            O = op1(P, k, N)
            mxo = max(mxo, abs(expect_local(psi, k, N, s) - real(psi' * O * psi)),
                           abs(expect_local(rho, k, N, s) - real(tr(rho * O))))
        end
        for i in 1:N, j in 1:N
            i == j && continue
            for (s, P) in [(:zz, PZ), (:xx, PX), (:yy, PY)]
                O = op2(P, P, i, j, N)
                mxo = max(mxo, abs(expect_corr(psi, i, j, N, s) - real(psi' * O * psi)),
                               abs(expect_corr(rho, i, j, N, s) - real(tr(rho * O))))
            end
        end
    end
    check("expect_local / expect_corr (psi and rho) == kron reference", mxo; tol = 1e-12)

    # Trotter must still be first order and still converge to exp(-iHT)
    let N = 6
        pars = build_hamiltonian_parameters(N, 1;
            J_x_direction = (1.0, 1.0, 0.5), J_y_direction = (0.0, 0.0, 0.0),
            h_field = (1.0, 0.0, 0.3))
        H = Matrix(construct_sparse_hamiltonian(pars)); T = 1.0
        psi0 = randpsi(N); exact = exp(-im * H * T) * psi0
        errs = Float64[]
        for nst in (32, 64, 128, 256)
            gates = precompute_trotter_gates_bitwise_cpu(pars, T / nst)
            p = copy(psi0); evolve_trotter_psi_cpu!(p, gates, N, nst)
            push!(errs, norm(p - exact))
        end
        slope = sum(log2(errs[i] / errs[i+1]) for i in 1:length(errs)-1) / (length(errs) - 1)
        check("Trotter convergence order == 1 (documented first order); measured slope $(round(slope, digits=4))",
              abs(slope - 1.0); tol = 0.05)
    end

    # Lanczos ground state against dense eigen
    function Hxxz(N, Jx, Jy, Jz, h)
        M = zeros(ComplexF64, 1 << N, 1 << N)
        for i in 1:(N-1)
            M += Jx*op2(PX,PX,i,i+1,N) + Jy*op2(PY,PY,i,i+1,N) + Jz*op2(PZ,PZ,i,i+1,N)
        end
        for i in 1:N; M += h * op1(PX, i, N); end
        M
    end
    for (N, Jx, Jy, Jz, h) in [(6, 1.0, 1.0, 1.0, 0.0), (6, 1.0, 1.0, 0.5, 0.3)]
        E0ex = minimum(real.(eigvals(Hermitian(Hxxz(N, Jx, Jy, Jz, h)))))
        E0, _ = lanczos_ground_state_xxz(N = N, Jx = Jx, Jy = Jy, Jz = Jz, h = h,
                                         max_iter = 120, tol = 1e-12)
        check("Lanczos E0 == eigen(H) for N=$N J=($Jx,$Jy,$Jz) h=$h", abs(E0 - E0ex); tol = 1e-10)
    end

    # Haar unitarity + Mezzadri phase fix (flat eigenphase histogram)
    let mxu = 0.0
        for nq in 1:3, _ in 1:60
            U = random_unitary(nq); mxu = max(mxu, norm(U * U' - I))
        end
        check("random_unitary: U U^dag == I (nq=1..3)", mxu; tol = 1e-12)
        ph = Float64[]
        for _ in 1:6000; append!(ph, angle.(eigvals(random_unitary(1)))); end
        nb = 12; hst = zeros(Int, nb)
        for a in ph; hst[clamp(floor(Int, (a + pi) / (2pi) * nb) + 1, 1, nb)] += 1; end
        expct = length(ph) / nb
        chi2 = sum((hst .- expct) .^ 2 ./ expct)
        check("Mezzadri phase fix: eigenphase histogram is flat (chi2=$(round(chi2,digits=2)), df=11)",
              max(0.0, chi2 - 31.26); tol = 1e-9)
    end

    # state preparation
    let mxg = 0.0
        prodLE(v) = (n = length(v); p = v[n]; for q in (n-1):-1:1; p = kron(p, v[q]); end; p)
        for N in 2:5
            z = [ComplexF64[1, 0] for _ in 1:N]; o = [ComplexF64[0, 1] for _ in 1:N]
            mxg = max(mxg, norm(make_ghz(N) - (prodLE(z) + prodLE(o)) / sqrt(2)))
            wref = zeros(ComplexF64, 1 << N)
            for k in 1:N
                v = copy(z); v[k] = o[k]; wref += prodLE(v)
            end
            mxg = max(mxg, norm(make_w(N) - wref / sqrt(N)))
        end
        check("make_ghz / make_w == kron reference (N=2..5)", mxg)
    end
end

# ==============================================================================
section("14. AUDIT_03 (2026-09-21) REGRESSIONS: resets, MCWF amplitude damping, Lüders, spin squeezing, ...")
# ==============================================================================
# Every reference below is again a dense kron/LinearAlgebra construction.

let
    # --- helpers: dense reset channel |t><t|_S ⊗ Tr_S(rho) and |fresh><s| on one qubit
    ketof(s) = s == :zero ? ComplexF64[1, 0] : s == :one ? ComplexF64[0, 1] :
               s == :plus ? ComplexF64[1, 1] / sqrt(2) : ComplexF64[1, -1] / sqrt(2)
    function reset_channel_ref(rho, qs, sts, N)
        # Σ over Kraus ops K_{s} = |t><s| on every reset qubit (independent of the library)
        out = zeros(ComplexF64, size(rho))
        for pat in 0:(1 << length(qs)) - 1
            K = Id(N)
            for (p, q) in enumerate(qs)
                b = (pat >> (p - 1)) & 1
                K = op1(ketof(sts[p]) * (b == 0 ? ComplexF64[1 0] : ComplexF64[0 1]), q, N) * K
            end
            out += K * rho * K'
        end
        out
    end

    # N-1  MCWF amplitude damping: every trajectory must be K0ψ/‖K0ψ‖ or K1ψ/‖K1ψ‖
    guarded("N-1  MCWF amplitude damping: every traje") do
        local emax = 0.0; local g = 0.5; local njump = 0
        for N in 1:3, k in 1:N, rep in 1:40
            ψ = randpsi(N); a = copy(ψ)
            apply_channel_amplitude_damping!(a, g, [k], N)
            K0 = op1(ComplexF64[1 0; 0 sqrt(1 - g)], k, N); K1 = op1(ComplexF64[0 sqrt(g); 0 0], k, N)
            b0 = K0 * ψ; b0 /= norm(b0); b1 = K1 * ψ; b1 /= norm(b1)
            d0, d1 = norm(a - b0), norm(a - b1); njump += d1 < d0
            emax = max(emax, min(d0, d1))
        end
        check("N-1 MCWF amplitude damping: trajectory ∈ {K0ψ, K1ψ}/‖·‖ ($njump jumps)", emax)
    end

    # N-2  Preparation.reset (psi): trajectory = |fresh⟩⟨s|_k ψ /‖·‖ for s ∈ {0,1}; rho = channel
    guarded("N-2  Preparation.reset (psi): trajectory") do
        local e = 0.0; local er = 0.0
        for N in 2:4, k in 1:N, st in (:zero, :one, :plus, :minus), rep in 1:5
            ψ = randpsi(N)
            v = CPUQuantumStatePreparation.reset(ψ, k, st, N)
            br = [op1(ketof(st) * (s == 0 ? ComplexF64[1 0] : ComplexF64[0 1]), k, N) * ψ for s in 0:1]
            br = [b / norm(b) for b in br]
            e = max(e, minimum(norm(v - b) for b in br))
            ρ = randrho(N)
            er = max(er, norm(CPUQuantumStatePreparation.reset(ρ, k, st, N) - reset_channel_ref(ρ, [k], [st], N)))
        end
        # multi-qubit, unsorted list: states[i] must land on qubits[i]
        for N in 3:4, rep in 1:5
            qs = randperm(N)[1:2]; sts = [:one, :plus]; ρ = randrho(N)
            er = max(er, norm(CPUQuantumStatePreparation.reset(ρ, qs, sts, N) - reset_channel_ref(ρ, qs, sts, N)))
        end
        check("N-2 Preparation.reset(psi,k): measures ONLY qubit k (N=2..4, all k)", e)
        check("N-2 Preparation.reset(rho,...) == reset channel (any k, unsorted lists)", er)
    end

    # N-3  Measurements.reset_state!(rho) is the (trace-preserving) reset channel
    guarded("N-3  Measurements.reset_state!(rho) is t") do
        local e = 0.0
        for N in 1:4, k in 1:N, st in (:zero, :one, :plus, :minus)
            ρ = randrho(N); a = copy(ρ); reset_state!(a, [k], [st], N)
            e = max(e, norm(a - reset_channel_ref(ρ, [k], [st], N)))
        end
        a = ComplexF64[0 0; 0 1]; reset_state!(a, [1], [:zero], 1)
        e = max(e, norm(a - ComplexF64[1 0; 0 0]))
        check("N-3 reset_state!(rho) == |t><t| ⊗ Tr_k(rho) (N=1..4, 4 targets; |1>->|0>)", e)
    end

    # N-4/N-5  collective spin: covariance, variance, Wineland squeezing (OAT from |+>^N)
    guarded("N-4/N-5  collective spin: covariance, va") do
        local e = 0.0; local N = 5
        Jx = 0.5 * sum(op1(PX, k, N) for k in 1:N); Jy = 0.5 * sum(op1(PY, k, N) for k in 1:N)
        Jz = 0.5 * sum(op1(PZ, k, N) for k in 1:N)
        plus = fill(ComplexF64(1), 1 << N) / sqrt(1 << N)
        for mu in (0.1, 0.25)
            ψ = exp(-im * mu * Jz * Jz) * plus
            ex(O) = real(ψ' * O * ψ)
            C = [ex(Jy * Jy) - ex(Jy)^2  0.5 * ex(Jy * Jz + Jz * Jy) - ex(Jy) * ex(Jz);
                 0.5 * ex(Jy * Jz + Jz * Jy) - ex(Jy) * ex(Jz)  ex(Jz * Jz) - ex(Jz)^2]
            xi2 = N * minimum(eigvals(Symmetric(C))) / ex(Jx)^2
            e = max(e, abs(spin_squeezing_wineland_fast(ψ, N)[1] - xi2))
            e = max(e, abs(collective_spin_covariance_yz(ψ, N) - C[1, 2]))
        end
        ψ = randpsi(N)
        for (ax, J) in ((:x, Jx), (:y, Jy), (:z, Jz))
            e = max(e, abs(collective_spin_variance(ψ, N, ax) - (real(ψ' * J * J * ψ) - real(ψ' * J * ψ)^2)))
        end
        check("N-4/5 Wineland xi^2 (full 2x2 cov), Cov(Jy,Jz), Var(J_a) vs dense", e; tol = 1e-10)
    end

    # N-7 (F-11)  Lüders rule for a degenerate observable
    guarded("N-7 (F-11)  Lüders rule for a degenerate") do
        local e = 0.0; local N = 3
        O = op1(PZ, 1, N) + op1(PZ, 3, N)          # spectrum {2, 0, 0, -2} degenerate
        F = eigen(Hermitian(O)); vals = round.(F.values, digits = 8)
        for rep in 1:60
            ψ = randpsi(N); a = copy(ψ); λ, _ = projective_measurement!(a, Matrix{ComplexF64}(O), N)
            Pλ = sum(F.vectors[:, i] * F.vectors[:, i]' for i in eachindex(vals) if abs(vals[i] - λ) < 1e-6)
            ref = Pλ * ψ; e = max(e, norm(a - ref / norm(ref)))
        end
        check("N-7 (F-11) projective_measurement!(psi,O) collapses with the Lüders rule", e)
    end

    # N-10 brick-wall with odd N applies ALL odd pairs
    guarded("N-10 brick-wall with odd N applies ALL o") do
        local N = 5
        ge = [random_unitary(2) for _ in 1:2]; go = [random_unitary(2) for _ in 1:2]
        ψ = randpsi(N); a = copy(ψ); apply_brickwall_layer!(a, ge, go, N)
        U = Id(N)
        for (G, q1, q2) in ((ge[1], 1, 2), (ge[2], 3, 4), (go[1], 2, 3), (go[2], 4, 5))
            U = refG2(G, q2, q1, N) * U        # apply_2qubit_gate!: q1 = LOW slot
        end
        check("N-10 apply_brickwall_layer! N=5 includes the (4,5) pair", norm(a - U * ψ))
    end

    # N-11 / N-12 / N-13 / N-14 small ones
    guarded("N-11 / N-12 / N-13 / N-14 small ones") do
        thrown = 0
        try; partial_trace(randrho(3), [2, 5], 3); catch; thrown += 1; end
        try; partial_trace(randpsi(3), [0], 3); catch; thrown += 1; end
        try; projective_measurement!(randpsi(2), [1, 2], [:q, :z], 2); catch; thrown += 1; end
        check("N-11/12 out-of-range trace qubit and unknown basis now throw (3 cases)", 3 - thrown; tol = 0)
        r = build_hamiltonian_parameters_simple(2, 3, :heisenberg_X)
        check("N-13 build_hamiltonian_parameters_simple: rungs of ALL rail pairs",
              r.inter_pairs == [1 => 3, 2 => 4, 3 => 5, 4 => 6] ? 0.0 : 1.0; tol = 0)
        check("N-14 purity(make_maximally_mixed(3)) = 1/8", abs(purity(make_maximally_mixed(3)) - 1 / 8))
    end

    # N-15 every exported name of every core module is defined (F-15 and the legacy spin names)
    guarded("N-15 every exported name of every core m") do
        local missing = String[]
        for M in (CPUQuantumChannelGates, CPUHamiltonianBuilder, CPUQuantumStatePartialTrace,
                  CPUQuantumStatePreparation, CPUQuantumStateObservables, CPUQuantumStateMeasurements,
                  CPUQuantumChannelKraus, CPUQuantumChannelUnitaryEvolutionTrotter,
                  CPUQuantumChannelUnitaryEvolutionChebyshev, CPUQuantumChannelUnitaryEvolutionExact,
                  CPUQuantumStateLanczos, CPUQuantumChannelRandomUnitaries, CPUQuantumStateCharacteristic)
            for s in names(M)
                isdefined(M, s) || push!(missing, "$(nameof(M)).$s")
            end
        end
        isempty(missing) || println("    undefined exports: ", join(missing, ", "))
        check("N-15 all exported names of the 13 core modules are defined", length(missing); tol = 0)
    end

    # N-9 TaskEvaluationHelper: memory capacity really is past recall
    guarded("N-9 TaskEvaluationHelper: memory capacit") do
        TE = TaskEvaluationHelper
        n = 600; u = rand(n)
        Xf = hcat(u, vcat(0.0, u[1:end-1]), vcat(0.0, 0.0, u[1:end-2]))   # x(k) holds u(k), u(k-1), u(k-2)
        Cm, _, _ = TE.compute_memory_capacity(Xf, u, 1:2)
        Cp, _, _ = TE.compute_capacity(Xf, u, 1:2)                          # prediction of i.i.d. input
        check("N-9 compute_memory_capacity of a 2-step delay line: C(1),C(2) ≈ 1", maximum(abs.(Cm .- 1)); tol = 1e-6)
        check("N-9 compute_capacity (= prediction) of i.i.d. input ≈ 0", maximum(Cp); tol = 0.1)
    end

    # Y pins for the Y-related doc fixes (numbers the docs now quote)
    guarded("Y pins for the Y-related doc fixes (numb") do
        local ψ = ComplexF64[1, im] / sqrt(2); local ρ = ψ * ψ'
        e = abs(expect_local(ψ, 1, 1, :y) - 1) + abs(expect_local(ρ, 1, 1, :y) - 1) +
            abs(get_expectation_pauli_string(ψ, [:Y], [1], 1) - 1) + abs(get_expectation_pauli_string(ρ, [:Y], [1], 1) - 1)
        φ = randpsi(4); p(i) = φ[i+1]
        doc = 2 * real(-conj(p(0))*p(11) - conj(p(1))*p(10) + conj(p(2))*p(9) + conj(p(3))*p(8) +
                        conj(p(4))*p(15) + conj(p(5))*p(14) - conj(p(6))*p(13) - conj(p(7))*p(12))
        O = embedLE(Dict(1 => PX, 2 => PY, 3 => PZ, 4 => PY), 4)
        e += abs(doc - real(φ' * O * φ)) + abs(get_expectation_pauli_string(φ, [:X, :Y, :Z, :Y], [1, 2, 3, 4], 4) - real(φ' * O * φ))
        check("Y pins: <Y>(|+i>) = +1 (4 routines); documented <X1Y2Z3Y4> formula", e)
    end
end

# ==============================================================================
println()
println("="^96)
if isempty(FAILURES)
    @printf("  PASS - %d checks, 0 failures\n", NCHECKS[])
    println("="^96)
    exit(0)
else
    @printf("  FAIL - %d checks, %d failures:\n", NCHECKS[], length(FAILURES))
    for f in FAILURES
        println("    * ", f)
    end
    println("="^96)
    exit(1)
end

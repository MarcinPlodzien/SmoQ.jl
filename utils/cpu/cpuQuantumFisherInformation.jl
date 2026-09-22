#=
================================================================================
                    CPU QUANTUM FISHER INFORMATION
                    Matrix-Free High-Performance Implementation
================================================================================

THEORY
------
Quantum Fisher Information (QFI): F = 4 Var(J) for pure states, SLD for mixed.
Parameter θ encoded via: U(θ) = exp(-iθG/2) = exp(-iθJ) where G = Σⱼ σ^(j), J = G/2
Since J = G/2, this equals F = Var(G).  GHZ with J_z gives F = N², product states F = N.
# AUDIT 2026-09-21: convention stated once for ALL functions in this file:
#   every returned F is the QFI w.r.t. the θ of encode_parameter, U(θ) = exp(-iθJ),
#   J = (1/2)Σⱼσ^(j):  F = 4 Var(J) = Var(G)  (NOT 4 Var(G)).  Cramér-Rao: Δθ ≥ 1/√(ν F).

COMPLEXITY
----------
Pure state (ψ), full:     O(n_encode × 2^N)  [NO diagonalization]
Pure state (ψ), subsystem: O(N_sub³) via Schmidt compression
Mixed state (ρ):          O(dim³) [SLD eigendecomposition]

EXPORTED FUNCTIONS
------------------
get_qfi(state, N, generator_qubits, pauli_type; subsystem_qubits=nothing, method=:sld)
  - state: Vector (ψ) or Matrix (ρ)   (AUDIT 2026-09-21: there is no θ argument; F is θ-independent)
  - N: total qubits
  - generator_qubits: qubits where encoding acts
  - pauli_type: :x, :y, or :z
  - subsystem_qubits: if nothing → full QFI, else → QFI of reduced state

encode_parameter!(state, θ, N, generator_qubits, pauli_type)
encode_parameter(state, θ, N, generator_qubits, pauli_type)
apply_generator!(out, inp, N, generator_qubits, pauli_type)
apply_generator(inp, N, generator_qubits, pauli_type)

DEPENDENCIES
------------
cpuQuantumChannelGates.jl: Pauli gates, rotation gates
cpuQuantumStatePartialTrace.jl: partial_trace (for subsystem QFI on ρ)
================================================================================
=#

module CPUQuantumFisherInformation

using LinearAlgebra

include("cpuQuantumChannelGates.jl")
include("cpuQuantumStatePartialTrace.jl")

using .CPUQuantumChannelGates: apply_pauli_x_psi!, apply_pauli_y_psi!, apply_pauli_z_psi!
using .CPUQuantumChannelGates: apply_rx_psi!, apply_ry_psi!, apply_rz_psi!
using .CPUQuantumChannelGates: apply_rx_rho!, apply_ry_rho!, apply_rz_rho!
using .CPUQuantumStatePartialTrace: partial_trace

# ============================================================================
# EXPORTS
# ============================================================================

export get_qfi
export encode_parameter!, encode_parameter
export apply_generator!, apply_generator

# ============================================================================
# CONSTANTS
# ============================================================================

const DTYPE = Float64
const CDTYPE = ComplexF64
const TOL_EIG = 1e-12

# ============================================================================
# 1. GENERATOR APPLICATION (Matrix-Free)
# ============================================================================

"""
    apply_generator!(out, inp, N, generator_qubits, pauli_type)

Apply G = Σⱼ σ^(j) to |inp⟩. Matrix-free bitwise operations.
"""
function apply_generator!(out::Vector{CDTYPE}, inp::Vector{CDTYPE}, N::Int, 
                          generator_qubits::Vector{Int}, pauli_type::Symbol)
    for q in generator_qubits
        temp = copy(inp)
        if pauli_type == :x
            apply_pauli_x_psi!(temp, q, N)
        elseif pauli_type == :y
            apply_pauli_y_psi!(temp, q, N)
        elseif pauli_type == :z
            apply_pauli_z_psi!(temp, q, N)
        else
            error("Unknown Pauli type: $pauli_type")
        end
        out .+= temp
    end
    return out
end

function apply_generator(inp::Vector{CDTYPE}, N::Int, 
                         generator_qubits::Vector{Int}, pauli_type::Symbol)
    out = zeros(CDTYPE, length(inp))
    apply_generator!(out, inp, N, generator_qubits, pauli_type)
    return out
end

# ============================================================================
# 2. ENCODING
# ============================================================================

"""
    encode_parameter!(ψ::Vector, θ, N, generator_qubits, pauli_type)

Encode θ into pure state: |ψ⟩ → exp(-iθG/2)|ψ⟩
"""
function encode_parameter!(ψ::Vector{CDTYPE}, θ::Float64, N::Int,
                           generator_qubits::Vector{Int}, pauli_type::Symbol)
    for q in generator_qubits
        if pauli_type == :x
            apply_rx_psi!(ψ, q, θ, N)
        elseif pauli_type == :y
            apply_ry_psi!(ψ, q, θ, N)
        elseif pauli_type == :z
            apply_rz_psi!(ψ, q, θ, N)
        else
            error("Unknown Pauli type: $pauli_type")
        end
    end
    return ψ
end

"""
    encode_parameter!(ρ::Matrix, θ, N, generator_qubits, pauli_type)

Encode θ into density matrix: ρ → U(θ)ρU(θ)†
"""
function encode_parameter!(ρ::Matrix{CDTYPE}, θ::Float64, N::Int,
                           generator_qubits::Vector{Int}, pauli_type::Symbol)
    for q in generator_qubits
        if pauli_type == :x
            apply_rx_rho!(ρ, q, θ, N)
        elseif pauli_type == :y
            apply_ry_rho!(ρ, q, θ, N)
        elseif pauli_type == :z
            apply_rz_rho!(ρ, q, θ, N)
        else
            error("Unknown Pauli type: $pauli_type")
        end
    end
    return ρ
end

function encode_parameter(state::Union{Vector{CDTYPE}, Matrix{CDTYPE}}, 
                          θ::Float64, N::Int,
                          generator_qubits::Vector{Int}, pauli_type::Symbol)
    state_out = copy(state)
    encode_parameter!(state_out, θ, N, generator_qubits, pauli_type)
    return state_out
end

# ============================================================================
# 3. UNIFIED QFI API
# ============================================================================

# AUDIT 2026-09-21: docstring said F_Q = 4 Var(G); the code returns Var(G) = 4 Var(J) (GHZ+J_z -> N²).
"""
    get_qfi(state, N, generator_qubits, pauli_type; kwargs...)

Compute the Quantum Fisher Information for the encoding U(θ) = exp(-iθG/2) = exp(-iθJ),
G = Σⱼ σ^(j), J = G/2:  F_Q = 4 Var(J) = Var(G) for pure states (SLD formula for ρ).

Arguments:
- `state`: Vector (ψ) or Matrix (ρ)
- `N`: total number of qubits
- `generator_qubits`: qubits where generator acts
- `pauli_type`: :x, :y, or :z
- `method`: :sld (default, exact for pure and mixed) or :variance (pure states only)
- `subsystem_qubits`: nothing → full QFI, else → SLD QFI of the reduced state on these
  qubits (any subset, any order; generator qubits outside the subset do not contribute)
- `:variance` on a Matrix keeps only the dominant eigenvector: valid for PURE ρ only

Examples:
  get_qfi(ψ, 4, [1,2], :y)                          # Pure state
  get_qfi(ρ, 4, [1,2], :z)                          # Mixed state (SLD, default)
  get_qfi(ψ, 6, [1,2], :y, subsystem_qubits=[1,2,3]) # Subsystem QFI
"""
function get_qfi(state::Vector{CDTYPE}, N::Int,
                 generator_qubits::Vector{Int}, pauli_type::Symbol;
                 subsystem_qubits::Union{Nothing, AbstractVector{<:Integer}}=nothing,  # AUDIT 2026-09-21: ranges (1:3) were a MethodError
                 tol::Float64=TOL_EIG)
    
    # Apply generator (no encoding needed - QFI is θ-invariant)
    Gψ = apply_generator(state, N, generator_qubits, pauli_type)
    
    if subsystem_qubits === nothing || Set(subsystem_qubits) == Set(1:N)
        # Full QFI: F = 4 Var(J) = Var(G) with J = G/2 - NO diagonalization
        exG = real(dot(state, Gψ))
        exG2 = real(dot(Gψ, Gψ))
        return exG2 - exG^2
    else
        # Subsystem QFI using Schmidt compression
        return _subsystem_qfi_from_vectors(state, Gψ, N, collect(Int, subsystem_qubits), tol)
    end
end

function get_qfi(state::Matrix{CDTYPE}, N::Int,
                 generator_qubits::Vector{Int}, pauli_type::Symbol;
                 subsystem_qubits::Union{Nothing, AbstractVector{<:Integer}}=nothing,  # AUDIT 2026-09-21: ranges (1:3) were a MethodError
                 method::Symbol=:sld,       # :sld is exact for pure AND mixed
                 tol::Float64=TOL_EIG)
    
    # Apply subsystem reduction if needed
    N_eff = N
    gen_qubits_eff = generator_qubits
    if subsystem_qubits !== nothing && Set(subsystem_qubits) != Set(1:N)
        trace_qubits = setdiff(1:N, subsystem_qubits)
        state = partial_trace(state, collect(trace_qubits), N)
        N_eff = length(subsystem_qubits)
        gen_map = Dict(q => findfirst(==(q), sort(subsystem_qubits)) 
                       for q in generator_qubits if q in subsystem_qubits)
        # AUDIT 2026-09-21: typed Int[] (an empty untyped comprehension gave Vector{Any} -> MethodError when no generator qubit is kept); Tr_B of [J_B, ρ] vanishes, so F = 0 then.
        gen_qubits_eff = Int[gen_map[q] for q in generator_qubits if haskey(gen_map, q)]
        isempty(gen_qubits_eff) && return 0.0
    end
    
    if method == :variance
        # PURE STATE: extract ψ from ρ = |ψ⟩⟨ψ|, use F = 4 Var(J) = Var(G)
        # AUDIT 2026-09-21: warn instead of silently purifying a mixed ρ (error up to 4.0 abs. measured)
        pur = real(sum(abs2, state))
        pur < 1 - 1e-8 && @warn "get_qfi(ρ; method=:variance) on a MIXED state (tr ρ² = $pur): result ignores all but the dominant eigenvector; use method=:sld" maxlog=1
        F_eig = eigen(Hermitian(state))
        idx = argmax(F_eig.values)
        ψ = F_eig.vectors[:, idx]
        
        # Compute variance (no encoding needed - QFI is θ-invariant)
        Gψ = apply_generator(ψ, N_eff, gen_qubits_eff, pauli_type)
        exG = real(dot(ψ, Gψ))
        exG2 = real(dot(Gψ, Gψ))
        return exG2 - exG^2
        
    else  # :sld - full SLD formula for mixed states
        # Use state directly (no encoding - QFI is θ-invariant)
        ρ = state
        
        # Compute ∂ρ/∂θ = -i[G, ρ]/2 = -i(Gρ - ρG)/2
        dim = size(ρ, 1)
        Gρ = zeros(CDTYPE, dim, dim)
        for j in 1:dim
            Gρ[:, j] = apply_generator(ρ[:, j], N_eff, gen_qubits_eff, pauli_type)
        end
        ρG = Matrix(adjoint(Gρ))  # ρG = (Gρ)† for Hermitian ρ, G
        
        # ∂ρ = -i[G,ρ]/2 because U = exp(-iGθ/2) = exp(-iJθ)
        # The SLD formula applied to this (true) ∂ρ already returns F = 4 Var(J)
        ∂ρ = -im / 2 .* (Gρ .- ρG)
        return _qfi_sld_mixed(ρ, ∂ρ, tol)
    end
end

# ============================================================================
# 4. INTERNAL HELPERS
# ============================================================================

"""
SLD QFI formula for mixed states.
F_Q = 2 Σ_{i,j} |⟨i|∂ρ|j⟩|² / (λ_i + λ_j)  for λ_i + λ_j > tol
"""
function _qfi_sld_mixed(ρ::Matrix{CDTYPE}, ∂ρ::Matrix{CDTYPE}, tol::Float64)
    ρ_h = (ρ .+ ρ') ./ 2
    ∂ρ_h = (∂ρ .+ ∂ρ') ./ 2
    
    F_eig = eigen(Hermitian(ρ_h))
    evals, evecs = F_eig.values, F_eig.vectors
    ∂ρ_eig = evecs' * ∂ρ_h * evecs
    
    qfi = zero(DTYPE)
    dim = length(evals)
    
    @inbounds for j in 1:dim, i in 1:dim
        λ_sum = evals[i] + evals[j]
        if λ_sum > tol
            qfi += 2 * abs2(∂ρ_eig[i, j]) / λ_sum
        end
    end
    return qfi
end

"""
Subsystem QFI from pure state vectors using Schmidt compression.
Works for ANY subsystem: the first-K case uses the fast path directly, any other
subset is relabelled so that the kept qubits become the first K (O(N·2^N)) and then
uses the same fast path. Permuting ψ and Gψ with the SAME permutation leaves ρ_A and
∂ρ_A unchanged up to that relabelling, so the QFI is invariant.
"""
function _subsystem_qfi_from_vectors(ψ::Vector{CDTYPE}, Gψ::Vector{CDTYPE}, 
                                     N::Int, subsystem_qubits::Vector{Int}, 
                                     tol::Float64)
    K = length(subsystem_qubits)
    if Set(subsystem_qubits) == Set(1:K)
        return _subsystem_qfi_first_K(ψ, Gψ, N, K, tol)
    else
        # General case: relabel qubits so the kept ones occupy bits 0..K-1, then reuse
        # the fast path. Both vectors must be permuted identically.
        sub = collect(subsystem_qubits)
        ψ_p  = _permute_qubits_to_front(ψ,  N, sub)
        Gψ_p = _permute_qubits_to_front(Gψ, N, sub)
        return _subsystem_qfi_first_K(ψ_p, Gψ_p, N, K, tol)
    end
end

"""
    _permute_qubits_to_front(ψ, N, front)

Reorder the qubits of ψ so that the qubits listed in `front` occupy the lowest bit
positions 1..length(front) (in ascending order), followed by the remaining qubits in
ascending order. LITTLE-ENDIAN: qubit q is bit q-1. Cost O(N·2^N), no allocation of ρ.
"""
function _permute_qubits_to_front(ψ::Vector{CDTYPE}, N::Int, front::Vector{Int})
    order = vcat(sort(front), sort(setdiff(1:N, front)))  # order[p] = old qubit -> new bit p-1
    dim = 1 << N
    out = Vector{CDTYPE}(undef, dim)
    @inbounds for old in 0:(dim - 1)
        new = 0
        for p in 1:N
            if (old >> (order[p] - 1)) & 1 == 1
                new |= (1 << (p - 1))
            end
        end
        out[new + 1] = ψ[old + 1]
    end
    return out
end

function _subsystem_qfi_first_K(ψ::Vector{CDTYPE}, Gψ::Vector{CDTYPE}, 
                                N::Int, K::Int, tol::Float64)
    dA, dB = 1 << K, 1 << (N - K)
    Ψ_mat = reshape(ψ, dA, dB)
    Φ_mat = reshape(Gψ, dA, dB)
    
    if dA <= dB
        ρ = Ψ_mat * Ψ_mat'
        term = Φ_mat * Ψ_mat'
        ∂ρ = -im / 2 .* (term .- term')
        return _qfi_sld_mixed(ρ, ∂ρ, tol)
    else
        # Schmidt compression
        Block = hcat(Ψ_mat, Φ_mat)
        F_qr = qr(Block)
        r = min(size(Block)...)
        Q = Matrix(F_qr.Q)[:, 1:r]
        
        Ψ_s, Φ_s = Q' * Ψ_mat, Q' * Φ_mat
        ρ_s = Ψ_s * Ψ_s'
        term_s = Φ_s * Ψ_s'
        ∂ρ_s = -im / 2 .* (term_s .- term_s')
        return _qfi_sld_mixed(ρ_s, ∂ρ_s, tol)
    end
end

# ============================================================================
# 5. FINITE-DIFFERENCE BASED SLD QFI
# ============================================================================

export get_qfi_finite_diff

"""
    get_qfi_finite_diff(state, N, generator_qubits, pauli_type; θ=0.0, dθ=1e-6, tol=1e-12)

Compute QFI via SLD formula using finite differences for ∂ρ/∂θ.
Works for both pure states (Vector) and mixed states (Matrix).

The parameter θ is encoded via U(θ) = exp(-iθG/2) where G = Σⱼ σ^(j), and the returned
value is the QFI with respect to that θ: F = 4 Var(J) = Var(G) for pure states (same
convention as `get_qfi`).

Arguments:
- `state`: Vector (ψ) or Matrix (ρ)
- `N`: total number of qubits
- `generator_qubits`: qubits where generator acts
- `pauli_type`: :x, :y, or :z
- `θ`: working point (default: 0.0)
- `dθ`: finite difference step size (default: 1e-6)
- `tol`: eigenvalue tolerance for SLD formula (default: 1e-12)

Returns:
- QFI computed via SLD formula: I_Q = 2 Σᵢⱼ |⟨ψⱼ|∂ρ|ψᵢ⟩|² / (pᵢ + pⱼ)

Examples:
    get_qfi_finite_diff(ψ, 4, collect(1:4), :z)              # Pure state at θ=0
    get_qfi_finite_diff(ρ, 4, collect(1:4), :y, θ=0.1)       # Mixed state at θ=0.1
    get_qfi_finite_diff(ψ, 4, [1,2], :x, dθ=1e-8)            # Custom step size
"""
function get_qfi_finite_diff(state::Vector{CDTYPE}, N::Int,
                              generator_qubits::Vector{Int}, pauli_type::Symbol;
                              θ::Float64=0.0, dθ::Float64=1e-6, tol::Float64=TOL_EIG)
    # Encode parameter and create density matrices
    ψ_θ = encode_parameter(state, θ, N, generator_qubits, pauli_type)
    ψ_plus = encode_parameter(state, θ + dθ, N, generator_qubits, pauli_type)
    ψ_minus = encode_parameter(state, θ - dθ, N, generator_qubits, pauli_type)
    
    ρ = ψ_θ * ψ_θ'
    ρ_plus = ψ_plus * ψ_plus'
    ρ_minus = ψ_minus * ψ_minus'
    
    # Finite difference derivative
    ∂ρ = (ρ_plus .- ρ_minus) ./ (2 * dθ)
    
    # The encoding U = exp(-iGθ/2) puts the 1/2 factor in ∂ρ, so the SLD
    # formula applied to this (true) ∂ρ already returns F = 4 Var(J)
    return _qfi_sld_mixed(ρ, ∂ρ, tol)
end

function get_qfi_finite_diff(state::Matrix{CDTYPE}, N::Int,
                              generator_qubits::Vector{Int}, pauli_type::Symbol;
                              θ::Float64=0.0, dθ::Float64=1e-6, tol::Float64=TOL_EIG)
    # Encode parameter into density matrices
    ρ_θ = encode_parameter(state, θ, N, generator_qubits, pauli_type)
    ρ_plus = encode_parameter(state, θ + dθ, N, generator_qubits, pauli_type)
    ρ_minus = encode_parameter(state, θ - dθ, N, generator_qubits, pauli_type)
    
    # Finite difference derivative
    ∂ρ = (ρ_plus .- ρ_minus) ./ (2 * dθ)
    
    # The SLD formula applied to this (true) ∂ρ already returns F = 4 Var(J)
    return _qfi_sld_mixed(ρ_θ, ∂ρ, tol)
end

# ============================================================================
# 6. FAST ACTIVE SUBSPACE QFI (for partial trace scenarios)
# ============================================================================
#=
====================================================================================================
                                    ACTIVE SUBSPACE QFI
                Fast QFI Computation via Schmidt Rank Compression for Subsystems
====================================================================================================

    AUTHOR:      MP
    DATE:        2026-01-15
    DESCRIPTION: High-performance QFI calculation for reduced density matrices using
                 Active Subspace Compression. Optimized for N > 16 qubits.

====================================================================================================
                                      1. PHYSICS BACKGROUND
====================================================================================================

    A. THE PROBLEM: QFI OF SUBSYSTEMS UNDER PARTICLE LOSS
    ------------------------------------------------------
    We study how quantum information encoded in a many-body state is affected by 
    particle loss (tracing out qubits). This is fundamental for understanding:
    
    1. Quantum Metrology: How robust is Heisenberg-limited sensing to decoherence?
    2. Quantum Scrambling: How does information "Page curve" under partial observation?
    3. Error Correction: Which stabilizer codes preserve QFI under local errors?
    
    Setup:
    - Initial State: |ψ(θ)⟩ = U_magic · exp(-iθG/2) |GHZ⟩
    - Generator:     G = Σⱼ σ_z^(j) (collective encoding, j ∈ encoding qubits)
    - Particle Loss: ρ_A = Tr_B(|ψ⟩⟨ψ|), tracing out subsystem B
    - Metric:        F_Q(ρ_A) via SLD formula

    B. THE SLD FORMULA FOR MIXED STATES
    ------------------------------------
    For a mixed state ρ with derivative ∂ρ/∂θ, the Quantum Fisher Information is:
    
        F_Q = 2 Σᵢⱼ |⟨i|∂ρ/∂θ|j⟩|² / (λᵢ + λⱼ)
    
    where λᵢ, |i⟩ are eigenvalues/vectors of ρ.
    
    This requires eigendecomposition of ρ, which is O(d³) for d-dimensional ρ.

    C. THE COMPUTATIONAL BOTTLENECK
    --------------------------------
    For N total qubits, keeping K qubits (tracing out N-K):
    
        dim(ρ) = 2^K
    
    When K is large (many qubits kept), ρ is HUGE:
    
        N=20, K=19 (trace out 1 qubit): ρ is 524,288 × 524,288
        Eigendecomposition: O(2^(3K)) ≈ 10^17 operations - IMPOSSIBLE!
    
    This creates an asymmetry: QFI(k=1) is slow, QFI(k=N-1) is fast.
    We want BOTH to be fast!

====================================================================================================
                            2. ALGORITHMIC OPTIMIZATIONS
====================================================================================================

    OPTIMIZATION #1: RESHAPE INSTEAD OF PARTIAL TRACE
    --------------------------------------------------
    Standard partial trace forms ρ = Tr_B(|ψ⟩⟨ψ|) explicitly.
    But for pure states, we can use a reshape trick:
    
    If |ψ⟩ ∈ H_A ⊗ H_B, reshape to matrix Ψ of size (dim_A, dim_B):
        |ψ⟩ = Σᵢⱼ Ψᵢⱼ |i⟩_A ⊗ |j⟩_B
    
    Then: ρ_A = Ψ Ψ†  (matrix multiplication, no explicit trace!)
    And:  ∂ρ_A/∂θ = ∂Ψ Ψ† + Ψ ∂Ψ†
    
    This is already much faster than forming ρ explicitly via partial_trace().

    OPTIMIZATION #2: ACTIVE SUBSPACE COMPRESSION (THE KEY INSIGHT!)
    ----------------------------------------------------------------
    Even with the reshape trick, we still need to eigendecompose ρ = Ψ Ψ†.
    When dim_A >> dim_B, this is prohibitive.
    
    KEY THEOREM (Schmidt Rank Bound):
    For any pure state |ψ⟩ ∈ H_A ⊗ H_B:
        Rank(ρ_A) ≤ min(dim_A, dim_B)
    
    This means:
        - If dim_A > dim_B: Rank(ρ_A) ≤ dim_B (ρ lives in a TINY subspace!)
        - The "active subspace" has dimension at most dim_B, not dim_A
    
    EXAMPLE: N=17 total qubits, K=14 kept (trace out 3)
        - Naive: ρ is 16,384 × 16,384, eigendecomp is O(16384³)
        - Rank bound: Rank(ρ) ≤ 2³ = 8
        - With compression: eigendecomp is O(8³) = 512 ops instead of 4×10¹² ops!
        - Speedup: ~8 BILLION times faster!

    ALGORITHM: ACTIVE SUBSPACE COMPRESSION
    ---------------------------------------
    Given Ψ (dim_kept × dim_traced) and dΨ (derivative):
    
    Step 1: Stack state and derivative
        Block = [Ψ | dΨ]  (dim_kept × 2*dim_traced)
    
    Step 2: QR decomposition to find active basis
        Block = Q_active · R
        Q_active has at most 2*dim_traced columns (the "active subspace")
    
    Step 3: Project into tiny active subspace
        Ψ_small = Q_active' · Ψ    (2*dim_traced × dim_traced)
        dΨ_small = Q_active' · dΨ  (2*dim_traced × dim_traced)
    
    Step 4: Form SMALL density matrix
        ρ_small = Ψ_small · Ψ_small'   (only 2*dim_traced × 2*dim_traced!)
        dρ_small = dΨ_small · Ψ_small' + Ψ_small · dΨ_small'
    
    Step 5: Eigendecompose ρ_small and compute QFI
        This is now O((2*dim_traced)³) instead of O(dim_kept³)
    
    RESULT: Computation time is now SYMMETRIC around k = N/2.
            QFI(k=1) is now as fast as QFI(k=N-1)!

    COMPLEXITY COMPARISON
    ---------------------
    Let N = total qubits, k = traced out qubits
    
    Method              |  Time Complexity
    --------------------|------------------
    Naive partial_trace |  O(4^(N-k))        ← Slow for small k
    Reshape only        |  O(8^(N-k))        ← Still slow for small k  
    Active Subspace     |  O(8^min(k,N-k))   ← Fast for ALL k!

====================================================================================================
    Reference: fast_QFI.jl - MP (2026)
====================================================================================================
=#

export qfi_sld_active_subspace, qfi_sld_active_subspace_finite_difference

"""
    qfi_sld_active_subspace(Ψ_mat, dΨ_mat; tol=1e-12)

FAST QFI computation using Active Subspace Compression.
Works on reshaped state matrices Ψ (dim_kept × dim_traced).

Key Optimization:
- When dim_kept ≤ dim_traced: Standard method (ρ = Ψ*Ψ†, size dim_kept²)
- When dim_kept > dim_traced: Active Subspace compression exploits 
  Schmidt rank bound: Rank(ρ) ≤ dim_traced

This makes QFI computation symmetric: large subsystems are as fast as small ones!

Arguments:
- `Ψ_mat::Matrix`: State reshaped to (dim_kept × dim_traced)
- `dΨ_mat::Matrix`: Derivative ∂Ψ/∂θ reshaped to same dimensions
- `tol::Float64`: Eigenvalue tolerance for SLD formula

Returns:
- QFI value (Float64)

Example:
```julia
# For N=10 qubits, trace out the last k=3 → keep qubits 1..7
dim_kept, dim_traced = 2^7, 2^3  # 128 × 8
Ψ_mat = reshape(ψ, dim_kept, dim_traced)
dΨ_mat = reshape((ψ_plus - ψ_minus)/(2*dθ), dim_kept, dim_traced)
qfi = qfi_sld_active_subspace(Ψ_mat, dΨ_mat)
```
"""
function qfi_sld_active_subspace(Ψ_mat::Matrix{CDTYPE}, dΨ_mat::Matrix{CDTYPE}; tol::Float64=TOL_EIG)
    dim_kept, dim_traced = size(Ψ_mat)
    
    if dim_kept <= dim_traced
        # CASE A: Standard method - reduced density matrix is small
        # ρ = Ψ * Ψ† is dim_kept × dim_kept
        ρ = Ψ_mat * Ψ_mat'
        
        # ∂ρ/∂θ = ∂Ψ*Ψ† + Ψ*∂Ψ†
        term = dΨ_mat * Ψ_mat'
        dρ = term + term'
        
        return _qfi_sld_spectral(ρ, dρ, tol)
    else
        # CASE B: Active Subspace Compression
        # Reduced density matrix would be dim_kept × dim_kept (huge!)
        # But Schmidt rank bound: Rank(ρ) ≤ dim_traced
        # Project to the active subspace spanned by columns of [Ψ, dΨ]
        
        # Stack state and derivative for shared subspace
        Block = hcat(Ψ_mat, dΨ_mat)  # dim_kept × 2*dim_traced
        
        # QR decomposition to find active basis
        F_qr = qr(Block)
        r = min(size(Block)...)  # Rank is at most 2*dim_traced
        
        # Extract thin Q (dim_kept × r) - the active subspace basis
        Q_thin = Matrix(F_qr.Q)[:, 1:r]
        
        # Project to small subspace: (r × dim_traced) matrices
        Ψ_small = Q_thin' * Ψ_mat
        dΨ_small = Q_thin' * dΨ_mat
        
        # Form small density matrix (r × r instead of dim_kept × dim_kept!)
        ρ_small = Ψ_small * Ψ_small'
        term_small = dΨ_small * Ψ_small'
        dρ_small = term_small + term_small'
        
        return _qfi_sld_spectral(ρ_small, dρ_small, tol)
    end
end

"""
    qfi_sld_active_subspace_finite_difference(ψ, ψ_plus, ψ_minus, k_traced, N; dθ=1e-6, tol=1e-12)

Compute QFI of subsystem after tracing out k qubits, using FINITE DIFFERENCES
and Active Subspace compression for efficiency.

Arguments:
- `ψ::Vector`: State at working point θ
- `ψ_plus::Vector`: State at θ + dθ
- `ψ_minus::Vector`: State at θ - dθ
- `k_traced::Int`: Number of qubits to trace out (the LAST k qubits, i.e. qubits N-k+1..N)
- `N::Int`: Total number of qubits
- `dθ::Float64`: Finite difference step size
- `tol::Float64`: Eigenvalue tolerance

Returns:
- QFI value (Float64)

Example:
```julia
# Prepare states at θ ± dθ
ψ = prepare_state(N, θ, ...)
ψ_plus = prepare_state(N, θ + dθ, ...)
ψ_minus = prepare_state(N, θ - dθ, ...)

# QFI after tracing out 2 qubits
qfi = qfi_sld_active_subspace_finite_difference(ψ, ψ_plus, ψ_minus, 2, N)
```
"""
function qfi_sld_active_subspace_finite_difference(ψ::Vector{CDTYPE}, ψ_plus::Vector{CDTYPE}, ψ_minus::Vector{CDTYPE},
                                                    k_traced::Int, N::Int; dθ::Float64=1e-6, tol::Float64=TOL_EIG)
    if k_traced == 0
        # Pure state - use variance formula
        dψ = (ψ_plus - ψ_minus) / (2 * dθ)
        norm_sq = real(dot(dψ, dψ))
        overlap = dot(ψ, dψ)
        return 4 * (norm_sq - abs2(overlap))
    end
    
    if k_traced >= N
        return 0.0  # All traced out → no information
    end
    
    # Dimensions
    dim_traced = 1 << k_traced       # 2^k
    dim_kept = 1 << (N - k_traced)   # 2^(N-k)
    
    # Reshape states to matrices: (dim_kept × dim_traced)
    Ψ_mat = reshape(ψ, dim_kept, dim_traced)
    Ψ_plus = reshape(ψ_plus, dim_kept, dim_traced)
    Ψ_minus = reshape(ψ_minus, dim_kept, dim_traced)
    
    # Derivative via central difference
    dΨ_mat = (Ψ_plus - Ψ_minus) / (2 * dθ)
    
    return qfi_sld_active_subspace(Ψ_mat, dΨ_mat; tol=tol)
end

"""
    _qfi_sld_spectral(ρ, dρ, tol)

Internal: SLD-based QFI via spectral decomposition.
F_Q = Σ_{m,n} 2|⟨m|∂ρ/∂θ|n⟩|² / (λ_m + λ_n) where λ_m + λ_n > tol
"""
function _qfi_sld_spectral(ρ::Matrix{CDTYPE}, dρ::Matrix{CDTYPE}, tol::Float64)
    λ, V = eigen(Hermitian(ρ))
    dρ_eig = V' * dρ * V
    
    qfi = zero(DTYPE)
    n = length(λ)
    @inbounds for m in 1:n, j in 1:n
        denom = λ[m] + λ[j]
        if denom > tol
            qfi += 2 * abs2(dρ_eig[m, j]) / denom
        end
    end
    return real(qfi)
end

end # module

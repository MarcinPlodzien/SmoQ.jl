# Date: 2026
#
#=
================================================================================
    cpuVQCEnzymeWrapper.jl - Enzyme-Compatible VQC Execution
================================================================================

PURPOSE:
--------
Provide Enzyme-differentiable VQC execution by avoiding closures over complex
circuit structs. Uses a "flattened" circuit representation.

APPROACH:
---------
Instead of closing over ParameterizedCircuit (which Enzyme can't handle),
we extract circuit info into simple arrays that Enzyme can differentiate through.

USAGE:
------
```julia
include("cpuVQCEnzymeWrapper.jl")
using .CPUVQCEnzymeWrapper

# Create wrapper from circuit
wrapper = build_enzyme_wrapper(circuit)

# Cost functions θ -> Float64 (Enzyme-compatible if energy_fn is, e.g. bitwise expect_*;
# a BLAS-based energy such as real(ψ'*H*ψ) makes Enzyme throw EnzymeNoDerivativeError)
cost_pure = make_cost_pure(wrapper, ψ -> energy_fn(ψ))   # pure state: NOISE IS IGNORED
cost_dm   = make_cost_dm(wrapper, ρ -> energy_fn(ρ))     # density matrix: exact Kraus noise

# Gradients with Enzyme
grad = gradient_enzyme(cost_dm, θ)
```
# AUDIT 2026-09-21: the usage block named functions that do not exist (EnzymeCircuitWrapper(circuit,N,f),
# cost_mcwf, cost_dm, gradient_enzyme(wrapper,θ,:mode)).

SUPPORTED OPERATIONS: gates rx ry rz h x y z s t cz cnot/cx rxx ryy rzz (variational or
fixed-angle); noise depolarizing, dephasing/phase_damping, amplitude_damping, bit_flip
(any number of qubits). Channel conventions are those of cpuQuantumChannelKrausOperators.jl
(dephasing: ρ₀₁ → √(1-p) ρ₀₁). Anything else (measurement, reset, trace_out, Lindblad,
classical conditioning) raises an error in build_enzyme_wrapper instead of being skipped.

================================================================================
=#

module CPUVQCEnzymeWrapper

using LinearAlgebra
using Random

# Import gate operations
include("cpuQuantumChannelGates.jl")
using .CPUQuantumChannelGates

# Try to import Enzyme
const ENZYME_AVAILABLE = try
    @eval using Enzyme
    true
catch
    false
end

export EnzymeCircuitWrapper, build_enzyme_wrapper
export make_cost_pure, make_cost_dm, gradient_enzyme
export apply_circuit_enzyme!

# ==============================================================================
# FLATTENED CIRCUIT REPRESENTATION
# ==============================================================================

"""
    EnzymeCircuitWrapper

Enzyme-compatible circuit representation using simple arrays.
Avoids complex struct closures that break Enzyme.

# Fields
- `N::Int`: Number of qubits
- `n_params::Int`: Number of variational parameters
- `op_types::Vector{Symbol}`: Operation types
- `op_qubits::Vector{Tuple{Int,Int}}`: Qubit indices (q1, q2) - q2=0 for single qubit
- `op_param_idx::Vector{Int}`: Parameter index (0 = not parameterized)
- `op_noise_p::Vector{Float64}`: Noise probability for each op
- `op_fixed_angle::Vector{Float64}`: Angle used when `op_param_idx == 0`
"""
struct EnzymeCircuitWrapper
    N::Int
    n_params::Int
    op_types::Vector{Symbol}
    op_qubits::Vector{Tuple{Int,Int}}
    op_param_idx::Vector{Int}
    op_noise_p::Vector{Float64}
    op_fixed_angle::Vector{Float64}   # AUDIT 2026-09-21: fixed angles were dropped (gate(:rz,q,angle=a) ran as angle 0)
end

const _WRAPPER_GATES = Set([:rx, :ry, :rz, :h, :x, :y, :z, :s, :t, :cz, :cnot, :cx, :rxx, :ryy, :rzz])
const _WRAPPER_NOISE = Set([:depolarizing, :dephasing, :phase_damping, :amplitude_damping, :bit_flip])

"""
    build_enzyme_wrapper(circuit::ParameterizedCircuit) -> EnzymeCircuitWrapper

Convert a ParameterizedCircuit to Enzyme-compatible wrapper.
"""
function build_enzyme_wrapper(circuit)
    op_types = Symbol[]
    op_qubits = Tuple{Int,Int}[]
    op_param_idx = Int[]
    op_noise_p = Float64[]
    op_fixed_angle = Float64[]
    
    for op in circuit.operations
        # AUDIT 2026-09-21: unsupported ops (e.g. :y/:s/:t before, measurements, resets,
        # :bit_flip/:amplitude_damping in DM mode) used to be skipped SILENTLY.
        op.if_outcome > 0 && error("build_enzyme_wrapper: classical conditioning (if_outcome) is not supported")
        if op.type in _WRAPPER_NOISE
            # AUDIT 2026-09-21: multi-qubit noise used to act on qubits[1] only; split per qubit
            for q in op.qubits
                push!(op_types, op.type); push!(op_qubits, (q, 0))
                push!(op_param_idx, 0); push!(op_noise_p, op.p); push!(op_fixed_angle, 0.0)
            end
            continue
        end
        op.type in _WRAPPER_GATES || error("build_enzyme_wrapper: operation $(op.type) is not supported")
        push!(op_types, op.type)
        
        q1 = length(op.qubits) >= 1 ? op.qubits[1] : 0
        q2 = length(op.qubits) >= 2 ? op.qubits[2] : 0
        push!(op_qubits, (q1, q2))
        
        push!(op_param_idx, op.param_idx)
        push!(op_noise_p, op.p)
        push!(op_fixed_angle, op.fixed_angle)
    end
    
    return EnzymeCircuitWrapper(
        circuit.N, circuit.n_params,
        op_types, op_qubits, op_param_idx, op_noise_p, op_fixed_angle
    )
end

# ==============================================================================
# CIRCUIT EXECUTION (PURE STATE - MCWF)
# ==============================================================================

"""
    apply_circuit_enzyme!(ψ, wrapper, θ, N)

Apply circuit to pure state. Enzyme-compatible.
"""
function apply_circuit_enzyme!(ψ::Vector{ComplexF64}, wrapper::EnzymeCircuitWrapper, 
                                θ::Vector{Float64})
    N = wrapper.N
    
    for i in eachindex(wrapper.op_types)
        op_type = wrapper.op_types[i]
        q1, q2 = wrapper.op_qubits[i]
        param_idx = wrapper.op_param_idx[i]
        noise_p = wrapper.op_noise_p[i]
        
        # Get angle if parameterized (else the gate's fixed angle). Written as a sum of
        # two branches so Enzyme never sees a pointer phi between active θ and constant memory.
        angle = (param_idx > 0 ? θ[param_idx] : 0.0) + (param_idx > 0 ? 0.0 : wrapper.op_fixed_angle[i])
        
        # Apply gate
        if op_type == :ry
            apply_ry_psi!(ψ, q1, angle, N)
        elseif op_type == :rx
            apply_rx_psi!(ψ, q1, angle, N)
        elseif op_type == :rz
            apply_rz_psi!(ψ, q1, angle, N)
        elseif op_type == :h
            apply_hadamard_psi!(ψ, q1, N)
        elseif op_type == :x
            apply_pauli_x_psi!(ψ, q1, N)
        elseif op_type == :y
            apply_pauli_y_psi!(ψ, q1, N)
        elseif op_type == :z
            apply_pauli_z_psi!(ψ, q1, N)
        elseif op_type == :s
            apply_s_psi!(ψ, q1, N)
        elseif op_type == :t
            apply_t_psi!(ψ, q1, N)
        elseif op_type == :cz
            apply_cz_psi!(ψ, q1, q2, N)
        elseif op_type == :cnot || op_type == :cx
            apply_cnot_psi!(ψ, q1, q2, N)
        elseif op_type == :rxx
            apply_rxx_psi!(ψ, q1, q2, angle, N)
        elseif op_type == :ryy
            apply_ryy_psi!(ψ, q1, q2, angle, N)
        elseif op_type == :rzz
            apply_rzz_psi!(ψ, q1, q2, angle, N)
        else
            # Noise channels: IGNORED in pure-state mode (the wrapped circuit is the
            # noiseless one). Use make_cost_dm for noisy circuits. make_cost_pure warns.
            nothing
        end
    end
    
    return ψ
end

# ==============================================================================
# CIRCUIT EXECUTION (DENSITY MATRIX)
# ==============================================================================

"""
    apply_circuit_enzyme!(ρ, wrapper, θ)

Apply circuit to density matrix. Enzyme-compatible.
"""
function apply_circuit_enzyme!(ρ::Matrix{ComplexF64}, wrapper::EnzymeCircuitWrapper,
                                θ::Vector{Float64})
    N = wrapper.N
    
    for i in eachindex(wrapper.op_types)
        op_type = wrapper.op_types[i]
        q1, q2 = wrapper.op_qubits[i]
        param_idx = wrapper.op_param_idx[i]
        noise_p = wrapper.op_noise_p[i]
        
        angle = (param_idx > 0 ? θ[param_idx] : 0.0) + (param_idx > 0 ? 0.0 : wrapper.op_fixed_angle[i])
        
        # Apply gate (DM version)
        if op_type == :ry
            apply_ry_rho!(ρ, q1, angle, N)
        elseif op_type == :rx
            apply_rx_rho!(ρ, q1, angle, N)
        elseif op_type == :rz
            apply_rz_rho!(ρ, q1, angle, N)
        elseif op_type == :h
            apply_hadamard_rho!(ρ, q1, N)
        elseif op_type == :x
            apply_pauli_x_rho!(ρ, q1, N)
        elseif op_type == :y
            # Y ρ Y = (XZ) ρ (XZ)† since XZ = -iY (the phase cancels)
            apply_pauli_z_rho!(ρ, q1, N)
            apply_pauli_x_rho!(ρ, q1, N)
        elseif op_type == :z
            apply_pauli_z_rho!(ρ, q1, N)
        elseif op_type == :s
            apply_t_rho!(ρ, q1, N); apply_t_rho!(ρ, q1, N)    # S = T²
        elseif op_type == :t
            apply_t_rho!(ρ, q1, N)
        elseif op_type == :cz
            apply_cz_rho!(ρ, q1, q2, N)
        elseif op_type == :cnot || op_type == :cx
            apply_cnot_rho!(ρ, q1, q2, N)
        elseif op_type == :rxx
            apply_rxx_rho!(ρ, q1, q2, angle, N)
        elseif op_type == :ryy
            apply_ryy_rho!(ρ, q1, q2, angle, N)
        elseif op_type == :rzz
            apply_rzz_rho!(ρ, q1, q2, angle, N)
        elseif op_type == :depolarizing && noise_p > 0
            _apply_depolarizing_kraus!(ρ, q1, noise_p, N)
        elseif (op_type == :dephasing || op_type == :phase_damping) && noise_p > 0
            _apply_dephasing_kraus!(ρ, q1, noise_p, N)
        elseif op_type == :amplitude_damping && noise_p > 0
            # AUDIT 2026-09-21: amplitude damping and bit flip were silently skipped in DM mode
            _apply_amplitude_damping_kraus!(ρ, q1, noise_p, N)
        elseif op_type == :bit_flip && noise_p > 0
            _apply_bit_flip_kraus!(ρ, q1, noise_p, N)
        end
    end
    
    return ρ
end

# Kraus operators for DM mode
function _apply_depolarizing_kraus!(ρ::Matrix{ComplexF64}, k::Int, p::Float64, N::Int)
    ρ_new = (1 - p) * ρ
    
    ρ_x = copy(ρ)
    apply_pauli_x_rho!(ρ_x, k, N)
    ρ_new .+= (p/3) .* ρ_x
    
    ρ_z = copy(ρ)
    apply_pauli_z_rho!(ρ_z, k, N)
    ρ_new .+= (p/3) .* ρ_z
    
    # Y ρ Y = (XZ) ρ (XZ)†, because XZ = -iY (i.e. Y = iXZ); the phase cancels
    # AUDIT 2026-09-21: comment said "Y = -iXZ" (sign wrong; code was right)
    ρ_y = copy(ρ)
    apply_pauli_z_rho!(ρ_y, k, N)
    apply_pauli_x_rho!(ρ_y, k, N)
    ρ_new .+= (p/3) .* ρ_y
    
    ρ .= ρ_new
end

# Dephasing: coherences of qubit k scaled by √(1-p) (= ρ → (1+√(1-p))/2 ρ + (1-√(1-p))/2 ZρZ).
# AUDIT 2026-09-21: was (1-p/2)ρ + (p/2)ZρZ (coherence × (1-p)), a different channel from
# cpuQuantumChannelKrausOperators / the MCWF path of the executor for the same p.
function _apply_dephasing_kraus!(ρ::Matrix{ComplexF64}, k::Int, p::Float64, N::Int)
    ρ_z = copy(ρ)
    apply_pauli_z_rho!(ρ_z, k, N)
    s = sqrt(1 - p)
    ρ .= ((1 + s)/2) .* ρ .+ ((1 - s)/2) .* ρ_z
end

# Amplitude damping (exact Kraus): K0 = |0⟩⟨0| + √(1-γ)|1⟩⟨1|, K1 = √γ|0⟩⟨1|
function _apply_amplitude_damping_kraus!(ρ::Matrix{ComplexF64}, k::Int, γ::Float64, N::Int)
    dim = size(ρ, 1)
    mask = 1 << (k - 1)
    s = sqrt(1 - γ)
    @inbounds for j0 in 0:(dim-1), i0 in 0:(dim-1)
        ((i0 & mask) == 0 && (j0 & mask) == 0) || continue
        i1 = i0 | mask; j1 = j0 | mask
        ρ11 = ρ[i1+1, j1+1]
        ρ[i0+1, j0+1] += γ * ρ11
        ρ[i1+1, j1+1]  = (1 - γ) * ρ11
        ρ[i0+1, j1+1] *= s
        ρ[i1+1, j0+1] *= s
    end
    return ρ
end

# Bit flip: ρ → (1-p)ρ + p XρX
function _apply_bit_flip_kraus!(ρ::Matrix{ComplexF64}, k::Int, p::Float64, N::Int)
    ρ_x = copy(ρ)
    apply_pauli_x_rho!(ρ_x, k, N)
    ρ .= (1 - p) .* ρ .+ p .* ρ_x
end

# ==============================================================================
# COST FUNCTIONS
# ==============================================================================

"""
Create pure-state cost function (for VQE energy). Noise channels in the circuit are
IGNORED (noiseless circuit); a warning is issued if any are present.
"""
function make_cost_pure(wrapper::EnzymeCircuitWrapper, energy_fn::Function)
    if any(i -> wrapper.op_types[i] in _WRAPPER_NOISE && wrapper.op_noise_p[i] > 0, eachindex(wrapper.op_types))
        @warn "make_cost_pure: noise channels are ignored in pure-state mode; use make_cost_dm" maxlog=1
    end
    function cost(θ::Vector{Float64})::Float64
        dim = 1 << wrapper.N
        ψ = zeros(ComplexF64, dim)
        ψ[1] = 1.0
        apply_circuit_enzyme!(ψ, wrapper, θ)
        return energy_fn(ψ)
    end
    return cost
end

"""
Create density matrix cost function (for noisy VQE).
"""
function make_cost_dm(wrapper::EnzymeCircuitWrapper, energy_fn::Function)
    function cost(θ::Vector{Float64})::Float64
        dim = 1 << wrapper.N
        ρ = zeros(ComplexF64, dim, dim)
        ρ[1, 1] = 1.0
        apply_circuit_enzyme!(ρ, wrapper, θ)
        return energy_fn(ρ)
    end
    return cost
end

# ==============================================================================
# ENZYME GRADIENT
# ==============================================================================

"""
    gradient_enzyme(cost_fn, θ) -> Vector{Float64}

Compute gradient using Enzyme reverse-mode autodiff.

NOTE: The cost function is wrapped in Const() because it may capture
immutable data (like the EnzymeCircuitWrapper).
"""
function gradient_enzyme(cost_fn, θ::Vector{Float64})
    if !ENZYME_AVAILABLE
        error("Enzyme not available")
    end
    
    dθ = zeros(Float64, length(θ))
    θ_copy = copy(θ)
    # Use Const(cost_fn) because the function closes over immutable data
    Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(cost_fn), Enzyme.Active, Enzyme.Duplicated(θ_copy, dθ))
    return dθ
end

# ==============================================================================
# SPSA WITH PROPER HYPERPARAMETERS
# ==============================================================================

export SPSAState, spsa_step!, spsa_gradient

"""
SPSA optimizer state with proper scheduling.

Standard hyperparameter schedule (Spall 1998):
- a_k = a / (A + k)^α
- c_k = c / k^γ

Recommended: α=0.602, γ=0.101, A=10% of iterations
"""
mutable struct SPSAState
    a::Float64      # Learning rate scale
    c::Float64      # Perturbation scale
    A::Float64      # Stability constant
    α::Float64      # LR decay exponent
    γ::Float64      # Perturbation decay exponent
    k::Int          # Current iteration
end

function SPSAState(; a=0.5, c=0.1, A=10.0, α=0.602, γ=0.101)
    SPSAState(a, c, A, α, γ, 0)
end

"""
Compute SPSA gradient estimate with proper scheduling.
"""
function spsa_gradient(cost_fn, θ::Vector{Float64}, state::SPSAState)
    state.k += 1
    k = state.k
    
    # Scheduled parameters
    a_k = state.a / (state.A + k)^state.α
    c_k = state.c / k^state.γ
    
    # Random perturbation (Bernoulli ±1)
    n = length(θ)
    Δ = 2.0 .* (rand(n) .> 0.5) .- 1.0
    
    # Evaluate cost at ±perturbation
    θ_plus = θ .+ c_k .* Δ
    θ_minus = θ .- c_k .* Δ
    
    f_plus = cost_fn(θ_plus)
    f_minus = cost_fn(θ_minus)
    
    # Gradient estimate
    g = (f_plus - f_minus) ./ (2 * c_k .* Δ)
    
    return g, a_k  # Return gradient and current LR
end

"""
Single SPSA optimization step.
"""
function spsa_step!(θ::Vector{Float64}, cost_fn, state::SPSAState)
    g, a_k = spsa_gradient(cost_fn, θ, state)
    θ .-= a_k .* g
    return θ
end

end # module CPUVQCEnzymeWrapper

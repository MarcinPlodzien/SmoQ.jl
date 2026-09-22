# Date: 2026
#
#=
================================================================================
    cpuVariationalQuantumCircuitExecutor.jl - Dual-Mode Circuit Execution
================================================================================

PURPOSE:
--------
Execute variational quantum circuits on both pure states (MCWF) and density
matrices (exact Kraus). All operations use matrix-free bitwise implementations.

EXECUTION MODES:
----------------
1. PURE STATE (MCWF):
   apply_circuit!(ψ::Vector, circuit, θ)
   - Gates: direct bitwise application
   - Noise: stochastic sampling (Monte Carlo Wave Function)
   - Measurement: projective collapse with random outcome
   - Reset: trace out + tensor in fresh state

2. DENSITY MATRIX (EXACT):
   apply_circuit!(ρ::Matrix, circuit, θ)
   - Gates: ρ' = U ρ U†
   - Noise: Kraus operators ρ' = Σₖ Kₖ ρ Kₖ† (same channel conventions as the
     pure-state/MCWF path, so the MCWF average converges to the DM result)
   - Measurement: NON-SELECTIVE, ρ' = Σ_s P_s ρ P_s in the requested basis
     (no outcome is recorded, so `if_outcome` conditioning is not supported here)
   - Reset: ρ' = |target⟩⟨target| ⊗ Tr_k ρ
   # AUDIT 2026-09-21: header claimed "measurement = partial trace"; see the fixes below.

USAGE:
------
```julia
using .CPUVariationalQuantumCircuitExecutor

# Pure state (fast, stochastic for noise)
ψ = zeros(ComplexF64, 2^N); ψ[1] = 1.0
outcomes = apply_circuit!(ψ, circuit, θ)

# Density matrix (exact, deterministic)
ρ = zeros(ComplexF64, 2^N, 2^N); ρ[1,1] = 1.0
apply_circuit!(ρ, circuit, θ)
```

================================================================================
=#

module CPUVariationalQuantumCircuitExecutor

using LinearAlgebra

# Import circuit builder
include("cpuVariationalQuantumCircuitBuilder.jl")
using .CPUVariationalQuantumCircuitBuilder

# Import gate operations
include("cpuQuantumChannelGates.jl")
using .CPUQuantumChannelGates

# Import measurements module (for projective_measurement!, reset_state!)
include("cpuQuantumStateMeasurements.jl")
using .CPUQuantumStateMeasurements: projective_measurement!, reset_state!, reset_qubit!

# Import partial trace module (for partial_trace)
include("cpuQuantumStatePartialTrace.jl")
using .CPUQuantumStatePartialTrace: partial_trace, partial_trace_regions

# Import Kraus operators module (for noise channels)
include("cpuQuantumChannelKrausOperators.jl")
using .CPUQuantumChannelKraus

export apply_circuit!, apply_operation!, CircuitResult
export apply_circuit_pure!, apply_circuit_dm!

# ==============================================================================
# OPERATION CATEGORIES (imported from builder)
# ==============================================================================

const GATE_TYPES = CPUVariationalQuantumCircuitBuilder.GATE_TYPES
const NOISE_TYPES = CPUVariationalQuantumCircuitBuilder.NOISE_TYPES
const MEASURE_TYPES = CPUVariationalQuantumCircuitBuilder.MEASURE_TYPES
const RESET_TYPES = CPUVariationalQuantumCircuitBuilder.RESET_TYPES
const TRACE_TYPES = CPUVariationalQuantumCircuitBuilder.TRACE_TYPES

# ==============================================================================
# MAIN DISPATCH: PURE STATE
# ==============================================================================

"""
    apply_circuit!(ψ::Vector{ComplexF64}, circuit::ParameterizedCircuit, θ::Vector{Float64}) -> CircuitResult

Apply circuit to pure state using MCWF (stochastic for noise).

# Returns
- `CircuitResult` with final state and measurement outcomes
"""
function apply_circuit!(ψ::Vector{ComplexF64}, circuit::ParameterizedCircuit, θ::Vector{Float64})
    @assert length(ψ) == 1 << circuit.N "State dimension mismatch"
    @assert length(θ) >= circuit.n_params "Not enough parameters"
    
    outcomes = Int[]
    
    for op in circuit.operations
        # Check classical conditioning
        if op.if_outcome > 0
            # Skip if condition not met
            if op.if_outcome > length(outcomes) || outcomes[op.if_outcome] != 1
                continue
            end
        end
        
        result = apply_operation!(ψ, op, θ, circuit.N)
        if !isnothing(result)
            append!(outcomes, result)
        end
    end
    
    return CircuitResult(ψ, outcomes)
end

"""
    apply_operation!(ψ::Vector, op::CircuitOperation, θ, N)

Apply a single operation to pure state. Returns measurement outcomes if applicable.
"""
function apply_operation!(ψ::Vector{ComplexF64}, op::CircuitOperation, θ::Vector{Float64}, N::Int)
    if op.type in GATE_TYPES
        return apply_gate_psi!(ψ, op, θ, N)
    elseif op.type in NOISE_TYPES
        return apply_noise_mcwf!(ψ, op, N)
    elseif op.type in MEASURE_TYPES
        return apply_measure_psi!(ψ, op, N)
    elseif op.type in RESET_TYPES
        return apply_reset_psi!(ψ, op, N)
    elseif op.type in TRACE_TYPES
        return apply_trace_out_psi!(ψ, op, N)
    elseif op.type == :lindblad_step
        return apply_lindblad_mcwf!(ψ, op, N)
    else
        error("Unknown operation type: $(op.type)")
    end
end

# ==============================================================================
# GATE APPLICATION (PURE STATE)
# ==============================================================================

function apply_gate_psi!(ψ::Vector{ComplexF64}, op::CircuitOperation, θ::Vector{Float64}, N::Int)
    angle = op.param_idx > 0 ? θ[op.param_idx] : op.fixed_angle
    q = op.qubits
    
    if op.type == :rx
        apply_rx_psi!(ψ, q[1], angle, N)
    elseif op.type == :ry
        apply_ry_psi!(ψ, q[1], angle, N)
    elseif op.type == :rz
        apply_rz_psi!(ψ, q[1], angle, N)
    elseif op.type == :h
        apply_hadamard_psi!(ψ, q[1], N)
    elseif op.type == :x
        apply_pauli_x_psi!(ψ, q[1], N)
    elseif op.type == :y
        apply_pauli_y_psi!(ψ, q[1], N)
    elseif op.type == :z
        apply_pauli_z_psi!(ψ, q[1], N)
    elseif op.type == :s
        apply_s_psi!(ψ, q[1], N)
    elseif op.type == :t
        apply_t_psi!(ψ, q[1], N)
    elseif op.type == :cz
        apply_cz_psi!(ψ, q[1], q[2], N)
    elseif op.type == :cnot || op.type == :cx
        apply_cnot_psi!(ψ, q[1], q[2], N)
    elseif op.type == :rxx
        apply_rxx_psi!(ψ, q[1], q[2], angle, N)
    elseif op.type == :ryy
        apply_ryy_psi!(ψ, q[1], q[2], angle, N)
    elseif op.type == :rzz
        apply_rzz_psi!(ψ, q[1], q[2], angle, N)
    end
    
    return nothing
end

# ==============================================================================
# NOISE (uses CPUQuantumChannelKrausOperators)
# ==============================================================================

function apply_noise_mcwf!(ψ::Vector{ComplexF64}, op::CircuitOperation, N::Int)
    p = op.p
    qubits = op.qubits
    
    if op.type == :depolarizing
        apply_channel_depolarizing!(ψ, p, qubits, N)
    elseif op.type == :amplitude_damping
        apply_channel_amplitude_damping!(ψ, p, qubits, N)
    elseif op.type == :dephasing
        apply_channel_dephasing!(ψ, p, qubits, N)
    elseif op.type == :bit_flip
        apply_channel_bit_flip!(ψ, p, qubits, N)
    elseif op.type == :phase_damping
        apply_channel_dephasing!(ψ, p, qubits, N)  # Same as dephasing
    else
        error("Noise channel $(op.type) not implemented")  # AUDIT 2026-09-21: was a silent no-op (:thermal_relaxation)
    end
    
    return nothing
end

# ==============================================================================
# MEASUREMENT (uses CPUQuantumStateMeasurements)
# ==============================================================================

function apply_measure_psi!(ψ::Vector{ComplexF64}, op::CircuitOperation, N::Int)
    # Use projective_measurement! from Measurements module
    outcomes, _ = projective_measurement!(ψ, op.qubits, op.basis, N)
    return outcomes
end

# ==============================================================================
# RESET (uses CPUQuantumStateMeasurements)
# ==============================================================================

function apply_reset_psi!(ψ::Vector{ComplexF64}, op::CircuitOperation, N::Int)
    # Use reset_state! from Measurements module
    targets = fill(op.target_state, length(op.qubits))
    reset_state!(ψ, op.qubits, targets, N)
    return nothing
end

# ==============================================================================
# TRACE OUT (PURE STATE -> needs partial trace, returns density matrix)
# ==============================================================================

function apply_trace_out_psi!(ψ::Vector{ComplexF64}, op::CircuitOperation, N::Int)
    # NOTE: trace_out converts pure state to density matrix for remaining qubits
    # This changes the state type - should be handled by circuit executor
    @warn "trace_out in pure state mode: use partial_trace from cpuQuantumStatePartialTrace.jl"
    return nothing
end

# ==============================================================================
# LINDBLADIAN MCWF (stub - use existing module)
# ==============================================================================

function apply_lindblad_mcwf!(ψ::Vector{ComplexF64}, op::CircuitOperation, N::Int)
    # TODO: Integrate with existing Lindbladian MCWF module
    @warn "Lindbladian step not yet integrated - skipping"
    return nothing
end

# ==============================================================================
# MAIN DISPATCH: DENSITY MATRIX
# ==============================================================================

"""
    apply_circuit!(ρ::Matrix{ComplexF64}, circuit::ParameterizedCircuit, θ::Vector{Float64})

Apply circuit to density matrix using exact Kraus operators.
"""
function apply_circuit!(ρ::Matrix{ComplexF64}, circuit::ParameterizedCircuit, θ::Vector{Float64})
    @assert size(ρ, 1) == 1 << circuit.N "State dimension mismatch"
    @assert length(θ) >= circuit.n_params "Not enough parameters"
    
    for op in circuit.operations
        # AUDIT 2026-09-21: conditioned ops were applied UNCONDITIONALLY on ρ (no outcomes exist here)
        op.if_outcome > 0 && error("if_outcome (classical feed-forward) is not supported in density-matrix mode; use the pure-state (MCWF) path")
        apply_operation!(ρ, op, θ, circuit.N)
    end
    
    return nothing
end

function apply_operation!(ρ::Matrix{ComplexF64}, op::CircuitOperation, θ::Vector{Float64}, N::Int)
    if op.type in GATE_TYPES
        return apply_gate_rho!(ρ, op, θ, N)
    elseif op.type in NOISE_TYPES
        return apply_noise_kraus!(ρ, op, N)
    elseif op.type in MEASURE_TYPES
        return apply_measure_rho!(ρ, op, N)
    elseif op.type in RESET_TYPES
        return apply_reset_rho!(ρ, op, N)
    elseif op.type == :lindblad_step
        return apply_lindblad_dm!(ρ, op, N)
    else
        error("Unknown operation type: $(op.type)")
    end
end

# ==============================================================================
# GATE APPLICATION (DENSITY MATRIX)
# ==============================================================================

function apply_gate_rho!(ρ::Matrix{ComplexF64}, op::CircuitOperation, θ::Vector{Float64}, N::Int)
    angle = op.param_idx > 0 ? θ[op.param_idx] : op.fixed_angle
    q = op.qubits
    
    if op.type == :rx
        apply_rx_rho!(ρ, q[1], angle, N)
    elseif op.type == :ry
        apply_ry_rho!(ρ, q[1], angle, N)
    elseif op.type == :rz
        apply_rz_rho!(ρ, q[1], angle, N)
    elseif op.type == :h
        apply_hadamard_rho!(ρ, q[1], N)
    elseif op.type == :x
        apply_pauli_x_rho!(ρ, q[1], N)
    elseif op.type == :y
        # AUDIT 2026-09-21: :y, :s, :t were silently skipped on ρ (identity instead of UρU†)
        _apply_unitary_rho_via_psi!(ρ, v -> apply_pauli_y_psi!(v, q[1], N))
    elseif op.type == :z
        apply_pauli_z_rho!(ρ, q[1], N)
    elseif op.type == :s
        _apply_unitary_rho_via_psi!(ρ, v -> apply_s_psi!(v, q[1], N))
    elseif op.type == :t
        _apply_unitary_rho_via_psi!(ρ, v -> apply_t_psi!(v, q[1], N))
    elseif op.type == :cz
        apply_cz_rho!(ρ, q[1], q[2], N)
    elseif op.type == :cnot || op.type == :cx
        apply_cnot_rho!(ρ, q[1], q[2], N)
    elseif op.type == :rxx
        apply_rxx_rho!(ρ, q[1], q[2], angle, N)
    elseif op.type == :ryy
        apply_ryy_rho!(ρ, q[1], q[2], angle, N)
    elseif op.type == :rzz
        apply_rzz_rho!(ρ, q[1], q[2], angle, N)
    else
        error("Gate $(op.type) not implemented for density matrices")  # AUDIT 2026-09-21: was a silent no-op
    end
    
    return nothing
end

"""
    _apply_unitary_rho_via_psi!(ρ, f!)

ρ ← U ρ U† for a unitary U given only as an in-place state-vector kernel `f!(v)`
(v ← U v). Uses U ρ U† = (U (U ρ)†)†: apply U to every column, take the adjoint,
apply U to every column again, take the adjoint. No sign/transpose convention of U
is needed, so the Y phases of the ψ kernel carry over exactly.
"""
function _apply_unitary_rho_via_psi!(ρ::Matrix{ComplexF64}, f!::Function)
    dim = size(ρ, 1)
    col = Vector{ComplexF64}(undef, dim)
    for pass in 1:2
        @inbounds for j in 1:dim
            col .= @view ρ[:, j]
            f!(col)
            ρ[:, j] .= col
        end
        ρ .= copy(ρ')
    end
    return ρ
end

# ==============================================================================
# NOISE (KRAUS OPERATORS - EXACT)
# ==============================================================================

function apply_noise_kraus!(ρ::Matrix{ComplexF64}, op::CircuitOperation, N::Int)
    p = op.p
    
    for q in op.qubits
        if op.type == :depolarizing
            _apply_depolarizing_kraus!(ρ, q, p, N)
        elseif op.type == :amplitude_damping
            _apply_amplitude_damping_kraus!(ρ, q, p, N)
        elseif op.type == :dephasing || op.type == :phase_damping
            # AUDIT 2026-09-21: :phase_damping was a silent no-op on ρ (ψ path maps it to dephasing)
            _apply_dephasing_kraus!(ρ, q, p, N)
        elseif op.type == :bit_flip
            _apply_bit_flip_kraus!(ρ, q, p, N)
        else
            error("Noise channel $(op.type) not implemented")  # AUDIT 2026-09-21: was a silent no-op
        end
    end
    
    return nothing
end

# Depolarizing Kraus: ρ' = (1-p)ρ + p/3 (XρX + YρY + ZρZ)
function _apply_depolarizing_kraus!(ρ::Matrix{ComplexF64}, k::Int, p::Float64, N::Int)
    dim = size(ρ, 1)
    ρ_new = (1 - p) * ρ
    
    # X contribution
    ρ_x = copy(ρ)
    apply_pauli_x_rho!(ρ_x, k, N)
    ρ_new .+= (p/3) .* ρ_x
    
    # Y contribution: X Z ρ Z X = (XZ) ρ (XZ)† = Y ρ Y exactly, since XZ = -iY
    # AUDIT 2026-09-21: comment said "approximate"; it is exact.
    ρ_y = copy(ρ)
    apply_pauli_z_rho!(ρ_y, k, N)
    apply_pauli_x_rho!(ρ_y, k, N)
    ρ_new .+= (p/3) .* ρ_y
    
    # Z contribution
    ρ_z = copy(ρ)
    apply_pauli_z_rho!(ρ_z, k, N)
    ρ_new .+= (p/3) .* ρ_z
    
    ρ .= ρ_new
end

# Bit flip Kraus
function _apply_bit_flip_kraus!(ρ::Matrix{ComplexF64}, k::Int, p::Float64, N::Int)
    ρ_x = copy(ρ)
    apply_pauli_x_rho!(ρ_x, k, N)
    ρ .= (1 - p) .* ρ .+ p .* ρ_x
end

# Dephasing Kraus: coherences of qubit k scaled by √(1-p), populations unchanged.
# AUDIT 2026-09-21: was (1-p/2)ρ + (p/2)ZρZ (coherence × (1-p)), a DIFFERENT channel from the
# one the pure-state path samples (apply_channel_dephasing!, coherence × √(1-p)), so DM and
# MCWF runs of the same circuit disagreed. Now uses the library-wide convention.
function _apply_dephasing_kraus!(ρ::Matrix{ComplexF64}, k::Int, p::Float64, N::Int)
    apply_channel_dephasing!(ρ, p, [k], N)
end

# Amplitude damping Kraus (exact):
# K0 = |0⟩⟨0| + √(1-γ)|1⟩⟨1|,  K1 = √γ |0⟩⟨1|
# AUDIT 2026-09-21: was the first-order dissipator step (coherence × (1-γ/2) instead of √(1-γ)),
# not CP and O(γ²) off the channel the MCWF path samples.
function _apply_amplitude_damping_kraus!(ρ::Matrix{ComplexF64}, k::Int, γ::Float64, N::Int)
    apply_channel_amplitude_damping!(ρ, γ, [k], N)
end

# ==============================================================================
# MEASUREMENT (DENSITY MATRIX - PARTIAL TRACE)
# ==============================================================================

function apply_measure_rho!(ρ::Matrix{ComplexF64}, op::CircuitOperation, N::Int)
    # For DM, measurement = NON-SELECTIVE projective measurement in op.basis:
    # ρ → Σ_s P_s ρ P_s (no outcome recorded).
    # AUDIT 2026-09-21: X and Y measurements used to dephase in the Z basis.
    # Basis change V with V|±⟩_basis = |0/1⟩: X: V = H;  Y: V = H S† (maps |+i⟩ → |0⟩).
    for q in op.qubits
        if op.basis == :z
            _decohere_qubit_rho!(ρ, q, N)
        elseif op.basis == :x
            apply_hadamard_rho!(ρ, q, N)
            _decohere_qubit_rho!(ρ, q, N)
            apply_hadamard_rho!(ρ, q, N)
        elseif op.basis == :y
            _apply_unitary_rho_via_psi!(ρ, v -> (apply_sdagger_psi!(v, q, N); apply_hadamard_psi!(v, q, N)))
            _decohere_qubit_rho!(ρ, q, N)
            _apply_unitary_rho_via_psi!(ρ, v -> (apply_hadamard_psi!(v, q, N); apply_s_psi!(v, q, N)))
        else
            error("Unknown measurement basis $(op.basis)")
        end
    end
    return nothing
end

function _decohere_qubit_rho!(ρ::Matrix{ComplexF64}, k::Int, N::Int)
    # Dephase: remove off-diagonal elements in Z basis
    dim = size(ρ, 1)
    bit_pos = k - 1
    
    @inbounds for i in 0:(dim-1)
        for j in 0:(dim-1)
            if ((i >> bit_pos) & 1) != ((j >> bit_pos) & 1)
                ρ[i+1, j+1] = 0.0
            end
        end
    end
end

# ==============================================================================
# RESET (DENSITY MATRIX)
# ==============================================================================

function apply_reset_rho!(ρ::Matrix{ComplexF64}, op::CircuitOperation, N::Int)
    for q in op.qubits
        _reset_qubit_rho!(ρ, q, op.target_state, N)
    end
    return nothing
end

# Reset channel on qubit k: ρ → |t⟩⟨t| ⊗ Tr_k ρ   (Kraus |t⟩⟨0|, |t⟩⟨1|).
# This is the ensemble average of the pure-state path (Z-measure, then force to |t⟩).
# AUDIT 2026-09-21: the old version only dephased qubit k and never reset it.
function _reset_qubit_rho!(ρ::Matrix{ComplexF64}, k::Int, target::Symbol, N::Int)
    s = 1 / sqrt(2)
    v = target == :zero  ? (1.0 + 0im, 0.0 + 0im) :
        target == :one   ? (0.0 + 0im, 1.0 + 0im) :
        target == :plus  ? (s + 0im,  s + 0im)    :
        target == :minus ? (s + 0im, -s + 0im)    :
        error("Unknown reset target $target")
    dim = size(ρ, 1)
    mask = 1 << (k - 1)
    @inbounds for j0 in 0:(dim-1), i0 in 0:(dim-1)
        ((i0 & mask) == 0 && (j0 & mask) == 0) || continue
        r = ρ[i0+1, j0+1] + ρ[(i0|mask)+1, (j0|mask)+1]      # (Tr_k ρ)[i0, j0]
        ρ[i0+1,        j0+1]        = v[1] * conj(v[1]) * r
        ρ[i0+1,        (j0|mask)+1] = v[1] * conj(v[2]) * r
        ρ[(i0|mask)+1, j0+1]        = v[2] * conj(v[1]) * r
        ρ[(i0|mask)+1, (j0|mask)+1] = v[2] * conj(v[2]) * r
    end
    return ρ
end

# ==============================================================================
# LINDBLADIAN (DENSITY MATRIX)
# ==============================================================================

function apply_lindblad_dm!(ρ::Matrix{ComplexF64}, op::CircuitOperation, N::Int)
    # TODO: Integrate with existing Lindbladian DM module
    @warn "Lindbladian step for DM not yet integrated - skipping"
    return nothing
end

end # module CPUVariationalQuantumCircuitExecutor

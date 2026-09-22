# Date: 2026
#
#!/usr/bin/env julia
#=
================================================================================
    Random Circuit Sampling Benchmark - SmoQ.jl Performance
================================================================================

BENCHMARK METHODOLOGY
---------------------
This script benchmarks random circuit sampling to compare with other frameworks:
 

BENCHMARK PARAMETERS
--------------------
- N_GATES:  Number of random gates per circuit (default: 1000)
- N_SHOTS:  Number of measurement samples (default: 100)
- N_RANGE:  Qubit range to benchmark (default: 2:2:20, even N only)  [AUDIT 2026-09-21: said 2:20]
- N_WARMUP: Warmup iterations before timing (default: 3)

BENCHMARK LOOP
--------------
For each qubit count N:
  1. Pre-generate 1000 random gates (mix of 1-qubit and 2-qubit)
  2. Run N_WARMUP warmup iterations (JIT compilation)
  3. Time N_SHOTS circuit executions:
     - Apply all gates to |0...0⟩
     - Sample bitstring via projective measurement
  4. Record total time

OUTPUT
------
- Console table: N | Time (s) | Gates/s | Shots/s
- Data file: demo_random_circuit_sampling/timings.txt
- Plot (optional): Log-scale timing vs N comparison

COMPLEXITY
----------
Per circuit run:
  - Gate application: O(N_GATES × 2^N)
  - Measurement: O(2^N)
Total: O(N_SHOTS × N_GATES × 2^N)

================================================================================
=#

using LinearAlgebra
using Printf
using Statistics
using Dates

println("=" ^ 70)
println("  RANDOM CIRCUIT SAMPLING BENCHMARK")
println("=" ^ 70)

# ==============================================================================
# SETUP PATHS
# ==============================================================================

SCRIPT_DIR = @__DIR__
WORKSPACE = dirname(SCRIPT_DIR)
UTILS_CPU = joinpath(WORKSPACE, "utils", "cpu")
OUTPUT_DIR = joinpath(SCRIPT_DIR, "demo_random_circuit_sampling")
mkpath(OUTPUT_DIR)

# Include modules
include(joinpath(UTILS_CPU, "cpuQuantumChannelGates.jl"))
include(joinpath(UTILS_CPU, "cpuQuantumStateMeasurements.jl"))

using .CPUQuantumStateMeasurements: projective_measurement_all!

# ==============================================================================
# BENCHMARK CONFIGURATION
# ==============================================================================

const N_GATES = 1000        # Number of random gates per circuit
const N_SHOTS = 100         # Number of measurement samples
const N_RANGE = 2:2:20      # Qubit range to benchmark (even numbers)
const N_WARMUP = 3          # Warmup iterations (JIT compilation)
const SINGLE_GATE_RATIO = 0.7  # 70% single-qubit, 30% two-qubit gates

# ==============================================================================
# SYSTEM INFO
# ==============================================================================

# Detect CPU info
function get_cpu_info()
    try
        cpu_info = read(`lscpu`, String)
        model_line = match(r"Model name:\s*(.+)", cpu_info)
        cpu_name = model_line !== nothing ? strip(model_line.captures[1]) : "Unknown CPU"
        # Extract clock speed
        mhz_line = match(r"CPU max MHz:\s*([\d.]+)", cpu_info)
        clock = mhz_line !== nothing ? round(parse(Float64, mhz_line.captures[1])/1000, digits=2) : 0.0
        return cpu_name, clock
    catch
        return "Unknown CPU", 0.0
    end
end

function get_ram_gb()
    try
        meminfo = read(`grep MemTotal /proc/meminfo`, String)
        kb_match = match(r"(\d+)", meminfo)
        return kb_match !== nothing ? round(parse(Float64, kb_match.captures[1]) / 1024 / 1024, digits=0) : 0
    catch
        return 0
    end
end

const CPU_NAME, CPU_CLOCK = get_cpu_info()
const RAM_GB = get_ram_gb()
const N_THREADS = Threads.nthreads()

# Short title string for plots
const SYSTEM_INFO_SHORT = "$(N_THREADS) threads, $(Int(RAM_GB)) GB RAM"

println("\nSystem Configuration:")
println("  CPU:           $CPU_NAME")
println("  Clock:         $(CPU_CLOCK) GHz")
println("  RAM:           $(Int(RAM_GB)) GB")
println("  Threads:       $N_THREADS")
println("  Julia:         $(VERSION)")
println("  Date:          $(Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))")
println("\nBenchmark Parameters:")
println("  Gates/circuit: $N_GATES")
println("  Shots:         $N_SHOTS")
println("  Qubit range:   $(first(N_RANGE)) to $(last(N_RANGE))")
println("  Warmup runs:   $N_WARMUP")
println("  Gate mix:      $(round(Int, SINGLE_GATE_RATIO*100))% single-qubit, $(round(Int, (1-SINGLE_GATE_RATIO)*100))% two-qubit")

# ==============================================================================
# FAST MATRIX-FREE GATE APPLICATION
# ==============================================================================

# Import all the fast matrix-free gates we need
using .CPUQuantumChannelGates: apply_rx_psi!, apply_ry_psi!, apply_rz_psi!,
    apply_hadamard_psi!, apply_pauli_x_psi!, apply_pauli_y_psi!, apply_pauli_z_psi!,
    apply_s_psi!, apply_sdagger_psi!, apply_t_psi!, apply_tdagger_psi!,
    apply_cnot_psi!, apply_cz_psi!

# Gate types for the random circuit
@enum GateType begin
    GATE_H = 1
    GATE_X = 2
    GATE_Y = 3
    GATE_Z = 4
    GATE_S = 5
    GATE_T = 6
    GATE_RX = 7
    GATE_RY = 8
    GATE_RZ = 9
    GATE_CNOT = 10
    GATE_CZ = 11
end

const SINGLE_QUBIT_GATES = [GATE_H, GATE_X, GATE_Y, GATE_Z, GATE_S, GATE_T, GATE_RX, GATE_RY, GATE_RZ]
const TWO_QUBIT_GATES = [GATE_CNOT, GATE_CZ]

"""
    GateOp

Lightweight specification for a gate operation (no matrix storage).
"""
struct GateOp
    gate_type::GateType
    q1::Int
    q2::Int       # Only for 2-qubit gates
    theta::Float64  # Only for rotation gates
end

"""
    generate_random_circuit(N::Int, n_gates::Int; single_ratio=0.7)

Generate a random circuit by selecting gates from a fixed gateset.
Much faster than generating Haar random unitaries!
"""
function generate_random_circuit(N::Int, n_gates::Int; single_ratio=0.7)
    ops = Vector{GateOp}(undef, n_gates)
    
    @inbounds for i in 1:n_gates
        if rand() < single_ratio || N == 1
            # Single-qubit gate
            gate = rand(SINGLE_QUBIT_GATES)
            q = rand(1:N)
            # Random angle for rotation gates
            theta = (gate in [GATE_RX, GATE_RY, GATE_RZ]) ? rand() * 2π : 0.0
            ops[i] = GateOp(gate, q, 0, theta)
        else
            # Two-qubit gate
            gate = rand(TWO_QUBIT_GATES)
            q1 = rand(1:N)
            q2 = rand(1:N-1)
            q2 = q2 >= q1 ? q2 + 1 : q2  # Ensure q1 != q2
            ops[i] = GateOp(gate, q1, q2, 0.0)
        end
    end
    
    return ops
end

"""
    run_circuit!(ψ::Vector{ComplexF64}, ops::Vector{GateOp}, N::Int)

Apply all gates using fast matrix-free implementations.
"""
function run_circuit!(ψ::Vector{ComplexF64}, ops::Vector{GateOp}, N::Int)
    @inbounds for op in ops
        if op.gate_type == GATE_H
            apply_hadamard_psi!(ψ, op.q1, N)
        elseif op.gate_type == GATE_X
            apply_pauli_x_psi!(ψ, op.q1, N)
        elseif op.gate_type == GATE_Y
            apply_pauli_y_psi!(ψ, op.q1, N)
        elseif op.gate_type == GATE_Z
            apply_pauli_z_psi!(ψ, op.q1, N)
        elseif op.gate_type == GATE_S
            apply_s_psi!(ψ, op.q1, N)
        elseif op.gate_type == GATE_T
            apply_t_psi!(ψ, op.q1, N)
        elseif op.gate_type == GATE_RX
            apply_rx_psi!(ψ, op.q1, op.theta, N)
        elseif op.gate_type == GATE_RY
            apply_ry_psi!(ψ, op.q1, op.theta, N)
        elseif op.gate_type == GATE_RZ
            apply_rz_psi!(ψ, op.q1, op.theta, N)
        elseif op.gate_type == GATE_CNOT
            apply_cnot_psi!(ψ, op.q1, op.q2, N)
        elseif op.gate_type == GATE_CZ
            apply_cz_psi!(ψ, op.q1, op.q2, N)
        end
    end
    return ψ
end

"""
    run_circuit_sampling(N::Int, ops::Vector{GateOp}, n_shots::Int)

Run circuit and sample n_shots bitstrings.
Uses multi-threading for parallel shot execution.
"""
function run_circuit_sampling(N::Int, ops::Vector{GateOp}, n_shots::Int)
    dim = 1 << N
    results = Vector{Vector{Int}}(undef, n_shots)
    
    # Multi-threaded shot execution
    Threads.@threads for shot in 1:n_shots
        # Each thread gets its own state vector
        ψ = zeros(ComplexF64, dim)
        ψ[1] = 1.0
        
        # Apply circuit
        run_circuit!(ψ, ops, N)
        
        # Sample measurement
        bitstring, _ = projective_measurement_all!(ψ, N)
        results[shot] = bitstring
    end
    
    return results
end

# ==============================================================================
# MAIN BENCHMARK LOOP
# ==============================================================================

println("\n" * "=" ^ 70)
println("  Running Benchmark...")
println("=" ^ 70)
println()

# Results storage
timings = Dict{Int, Float64}()
gates_per_sec = Dict{Int, Float64}()
shots_per_sec = Dict{Int, Float64}()

# Header
@printf("  %4s  │  %10s  │  %12s  │  %12s\n", "N", "Time (s)", "Gates/s", "Shots/s")
println("  " * "─" ^ 4 * "──┼──" * "─" ^ 10 * "──┼──" * "─" ^ 12 * "──┼──" * "─" ^ 12)

for N in N_RANGE
    # Generate random circuit (same circuit for all shots)
    gates = generate_random_circuit(N, N_GATES; single_ratio=SINGLE_GATE_RATIO)
    
    # Warmup (JIT compilation)
    for _ in 1:N_WARMUP
        run_circuit_sampling(N, gates, 1)
    end
    
    # Timed benchmark
    t_start = time()
    results = run_circuit_sampling(N, gates, N_SHOTS)
    t_elapsed = time() - t_start
    
    # Store results
    timings[N] = t_elapsed
    gates_per_sec[N] = (N_GATES * N_SHOTS) / t_elapsed
    shots_per_sec[N] = N_SHOTS / t_elapsed
    
    # Print row
    @printf("  %4d  │  %10.4f  │  %12.1f  │  %12.1f\n", 
            N, t_elapsed, gates_per_sec[N], shots_per_sec[N])
    
    # Flush output for progress monitoring
    flush(stdout)
end

# ==============================================================================
# SAVE RESULTS
# ==============================================================================

println("\n" * "=" ^ 70)
println("  Saving Results...")
println("=" ^ 70)

# Save timing data
timing_file = joinpath(OUTPUT_DIR, "timings.txt")
open(timing_file, "w") do f
    println(f, "# Random Circuit Sampling Benchmark - SmoQ.jl")
    println(f, "# Date: $(Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))")
    println(f, "# Julia $(VERSION), $(Threads.nthreads()) threads")
    println(f, "# Gates/circuit: $N_GATES, Shots: $N_SHOTS")
    println(f, "#")
    println(f, "# N\tTime_s\tGates_per_s\tShots_per_s")
    for N in N_RANGE
        @printf(f, "%d\t%.6f\t%.1f\t%.1f\n", 
                N, timings[N], gates_per_sec[N], shots_per_sec[N])
    end
end
println("  Saved: $(timing_file)")

# ==============================================================================
# GENERATE COMPARISON PLOT  
# ==============================================================================

# Reference data extracted from benchmark image
# Source: QiliSDK benchmark (1000 random gates, 100 shots, 4 threads)
# Hardware: AMD Ryzen 7 7840HS, 32 GB RAM, NVIDIA GeForce RTX 4060

const REFERENCE_N = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]

# Approximate timings from reference plot (log scale reading)
const REF_QISKIT_AER = [0.02, 0.025, 0.012, 0.018, 0.022, 0.025, 0.028, 0.032, 0.035, 0.04, 0.05, 0.018, 0.02, 0.025, 0.035, 0.05, 0.07, 0.1, 0.15]
const REF_CIRQ = [0.08, 0.08, 0.08, 0.09, 0.1, 0.12, 0.15, 0.2, 0.25, 0.35, 0.5, 0.7, 1.0, 1.5, 2.0, 3.5, 6.0, 10.0, 40.0]
const REF_PENNYLANE = [0.25, 0.25, 0.3, 0.3, 0.32, 0.35, 0.38, 0.35, 0.28, 0.32, 0.35, 0.4, 0.5, 0.8, 1.5, 3.0, 6.0, 15.0, 35.0]
const REF_QILISDK_QUTIP = [0.04, 0.05, 0.2, 0.3, 0.6, 1.0, 3.0, 10.0, 25.0, 80.0, 250.0, 900.0, NaN, NaN, NaN, NaN, NaN, NaN, NaN]
const REF_QILISDK_QILISIM = [0.007, 0.008, 0.009, 0.01, 0.01, 0.012, 0.015, 0.03, 0.06, 0.12, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 20.0, NaN, NaN]
const REF_QILISDK_CUDA = [1.8, 1.8, 1.8, 1.8, 1.8, 1.8, 1.8, 1.8, 1.8, 1.8, 1.8, 1.8, 1.8, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5]

try
    using Plots
    
    println("\n  Generating comparison plot...")
    
    Ns = collect(N_RANGE)
    times = [timings[N] for N in Ns]
    
    # Create plot with SmoQ.jl data
    p = plot(
        xlabel = "Number of Qubits",
        ylabel = "Execution Time (seconds)",
        title = "Circuit Sampling ($N_GATES gates, $N_SHOTS shots)\n$CPU_NAME ($SYSTEM_INFO_SHORT)",
        yscale = :log10,
        legend = :topright,
        grid = true,
        minorgrid = true,
        size = (900, 650),
        titlefontsize = 11,
        guidefontsize = 10,
        tickfontsize = 9,
        legendfontsize = 8,
        ylims = (1e-3, 1e3),
        yticks = [1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2],
        xlims = (1.5, 20.5),
        xticks = 2:2:20,
        margin = 5Plots.mm
    )
    
    # Plot reference data (filtered to valid range)
    ref_mask = [n in N_RANGE for n in REFERENCE_N]
    ref_ns = REFERENCE_N[ref_mask]
    
    # QiliSDK: QuTiP (slow, Python-based)
    qutip_times = REF_QILISDK_QUTIP[ref_mask]
    valid_qutip = .!isnan.(qutip_times)
    if any(valid_qutip)
        plot!(p, ref_ns[valid_qutip], qutip_times[valid_qutip],
            label = "QiliSDK: QuTiP", color = :steelblue, 
            marker = :circle, markersize = 4, linewidth = 1.5)
    end
    
    # QiliSDK: QiliSim
    qilisim_times = REF_QILISDK_QILISIM[ref_mask]
    valid_qilisim = .!isnan.(qilisim_times)
    if any(valid_qilisim)
        plot!(p, ref_ns[valid_qilisim], qilisim_times[valid_qilisim],
            label = "QiliSDK: QiliSim", color = :orange,
            marker = :circle, markersize = 4, linewidth = 1.5)
    end
    
    # QiliSDK: CUDA
    cuda_times = REF_QILISDK_CUDA[ref_mask]
    valid_cuda = .!isnan.(cuda_times)
    if any(valid_cuda)
        plot!(p, ref_ns[valid_cuda], cuda_times[valid_cuda],
            label = "QiliSDK: CUDA", color = :green,
            marker = :circle, markersize = 4, linewidth = 1.5)
    end
    
    # Qiskit Aer
    plot!(p, ref_ns, REF_QISKIT_AER[ref_mask],
        label = "Qiskit Aer", color = :red,
        marker = :circle, markersize = 4, linewidth = 1.5)
    
    # Cirq
    plot!(p, ref_ns, REF_CIRQ[ref_mask],
        label = "Cirq", color = :purple,
        marker = :circle, markersize = 4, linewidth = 1.5)
    
    # PennyLane Lightning
    plot!(p, ref_ns, REF_PENNYLANE[ref_mask],
        label = "PennyLane Lightning", color = :brown,
        marker = :circle, markersize = 4, linewidth = 1.5)
    
    # SmoQ.jl (our data - plot last so it's on top)
    plot!(p, Ns, times,
        label = "SmoQ.jl",
        marker = :diamond,
        markersize = 6,
        linewidth = 2.5,
        color = :black)
    
    plot_file = joinpath(OUTPUT_DIR, "random_circuit_sampling_benchmark.png")
    savefig(p, plot_file)
    println("  Saved: $(plot_file)")
    
    # Also save just SmoQ.jl plot
    p2 = plot(Ns, times,
        xlabel = "Number of Qubits",
        ylabel = "Execution Time (seconds)",
        title = "SmoQ.jl Random Circuit Sampling ($N_GATES gates, $N_SHOTS shots)\n$CPU_NAME ($SYSTEM_INFO_SHORT)",
        label = "SmoQ.jl",
        marker = :circle,
        markersize = 5,
        linewidth = 2,
        color = :blue,
        yscale = :log10,
        legend = :topleft,
        grid = true,
        minorgrid = true,
        size = (900, 650),
        titlefontsize = 11,
        ylims = (1e-3, 1e3),
        yticks = [1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2],
        xlims = (1.5, 20.5),
        xticks = 2:2:20
    )
    
    plot_file2 = joinpath(OUTPUT_DIR, "smoq_benchmark_only.png")
    savefig(p2, plot_file2)
    println("  Saved: $(plot_file2)")
    
catch e
    if isa(e, ArgumentError) || occursin("Plots", string(typeof(e)))
        println("\n  [Note] Plots.jl not available - skipping plot generation")
        println("  To generate plots, add Plots.jl: using Pkg; Pkg.add(\"Plots\")")
    else
        println("\n  [Warning] Plot generation failed: $e")
        println("  ", e)
    end
end

# ==============================================================================
# SUMMARY
# ==============================================================================

println("\n" * "=" ^ 70)
println("  BENCHMARK COMPLETE")
println("=" ^ 70)

# Find key data points for comparison
n_small = minimum(N_RANGE)
n_mid = 10
n_large = maximum(N_RANGE)

println("\nKey Results (for comparison with other frameworks):")
@printf("  N=%2d:  %.4f s  (%.0f gates/s)\n", n_small, timings[n_small], gates_per_sec[n_small])
if haskey(timings, n_mid)
    @printf("  N=%2d:  %.4f s  (%.0f gates/s)\n", n_mid, timings[n_mid], gates_per_sec[n_mid])
end
@printf("  N=%2d:  %.4f s  (%.0f gates/s)\n", n_large, timings[n_large], gates_per_sec[n_large])

println("\nOutput directory: $(OUTPUT_DIR)")
println()

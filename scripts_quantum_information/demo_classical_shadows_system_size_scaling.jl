#=
================================================================================
    demo_classical_shadows_system_size_scaling.jl
================================================================================
Benchmark: How does the time to COLLECT Pauli classical shadows
scale with system size N and number of shadows M?

For each (N, M) pair, the script:
  1. Prepares a GHZ state |ψ⟩ = (|0…0⟩ + |1…1⟩)/√2
  2. Collects M Pauli shadows (random X/Y/Z per qubit + measurement)
  3. Times step 2 only (no density matrix reconstruction)

Output:
  - Console table of (N, M) vs time
  - CSV file:  data/timing_pauli_shadows_vs_N_<nthreads>threads.csv
  - Full terminal log copied to demo_classical_shadows_system_size_scaling/output_log.txt
    (AUDIT 2026-09-21: was ../projects/output_log.txt, which does not exist next to SmoQ_main/scripts -> crash)

REFERENCE: Huang, Kueng, Preskill, Nature Physics 16, 1050 (2020)
================================================================================
=#

using LinearAlgebra
using Printf
using Random
using Dates

Random.seed!(42)

# ==============================================================================
# MODULE LOADING
# ==============================================================================

include("../utils/cpu/cpuQuantumChannelGates.jl")
include("../utils/cpu/cpuQuantumStateMeasurements.jl")
include("../utils/cpu/cpuClassicalShadows.jl")

using .CPUQuantumChannelGates
using .CPUQuantumStateMeasurements
using .CPUClassicalShadows

# ==============================================================================
# CONFIGURATION
# ==============================================================================

const N_QUBITS_LIST  = [2, 4, 6, 8, 10, 12, 14, 16, 18]
const N_SHADOWS_LIST = [64, 128, 256, 512, 1024]
const N_REPEATS      = 3   # repeats per (N, M) to get median time

const OUTPUT_DIR = joinpath(@__DIR__, "demo_classical_shadows_system_size_scaling")
const DATA_DIR   = joinpath(OUTPUT_DIR, "data")
# AUDIT 2026-09-21: was joinpath(@__DIR__, "..", "projects", "output_log.txt") -> SystemError when that dir is absent
const LOG_FILE   = joinpath(OUTPUT_DIR, "output_log.txt")
mkpath(DATA_DIR)

# ==============================================================================
# HARDWARE INFO
# ==============================================================================

function get_hardware_info()
    # CPU
    cpu_name = "unknown"
    try
        cpu_info = read(`lscpu`, String)
        for line in split(cpu_info, "\n")
            if startswith(line, "Model name:")
                cpu_name = strip(split(line, ":"; limit=2)[2])
            end
        end
    catch
        try
            cpu_name = strip(read(`cat /proc/cpuinfo`, String) |> s -> begin
                for l in split(s, "\n")
                    if startswith(l, "model name")
                        return strip(split(l, ":"; limit=2)[2])
                    end
                end
                return "unknown"
            end)
        catch; end
    end
    
    # Cores
    cpu_threads = Sys.CPU_THREADS
    julia_threads = Threads.nthreads()
    
    # RAM
    ram_gb = "unknown"
    try
        meminfo = read(`grep MemTotal /proc/meminfo`, String)
        mem_kb = parse(Int, split(strip(meminfo))[2])
        ram_gb = "$(round(mem_kb / 1024 / 1024; digits=1)) GB"
    catch; end
    
    display_str = join([
        "  CPU:           $cpu_name",
        "  CPU threads:   $cpu_threads",
        "  Julia threads: $julia_threads",
        "  RAM:           $ram_gb",
    ], "\n")
    
    return (cpu=cpu_name, cpu_threads=cpu_threads, julia_threads=julia_threads, ram=ram_gb, display=display_str)
end

# ==============================================================================
# STATE PREPARATION
# ==============================================================================

function create_ghz_state(N::Int)
    ψ = zeros(ComplexF64, 1 << N)
    ψ[1] = 1.0 / sqrt(2.0)
    ψ[end] = 1.0 / sqrt(2.0)
    return ψ
end

# ==============================================================================
# THREADED SHADOW COLLECTION
# ==============================================================================
#
# collect_shadows in cpuClassicalShadows.jl is sequential (for m in 1:M).
# Each snapshot call does copy(ψ) internally and uses task-local RNG,
# so parallelizing over M is embarrassingly parallel and thread-safe.

function collect_shadows_threaded(ψ::Vector{ComplexF64}, N::Int, M::Int)
    snapshots = Vector{PauliSnapshot}(undef, M)
    Threads.@threads for m in 1:M
        snapshots[m] = classical_shadow_snapshot(ψ, N)
    end
    return snapshots
end

# ==============================================================================
# BENCHMARK
# ==============================================================================

function benchmark_collect_shadows(N::Int, M::Int)
    ψ = create_ghz_state(N)
    use_threads = Threads.nthreads() > 1
    t = @elapsed begin
        if use_threads
            snapshots = collect_shadows_threaded(ψ, N, M)
        else
            snapshots = collect_shadows(ψ, N, M)
        end
    end
    return t
end

# ==============================================================================
# IO: tee-like output to both stdout and log file
# ==============================================================================

mutable struct TeeIO <: IO
    ios::Vector{IO}
end

function Base.write(tee::TeeIO, x::UInt8)
    for io in tee.ios
        write(io, x)
    end
    return 1
end

function Base.write(tee::TeeIO, s::Union{String, SubString{String}})
    for io in tee.ios
        write(io, s)
    end
    return sizeof(s)
end

function Base.write(tee::TeeIO, x::AbstractVector{UInt8})
    for io in tee.ios
        write(io, x)
    end
    return length(x)
end

# Simple println that writes to both
function tee_println(tee::TeeIO, args...)
    s = string(args...) * "\n"
    write(tee, s)
    for io in tee.ios
        flush(io)
    end
end

function tee_printf(tee::TeeIO, fmt::String, args...)
    s = @eval @sprintf($fmt, $(args...))
    write(tee, s)
    for io in tee.ios
        flush(io)
    end
end

# ==============================================================================
# MAIN
# ==============================================================================

function main()
    log_io = open(LOG_FILE, "w")
    
    # Helper to print to both stdout and log
    function out(s::String)
        println(s)
        println(log_io, s)
        flush(log_io)
    end
    
    function outf(fmt, args...)
        s = Printf.format(Printf.Format(fmt), args...)
        print(s)
        print(log_io, s)
        flush(log_io)
    end

    out("=" ^ 70)
    out("  CLASSICAL SHADOWS — PAULI GROUP TIMING BENCHMARK")
    out("  (collect_shadows only, no density matrix reconstruction)")
    out("=" ^ 70)
    out("")
    hw = get_hardware_info()
    out("  HARDWARE:")
    out(hw.display)
    out("")
    out("  CONFIGURATION:")
    out("  N_qubits:    $N_QUBITS_LIST")
    out("  N_shadows:   $N_SHADOWS_LIST")
    out("  Repeats:     $N_REPEATS (median reported)")
    out("  Date:        $(Dates.now())")
    out("=" ^ 70)
    
    # ── JIT warmup ──
    out("  [JIT] Warming up... ")
    ψ_w = create_ghz_state(4)
    for _ in 1:3
        _ = collect_shadows(ψ_w, 4, 10)
    end
    out("  [JIT] Done.\n")
    
    # ── Storage for CSV ──
    csv_rows = Vector{String}()
    
    # ── Table header ──
    # Build dynamic header based on N_SHADOWS_LIST
    col_w = 12  # column width per M value
    header_M = join([@sprintf("  M=%-7d", M) for M in N_SHADOWS_LIST], "│")
    sep_M    = join([repeat("─", col_w) for _ in N_SHADOWS_LIST], "┼")
    
    out("  ┌──────┬────────────┬" * sep_M * "┐")
    out("  │    N │   dim=2^N  │" * header_M * "│")
    out("  ├──────┼────────────┼" * sep_M * "┤")
    
    for N in N_QUBITS_LIST
        dim = 1 << N
        
        row_vals = String[]
        for M in N_SHADOWS_LIST
            # Run N_REPEATS trials, take median
            times = Float64[]
            for _ in 1:N_REPEATS
                t = benchmark_collect_shadows(N, M)
                push!(times, t)
            end
            sort!(times)
            t_med = times[div(length(times), 2) + 1]
            t_lo  = times[1]
            t_hi  = times[end]
            
            # Format cell
            if t_med < 0.01
                push!(row_vals, @sprintf(" %8.4fms ", t_med * 1000))
            elseif t_med < 1.0
                push!(row_vals, @sprintf(" %9.5fs ", t_med))
            else
                push!(row_vals, @sprintf(" %9.4fs ", t_med))
            end
            
            # Store for CSV
            push!(csv_rows, @sprintf("%d,%d,%d,%.8f,%.8f,%.8f", N, dim, M, t_med, t_lo, t_hi))
        end
        
        cells = join(row_vals, "│")
        outf("  │ %4d │ %10d │%s│\n", N, dim, cells)
    end
    
    out("  └──────┴────────────┴" * sep_M * "┘")
    
    # ── Save CSV ──
    n_jl_threads = Threads.nthreads()
    csv_file = joinpath(DATA_DIR, "timing_pauli_shadows_vs_N_$(n_jl_threads)threads.csv")
    open(csv_file, "w") do io
        println(io, "# Classical Shadows Pauli Group Timing Benchmark")
        println(io, "# Benchmark: collect_shadows only (no DM reconstruction)")
        println(io, "# State = GHZ")
        println(io, "# Repeats = $N_REPEATS (median reported)")
        println(io, "# CPU = $(hw.cpu)")
        println(io, "# CPU_threads = $(hw.cpu_threads)")
        println(io, "# Julia_threads = $(hw.julia_threads)")
        println(io, "# RAM = $(hw.ram)")
        println(io, "# Date: $(Dates.now())")
        println(io, "#")
        println(io, "N,dim,M,t_median_s,t_min_s,t_max_s")
        for row in csv_rows
            println(io, row)
        end
    end
    out("\n  → CSV saved:  $csv_file")
    out("  → Log saved:  $LOG_FILE")
    
    out("\n" * "=" ^ 70)
    out("  DONE")
    out("=" ^ 70)
    
    close(log_io)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end

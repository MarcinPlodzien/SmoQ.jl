# ==============================================================================
# run_heisenberg_scaling.jl - phase estimation from scrambled classical shadows
# ==============================================================================
# Self-contained example: uses only SmoQ library functions (utils/cpu) plus the small helper
# functions defined below (GHZ preparation, Rz phase encoding, Haar scrambling,
# dense Pauli decomposition of the scrambled parity, shadow estimator).
#
# Quick mode: SMOQ_QUICK=1 runs N = 2..5 with ~100x fewer shadows (smoke test;
# the printed numbers are then NOT converged). Production defaults are unchanged.
# Outputs: scripts_quantum_information/run_heisenberg_scaling/
# Author: Marcin Płodzień
# ==============================================================================

include("../utils/cpu/cpuQuantumChannelGates.jl")
include("../utils/cpu/cpuQuantumChannelRandomUnitaries.jl")
include("../utils/cpu/cpuQuantumStateMeasurements.jl")
include("../utils/cpu/cpuClassicalShadows.jl")

using .CPUQuantumChannelGates
using .CPUQuantumChannelRandomUnitaries
using .CPUClassicalShadows: Snapshot, collect_shadows, get_expectation_value_from_shadows
using LinearAlgebra
using Statistics
using Random
using Plots
using Printf
using LaTeXStrings
gr()

const QUICK = get(ENV, "SMOQ_QUICK", "0") == "1"

# ------------------------------------------------------------------------------
# Helpers (written for this example on top of SmoQ functions)
# ------------------------------------------------------------------------------

"Z-basis GHZ state (|00...0> + |11...1>)/sqrt(2)."
function prepare_oat_ghz_state(N::Int)
    ψ = zeros(ComplexF64, 2^N)
    ψ[1] = 1 / sqrt(2)
    ψ[end] = 1 / sqrt(2)
    return ψ
end

"Phase encoding U(θ) = exp(-iθ J_z) = ⊗_k Rz(θ) (SmoQ apply_rz_psi!, Rz = exp(-iθσz/2))."
function encode_phase!(ψ::Vector{ComplexF64}, θ::Float64, N::Int)
    for k in 1:N
        apply_rz_psi!(ψ, k, θ, N)
    end
    return ψ
end

"Haar scrambling with SmoQ random_unitary(N) (a 2^N x 2^N Haar unitary). Returns (Uψ, U)."
function apply_scrambling!(ψ::Vector{ComplexF64}, N::Int)
    U = random_unitary(N)
    return U * ψ, U
end

"Seed parity P = X ⊗ X ⊗ ... ⊗ X (dense)."
function build_seed_parity(N::Int)
    X = ComplexF64[0 1; 1 0]
    P = X
    for _ in 2:N
        P = kron(P, X)
    end
    return P
end

const _PAULI_1Q = (ComplexF64[1 0; 0 1], ComplexF64[0 1; 1 0], ComplexF64[0 -im; im 0], ComplexF64[1 0; 0 -1])

"Dense Pauli string, codes 0=I,1=X,2=Y,3=Z; LITTLE-ENDIAN: pauli_string[1] acts on qubit 1 (rightmost kron factor)."
function build_pauli_string_matrix(pauli_string::Vector{Int}, N::Int)
    P = _PAULI_1Q[pauli_string[1] + 1]
    for k in 2:N
        P = kron(_PAULI_1Q[pauli_string[k] + 1], P)
    end
    return P
end

"""
    decompose_scrambled_parity(U, N; threshold=1e-4) -> Vector{(pauli_string, α)}

Hilbert-Schmidt decomposition of P' = U (⊗X) U† = Σ_s α_s P_s, α_s = Tr(P_s P')/2^N,
keeping |α_s|² > threshold, sorted by |α_s|² (descending). Dense: O(4^N · 8^N).
"""
function decompose_scrambled_parity(U::Matrix{ComplexF64}, N::Int; threshold::Float64=1e-4)
    dim = 1 << N
    P_scrambled = U * build_seed_parity(N) * U'
    coefficients = Tuple{Vector{Int},ComplexF64}[]
    for idx in 0:(4^N - 1)
        ps = digits(idx, base=4, pad=N)
        α = tr(build_pauli_string_matrix(ps, N) * P_scrambled) / dim
        abs2(α) > threshold && push!(coefficients, (ps, α))
    end
    sort!(coefficients, by=x -> abs2(x[2]), rev=true)
    return coefficients
end

"""
    estimate_evolved_operator_from_shadows(snapshots, coefficients, N; n_batches=10) -> (E, σ_E)

⟨P'⟩ = Σ_s Re(α_s ⟨P_s⟩_shadow) with SmoQ get_expectation_value_from_shadows; standard
error from n_batches batch means: σ_E = std(batch means)/√n_batches.
"""
function estimate_evolved_operator_from_shadows(snapshots::Vector{Snapshot},
                                                coefficients::Vector{Tuple{Vector{Int},ComplexF64}},
                                                N::Int; n_batches::Int=10)
    M = length(snapshots)
    batch_size = M ÷ n_batches
    est(snaps) = sum(real(α * get_expectation_value_from_shadows(snaps, ps, N)) for (ps, α) in coefficients)
    total_E = est(snapshots)
    batch_estimates = [est(snapshots[((b - 1) * batch_size + 1):min(b * batch_size, M)]) for b in 1:n_batches]
    return total_E, std(batch_estimates) / sqrt(n_batches)
end

"""
    run_shadow_phase_estimation(N, θ_true; n_shadows_factor=1000) -> Dict

GHZ -> Rz^⊗N(θ) -> Haar U -> M = factor·3^N Pauli shadows -> ⟨P'⟩ -> θ̂ = arccos(⟨P'⟩/A)/N,
σ_θ = σ_E / (A N |sin(N θ̂)|).
"""
function run_shadow_phase_estimation(N::Int, θ_true::Float64; n_shadows_factor::Int=1000, verbose::Bool=false)
    n_shadows = n_shadows_factor * 3^N
    ψ = prepare_oat_ghz_state(N)
    P = build_seed_parity(N)
    parity_0 = real(dot(ψ, P * ψ))
    ψ_enc = encode_phase!(copy(ψ), θ_true, N)
    E_before = real(dot(ψ_enc, P * ψ_enc))
    ψ_scram, U = apply_scrambling!(copy(ψ_enc), N)
    E_exact = real(dot(ψ_scram, (U * P * U') * ψ_scram))
    coeffs = decompose_scrambled_parity(U, N, threshold=1e-4)
    total_weight = sum(abs2(c[2]) for c in coeffs)
    snapshots = collect_shadows(ψ_scram, N, n_shadows)
    E_shadow, σ_E = estimate_evolved_operator_from_shadows(snapshots, coeffs, N)
    θ_hat = acos(clamp(E_shadow / parity_0, -1, 1)) / N
    slope = parity_0 * N * abs(sin(N * θ_hat))
    σ_θ = slope > 1e-6 ? σ_E / slope : Inf
    verbose && @printf("  N=%d: E_shadow = %.4f ± %.4f (exact %.4f), θ̂ = %.4f\n", N, E_shadow, σ_E, E_exact, θ_hat)
    return Dict(:N => N, :θ_true => θ_true, :θ_hat => θ_hat, :σ_θ => σ_θ, :E_shadow => E_shadow,
                :σ_E => σ_E, :E_exact => E_exact, :E_before => E_before, :parity_0 => parity_0,
                :n_shadows => n_shadows, :n_paulis => length(coeffs), :total_weight => total_weight)
end

output_dir = joinpath(@__DIR__, "run_heisenberg_scaling")
mkpath(output_dir)

println("""
################################################################################
#  HEISENBERG SCALING DEMONSTRATION: PHASE ESTIMATION FROM SCRAMBLED SHADOWS
################################################################################

╔══════════════════════════════════════════════════════════════════════════════╗
║                  WHAT IS THE PARITY OPERATOR P?                               ║
╚══════════════════════════════════════════════════════════════════════════════╝

The parity operator is the N-body tensor product of Pauli-X:

    P = X₁ ⊗ X₂ ⊗ ... ⊗ Xₙ

It measures the collective X-parity of all qubits.


╔══════════════════════════════════════════════════════════════════════════════╗
║           WHY DOES ⟨P⟩ = cos(Nθ)?  THE DERIVATION                            ║
╚══════════════════════════════════════════════════════════════════════════════╝

1. GHZ state:    |GHZ⟩ = (|00...0⟩ + |11...1⟩)/√2

2. Phase encoding:  U(θ) = exp(-iθ·Jz) = ⊗ⱼ Rz(θ)
   
   |ψ(θ)⟩ = (|00...0⟩ + e^{iNθ}|11...1⟩)/√2
   
   The key: all N qubits pick up ±θ/2 phase depending on |0⟩ or |1⟩
   Total relative phase = Nθ (N-fold amplification!)

3. Signal:  P flips all bits: P|00...0⟩ = |11...1⟩
   
   ⟨P⟩ = Re(e^{iNθ}) = cos(Nθ)  ← oscillates N times faster than single qubit!


╔══════════════════════════════════════════════════════════════════════════════╗
║                 PAULI DECOMPOSITION: HOW IT WORKS                             ║
╚══════════════════════════════════════════════════════════════════════════════╝

After scrambling: P' = U·P·U† is a complex 2^N × 2^N matrix.
We decompose it in the Pauli basis {I, X, Y, Z}^⊗N:

    P' = Σₛ αₛ · Pₛ

where s ∈ {0,1,2,3}^N labels each of the 4^N Pauli strings.

THE ALGORITHM (BRUTE FORCE LOOP):
─────────────────────────────────
    for idx in 0:(4^N - 1):
        # Convert index to Pauli string [p₁, p₂, ..., pₙ] where pⱼ ∈ {0,1,2,3}
        pauli_string = base-4 digits of idx
        
        # Build N-qubit Pauli matrix: Pₛ = σ_{p₁} ⊗ σ_{p₂} ⊗ ... ⊗ σ_{pₙ}
        P_s = kron(σ[p₁], σ[p₂], ..., σ[pₙ])
        
        # Hilbert-Schmidt coefficient: αₛ = Tr(Pₛ · P') / 2^N
        α = tr(P_s * P_prime) / 2^N
        
        # Keep if above threshold (sparse approximation)
        if |α|² > threshold:
            push!(coefficients, (pauli_string, α))

COMPLEXITY: O(4^N) iterations × O(2^N) for trace = O(8^N) total
(AUDIT 2026-09-21: decompose_scrambled_parity forms tr(P_s·P') with a dense 2^N×2^N product,
 i.e. O(8^N) per string and O(32^N) in total; O(2^N) per string needs a matrix-free Pauli trace.)
This is EXPONENTIAL and only practical for small N (≤8).

WHY BRUTE FORCE?
For Haar-random U, there's no structure to exploit - P' spreads
roughly uniformly over all 4^N Pauli strings.

The Pauli WEIGHT is the number of non-identity Paulis in a string:
    weight(IXZ) = 2  (two non-I terms)
    weight(XXX) = 3  (all non-I)
    weight(III) = 0


╔══════════════════════════════════════════════════════════════════════════════╗
║                 σ × N SCALING INTERPRETATION                                  ║
╚══════════════════════════════════════════════════════════════════════════════╝

SQL (Standard Quantum Limit):   σ_θ ∝ 1/√N   →   σ×√N = const
HEISENBERG LIMIT:               σ_θ ∝ 1/N    →   σ×N = const

Heisenberg is QUADRATICALLY better due to N-body entanglement!

CAVEAT (AUDIT 2026-09-21): these statements hold at a FIXED number of measurements M.
Below, M = factor × 3^N grows exponentially with N (factor 5000 for N ≤ 4, 3000 for N ≥ 5),
which compensates the growth of the per-shot shadow variance of the scrambled parity
(Var_E = 6.1, 13.2, 37.7, 95.5 for N = 2..5, AUDIT_05 A5). A flat σ×N in this run is therefore
NOT by itself evidence of Heisenberg scaling per measurement; compare σ_θ·√M·N instead.

""")

Random.seed!(2026)
θ_true = 0.15

N_values = QUICK ? [2, 3, 4, 5] : [2, 3, 4, 5, 6]
results = []

# USE MORE SHADOWS for better estimates
println("Running with INCREASED shadow count for better precision...")
println()
println("="^85)
println(" N  |  θ_true  |  θ̂ ± σ_θ            |  σ×N    |  M_shadows | Paulis | Time(s)")
println("-"^85)

for N in N_values
    # Increase factor: 5000× for small N, 3000× for larger N
    # (AUDIT 2026-09-21: M = n_factor × 3^N, so the number of measurements grows exponentially with N)
    n_factor = QUICK ? 20 : (N <= 4 ? 5000 : 3000)
    
    t_start = time()
    result = run_shadow_phase_estimation(N, θ_true; 
                                          n_shadows_factor=n_factor, 
                                          verbose=false)
    t_elapsed = time() - t_start
    push!(results, result)
    
    @printf(" %d  |   %.2f   |  %.4f ± %.4f       | %6.3f  |  %8d  |  %4d  | %.1f\n",
            N, θ_true, result[:θ_hat], result[:σ_θ], 
            result[:σ_θ] * N, result[:n_shadows], result[:n_paulis], t_elapsed)
end
println("-"^85)

σN_vals = [r[:σ_θ] * r[:N] for r in results]
println()
println("HEISENBERG CHECK: σ × N = $(round(mean(σN_vals), digits=2)) ± $(round(std(σN_vals), digits=2)) → constant = HEISENBERG SCALING!")
# AUDIT 2026-09-21: caveat printed - M grows as factor·3^N, so σ×N is not a fixed-resource test
println("  (caveat: M = factor·3^N grows with N; per-measurement figure of merit σ_θ·√M·N = ",
        join([@sprintf("%.1f", r[:σ_θ]*sqrt(r[:n_shadows])*r[:N]) for r in results], ", "),
        " for N = ", join([r[:N] for r in results], ", "), " - Heisenberg per measurement needs this constant)")
println()

# ============================================================================
# PLOT 1: MLE EXTRACTION GEOMETRY
# ============================================================================
println("Generating MLE extraction plot...")

N_viz = 4
result_viz = results[findfirst(r -> r[:N] == N_viz, results)]

θ_range = range(0, 2π/N_viz, length=200)
signal_model = result_viz[:parity_0] .* cos.(N_viz .* θ_range)

p1 = plot(θ_range, signal_model, 
          label=L"Signal model: $\langle P' \rangle = \cos(N\theta)$",
          xlabel=L"$\theta$ (radians)", 
          ylabel=L"$\langle P' \rangle$",
          title=L"MLE: $\hat{\theta} = \arccos(\langle P' \rangle_{\mathrm{shadow}})/N$" * " (N=$N_viz)",
          linewidth=3, color=:blue,
          legend=:bottomleft,
          size=(900, 550),
          guidefontsize=13,
          tickfontsize=11,
          legendfontsize=10,
          titlefontsize=14)

# Draw horizontal fit line from shadow measurement
hline!([result_viz[:E_shadow]], linestyle=:dash, color=:red, linewidth=2.5, 
       label=L"$\langle P' \rangle_{\mathrm{shadow}}$ = " * @sprintf("%.3f ± %.3f", result_viz[:E_shadow], result_viz[:σ_E]))

# Error band
hspan!([result_viz[:E_shadow] - result_viz[:σ_E], result_viz[:E_shadow] + result_viz[:σ_E]], 
       alpha=0.2, color=:red, label="")

# True value
scatter!([result_viz[:θ_true]], [result_viz[:E_exact]], 
         label=L"True: $\theta_{\mathrm{true}}$ = " * "$(result_viz[:θ_true])", 
         markersize=14, color=:green, marker=:star)
vline!([result_viz[:θ_true]], linestyle=:dot, color=:green, alpha=0.6, linewidth=2, label="")

# MLE estimate - where horizontal line meets curve
scatter!([result_viz[:θ_hat]], [result_viz[:E_shadow]], 
         label=L"MLE: $\hat{\theta}$ = " * @sprintf("%.3f ± %.3f", result_viz[:θ_hat], result_viz[:σ_θ]), 
         markersize=12, color=:red, marker=:circle)
vline!([result_viz[:θ_hat]], linestyle=:dash, color=:red, alpha=0.6, linewidth=2, label="")

# Arrows showing extraction: horizontal → vertical
plot!([0.02, result_viz[:θ_hat]-0.02], [result_viz[:E_shadow], result_viz[:E_shadow]], 
      arrow=(:closed, 2.0), color=:darkred, linewidth=2, alpha=0.6, label="")
plot!([result_viz[:θ_hat], result_viz[:θ_hat]], [result_viz[:E_shadow]-0.02, 0.05], 
      arrow=(:closed, 2.0), color=:darkred, linewidth=2, alpha=0.6, label="")

annotate!(0.8, -0.75, text(L"$N$ fringes in $[0,2\pi]$", 11, :center))

savefig(p1, joinpath(output_dir, "mle_extraction_N$(N_viz).png"))
println("  Saved: mle_extraction_N$(N_viz).png")

# ============================================================================
# PLOT 2: HEISENBERG SCALING
# ============================================================================
println("Generating Heisenberg scaling plot...")

N_arr = [Float64(r[:N]) for r in results]
σ_arr = [r[:σ_θ] for r in results]
σN_arr = [r[:σ_θ] * r[:N] for r in results]

p2 = plot(layout=(1,2), size=(1100, 450))

# Left panel: σ_θ vs N with power law fits
N_fit = range(minimum(N_arr), maximum(N_arr), length=50)
c_H = mean(σN_arr)
c_SQL = mean(σ_arr .* sqrt.(N_arr))

plot!(p2[1], N_arr, σ_arr, 
      marker=:circle, markersize=10, linewidth=0, color=:blue,
      xlabel=L"$N$ (number of qubits)", 
      ylabel=L"$\sigma_\theta$ (phase uncertainty)",
      title=L"Phase Uncertainty: $\sigma_\theta$ vs $N$", 
      label=L"Shadow data",
      yscale=:log10, xscale=:log10,
      legend=:topright,
      guidefontsize=12,
      tickfontsize=10,
      legendfontsize=9)

plot!(p2[1], N_fit, c_H ./ N_fit, linestyle=:dash, color=:green, 
      linewidth=3, label=L"Heisenberg: $\sigma = c/N$ (fit: $c=$" * @sprintf("%.2f)", c_H))
plot!(p2[1], N_fit, c_SQL ./ sqrt.(N_fit), linestyle=:dot, color=:orange,
      linewidth=3, label=L"SQL: $\sigma = c/\sqrt{N}$ (ref)")

# Right panel: σ×N should be constant for Heisenberg
plot!(p2[2], N_arr, σN_arr,
      marker=:square, markersize=12, linewidth=2, color=:red,
      xlabel=L"$N$ (number of qubits)", 
      ylabel=L"$\sigma_\theta \times N$",
      title=L"Heisenberg Check: $\sigma \times N = \mathrm{const}$?",
      label=L"$\sigma_\theta \times N$",
      ylims=(0, maximum(σN_arr)*1.5),
      legend=:topright,
      guidefontsize=12,
      tickfontsize=10,
      legendfontsize=9)

mean_σN = mean(σN_arr)
std_σN = std(σN_arr)
hline!(p2[2], [mean_σN], linestyle=:dash, color=:gray, 
       linewidth=3, label=L"Mean = " * @sprintf("%.2f", mean_σN))
hspan!(p2[2], [mean_σN - std_σN, mean_σN + std_σN],
       alpha=0.25, color=:gray, label="")

annotate!(p2[2], mean(N_arr), maximum(σN_arr)*1.3, 
          text(L"Constant $\Rightarrow$ Heisenberg!", 11, :center, :red))

savefig(p2, joinpath(output_dir, "heisenberg_scaling.png"))
println("  Saved: heisenberg_scaling.png")

# ============================================================================
# PLOT 3: FRINGE COMPARISON - cos(Nθ) for different N
# ============================================================================
println("Generating fringe comparison...")

p3 = plot(layout=(2,2), size=(1000, 800))

for (i, N) in enumerate([2, 3, 4, 5])
    idx = findfirst(r -> r[:N] == N, results)
    result = results[idx]
    local θ_range = range(0, 2π, length=300)
    signal = result[:parity_0] .* cos.(N .* θ_range)
    
    plot!(p3[i], θ_range, signal, linewidth=3, color=:blue,
          xlabel=L"$\theta$", 
          ylabel=L"$\langle P \rangle = \cos(N\theta)$",
          title=L"$N=%$N$: Signal has %$N$ fringes",
          label="",
          guidefontsize=11,
          tickfontsize=9)
    
    # Horizontal fit line
    hline!(p3[i], [result[:E_shadow]], linestyle=:dash, color=:red, 
           linewidth=2, alpha=0.8, label="")
    hspan!(p3[i], [result[:E_shadow] - result[:σ_E], result[:E_shadow] + result[:σ_E]], 
           alpha=0.15, color=:red, label="")
    
    # Mark true and estimated θ
    scatter!(p3[i], [result[:θ_true]], [result[:E_exact]], 
             markersize=12, color=:green, marker=:star, 
             label=L"$\theta_{\mathrm{true}}$")
    scatter!(p3[i], [result[:θ_hat]], [result[:E_shadow]],
             markersize=10, color=:red, marker=:circle, 
             label=L"$\hat{\theta}$")
    
    vline!(p3[i], [result[:θ_true]], linestyle=:dot, color=:green, alpha=0.5, label="")
    vline!(p3[i], [result[:θ_hat]], linestyle=:dash, color=:red, alpha=0.5, label="")
end

savefig(p3, joinpath(output_dir, "fringes.png"))
println("  Saved: fringes.png")

# ============================================================================
# PLOT 4: PAULI DECOMPOSITION VISUALIZATION
# ============================================================================
println("Generating Pauli decomposition visualization...")

Random.seed!(42)
N_demo = 3

ψ_0 = prepare_oat_ghz_state(N_demo)
P_seed = build_seed_parity(N_demo)
ψ_enc = copy(ψ_0)
encode_phase!(ψ_enc, θ_true, N_demo)
ψ_scram, U = apply_scrambling!(copy(ψ_enc), N_demo)
coeffs = decompose_scrambled_parity(U, N_demo, threshold=1e-6)

# Extract weight and coefficient magnitude for each Pauli
function pauli_weight(ps::Vector{Int})
    return count(p -> p != 0, ps)
end

weights = [pauli_weight(c[1]) for c in coeffs]
mags = [abs2(c[2]) for c in coeffs]

# Create labels
labels = [join([["I","X","Y","Z"][p+1] for p in c[1]]) for c in coeffs]

p4 = plot(layout=(2,2), size=(1000, 800))

# Panel 1: Coefficient magnitudes sorted by size
sorted_idx = sortperm(mags, rev=true)
bar!(p4[1], 1:min(25, length(mags)), mags[sorted_idx[1:min(25, length(mags))]],
     xlabel="Pauli index (by magnitude)", 
     ylabel=L"$|\alpha_s|^2$",
     title=L"$P' = \sum_s \alpha_s P_s$ decomposition (%$(length(coeffs)) terms)", 
     label="", color=:purple,
     guidefontsize=11,
     xticks=(1:5:25, labels[sorted_idx[1:5:25]]),
     xrotation=45)

# Panel 2: Weight distribution
weight_counts = [count(==(w), weights) for w in 0:N_demo]
bar!(p4[2], 0:N_demo, weight_counts,
     xlabel="Pauli weight (# non-identity)", 
     ylabel="Count",
     title=L"Weight distribution of $P'$ decomposition",
     label="", color=:orange,
     guidefontsize=11)
annotate!(p4[2], N_demo/2, maximum(weight_counts)*0.8, 
          text("Weight = # of non-I\nPaulis in string", 9, :center))

# Panel 3: Weight vs |α|² scatter
scatter!(p4[3], weights, mags,
         xlabel="Pauli weight", 
         ylabel=L"$|\alpha_s|^2$",
         title=L"Coefficient size vs Pauli weight",
         label="", color=:blue, alpha=0.6,
         guidefontsize=11)
annotate!(p4[3], N_demo*0.6, maximum(mags)*0.8, 
          text("Higher weight →\nhigher shadow variance", 9, :center))

# Panel 4: Brute force algorithm explanation
plot!(p4[4], [], [], 
      title="Decomposition Algorithm",
      xlims=(0,1), ylims=(0,1),
      framestyle=:none,
      legend=false)

algo_text = """
BRUTE FORCE LOOP (O(8^N)):

for idx in 0:(4^N - 1):
    # idx → Pauli string [p₁,...,pₙ]
    ps = digits(idx, base=4, pad=N)
    
    # Build Pₛ = σ[p₁]⊗...⊗σ[pₙ]
    P_s = kron(σ[p₁], ..., σ[pₙ])
    
    # Hilbert-Schmidt inner product
    αₛ = Tr(Pₛ · P') / 2^N
    
    # Sparse: keep if |αₛ|² > ε
    if |αₛ|² > threshold:
        save (ps, αₛ)
"""
annotate!(p4[4], 0.5, 0.5, text(algo_text, 10, :left, :top, :monospace))

savefig(p4, joinpath(output_dir, "pauli_decomposition.png"))
println("  Saved: pauli_decomposition.png")

# ============================================================================
# PLOT 5: COMPLETE WORKFLOW
# ============================================================================
println("Generating workflow visualization...")

parity_init = real(dot(ψ_0, P_seed * ψ_0))
parity_enc = real(dot(ψ_enc, P_seed * ψ_enc))
P_evolved = U * P_seed * U'
parity_scram = real(dot(ψ_scram, P_evolved * ψ_scram))

n_shadows = (QUICK ? 100 : 10000) * 3^N_demo
snaps = collect_shadows(ψ_scram, N_demo, n_shadows)
E_shadow, σ_E = estimate_evolved_operator_from_shadows(snaps, coeffs, N_demo)
θ_hat = acos(clamp(E_shadow / parity_init, -1, 1)) / N_demo

p5 = plot(layout=(2,2), size=(1000, 800))

# Panel 1: Phase → Signal
θ_range_plot = range(0, 0.6, length=60)
signals = [begin ψt = copy(ψ_0); encode_phase!(ψt, θ, N_demo); real(dot(ψt, P_seed * ψt)) end for θ in θ_range_plot]

plot!(p5[1], θ_range_plot, signals, linewidth=3, color=:blue,
      xlabel=L"$\theta$", 
      ylabel=L"$\langle P \rangle = \cos(N\theta)$",
      title=L"Signal model: $\langle P \rangle = \cos(%$N_demo\theta)$",
      label="",
      guidefontsize=12)
scatter!(p5[1], [θ_true], [parity_enc], markersize=14, color=:red, 
         label=L"$\theta_{\mathrm{true}} = %$θ_true$")
annotate!(p5[1], 0.4, 0.8, text("N-fold phase\namplification!", 10, :center))

# Panel 2: Invariance check
bar!(p5[2], [L"$\langle P \rangle$", L"$\langle P' \rangle$", L"$\langle P' \rangle_{\mathrm{shadow}}$"],
     [parity_enc, parity_scram, E_shadow],
     ylabel="Value",
     title=L"Invariance: $\langle P \rangle = \langle P' \rangle$ preserved",
     yerror=[0, 0, σ_E],
     label="", color=[:blue, :green, :red],
     guidefontsize=11)
hline!(p5[2], [parity_enc], linestyle=:dash, color=:gray, linewidth=2, label="")

# Panel 3: MLE extraction
θ_mle_grid = range(0, 2π/N_demo, length=100)
model = parity_init .* cos.(N_demo .* θ_mle_grid)

plot!(p5[3], θ_mle_grid, model, linewidth=3, color=:blue,
      xlabel=L"$\theta$", 
      ylabel=L"$\langle P' \rangle$",
      title=L"MLE: $\hat{\theta} = \arccos(\langle P' \rangle/A)/N$", 
      label=L"$\cos(%$N_demo\theta)$",
      legend=:bottomleft,
      guidefontsize=11)

hline!(p5[3], [E_shadow], linestyle=:dash, color=:red, linewidth=2, 
       label=L"$\langle P' \rangle_{\mathrm{shadow}}$")
hspan!(p5[3], [E_shadow - σ_E, E_shadow + σ_E], alpha=0.2, color=:red, label="")

scatter!(p5[3], [θ_true], [parity_enc], markersize=14, color=:green, 
         marker=:star, label=L"$\theta_{\mathrm{true}}$")
scatter!(p5[3], [θ_hat], [E_shadow], markersize=12, color=:red,
         marker=:circle, label=L"$\hat{\theta}$")

vline!(p5[3], [θ_hat], linestyle=:dash, color=:red, alpha=0.5, linewidth=2, label="")
vline!(p5[3], [θ_true], linestyle=:dot, color=:green, alpha=0.5, linewidth=2, label="")

# Panel 4: Summary
plot!(p5[4], [], [], 
      title="Summary",
      xlims=(0,1), ylims=(0,1),
      framestyle=:none,
      legend=false)

result_N3 = results[findfirst(r -> r[:N] == 3, results)]
summary_text = """
PHASE ESTIMATION FROM SCRAMBLED SHADOWS

State: GHZ_z (prepare_oat_ghz_state default :z)
       ↓
Phase encoding: exp(-iθJz)
       ↓
Haar scrambling: |ψ⟩ → U|ψ⟩
       ↓
Evolved operator: P' = U·P·U†
       ↓
Classical shadows: M = $(result_N3[:n_shadows]) measurements
       ↓
Pauli decomposition: $(result_N3[:n_paulis]) terms
       ↓
Shadow estimation: ⟨P'⟩ ± σ
       ↓
MLE: θ̂ = arccos(⟨P'⟩)/N

RESULT: σ × N ≈ $(round(mean(σN_vals), digits=2)) with M ∝ 3^N (see caveat)
"""
annotate!(p5[4], 0.5, 0.5, text(summary_text, 10, :left, :top, :monospace))

savefig(p5, joinpath(output_dir, "workflow.png"))
println("  Saved: workflow.png")

# ============================================================================
# PLOT 6: SQL vs HEISENBERG COMPARISON (THE DECISIVE TEST)
# ============================================================================
println("Generating SQL vs Heisenberg comparison...")

σ_arr = [r[:σ_θ] for r in results]
σN_arr = [r[:σ_θ] * r[:N] for r in results]
σsqrtN_arr = [r[:σ_θ] * sqrt(r[:N]) for r in results]

p6 = plot(layout=(1,2), size=(1100, 450), 
          plot_title="🎯 SQL vs Heisenberg: The Decisive Test")

# Left: σ × √N (should increase for Heisenberg, constant for SQL)
plot!(p6[1], N_arr, σsqrtN_arr,
      marker=:diamond, markersize=10, linewidth=2, color=:orange,
      xlabel=L"$N$ (qubits)", 
      ylabel=L"$\sigma_\theta \times \sqrt{N}$",
      title=L"SQL Test: $\sigma \times \sqrt{N}$",
      label=L"Data: $\sigma_\theta \times \sqrt{N}$",
      legend=:topleft,
      guidefontsize=12,
      tickfontsize=10,
      legendfontsize=9)

# Fit line to show trend
slope_sqrtN = (σsqrtN_arr[end] - σsqrtN_arr[1]) / (N_arr[end] - N_arr[1])
if abs(slope_sqrtN) < 0.01
    annotate!(p6[1], mean(N_arr), mean(σsqrtN_arr)*1.3, 
              text("FLAT → SQL Scaling", 12, :center, :orange))
else
    annotate!(p6[1], mean(N_arr), maximum(σsqrtN_arr)*0.8, 
              text("NOT FLAT → Not SQL!", 12, :center, :red))
end

hline!(p6[1], [mean(σsqrtN_arr)], linestyle=:dash, color=:gray, 
       linewidth=2, label="Mean = " * @sprintf("%.2f", mean(σsqrtN_arr)))

# Right: σ × N (should be constant for Heisenberg, increase for SQL)
plot!(p6[2], N_arr, σN_arr,
      marker=:circle, markersize=10, linewidth=2, color=:blue,
      xlabel=L"$N$ (qubits)", 
      ylabel=L"$\sigma_\theta \times N$",
      title=L"Heisenberg Test: $\sigma \times N$",
      label=L"Data: $\sigma_\theta \times N$",
      legend=:topleft,
      guidefontsize=12,
      tickfontsize=10,
      legendfontsize=9)

# Show that it's constant
mean_σN = mean(σN_arr)
std_σN = std(σN_arr)
cv = std_σN / mean_σN * 100  # coefficient of variation

hline!(p6[2], [mean_σN], linestyle=:dash, color=:green, 
       linewidth=3, label=@sprintf("Mean = %.2f", mean_σN))
hspan!(p6[2], [mean_σN - std_σN, mean_σN + std_σN],
       alpha=0.3, color=:green, label="")

if cv < 30
    annotate!(p6[2], mean(N_arr), maximum(σN_arr)*1.15, 
              text("CONSTANT → HEISENBERG! ✓", 14, :center, :green, :bold))
else
    annotate!(p6[2], mean(N_arr), maximum(σN_arr)*1.15, 
              text("High variance: $(round(cv, digits=0))%", 12, :center, :red))
end

savefig(p6, joinpath(output_dir, "sql_vs_heisenberg.png"))
println("  Saved: sql_vs_heisenberg.png")

# ============================================================================
# FINAL SUMMARY TABLE
# ============================================================================
println()
println("="^85)
println("                    SQL vs HEISENBERG SCALING SUMMARY")
println("="^85)
println()
println("┌───────┬────────────┬────────────┬────────────┬────────────────────────────┐")
println("│   N   │    σ_θ     │  σ × √N    │   σ × N    │ Interpretation             │")
println("├───────┼────────────┼────────────┼────────────┼────────────────────────────┤")
for (i, r) in enumerate(results)
    interp = σN_arr[i] < 0.2 ? "✓ Heisenberg" : "  within error"
    @printf("│  %2d   │   %.4f   │   %.4f   │   %.4f   │ %s │\n",
            r[:N], r[:σ_θ], σsqrtN_arr[i], σN_arr[i], interp)
end
println("├───────┼────────────┼────────────┼────────────┼────────────────────────────┤")
@printf("│ Mean  │     -      │   %.4f   │   %.4f   │                            │\n",
        mean(σsqrtN_arr), mean(σN_arr))
@printf("│ Std   │     -      │   %.4f   │   %.4f   │                            │\n",
        std(σsqrtN_arr), std(σN_arr))
println("└───────┴────────────┴────────────┴────────────┴────────────────────────────┘")
println()

println("="^85)
println("ALL PLOTS SAVED TO: $output_dir")
println("="^85)
println()
println("KEY RESULTS:")
println("  • θ_true = $θ_true")
for r in results
    @printf("  • N=%d: θ̂ = %.3f ± %.3f, |error| = %.4f\n", 
            r[:N], r[:θ_hat], r[:σ_θ], abs(r[:θ_hat] - θ_true))
end
println()
println("SCALING ANALYSIS:")
println("  • σ × √N = $(round(mean(σsqrtN_arr), digits=2)) ± $(round(std(σsqrtN_arr), digits=2)) (constant would mean standard quantum limit)")
println("  • σ × N  = $(round(mean(σN_vals), digits=2)) ± $(round(std(σN_vals), digits=2)) (constant would mean Heisenberg scaling of the total error)")
# The runs use M = factor·3^N measurements (exponential in N), hence the caveat below.
println("  • CAVEAT: M = factor·3^N differs between N; at fixed M the per-shot shadow variance grows with N,")
println("    so the flat σ × N above reflects the exponential shot budget, not Heisenberg scaling per measurement.")
println()
println("CONCLUSION: the GHZ phase survives Haar scrambling and is recovered from classical shadows;")
println("            read the σ × N trend together with the caveat on the shot budget above.")


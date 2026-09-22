# ==============================================================================
# smoq.jl - load the whole SmoQ library (utils/cpu) with one line
# ==============================================================================
# Usage, from a Julia session started in this folder with `julia --project=.`:
#
#     include("smoq.jl")
#     using .SmoQ
#
# The demo scripts do not need this file: each of them includes only the
# library files it uses, e.g.
#
#     include("../utils/cpu/cpuQuantumChannelGates.jl")
#     using .CPUQuantumChannelGates
#
# Every library file is a module (SmoQ.CPUQuantumChannelGates, ...). Names that
# are exported by exactly one module are re-exported by SmoQ. Names exported by
# two modules with different meanings (SmoQ.AMBIGUOUS_NAMES) must be qualified,
# e.g. SmoQ.CPUStabilizerRenyiEntropyFastWalshHadamardTransform.get_stabilizer_renyi_entropy.
# Author: Marcin Płodzień
# ==============================================================================

# The library files are included at top level (some of them import their
# siblings as Main.CPU...), and the module SmoQ below collects them.

include(joinpath(@__DIR__, "utils", "cpu", "cpuQuantumChannelGates.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuHamiltonianBuilder.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuQuantumStatePartialTrace.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuQuantumStatePreparation.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuQuantumStateObservables.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuQuantumStateMeasurements.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuQuantumChannelKrausOperators.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuQuantumChannelUnitaryEvolutionTrotter.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuQuantumChannelUnitaryEvolutionChebyshev.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuQuantumChannelUnitaryEvolutionExact.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuQuantumStateLanczos.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuQuantumChannelRandomUnitaries.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuQuantumStateCharacteristic.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuQuantumStateTomography.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuQuantumChannelLindbladianEvolutionDensityMatrix.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuQuantumChannelLindbladianEvolutionMonteCarloWaveFunction.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuQuantumChannelLindbladianEvolution.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuQuantumFisherInformation.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuClassicalShadows.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuQuantumStateManyBodyBellCorrelator.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuStabilizerRenyiEntropyBruteForce.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuStabilizerRenyiEntropyFastWalshHadamardTransform.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuVariationalQuantumCircuitExecutor.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuVariationalQuantumCircuitCostFunctions.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuVariationalQuantumCircuitGradients.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuVariationalQuantumCircuitOptimizers.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuVQCEnzymeWrapper.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuQRCstep.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuQRCSimulationDensityMatrix.jl"))
include(joinpath(@__DIR__, "utils", "cpu", "cpuQRCSimulationMonteCarloWaveFunction.jl"))
include(joinpath(@__DIR__, "utils", "helpers", "TaskEvaluationHelper.jl"))

module SmoQ

const CPUQuantumChannelGates = Main.CPUQuantumChannelGates
const CPUHamiltonianBuilder = Main.CPUHamiltonianBuilder
const CPUQuantumStatePartialTrace = Main.CPUQuantumStatePartialTrace
const CPUQuantumStatePreparation = Main.CPUQuantumStatePreparation
const CPUQuantumStateObservables = Main.CPUQuantumStateObservables
const CPUQuantumStateMeasurements = Main.CPUQuantumStateMeasurements
const CPUQuantumChannelKraus = Main.CPUQuantumChannelKraus
const CPUQuantumChannelUnitaryEvolutionTrotter = Main.CPUQuantumChannelUnitaryEvolutionTrotter
const CPUQuantumChannelUnitaryEvolutionChebyshev = Main.CPUQuantumChannelUnitaryEvolutionChebyshev
const CPUQuantumChannelUnitaryEvolutionExact = Main.CPUQuantumChannelUnitaryEvolutionExact
const CPUQuantumStateLanczos = Main.CPUQuantumStateLanczos
const CPUQuantumChannelRandomUnitaries = Main.CPUQuantumChannelRandomUnitaries
const CPUQuantumStateCharacteristic = Main.CPUQuantumStateCharacteristic
const CPUQuantumStateTomography = Main.CPUQuantumStateTomography
const CPUQuantumChannelLindbladianEvolutionDensityMatrix = Main.CPUQuantumChannelLindbladianEvolutionDensityMatrix
const CPUQuantumChannelLindbladianEvolutionMonteCarloWaveFunction = Main.CPUQuantumChannelLindbladianEvolutionMonteCarloWaveFunction
const CPUQuantumChannelLindbladianEvolution = Main.CPUQuantumChannelLindbladianEvolution
const CPUQuantumFisherInformation = Main.CPUQuantumFisherInformation
const CPUClassicalShadows = Main.CPUClassicalShadows
const CPUQuantumStateManyBodyBellCorrelator = Main.CPUQuantumStateManyBodyBellCorrelator
const CPUStabilizerRenyiEntropyBruteForce = Main.CPUStabilizerRenyiEntropyBruteForce
const CPUStabilizerRenyiEntropyFastWalshHadamardTransform = Main.CPUStabilizerRenyiEntropyFastWalshHadamardTransform
# The executor loads its own copy of the circuit builder; use that copy, so that
# circuits built here are the type the executor accepts.
const CPUVariationalQuantumCircuitBuilder = Main.CPUVariationalQuantumCircuitExecutor.CPUVariationalQuantumCircuitBuilder
const CPUVariationalQuantumCircuitExecutor = Main.CPUVariationalQuantumCircuitExecutor
const CPUVariationalQuantumCircuitCostFunctions = Main.CPUVariationalQuantumCircuitCostFunctions
const CPUVariationalQuantumCircuitGradients = Main.CPUVariationalQuantumCircuitGradients
const CPUVariationalQuantumCircuitOptimizers = Main.CPUVariationalQuantumCircuitOptimizers
const CPUVQCEnzymeWrapper = Main.CPUVQCEnzymeWrapper
const CPUQRCstep = Main.CPUQRCstep
const CPUQRCSimulationDensityMatrix = Main.CPUQRCSimulationDensityMatrix
const CPUQRCSimulationMonteCarloWaveFunction = Main.CPUQRCSimulationMonteCarloWaveFunction
const TaskEvaluationHelper = Main.TaskEvaluationHelper

"All library modules loaded by this file."
const SUBMODULES = (
    CPUQuantumChannelGates, CPUHamiltonianBuilder, CPUQuantumStatePartialTrace,
    CPUQuantumStatePreparation, CPUQuantumStateObservables, CPUQuantumStateMeasurements,
    CPUQuantumChannelKraus, CPUQuantumChannelUnitaryEvolutionTrotter,
    CPUQuantumChannelUnitaryEvolutionChebyshev, CPUQuantumChannelUnitaryEvolutionExact,
    CPUQuantumStateLanczos, CPUQuantumChannelRandomUnitaries, CPUQuantumStateCharacteristic,
    CPUQuantumStateTomography,
    CPUQuantumChannelLindbladianEvolutionDensityMatrix,
    CPUQuantumChannelLindbladianEvolutionMonteCarloWaveFunction,
    CPUQuantumChannelLindbladianEvolution, CPUQuantumFisherInformation, CPUClassicalShadows,
    CPUQuantumStateManyBodyBellCorrelator, CPUStabilizerRenyiEntropyBruteForce,
    CPUStabilizerRenyiEntropyFastWalshHadamardTransform, CPUVariationalQuantumCircuitBuilder,
    CPUVariationalQuantumCircuitExecutor, CPUVariationalQuantumCircuitCostFunctions,
    CPUVariationalQuantumCircuitGradients, CPUVariationalQuantumCircuitOptimizers,
    CPUVQCEnzymeWrapper, CPUQRCstep, CPUQRCSimulationDensityMatrix,
    CPUQRCSimulationMonteCarloWaveFunction, TaskEvaluationHelper,
)

# The printing helpers are plain functions (no module): load them into SmoQ.
include(joinpath(@__DIR__, "utils", "cpu", "cpuQuantumStatePrintingHelpers.jl"))

"Names exported by two modules with different meanings: always qualify them."
const AMBIGUOUS_NAMES = (:get_stabilizer_renyi_entropy, :reset)

# Re-export every other exported name (the first module that exports it wins;
# all later exports of the same name are the same function re-exported).
let seen = Set{Symbol}()
    for m in SUBMODULES
        for n in names(m)
            (n === nameof(m) || n in AMBIGUOUS_NAMES || n in seen || !isdefined(m, n)) && continue
            push!(seen, n)
            Core.eval(SmoQ, Expr(:using, Expr(:(:), Expr(:., :., nameof(m)), Expr(:., n))))
            Core.eval(SmoQ, Expr(:export, n))
        end
    end
end

end # module SmoQ

import Distributions
import TinyPPL.Distributions: mean, mode, VariationalParameters, VariationalDistribution, rand_reparam

const Param2Ix = Dict{Address, UnitRange{Int}}

"""
Collects all parameters in a model by executing it.
Maps parameters to index in vector.
Names are mapped to ranges i:j, where j-i+1 is the size of parameter vector for name.
"""
mutable struct ParametersCollector <: StaticSampler
    params_to_ix::Param2Ix
    params_size::Int
    function ParametersCollector()
        return new(Param2Ix(),0)
    end
end

function sample(sampler::ParametersCollector, addr::Address, dist::Distribution, obs::Union{Nothing,RVValue})::RVValue
    if !isnothing(obs)
        return obs
    end
    return  dist isa Distributions.DiscreteDistribution ? mode(dist) : mean(dist)
end

function param(sampler::ParametersCollector, addr::Address; size::Int=1, constraint::ParamConstraint=Unconstrained())
    sampler.params_to_ix[addr] = (sampler.params_size+1):(sampler.params_size+size)
    sampler.params_size += size
    if size == 1
        return 0
    else
        return zeros(size)
    end
end

function get_params_to_ix(model::StaticModel, args::Tuple, observations::AbstractObservations)::Param2Ix
    sampler = ParametersCollector()
    model(args, sampler, observations)
    return sampler.params_to_ix
end

import Tracker
import ForwardDiff
import ReverseDiff

# Concrete element type of values computed from `X` (for type-stable buffers and weights, an abstract Real is slow).
# Float64 values (that do not depend on the tracked parameters) are converted to this type.
guide_value_type(::AbstractVector{T}) where T <: Real = T # Float64, ForwardDiff.Dual, Tracker.TrackedReal, ...
guide_value_type(::Tracker.TrackedVector{T}) where T = Tracker.TrackedReal{T}
# values computed from a ReverseDiff.TrackedArray have no origin (only indexed elements of the array have one)
guide_value_type(::ReverseDiff.TrackedArray{V,D}) where {V,D} = ReverseDiff.TrackedReal{V,D,Nothing}
guide_value_type(::AbstractVector{ReverseDiff.TrackedReal{V,D,O}}) where {V,D,O} = ReverseDiff.TrackedReal{V,D,Nothing}

"""
For given parameteers `phi` this sampler generates a trace into `X`.
Type-optimised for generating (tracked) samples.
Cannot evaluate logjoint in contrast to UniversalGuideSampler.
"""
mutable struct StaticGuideSampler{T,V} <: StaticSampler
    W::T # depends on the eltype of phi
    params_to_ix::Param2Ix
    addresses_to_ix::Addr2Ix
    phi::V
    X::Vector{T}
    # phi may be tracked by some AD backend (Tracker.TrackedVector, Vector{<:ForwardDiff.Dual}, ReverseDiff.TrackedArray),
    # then sampled values and W have the concrete tracked type of the backend.
    function StaticGuideSampler(params_to_ix::Param2Ix, addresses_to_ix::Addr2Ix, phi::V) where V <: AbstractVector{<:Real}
        T = guide_value_type(phi)
        return new{T,V}(zero(T), params_to_ix, addresses_to_ix, phi, zeros(T, length(addresses_to_ix)))
    end
end

# A guide / proposal program may condition on observed values (e.g. if the model itself is used as proposal),
# observed values do not contribute to log Q.
function sample(sampler::StaticGuideSampler, addr::Address, dist::Distribution, obs::RVValue)::RVValue
    return obs
end

function sample(sampler::StaticGuideSampler, addr::Address, dist::Distribution, obs::Nothing)::RVValue
    value = rand_reparam(dist) # differentiable w.r.t. parameters of dist (for location-scale families)
    sampler.X[sampler.addresses_to_ix[addr]] = value
    sampler.W += logpdf(dist, value)
    return value
end

function param(sampler::StaticGuideSampler, addr::Address; size::Int=1, constraint::ParamConstraint=Unconstrained())
    ix = sampler.params_to_ix[addr]
    if size == 1
        return constrain_param(constraint, sampler.phi[ix[1]])
    else
        return constrain_param(constraint, sampler.phi[ix])
    end
end

"""
Wraps `StaticGuideSampler` and guide program.
Implements the VariationalDistribution interface.
"""
struct StaticGuide <: VariationalDistribution
    sampler::StaticGuideSampler
    model::StaticModel
    args::Tuple
    observations::AbstractObservations
end
Base.show(io::IO, guide::StaticGuide) = print(io, "Guide($(guide.model.f))")

# guide can be used for unconstrained and constrained logjoint
# `observations` are passed to the guide program, which may be useful if the guide is used as proposal
# (e.g. the model itself as proposal, then observed values are not sampled).
function make_guide(model::StaticModel, args::Tuple, addresses_to_ix::Addr2Ix, observations::AbstractObservations=Observations())
    params_to_ix = get_params_to_ix(model, args, observations)
    N = sum((length(ix) for (_, ix) in params_to_ix), init=0)
    sampler = StaticGuideSampler(params_to_ix, addresses_to_ix, zeros(N))
    return StaticGuide(sampler, model, args, observations)
end
export make_guide

import TinyPPL.Distributions: get_params
function get_params(q::StaticGuide)::AbstractVector{<:Real}
    return q.sampler.phi
end

import TinyPPL.Distributions: update_params
function update_params(guide::StaticGuide, params::VariationalParameters)::VariationalDistribution
    # since StaticGuideSampler is generic type, we freshly instantiate
    new_sampler = StaticGuideSampler(guide.sampler.params_to_ix, guide.sampler.addresses_to_ix, params)
    return StaticGuide(new_sampler, guide.model, guide.args, guide.observations)
end

import TinyPPL.Distributions: rand_and_logpdf
function rand_and_logpdf(guide::StaticGuide)
    guide.sampler.W = 0.0
    guide.model(guide.args, guide.sampler, guide.observations)
    return guide.sampler.X, guide.sampler.W
end

function Distributions.rand(guide::StaticGuide)
    guide.sampler.W = 0.0
    guide.model(guide.args, guide.sampler, guide.observations)
    return guide.sampler.X
end

function Distributions.rand(guide::StaticGuide, n::Int)
    K = length(guide.sampler.addresses_to_ix)
    X = Matrix{eltype(guide.sampler.X)}(undef, K, n) # Float64 for untracked parameters
    for i in 1:n
        X[:,i] = Distributions.rand(guide)
    end
    return X
end

"""
For given parameteers `phi` this sampler scores a trace `X`.
"""
mutable struct StaticGuideScorer{T,V} <: StaticSampler
    W::T
    params_to_ix::Param2Ix
    addresses_to_ix::Addr2Ix
    phi::V
    X::AbstractStaticTrace
    # phi and/or X may be tracked by some AD backend (the same backend if both are tracked),
    # then W has the concrete tracked type of the backend.
    function StaticGuideScorer(params_to_ix::Param2Ix, addresses_to_ix::Addr2Ix, phi::V, X::AbstractVector{<:Real}) where {V <: AbstractVector{<:Real}}
        T = phi isa AbstractVector{Float64} ? guide_value_type(X) : guide_value_type(phi)
        return new{T,V}(zero(T), params_to_ix, addresses_to_ix, phi, X)
    end
end

function sample(sampler::StaticGuideScorer, addr::Address, dist::Distribution, obs::RVValue)::RVValue
    return obs # observed values do not contribute to log Q
end

function sample(sampler::StaticGuideScorer, addr::Address, dist::Distribution, obs::Nothing)::RVValue
    value = sampler.X[sampler.addresses_to_ix[addr]]
    sampler.W += logpdf(dist, value)
    return value
end

function param(sampler::StaticGuideScorer, addr::Address; size::Int=1, constraint::ParamConstraint=Unconstrained())
    ix = sampler.params_to_ix[addr]
    if size == 1
        return constrain_param(constraint, sampler.phi[ix[1]])
    else
        return constrain_param(constraint, sampler.phi[ix])
    end
end

function Distributions.logpdf(guide::StaticGuide, X::AbstractStaticTrace)
    scorer = StaticGuideScorer(guide.sampler.params_to_ix, guide.sampler.addresses_to_ix, guide.sampler.phi, X)
    guide.model(guide.args, scorer, guide.observations)
    return scorer.W
end

"""
For parameters `phi`, run the model and transform them accorinding to their static constraints.
Result is stored in `transformed_phi`.
"""
mutable struct StaticParameterTransformer <: StaticSampler
    phi::VariationalParameters
    params_to_ix::Param2Ix
    transformed_phi::VariationalParameters
    function StaticParameterTransformer(guide::StaticGuide)
        return new(guide.sampler.phi, guide.sampler.params_to_ix, similar(guide.sampler.phi))
    end
end

function sample(sampler::StaticParameterTransformer, addr::Address, dist::Distribution, obs::Nothing)::RVValue
    return dist isa Distributions.DiscreteDistribution ? mode(dist) : mean(dist)
end

function param(sampler::StaticParameterTransformer, addr::Address; size::Int=1, constraint::ParamConstraint=Unconstrained())
    ix = sampler.params_to_ix[addr]
    if size == 1
        parameters = constrain_param(constraint, sampler.phi[ix[1]])
    else
        parameters = constrain_param(constraint, sampler.phi[ix])
    end
    sampler.transformed_phi[ix] .= parameters
    return parameters
end


struct StaticVIParameters <: VIParameters
    phi::VariationalParameters
    params_to_ix::Param2Ix
end
function Base.show(io::IO, p::StaticVIParameters)
    print(io, "StaticVIParameters(")
    print(io, sort(collect(keys(p.params_to_ix)), lt = (x,y) -> first(p.params_to_ix[x]) < first(p.params_to_ix[y])))
    print(io, ")")
end
function Base.getindex(p::StaticVIParameters, addr::Address)
    ix = p.params_to_ix[addr]
    if length(ix) == 1
        return p.phi[ix[1]]
    else
        return p.phi[ix]
    end
end

"""
Extracts parameters of guide and transforms them to the specified constraints.
"""
function get_constrained_parameters(guide::StaticGuide)
    sampler = StaticParameterTransformer(guide)
    guide.model(guide.args, sampler, guide.observations)
    return StaticVIParameters(sampler.transformed_phi, guide.sampler.params_to_ix)
end

export get_constrained_parameters
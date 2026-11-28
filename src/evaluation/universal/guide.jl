import Tracker
import TinyPPL.Distributions: VariationalParameters, rand_reparam

"""
Samples values or reuses values of trace `X` and computes log Q(X).
Parameter name are directly mapped to their values in `phi`.
If we encounter parameter with unknown address, then we add the new parameter to `phi`.
Parameters are always initiliased to 0.
Also, the parameter constraints are recorded which are assumed to be *static*.

The compile time flag `strict` is used for scoring a given trace `X` exactly (see `strict_logpdf`):
instead of sampling missing addresses an error is thrown, and values are consumed (removed from `X`),
such that after running the guide `X` is empty if and only if the guide visited every address of `X` exactly once.
"""
mutable struct UniversalGuideSampler{V,strict} <: UniversalSampler
    W::Real                                 # log Q(X), type depends on the eltype of phi and X
    phi::Dict{Address,V}                    # mapping of params to address
    X::UniversalTrace                       # Sample trace of guide, values will be sampled if not provided 
    constraints::Dict{Address,ParamConstraint}
    function UniversalGuideSampler(phi::Dict{Address,V}, constraints=Dict{Address,ParamConstraint}(); strict::Bool=false) where {V <: VariationalParameters}
        return new{V,strict}(0., phi, UniversalTrace(), constraints)
    end
end

# A guide / proposal program may condition on observed values (e.g. if the model itself is used as proposal),
# observed values do not contribute to log Q.
function sample(sampler::UniversalGuideSampler, addr::Address, dist::Distribution, obs::RVValue)::RVValue
    return obs
end

function sample(sampler::UniversalGuideSampler{V,false}, addr::Address, dist::Distribution, obs::Nothing)::RVValue where V
    # if there is a value in trace use it else sample
    if !haskey(sampler.X, addr)
        sampler.X[addr] = rand_reparam(dist) # differentiable w.r.t. parameters of dist (for location-scale families)
    end
    value = sampler.X[addr]
    sampler.W += logpdf(dist, value)
    return value
end

function sample(sampler::UniversalGuideSampler{V,true}, addr::Address, dist::Distribution, obs::Nothing)::RVValue where V
    if !haskey(sampler.X, addr)
        error("Address $addr is not in the scored trace (or visited twice). The guide has to visit exactly the addresses of the trace.")
    end
    value = pop!(sampler.X, addr) # consume value
    sampler.W += logpdf(dist, value)
    return value
end

function param(sampler::UniversalGuideSampler{V}, addr::Address; size::Int=1, constraint::ParamConstraint=Unconstrained()) where V <: VariationalParameters
    if !haskey(sampler.phi, addr)
        # add new parameter
        sampler.constraints[addr] = constraint
        # all parameters are initialised to 0, vcat to preserve TrackedVector type
        if V == Vector{Float64}
            # sampler.phi = vcat(sampler.phi, zeros(eltype(sampler.phi), size))
            sampler.phi[addr] = zeros(size)
        else
            # This does not feed back grads correctly, because phi is not leaf?
            # sampler.phi = vcat(sampler.phi, Tracker.param(zeros(size)))
            sampler.phi[addr] = Tracker.param(zeros(size))
        end
    end
    # inject parameter
    if size == 1
        return constrain_param(constraint, sampler.phi[addr][1])
    else
        return constrain_param(constraint, sampler.phi[addr])
    end
end

import TinyPPL.Distributions: VariationalDistribution

"""
Wraps `UniversalGuideSampler` and guide program.
Implements similar interface to VariationalDistribution.
"""
struct UniversalGuide <: VariationalDistribution # need to subtype to reuse estimate_elbo
    sampler::UniversalGuideSampler
    model::UniversalModel
    args::Tuple
    observations::AbstractObservations
end

# guide can be used for unconstrained and constrained logjoint
# `observations` are passed to the guide program, which may be useful if the guide is used as proposal
# (e.g. the model itself as proposal, then observed values are not sampled).
function make_guide(model::UniversalModel, args::Tuple, observations::AbstractObservations=Observations())::UniversalGuide
    sampler = UniversalGuideSampler(Dict{Address,Vector{Float64}}())
    return UniversalGuide(sampler, model, args, observations)
end
export make_guide

# deliberate violation of VariationalDistribution interface types
import TinyPPL.Distributions: get_params
function get_params(q::UniversalGuide)::Dict{Address,<:VariationalParameters}
    return q.sampler.phi
end

# deliberate violation of VariationalDistribution interface types
import TinyPPL.Distributions: update_params
function update_params(guide::UniversalGuide, params::Dict{Address,<:VariationalParameters})::VariationalDistribution
    new_sampler = UniversalGuideSampler(params, copy(guide.sampler.constraints))
    return UniversalGuide(new_sampler, guide.model, guide.args, guide.observations)
end

import TinyPPL.Distributions: rand_and_logpdf
function rand_and_logpdf(guide::UniversalGuide)
    guide.sampler.W = 0.0
    guide.sampler.X = UniversalTrace()
    guide.model(guide.args, guide.sampler, guide.observations)
    return guide.sampler.X, guide.sampler.W
end

import Distributions
function Distributions.rand(guide::UniversalGuide)
    guide.sampler.W = 0.0
    guide.sampler.X = UniversalTrace()
    guide.model(guide.args, guide.sampler, guide.observations)
    return guide.sampler.X
end

# This is wasteful because we have to rerun model.
# If possible use rand_and_logpdf instead.
function Distributions.logpdf(guide::UniversalGuide, X::UniversalTrace)
    guide.sampler.W = 0.0
    guide.sampler.X = X
    guide.model(guide.args, guide.sampler, guide.observations)
    return guide.sampler.W
end

"""
Computes log Q(X) and checks that the guide visits exactly the addresses of `X`, otherwise an error is thrown.
In contrast to `logpdf`, missing addresses are not sampled and `X` is not modified.
"""
function strict_logpdf(guide::UniversalGuide, X::AbstractUniversalTrace)
    sampler = UniversalGuideSampler(guide.sampler.phi, guide.sampler.constraints; strict=true)
    sampler.X = UniversalTrace(X) # copy, values are consumed
    guide.model(guide.args, sampler, guide.observations)
    if !isempty(sampler.X)
        error("Addresses $(collect(keys(sampler.X))) of the scored trace are not visited by the guide. The guide has to visit exactly the addresses of the trace.")
    end
    return sampler.W
end

function Distributions.rand(guide::UniversalGuide, n::Int)
    return [Distributions.rand(guide) for _ in 1:n]
end

struct UniversalVIParameters <: VIParameters
    phi::Dict{Address, <:VariationalParameters}
end
function Base.show(io::IO, p::UniversalVIParameters)
    print(io, "UniversalVIParameters(")
    print(io, sort(collect(keys(p.phi))))
    print(io, ")")
end
function Base.getindex(p::UniversalVIParameters, addr::Address)
    params = p.phi[addr]
    if length(params) == 1
        return params[1]
    else
        return params
    end
end

"""
Extracts parameters of guide and transforms them to the specified *static* constraints.
UniversalParameterTransformer with dynamic constraints does not work,
since we do not know if all parameters are encountered in model execution.
"""
function get_constrained_parameters(guide::UniversalGuide)
    transformed_phi = empty(guide.sampler.phi)
    for (addr, params) in guide.sampler.phi
        transformed_phi[addr] = constrain_param(guide.sampler.constraints[addr], params)
    end
    return UniversalVIParameters(transformed_phi)
end

export get_constrained_parameters
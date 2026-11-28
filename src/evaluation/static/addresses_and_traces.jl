import TinyPPL.Distributions: mean, mode

const Addr2Ix = Dict{Address, Int} # note: change here for multivariate support to UnitRange{Int}
const Addresses = Vector{Address} # addresses in order of execution

"""
Collects all addresses of sample statements (no observed value provided) by running the model.
Since static models instantiate the same set of addresses in each run, this only has to be done once.
The AddressCollector does not use `rand` but uses mean and mode to insert RV values. 
"""
struct AddressCollector <: StaticSampler
    addresses::Addresses
    function AddressCollector()
        return new(Addresses())
    end
end

function sample(sampler::AddressCollector, addr::Address, dist::Distribution, obs::Union{Nothing,RVValue})::RVValue
    if !isnothing(obs)
        return obs
    end

    value = dist isa Distributions.DiscreteDistribution ? mode(dist) : mean(dist)
    push!(sampler.addresses, addr)
    
    return value
end

# parameters are initialised to 0 (unconstrained), such that addresses of guide / proposal programs can be collected
function param(sampler::AddressCollector, addr::Address; size::Int=1, constraint::ParamConstraint=Unconstrained())
    return size == 1 ? constrain_param(constraint, 0.) : constrain_param(constraint, zeros(size))
end

function get_addresses(model::StaticModel, args::Tuple, observations::AbstractObservations)::Addresses
    sampler = AddressCollector()
    model(args, sampler, observations)
    return sampler.addresses
end

function get_number_of_latent_variables(model::StaticModel, args::Tuple, observations::AbstractObservations)
    return length(get_addresses(model, args, observations))
end
export get_number_of_latent_variables


"""
Maps each address to an unique index.
"""
function get_address_to_ix(model::StaticModel, args::Tuple, observations::AbstractObservations)::Addr2Ix
    addresses = get_addresses(model, args, observations)
    addresses_to_ix = Addr2Ix()
    for addr in addresses
        addresses_to_ix[addr] = length(addresses_to_ix)+1 # note: change here for multivariate support to UnitRange{Int}
    end
    return addresses_to_ix
end
export get_address_to_ix


const AbstractStaticTrace = AbstractVector{<:RVValue} # note: change here for multivariate support to UnitRange{Int}
const StaticTrace = Vector{Real}
StaticTrace(n::Int) = Vector{Real}(undef, n)

export AbstractStaticTrace, StaticTrace

"""
Wraps a static trace `X` and `addresses_to_ix`, such that values can be read by address, tr[addr] = X[addresses_to_ix[addr]].
Does not copy `X`.
E.g. passed to proposal programs (see MH.jl), which then read the current trace the same way as for universal models.
"""
struct AddressedStaticTrace{T<:AbstractStaticTrace}
    X::T
    addresses_to_ix::Addr2Ix
end
Base.getindex(tr::AddressedStaticTrace, addr::Address) = tr.X[tr.addresses_to_ix[addr]]
Base.haskey(tr::AddressedStaticTrace, addr::Address) = haskey(tr.addresses_to_ix, addr)
Base.keys(tr::AddressedStaticTrace) = keys(tr.addresses_to_ix)
Base.length(tr::AddressedStaticTrace) = length(tr.addresses_to_ix)
Base.show(io::IO, tr::AddressedStaticTrace) = print(io, "AddressedStaticTrace(", Dict(addr => tr[addr] for addr in keys(tr)), ")")

export AddressedStaticTrace

"""
Wrapper for the result of sample based inference algorithms, like MH or IS.
Provides getters for retrieving all values / specific value of a given address.
"""
struct StaticTraces <: AbstractTraces
    addresses_to_ix::Addr2Ix
    data::Array{RVValue} # note: change here for multivariate support to UnitRange{Int}
    retvals::Vector{Any}
    function StaticTraces(addresses_to_ix::Addr2Ix, n::Int)
        return new(addresses_to_ix, Array{RVValue}(undef, length(addresses_to_ix), n), Vector{Any}(undef, n))
    end

    function StaticTraces(addresses_to_ix::Addr2Ix, k::Int, n::Int)
        return new(addresses_to_ix, Array{RVValue}(undef, k, n), Vector{Any}(undef, n))
    end
    
    function StaticTraces(addresses_to_ix::Addr2Ix, data::AbstractArray{<:RVValue}, retvals::Vector{Any})
        return new(addresses_to_ix, data, retvals)
    end
end

function Base.show(io::IO, traces::StaticTraces)
    print(io, "StaticTraces($(size(traces.data,2)) entries for $(length(traces.addresses_to_ix)) addresses)")
end

retvals(traces::StaticTraces) = traces.retvals

Base.length(traces::StaticTraces) = size(traces.data,2)

function Base.getindex(traces::StaticTraces, addr::Address)
    @assert haskey(traces.addresses_to_ix, addr) "$addr not in addresses_to_ix"
    return traces.data[traces.addresses_to_ix[addr], :]
end

function Base.getindex(traces::StaticTraces, addr::Address, i::Int)
    @assert haskey(traces.addresses_to_ix, addr) "$addr not in addresses_to_ix"
    return traces.data[traces.addresses_to_ix[addr], i]
end

function Base.getindex(traces::StaticTraces, addr::Address, ixs::AbstractVector{<:Integer})
    @assert haskey(traces.addresses_to_ix, addr) "$addr not in addresses_to_ix"
    return traces.data[traces.addresses_to_ix[addr], ixs]
end

function subset(traces::StaticTraces, ixs)
    return StaticTraces(traces.addresses_to_ix, traces.data[:,ixs], traces.retvals[ixs])
end
export subset

function Base.getindex(traces::StaticTraces, ::Colon, ix::Int)
    return traces.data[:,ix]
end

function Base.getindex(traces::StaticTraces, ::Colon, ixs::AbstractVector{<:Integer})
    return subset(traces, ixs)
end

export StaticTraces


mutable struct StaticForward <: StaticSampler
    addresses_to_ixs::Addr2Ix
    X::AbstractStaticTrace   # trace to evaluate model at
    function StaticForward(addresses_to_ixs::Addr2Ix, X::AbstractStaticTrace)
        return new(addresses_to_ixs, X)
    end
end

function sample(sampler::StaticForward, addr::Address, dist::Distribution, obs::Union{Nothing,RVValue})::RVValue
    if !isnothing(obs)
        return obs
    end
    value = sampler.X[sampler.addresses_to_ixs[addr]]
    return value
end

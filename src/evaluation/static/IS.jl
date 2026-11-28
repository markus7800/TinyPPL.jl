
"""
Checks that the proposal program `q` (run with arguments `proposal_args`) samples each latent address of `model`
exactly once and no other address, and that `q` stores the values according to `addresses_to_ix` of the model.
For static models (and static proposals) this only has to be done once.
"""
function check_proposal_addresses(model::StaticModel, args::Tuple, observations::AbstractObservations, q::StaticGuide, proposal_args::Tuple)
    model_addresses = Set(get_addresses(model, args, observations))
    if Set(keys(q.sampler.addresses_to_ix)) != model_addresses
        error("addresses_to_ix of proposal do not match the latent addresses of the model $model_addresses.")
    end
    proposal_addresses = get_addresses(q.model, proposal_args, q.observations)
    if !allunique(proposal_addresses)
        error("Proposal samples addresses multiple times: $proposal_addresses.")
    end
    missing_addresses = setdiff(model_addresses, proposal_addresses)
    if !isempty(missing_addresses)
        error("Proposal does not sample the latent addresses $missing_addresses of the model.")
    end
    superfluous_addresses = setdiff(proposal_addresses, model_addresses)
    if !isempty(superfluous_addresses)
        error("Proposal samples addresses $superfluous_addresses which are not latent addresses of the model.")
    end
end

# returns log p(X,Y) and the return value of the model
function score_static_trace(model::StaticModel, args::Tuple, observations::AbstractObservations, addresses_to_ix::Addr2Ix, X::AbstractStaticTrace)
    sampler = StaticLogJointSampler(addresses_to_ix, X)
    retval = model(args, sampler, observations)
    return sampler.W, retval
end

"""
Importance sampling with a probabilistic program as proposal, see evaluation/universal/IS.jl.

The proposal `q` is a static guide (see guide.jl) which stores its values according to the `addresses_to_ix`
of the model, e.g. `make_guide(proposal, proposal_args, get_address_to_ix(model, args, observations), observations)`.
It has to sample exactly the latent addresses of the model.

Likelihood weighting is the special case where the proposal is the model (prior) itself:
q(X) = p(X) ⇒ w = p(X,Y) / p(X) = p(Y|X).

Returns traces, normalised log weights and the log evidence estimate (same as `likelihood_weighting`).
"""
function importance_sampling(model::StaticModel, args::Tuple, observations::AbstractObservations, q::StaticGuide, n_samples::Int)
    check_proposal_addresses(model, args, observations, q, q.args)
    addresses_to_ix = q.sampler.addresses_to_ix
    traces = StaticTraces(addresses_to_ix, n_samples)
    logw = Vector{Float64}(undef, n_samples)
    @progress for i in 1:n_samples
        X, log_q = rand_and_logpdf(q) # X is the buffer of the guide sampler and is overwritten in the next iteration
        log_p, retval = score_static_trace(model, args, observations, addresses_to_ix, X)
        traces.data[:,i] = X
        traces.retvals[i] = retval
        logw[i] = log_p - log_q
    end
    return traces, normalise_with_log_evidence(logw)...
end

"""
Importance sampling with the program `proposal(proposal_args...)` as proposal, see above.
The proposal program is run with `observations`, e.g.
`importance_sampling(model, args, observations, model, args, n_samples)` is likelihood weighting.
"""
function importance_sampling(model::StaticModel, args::Tuple, observations::AbstractObservations,
    proposal::StaticModel, proposal_args::Tuple, n_samples::Int)
    addresses_to_ix = get_address_to_ix(model, args, observations)
    q = make_guide(proposal, proposal_args, addresses_to_ix, observations)
    return importance_sampling(model, args, observations, q, n_samples)
end

export importance_sampling


# sample from prior
function sample_static_prior_trace(model::StaticModel, args::Tuple, observations::AbstractObservations, addresses_to_ix::Addr2Ix)
    sampler = StaticLW(addresses_to_ix)
    sampler.trace = zeros(length(addresses_to_ix))
    model(args, sampler, observations)
    return sampler.trace
end

"""
Metropolis Hastings with a probabilistic program as proposal, see evaluation/universal/MH.jl.

The proposal program is run with the current trace as first argument, `q.model(X, q.args...)`,
where X is given as `AddressedStaticTrace` (i.e. values are read with X[addr] as for universal models).
It has to sample exactly the latent addresses of the model and store them according to the `addresses_to_ix` of the model.
An independent proposal simply ignores the current trace argument.

The chain is initialised with a sample from the prior.
Returns traces (like all MCMC algorithms).
"""
function metropolis_hastings(model::StaticModel, args::Tuple, observations::AbstractObservations, q::StaticGuide, n_samples::Int)
    addresses_to_ix = q.sampler.addresses_to_ix
    model_addresses = Set(get_addresses(model, args, observations))
    if Set(keys(addresses_to_ix)) != model_addresses
        error("addresses_to_ix of proposal do not match the latent addresses of the model $model_addresses.")
    end

    # initialise with prior sample
    X_current = sample_static_prior_trace(model, args, observations, addresses_to_ix)
    log_p_current, retval_current = score_static_trace(model, args, observations, addresses_to_ix, X_current)

    # static proposal: check addresses once
    check_proposal_addresses(model, args, observations, q, (AddressedStaticTrace(X_current, addresses_to_ix), q.args...))

    traces = StaticTraces(addresses_to_ix, n_samples)
    n_accepted = 0
    @progress for i in 1:n_samples
        # X' ~ q(⋅|X)
        forward = StaticGuide(q.sampler, q.model, (AddressedStaticTrace(X_current, addresses_to_ix), q.args...), q.observations)
        X_proposed, log_q_forward = rand_and_logpdf(forward)
        X_proposed = copy(X_proposed) # buffer of guide sampler

        # log p(X',Y)
        log_p_proposed, retval_proposed = score_static_trace(model, args, observations, addresses_to_ix, X_proposed)

        # log q(X|X')
        backward = StaticGuide(q.sampler, q.model, (AddressedStaticTrace(X_proposed, addresses_to_ix), q.args...), q.observations)
        log_q_backward = Distributions.logpdf(backward, X_current)

        log_α = log_p_proposed + log_q_backward - log_p_current - log_q_forward
        if log(rand()) < log_α
            n_accepted += 1
            X_current = X_proposed
            retval_current = retval_proposed
            log_p_current = log_p_proposed
        end

        traces.data[:,i] = X_current
        traces.retvals[i] = retval_current
    end
    @info "MH" n_accepted/n_samples

    return traces
end

"""
Metropolis Hastings with the program `proposal(X, proposal_args...)` as proposal, see above.
"""
function metropolis_hastings(model::StaticModel, args::Tuple, observations::AbstractObservations,
    proposal::StaticModel, proposal_args::Tuple, n_samples::Int)
    addresses_to_ix = get_address_to_ix(model, args, observations)
    # the parameters of the proposal are collected by running it with a prior trace as current trace
    X = AddressedStaticTrace(sample_static_prior_trace(model, args, observations, addresses_to_ix), addresses_to_ix)
    q = make_guide(proposal, (X, proposal_args...), addresses_to_ix, observations)
    q = StaticGuide(q.sampler, q.model, proposal_args, q.observations) # current trace is passed in each iteration
    return metropolis_hastings(model, args, observations, q, n_samples)
end

export metropolis_hastings


"""
Metropolis Hastings with a probabilistic program as proposal.

The proposal program is run with the current trace as first argument, `q.model(X, q.args...)`,
and has to sample a complete trace X' ~ q(X'|X), i.e. values for all latent addresses that the model visits
given X' (otherwise an error is thrown). Values that should be copied can be sampled from `Dirac(X[addr])`.
An independent proposal simply ignores the current trace argument.
The proposal is run with the observations of `q`.

The acceptance probability is given by

log α = log p(X',Y) + log q(X|X') - log p(X,Y) - log q(X'|X).

The backward proposal q(⋅|X') has to visit exactly the addresses of X, otherwise an error is thrown.

The chain is initialised with a sample from the prior.
Returns traces (like all MCMC algorithms).
"""
function metropolis_hastings(model::UniversalModel, args::Tuple, observations::AbstractObservations, q::UniversalGuide, n_samples::Int)
    traces = Vector{UniversalTrace}(undef, n_samples)
    retvals = Vector{Any}(undef, n_samples)

    # initialise with prior sample
    sampler = TraceSampler()
    retval_current = model(args, sampler, observations)
    trace_current = sampler.X
    log_p_current = sampler.W

    n_accepted = 0
    @progress for i in 1:n_samples
        # X' ~ q(⋅|X)
        forward = UniversalGuide(q.sampler, q.model, (trace_current, q.args...), q.observations)
        trace_proposed, log_q_forward = rand_and_logpdf(forward)

        # log p(X',Y), X' has to be complete (no missing / superfluous addresses)
        log_p_proposed, retval_proposed = strict_score_trace(model, args, observations, trace_proposed; producer="proposal")

        # log q(X|X')
        backward = UniversalGuide(q.sampler, q.model, (trace_proposed, q.args...), q.observations)
        log_q_backward = strict_logpdf(backward, trace_current)

        log_α = log_p_proposed + log_q_backward - log_p_current - log_q_forward
        if log(rand()) < log_α
            n_accepted += 1
            trace_current = trace_proposed
            retval_current = retval_proposed
            log_p_current = log_p_proposed
        end

        traces[i] = trace_current
        retvals[i] = retval_current
    end
    @info "MH" n_accepted/n_samples

    return UniversalTraces(traces, retvals)
end

"""
Metropolis Hastings with the program `proposal(X, proposal_args...)` as proposal, see above.
"""
function metropolis_hastings(model::UniversalModel, args::Tuple, observations::AbstractObservations,
    proposal::UniversalModel, proposal_args::Tuple, n_samples::Int)
    q = make_guide(proposal, proposal_args, observations)
    return metropolis_hastings(model, args, observations, q, n_samples)
end

export metropolis_hastings

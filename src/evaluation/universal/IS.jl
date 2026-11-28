
"""
Importance sampling with a probabilistic program as proposal.

The proposal program `q` (a guide, see guide.jl) is run to sample a trace X ~ q(X) and its log density log q(X).
The model scores the trace, log p(X,Y), and the importance weight is w = p(X,Y) / q(X).
The posterior can be approximated with ∑ w̃_i δ_{X_i}, where w̃_i = w_i / ∑ w_i are the normalised weights,
and the evidence is estimated with p(Y) ≈ 1/N ∑ w_i.

The proposal has to sample exactly the latent addresses that the model visits for the proposed trace,
otherwise an error is thrown (the weight would be undefined).
The proposal is run with the observations of `q`, which allows the model itself to be used as proposal
(observed addresses are then not sampled and do not contribute to log q).

Likelihood weighting is the special case where the proposal is the model (prior) itself:
q(X) = p(X) ⇒ w = p(X,Y) / p(X) = p(Y|X).
Since the guide sampler draws the same random numbers as `likelihood_weighting`,
both methods return identical traces (and equal weights) for the same random seed.

Returns traces, normalised log weights log w̃_i and the log evidence estimate log(1/N ∑ w_i)
(same as `likelihood_weighting`).
"""
function importance_sampling(model::UniversalModel, args::Tuple, observations::AbstractObservations, q::UniversalGuide, n_samples::Int)
    traces = Vector{UniversalTrace}(undef, n_samples)
    retvals = Vector{Any}(undef, n_samples)
    logw = Vector{Float64}(undef, n_samples)
    @progress for i in 1:n_samples
        X, log_q = rand_and_logpdf(q) # fresh trace for each sample
        log_p, retval = strict_score_trace(model, args, observations, X; producer="proposal")
        traces[i] = X
        retvals[i] = retval
        logw[i] = log_p - log_q
    end
    return UniversalTraces(traces, retvals), normalise_with_log_evidence(logw)...
end

"""
Importance sampling with the program `proposal(proposal_args...)` as proposal, see above.
The proposal program is run with `observations`, e.g.
`importance_sampling(model, args, observations, model, args, n_samples)` is likelihood weighting.
"""
function importance_sampling(model::UniversalModel, args::Tuple, observations::AbstractObservations,
    proposal::UniversalModel, proposal_args::Tuple, n_samples::Int)
    q = make_guide(proposal, proposal_args, observations)
    return importance_sampling(model, args, observations, q, n_samples)
end

export importance_sampling

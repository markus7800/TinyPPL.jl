# Probabilistic programs as proposals for importance sampling and Metropolis-Hastings (static models).
#
# importance_sampling(model, args, observations, proposal, proposal_args, n_samples) samples X ~ q(X) by running
# the proposal program and weights it with w = p(X,Y) / q(X).
# metropolis_hastings(model, args, observations, proposal, proposal_args, n_samples) runs the proposal program
# with the current trace as first argument, proposal(X, proposal_args...), to sample X' ~ q(X'|X), and accepts with
#   min(1, p(X',Y) q(X|X') / (p(X,Y) q(X'|X))).
# The proposal has to sample exactly the latent addresses of the model. Proposals are guides (see vi.jl),
# so they may have parameters and a guide fitted with VI can be used as proposal.
#
# Bayesian linear regression has a known posterior and evidence (see common/linear_regression.jl).
# Proposal programs for a universal model whose addresses change: universal/proposal_programs.jl.
#
# Run: julia --project=examples examples/static/proposal_programs.jl

using TinyPPL.Distributions
using TinyPPL.Evaluation
import Random
import LinearAlgebra: diag
include("../common/linear_regression.jl")

@ppl static function linear_regression(xs)
    intercept ~ Normal(0., prior_σ)
    slope ~ Normal(0., prior_σ)
    for i in eachindex(xs)
        {:y => i} ~ Normal(intercept + slope * xs[i], σ)
    end
    return (intercept, slope)
end

args = (xs,)
observations = Observations((:y => i) => y for (i, y) in enumerate(ys))
N = 100_000

# effective sample size of normalised log weights
ess(logw) = 1 / sum(exp.(2 .* logw))
print_evidence(method, log_Z, logw) = println(rpad(method, 30), "log Z = ", _fmt(log_Z), "   ESS = ", round(Int, ess(logw)), " / ", length(logw))

print_posterior("exact", posterior_μ, posterior_std)
println(rpad("exact", 30), "log Z = ", _fmt(log_evidence))
println()


# ===== Likelihood weighting is importance sampling with the model as proposal =====
# If the proposal is the model itself, q(X) = p(X) and the weights are w = p(X,Y) / p(X) = p(Y|X).
# The proposal program is run with the observations, so observed addresses are not sampled.
# Both methods draw the same random numbers, so for the same seed they return the same traces and weights.
Random.seed!(0)
traces_lw, logw_lw, log_Z_lw = likelihood_weighting(linear_regression, args, observations, N)
Random.seed!(0)
traces_is, logw_is, log_Z_is = importance_sampling(linear_regression, args, observations, linear_regression, args, N)
println("model as proposal: same traces as LW: ", traces_is.data == traces_lw.data,
    ", same weights: ", logw_is ≈ logw_lw, ", same evidence: ", log_Z_is ≈ log_Z_lw)
print_posterior("likelihood weighting", traces_lw, exp.(logw_lw))
print_evidence("likelihood weighting", log_Z_lw, logw_lw)
print_posterior("IS, model as proposal", traces_is, exp.(logw_is))
print_evidence("IS, model as proposal", log_Z_is, logw_is)
println()


# ===== A hand-written proposal program =====
# The proposal is centred at the least-squares fit and uses its covariance σ² (ΦᵀΦ)⁻¹, widened by `scale`
# (it ignores the prior, so it is not the exact posterior).
# It is a program: the intercept is sampled conditionally on the sampled slope,
# which captures the strong negative correlation of intercept and slope.
const ls_β = Phi \ ys # (intercept, slope)
const ls_Σ = σ^2 * inv(Phi'Phi)

@ppl static function least_squares_proposal(scale)
    slope ~ Normal(ls_β[2], scale * sqrt(ls_Σ[2, 2]))
    # Gaussian conditional intercept | slope
    intercept_mean = ls_β[1] + ls_Σ[1, 2] / ls_Σ[2, 2] * (slope - ls_β[2])
    intercept_var = ls_Σ[1, 1] - ls_Σ[1, 2]^2 / ls_Σ[2, 2]
    intercept ~ Normal(intercept_mean, scale * sqrt(intercept_var))
end

Random.seed!(0)
traces, logw, log_Z = importance_sampling(linear_regression, args, observations, least_squares_proposal, (1.5,), N)
print_posterior("IS, least-squares proposal", traces, exp.(logw))
print_evidence("IS, least-squares proposal", log_Z, logw)
println()


# ===== A guide fitted with variational inference as proposal =====
# Guides and proposals are the same kind of program, so the guide fitted by ADVI (`vi.Q`) can be used directly.
# But minimising KL(q || p) gives a guide that is narrower than the posterior, and the mean-field guide cannot
# represent the correlation. Its tails are too light for importance sampling: the ESS is low and the
# standard deviations are underestimated. Good IS proposals are wider than the posterior (like the one above).
@ppl static function guide()
    mu_intercept = param("mu_intercept")
    sigma_intercept = param("sigma_intercept", constraint=Positive())
    mu_slope = param("mu_slope")
    sigma_slope = param("sigma_slope", constraint=Positive())

    intercept ~ Normal(mu_intercept, sigma_intercept)
    slope ~ Normal(mu_slope, sigma_slope)
end

Random.seed!(0)
vi = advi(linear_regression, args, observations, 10_000, 10, 0.01, guide, (), MonteCarloELBO())
Random.seed!(0)
traces, logw, log_Z = importance_sampling(linear_regression, args, observations, vi.Q, N)
print_posterior("IS, ADVI guide", traces, exp.(logw))
print_evidence("IS, ADVI guide", log_Z, logw)
println()


# ===== Metropolis-Hastings with proposal programs =====
# The proposal program gets the current trace `tr` as first argument and reads values with tr[addr].

# Random walk on each variable independently. Because of the correlation, the steps have to be small.
@ppl static function random_walk_proposal(tr, step)
    intercept ~ Normal(tr[:intercept], step)
    slope ~ Normal(tr[:slope], step)
end

Random.seed!(0)
traces = metropolis_hastings(linear_regression, args, observations, random_walk_proposal, (0.5,), N)
print_posterior("MH, random walk", traces)

# Random walk along the ridge of the posterior: if the slope changes by Δ, the intercept moves by -mean(xs) Δ,
# such that the fitted value at the centre of the data, intercept + slope * mean(xs), stays roughly the same.
@ppl static function ridge_proposal(tr, step)
    slope ~ Normal(tr[:slope], step)
    intercept ~ Normal(tr[:intercept] - (slope - tr[:slope]) * sum(xs) / length(xs), step / 2)
end

Random.seed!(0)
traces = metropolis_hastings(linear_regression, args, observations, ridge_proposal, (1.,), N)
print_posterior("MH, ridge random walk", traces)

# An independent proposal simply ignores the current trace.
# Here we reuse the least-squares proposal program as submodel.
@ppl static function independent_proposal(tr, scale)
    @subppl least_squares_proposal(scale)
end

Random.seed!(0)
traces = metropolis_hastings(linear_regression, args, observations, independent_proposal, (1.5,), N)
print_posterior("MH, independent proposal", traces)

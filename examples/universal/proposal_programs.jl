# Probabilistic programs as proposals for importance sampling and Metropolis-Hastings (universal models).
#
# importance_sampling(model, args, observations, proposal, proposal_args, n_samples) samples X ~ q(X) by running
# the proposal program and weights it with w = p(X,Y) / q(X).
# metropolis_hastings(model, args, observations, proposal, proposal_args, n_samples) runs the proposal program
# with the current trace as first argument, proposal(X, proposal_args...), to sample X' ~ q(X'|X), and accepts with
#   min(1, p(X',Y) q(X|X') / (p(X,Y) q(X'|X))).
#
# For universal models the set of addresses depends on the values, so the proposal has to follow the control flow
# of the model: it has to sample exactly the addresses that the model visits for the proposed trace
# (otherwise an error is thrown). Values that should stay the same can be "sampled" from Dirac(tr[addr]).
#
# Proposal programs for a static model, and a guide fitted with VI as proposal: static/proposal_programs.jl.
#
# Run: julia --project=examples examples/universal/proposal_programs.jl

using TinyPPL.Distributions
using TinyPPL.Evaluation
import Random
import Distributions: pdf

# The observation y is explained either by a Normal variable x or by a positive Gamma variable z.
# The model has the addresses (b, x) or (b, z).
@ppl function model()
    b ~ Bernoulli(0.3)
    if b == 1
        v = x ~ Normal(0., 1.)
    else
        v = z ~ Gamma(2., 1.)
    end
    {:y} ~ Normal(v, σ_y)
    return b
end
const σ_y = 0.5
const y = 2.5
observations = Observations(:y => y)

# ===== Exact posterior =====
# For b = 1 the evidence is Gaussian, for b = 0 we integrate over z numerically.
const dz = 1e-4
const zs = dz/2:dz:30.
const lik_z = [pdf(Gamma(2., 1.), z) * pdf(Normal(z, σ_y), y) for z in zs]
const p_b1 = 0.3 * pdf(Normal(0., sqrt(1 + σ_y^2)), y)
const p_b0 = 0.7 * sum(lik_z) * dz
const exact_P_b1 = p_b1 / (p_b1 + p_b0)
const exact_E_x = y / (1 + σ_y^2)                  # E[x | b = 1, y]
const exact_E_z = sum(zs .* lik_z) / sum(lik_z)     # E[z | b = 0, y]
const exact_log_Z = log(p_b1 + p_b0)

_fmt(x) = lpad(string(round(x, digits=3)), 6)
# weighted posterior summary, W = nothing for MCMC samples
function print_posterior(method, traces, W=nothing)
    W = isnothing(W) ? fill(1 / length(traces), length(traces)) : W
    b = traces[:b]
    P_b1 = sum(W[b .== 1])
    E_x = sum(W[b .== 1] .* traces[:x][b .== 1]) / P_b1
    E_z = sum(W[b .== 0] .* traces[:z][b .== 0]) / (1 - P_b1)
    println(rpad(method, 32), "P(b=1) = ", _fmt(P_b1), "   E[x|b=1] = ", _fmt(E_x), "   E[z|b=0] = ", _fmt(E_z))
end
ess(logw) = 1 / sum(exp.(2 .* logw))
print_evidence(method, log_Z, logw) = println(rpad(method, 32), "log Z = ", _fmt(log_Z), "   ESS = ", round(Int, ess(logw)), " / ", length(logw))

println(rpad("exact", 32), "P(b=1) = ", _fmt(exact_P_b1), "   E[x|b=1] = ", _fmt(exact_E_x), "   E[z|b=0] = ", _fmt(exact_E_z))
println(rpad("exact", 32), "log Z = ", _fmt(exact_log_Z))
println()

N = 100_000


# ===== Likelihood weighting is importance sampling with the model as proposal =====
# q(X) = p(X) ⇒ w = p(X,Y) / p(X) = p(Y|X). The proposal program is run with the observations,
# so y is not sampled. Both draw the same random numbers: same seed, same traces and weights.
Random.seed!(0)
traces_lw, logw_lw, log_Z_lw = likelihood_weighting(model, (), observations, N)
Random.seed!(0)
traces_is, logw_is, log_Z_is = importance_sampling(model, (), observations, model, (), N)
println("model as proposal: same traces as LW: ", traces_is.data == traces_lw.data,
    ", same weights: ", logw_is ≈ logw_lw, ", same evidence: ", log_Z_is ≈ log_Z_lw)
print_posterior("likelihood weighting", traces_lw, exp.(logw_lw))
print_evidence("likelihood weighting", log_Z_lw, logw_lw)
print_posterior("IS, model as proposal", traces_is, exp.(logw_is))
print_evidence("IS, model as proposal", log_Z_is, logw_is)
println()


# ===== A data-informed proposal program =====
# The proposal mirrors the control flow of the model and proposes values close to the observation.
# The Gamma branch explains y = 2.5 better, so it is proposed more often (b = 1 with probability p_b1).
@ppl function data_proposal(y, p_b1)
    b ~ Bernoulli(p_b1)
    if b == 1
        x ~ Normal(y, 1.)
    else
        z ~ LogNormal(log(y), 0.3)
    end
end

Random.seed!(0)
traces, logw, log_Z = importance_sampling(model, (), observations, data_proposal, (y, 0.1), N)
print_posterior("IS, data-informed proposal", traces, exp.(logw))
print_evidence("IS, data-informed proposal", log_Z, logw)
println()


# ===== Trans-dimensional Metropolis-Hastings =====
# The proposal gets the current trace `tr`. It proposes b afresh. If b stays the same, the existing variable
# makes a random walk step (on log scale for z), otherwise the new variable is sampled close to the observation.
# The reverse move is scored by running the proposal with the proposed trace, so the acceptance probability
# accounts for both directions.
@ppl function switch_proposal(tr::UniversalTrace, y)
    b ~ Bernoulli(0.5)
    if b == 1
        x ~ haskey(tr, :x) ? Normal(tr[:x], 0.5) : Normal(y, 1.)
    else
        z ~ haskey(tr, :z) ? LogNormal(log(tr[:z]), 0.3) : LogNormal(log(y), 0.5)
    end
end

Random.seed!(0)
traces = metropolis_hastings(model, (), observations, switch_proposal, (y,), N)
print_posterior("MH, switch proposal", traces)

# For comparison: single-site MH with proposals from the prior (b is only switched if the
# variable of the other branch, sampled from the prior, explains y).
Random.seed!(0)
traces = lmh(model, (), observations, N)
print_posterior("LMH", traces)

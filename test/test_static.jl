module StaticEvaluationTests
# Evaluation-based inference for static models (src/evaluation/static).

using Test, Random, Statistics
using TinyPPL.Distributions
using TinyPPL.Evaluation
import TinyPPL.Evaluation as E
import Tracker, ForwardDiff, ReverseDiff
import ..References as R
using ..TestUtils

# ---------------------------------------------------------------------- models
# see references.jl for the mathematical definitions

@ppl static function normal_normal()
    μ ~ Normal(0., R.NN_PRIOR_SD)
    for i in 1:3
        {:y => i} ~ Normal(μ, 1.)
    end
    return μ
end
const nn_obs = Observations((:y => i) => R.NN_YS[i] for i in 1:3)

# normal_normal with a latent variable after the last observation
@ppl static function normal_normal_trailing()
    μ ~ Normal(0., R.NN_PRIOR_SD)
    for i in 1:3
        {:y => i} ~ Normal(μ, 1.)
    end
    z ~ Normal(μ, 1.)
    return z
end

@ppl static function gamma_scale()
    s ~ Gamma(2., 1.)
    for i in 1:3
        {:y => i} ~ Normal(0., s)
    end
    return s
end
const gs_obs = Observations((:y => i) => R.GS_YS[i] for i in 1:3)

@ppl static function beta_bernoulli()
    p ~ Beta(2., 2.)
    for i in 1:5
        {:y => i} ~ Bernoulli(p)
    end
    return p
end
const bb_obs = Observations((:y => i) => R.BB_YS[i] for i in 1:5)

@ppl static function discrete_network()
    z ~ Categorical([0.5, 0.3, 0.2])
    b ~ Bernoulli(R.dn_pb(z))
    {:o1} ~ Bernoulli(R.dn_po1(b))
    {:o2} ~ Bernoulli(R.dn_po2(z))
    return z
end
const dn_obs = Observations(:o1 => 1., :o2 => 0.)

@ppl static function mixed()
    z ~ Bernoulli(0.3)
    x ~ Normal(R.mx_mean(z), 1.)
    {:y} ~ Normal(x, 0.5)
    return x
end
const mx_obs = Observations(:y => R.MX_Y)

@ppl static function linear_regression(xs)
    slope ~ Normal(0., 10.)
    intercept ~ Normal(0., 10.)
    for i in eachindex(xs)
        {:y => i} ~ Normal(intercept + slope * xs[i], 1.)
    end
    return (slope, intercept)
end
const lr_obs = Observations((:y => i) => R.LR_YS[i] for i in eachindex(R.LR_YS))
const lr_args = (R.LR_XS,)

lr_means(traces) = [mean(traces[:slope]), mean(traces[:intercept])]

# -------------------------------------------------------------- deterministic

@testset "logjoint" begin
    lj = E.make_logjoint(gamma_scale, (), gs_obs)
    addresses_to_ix = E.get_address_to_ix(gamma_scale, (), gs_obs)
    @test addresses_to_ix == Dict(:s => 1)
    s = 1.7
    ref = logpdf(Gamma(2., 1.), s) + sum(logpdf(Normal(0., s), y) for y in R.GS_YS)
    @test lj([s]) ≈ ref

    ulj = E.make_unconstrained_logjoint(gamma_scale, (), gs_obs)
    @test ulj([log(s)]) ≈ ref + log(s)

    X = [s]
    E.transform_to_unconstrained!(X, gamma_scale, (), gs_obs, addresses_to_ix)
    @test X ≈ [log(s)]
    _, retval = E.transform_to_constrained!(X, gamma_scale, (), gs_obs, addresses_to_ix)
    @test X ≈ [s]
    @test retval ≈ s
end

# ---------------------------------------------------------- likelihood weighting

@testset "observations as plain Dict" begin # A2
    obs = Dict((:y => i) => R.NN_YS[i] for i in 1:3) # Dict{Pair{Symbol,Int},Float64}
    Random.seed!(0)
    _, _, log_Z = likelihood_weighting(normal_normal, (), obs, 50_000)
    @test log_Z ≈ R.NN_LOG_EVIDENCE atol = 0.02
    _, _, log_Z = smc(normal_normal, (), obs, 1_000)
    @test log_Z ≈ R.NN_LOG_EVIDENCE atol = 0.05
    lj = E.make_logjoint(normal_normal, (), obs)
    lj_ref = E.make_logjoint(normal_normal, (), nn_obs)
    @test lj([0.5]) ≈ lj_ref([0.5])
    @test hmc(normal_normal, (), obs, 10, 5, 0.1) isa StaticTraces
end

@testset "likelihood_weighting" begin
    N = 50_000
    @testset "normal_normal" begin
        Random.seed!(0)
        traces, lw, log_Z = likelihood_weighting(normal_normal, (), nn_obs, N)
        @test sum(exp, lw) ≈ 1 # normalised log weights (A1)
        @test wmean(traces[:μ], lw) ≈ R.NN_POST_MEAN atol = 0.03
        @test wstd(traces[:μ], lw) ≈ R.NN_POST_SD atol = 0.03
        @test log_Z ≈ R.NN_LOG_EVIDENCE atol = 0.02
    end
    @testset "gamma_scale" begin
        Random.seed!(0)
        traces, lw, log_Z = likelihood_weighting(gamma_scale, (), gs_obs, N)
        @test wmean(traces[:s], lw) ≈ R.GS_POST_MEAN atol = 0.05
        @test log_Z ≈ R.GS_LOG_EVIDENCE atol = 0.02
    end
    @testset "beta_bernoulli" begin
        Random.seed!(0)
        traces, lw, log_Z = likelihood_weighting(beta_bernoulli, (), bb_obs, N)
        @test wmean(traces[:p], lw) ≈ R.BB_POST_MEAN atol = 0.01
        @test log_Z ≈ R.BB_LOG_EVIDENCE atol = 0.02
    end
    @testset "discrete_network" begin
        Random.seed!(0)
        traces, lw, log_Z = likelihood_weighting(discrete_network, (), dn_obs, N)
        @test [wprob(traces[:z], lw, k) for k in 1:3] ≈ R.DN_POST_Z atol = 0.01
        @test log_Z ≈ R.DN_LOG_EVIDENCE atol = 0.02
    end
    @testset "mixed" begin
        Random.seed!(0)
        traces, lw, log_Z = likelihood_weighting(mixed, (), mx_obs, N)
        @test wprob(traces[:z], lw, 1) ≈ R.MX_POST_Z1 atol = 0.01
        @test wmean(traces[:x], lw) ≈ R.MX_POST_MEAN_X atol = 0.03
        @test log_Z ≈ R.MX_LOG_EVIDENCE atol = 0.02
    end
    @testset "linear_regression with address subset" begin
        Random.seed!(0)
        traces, lw, log_Z = likelihood_weighting(linear_regression, lr_args, lr_obs, 200_000; addresses=Address[:slope])
        @test size(traces.data, 1) == 1
        @test wmean(traces[:slope], lw) ≈ R.LR_POST_MEAN[1] atol = 0.1
        @test log_Z ≈ R.LR_LOG_EVIDENCE atol = 0.2
    end
end

# ---------------------------------------------------------------------- HMC

@testset "trace indexing with ranges and masks" begin
    Random.seed!(0)
    traces, _, _ = likelihood_weighting(normal_normal, (), nn_obs, 100)
    test_trace_indexing(traces, :μ)
end

@testset "hmc" begin
    @testset "normal_normal" begin
        Random.seed!(0)
        traces = hmc(normal_normal, (), nn_obs, 3_000, 10, 0.1)
        @test mean(burn(traces[:μ])) ≈ R.NN_POST_MEAN atol = 0.05
        @test std(burn(traces[:μ])) ≈ R.NN_POST_SD atol = 0.05
    end
    @testset "gamma_scale constrained" begin # C4
        Random.seed!(0)
        traces = hmc(gamma_scale, (), gs_obs, 3_000, 10, 0.05; x_initial=[1.0])
        @test all(traces[:s] .> 0)
        @test mean(burn(traces[:s])) ≈ R.GS_POST_MEAN atol = 0.1
        @test retvals(traces) == traces[:s]
    end
    @testset "gamma_scale constrained default initialisation" begin # C4
        Random.seed!(0)
        traces = hmc(gamma_scale, (), gs_obs, 3_000, 10, 0.05)
        @test mean(burn(traces[:s])) ≈ R.GS_POST_MEAN atol = 0.1
    end
    @testset "gamma_scale unconstrained" begin
        Random.seed!(0)
        x_initial = [1.0]
        traces = hmc(gamma_scale, (), gs_obs, 3_000, 10, 0.1; unconstrained=true, x_initial=x_initial)
        @test x_initial == [1.0] # A6
        @test mean(burn(traces[:s])) ≈ R.GS_POST_MEAN atol = 0.1
    end
    @testset "linear_regression" begin
        Random.seed!(0)
        traces = hmc(linear_regression, lr_args, lr_obs, 3_000, 10, 0.05)
        @test lr_means(subset(traces, 301:3000)) ≈ R.LR_POST_MEAN atol = 0.1
    end
end

# ---------------------------------------------------------------- variational

@testset "advi_meanfield" begin
    @testset "normal_normal" begin
        Random.seed!(0)
        traces = sample_posterior(advi_meanfield(normal_normal, (), nn_obs, 10_000, 10, 0.01), 10_000)
        @test mean(traces[:μ]) ≈ R.NN_POST_MEAN atol = 0.05
        @test std(traces[:μ]) ≈ R.NN_POST_SD atol = 0.05
    end
    @testset "gamma_scale" begin
        Random.seed!(0)
        traces = sample_posterior(advi_meanfield(gamma_scale, (), gs_obs, 10_000, 10, 0.01), 10_000)
        @test all(traces[:s] .> 0)
        @test mean(traces[:s]) ≈ R.GS_POST_MEAN atol = 0.2
    end
    @testset "linear_regression" begin
        Random.seed!(0)
        traces = sample_posterior(advi_meanfield(linear_regression, lr_args, lr_obs, 10_000, 10, 0.01), 10_000)
        @test lr_means(traces) ≈ R.LR_POST_MEAN atol = 0.1
    end
end

@testset "advi_fullrank" begin
    @testset "linear_regression" begin
        Random.seed!(0)
        traces = sample_posterior(advi_fullrank(linear_regression, lr_args, lr_obs, 10_000, 10, 0.01), 10_000)
        @test lr_means(traces) ≈ R.LR_POST_MEAN atol = 0.1
        @test [std(traces[:slope]), std(traces[:intercept])] ≈ R.LR_POST_SD atol = 0.1
    end
end

# guides (B14)
@ppl static function normal_normal_guide()
    m = param("m")
    s = param("s", constraint=Positive())
    μ ~ Normal(m, s)
end
# guide that stores a parameter directly as value (ReverseDiff: element of tracked array with origin)
@ppl static function dirac_guide()
    m = param("m")
    s = param("s", constraint=Positive())
    a ~ Dirac(m)
    b ~ Normal(m, s)
end
# guide for unconstrained gamma_scale (values of s are unconstrained)
@ppl static function gamma_scale_guide()
    m = param("m")
    s = param("s", constraint=Positive())
    s ~ Normal(m, s)
end

@testset "guides" begin # B14
    q = E.make_guide(normal_normal_guide, (), Dict{Any,Int}(:μ => 1))
    phi = [0.3, -0.2]
    function f(p)
        Random.seed!(1)
        x, lp = E.rand_and_logpdf(E.update_params(q, p))
        return x[1]^2 + lp
    end
    @testset "rand_and_logpdf gradients agree for all AD backends" begin
        g = Tracker.data(Tracker.gradient(f, phi)[1])
        @test ForwardDiff.gradient(f, phi) ≈ g
        @test ReverseDiff.gradient(f, phi) ≈ g
        # reparametrised sample μ = m + exp(ω) ε, so d/dm (μ^2 + logpdf) = 2μ
        Random.seed!(1); μ = E.rand(E.update_params(q, phi))[1]
        @test g[1] ≈ 2μ
    end
    @testset "concrete value types" begin
        rcfg = ReverseDiff.GradientConfig(phi); ReverseDiff.track!(rcfg.input, phi)
        for p in (phi, Tracker.param(phi), ForwardDiff.GradientConfig(nothing, phi).duals, rcfg.input)
            sampler = E.update_params(q, p).sampler
            @test isconcretetype(eltype(sampler.X)) && isconcretetype(typeof(sampler.W))
        end
    end
    @testset "parameter stored as value" begin
        q_dirac = E.make_guide(dirac_guide, (), Dict{Any,Int}(:a => 1, :b => 2))
        function f_dirac(p)
            Random.seed!(1)
            x = rand(E.update_params(q_dirac, p))
            return 3 * x[1] + x[2]^2
        end
        g = Tracker.data(Tracker.gradient(f_dirac, phi)[1])
        @test ForwardDiff.gradient(f_dirac, phi) ≈ g
        @test ReverseDiff.gradient(f_dirac, phi) ≈ g
        Random.seed!(1); b = rand(E.update_params(q_dirac, phi))[2]
        @test g[1] ≈ 3 + 2b # a = m, b = m + exp(ω) ε
    end
    @testset "logpdf" begin
        q_phi = E.update_params(q, phi)
        X = [0.7]
        @test logpdf(q_phi, X) ≈ logpdf(Normal(0.3, exp(-0.2)), 0.7)
        @test logpdf(q_phi, view([0.1, 0.7], 2:2)) ≈ logpdf(Normal(0.3, exp(-0.2)), 0.7)
        @test eltype(rand(q_phi, 5)) == Float64
    end
    for backend in (:tracker, :forwarddiff, :reversediff)
        @testset "advi normal_normal $backend" begin
            Random.seed!(0)
            res = advi(normal_normal, (), nn_obs, 2_000, 10, 0.05, normal_normal_guide, (), MonteCarloELBO(); ad_backend=backend)
            p = E.get_constrained_parameters(res.Q)
            @test p["m"] ≈ R.NN_POST_MEAN atol = 0.05
            @test p["s"] ≈ R.NN_POST_SD atol = 0.05
            traces = sample_posterior(res, 10_000)
            @test mean(traces[:μ]) ≈ R.NN_POST_MEAN atol = 0.05
        end
    end
    @testset "advi gamma_scale unconstrained" begin
        Random.seed!(0)
        res = advi(gamma_scale, (), gs_obs, 5_000, 10, 0.05, gamma_scale_guide, (), MonteCarloELBO(); unconstrained=true)
        traces = sample_posterior(res, 10_000)
        @test all(traces[:s] .> 0)
        @test mean(traces[:s]) ≈ R.GS_POST_MEAN atol = 0.2
    end
end

@testset "advi with estimator" begin
    for estimator in (MonteCarloELBO(), RelativeEntropyELBO(), PathDerivativeELBO())
        @testset "normal_normal $(typeof(estimator))" begin
            Random.seed!(0)
            res = advi(normal_normal, (), nn_obs, 10_000, 10, 0.01, MeanFieldGaussian(1), estimator)
            traces = sample_posterior(res, 10_000)
            @test mean(traces[:μ]) ≈ R.NN_POST_MEAN atol = 0.05
        end
        @testset "gamma_scale unconstrained $(typeof(estimator))" begin # B5
            Random.seed!(0)
            res = advi(gamma_scale, (), gs_obs, 10_000, 10, 0.01, MeanFieldGaussian(1), estimator; unconstrained=true)
            traces = sample_posterior(res, 10_000)
            @test all(traces[:s] .> 0)
            @test mean(traces[:s]) ≈ R.GS_POST_MEAN atol = 0.2
        end
    end
    @testset "forwarddiff backend" begin
        Random.seed!(0)
        res = advi(linear_regression, lr_args, lr_obs, 10_000, 10, 0.01, MeanFieldGaussian(2), RelativeEntropyELBO(); ad_backend=:forwarddiff)
        @test lr_means(sample_posterior(res, 10_000)) ≈ R.LR_POST_MEAN atol = 0.1
    end
end

@testset "bbvi" begin
    @testset "normal_normal" begin
        Random.seed!(0)
        traces = sample_posterior(bbvi(normal_normal, (), nn_obs, 10_000, 10, 0.01), 10_000)
        @test mean(traces[:μ]) ≈ R.NN_POST_MEAN atol = 0.1
    end
    @testset "gamma_scale" begin
        Random.seed!(0)
        traces = sample_posterior(bbvi(gamma_scale, (), gs_obs, 10_000, 10, 0.01), 10_000)
        @test mean(traces[:s]) ≈ R.GS_POST_MEAN atol = 0.2
    end
end

# ---------------------------------------------------------------------- SMC

@testset "smc" begin
    N = 5_000
    # Tolerances are ≈ 3 sd of the estimates across seeds, so the tests do not depend on the random stream
    # (which changes with Julia / Distributions versions). N_large where N = 5_000 gives only ≈ 1.5 sd.
    N_large = 20_000
    @testset "normal_normal" begin # C3
        Random.seed!(0)
        traces, lw, log_marginal_lik = smc(normal_normal, (), nn_obs, N)
        @test sum(exp, lw) ≈ 1 # normalised log weights (A1)
        @test wmean(traces[:μ], lw) ≈ R.NN_POST_MEAN atol = 0.05
        @test log_marginal_lik ≈ R.NN_LOG_EVIDENCE atol = 0.05
    end
    @testset "discrete_network" begin # C3
        Random.seed!(0)
        traces, lw, log_marginal_lik = smc(discrete_network, (), dn_obs, N_large)
        @test [wprob(traces[:z], lw, k) for k in 1:3] ≈ R.DN_POST_Z atol = 0.02 # sd ≈ 0.005
        @test log_marginal_lik ≈ R.DN_LOG_EVIDENCE atol = 0.05
    end
    @testset "mixed" begin # C3
        Random.seed!(0)
        traces, lw, log_marginal_lik = smc(mixed, (), mx_obs, N_large)
        @test wprob(traces[:z], lw, 1) ≈ R.MX_POST_Z1 atol = 0.03 # sd ≈ 0.009
        @test log_marginal_lik ≈ R.MX_LOG_EVIDENCE atol = 0.05
    end
    @testset "latent after last observation with proposal" begin # C3
        Random.seed!(0)
        traces, lw, log_marginal_lik = smc(normal_normal_trailing, (), nn_obs, N_large;
            addr2proposal=Addr2Proposal(:z => StaticProposal(Normal(2., 2.))))
        @test log_marginal_lik ≈ R.NN_LOG_EVIDENCE atol = 0.05 # sd ≈ 0.012
        @test wmean(traces[:z], lw) ≈ R.NN_POST_MEAN atol = 0.05
        @test wstd(traces[:z], lw) ≈ sqrt(R.NN_POST_SD^2 + 1) atol = 0.05
    end
    @testset "evidence of many observations does not underflow" begin # C3
        Random.seed!(0)
        traces, lw, log_marginal_lik = smc(normal_normal, (), Observations((:y => i) => 100. for i in 1:3), 1_000)
        @test isfinite(log_marginal_lik)
    end
end

@testset "conditional_smc" begin # T2
    addresses_to_ix = E.get_address_to_ix(normal_normal_trailing, (), nn_obs)
    X_ref = zeros(2)
    X_ref[addresses_to_ix[:μ]], X_ref[addresses_to_ix[:z]] = 0.3, -0.7
    @testset "reference particle is retained" begin
        Random.seed!(0)
        traces, lw, log_Z = conditional_smc(normal_normal_trailing, (), nn_obs, 10, X_ref)
        @test traces[:, 1] == X_ref
        @test traces.retvals[1] == -0.7 # return value of the reference particle
        @test sum(exp, lw) ≈ 1 && isfinite(log_Z)
    end
    # conditional SMC leaves the posterior invariant: if X_ref ~ p(X|Y), then a particle picked by weight ~ p(X|Y)
    @testset "posterior invariance ancestral_sampling=$ancestral_sampling" for ancestral_sampling in (false, true)
        Random.seed!(0)
        n = 2_000
        μs, zs = zeros(n), zeros(n)
        for j in 1:n
            μ = rand(Normal(R.NN_POST_MEAN, R.NN_POST_SD))
            X_ref[addresses_to_ix[:μ]], X_ref[addresses_to_ix[:z]] = μ, rand(Normal(μ, 1.))
            traces, lw, _ = conditional_smc(normal_normal_trailing, (), nn_obs, 5, X_ref; ancestral_sampling=ancestral_sampling)
            k = rand(Categorical(exp.(lw)))
            μs[j], zs[j] = traces[:μ, k], traces[:z, k]
        end
        @test mean(μs) ≈ R.NN_POST_MEAN atol = 0.05
        @test std(μs) ≈ R.NN_POST_SD atol = 0.05
        @test mean(zs) ≈ R.NN_POST_MEAN atol = 0.08
        @test std(zs) ≈ sqrt(R.NN_POST_SD^2 + 1) atol = 0.08
    end
end

@testset "particle MCMC" begin
    @testset "particle_gibbs normal_normal" begin
        Random.seed!(0)
        traces = particle_gibbs(normal_normal, (), nn_obs, 10, 1_000)
        @test mean(burn(traces[:μ])) ≈ R.NN_POST_MEAN atol = 0.05
        @test std(burn(traces[:μ])) ≈ R.NN_POST_SD atol = 0.05
    end
    @testset "particle_gibbs discrete_network" begin
        Random.seed!(0)
        traces = particle_gibbs(discrete_network, (), dn_obs, 10, 1_000)
        @test frequencies(burn(traces[:z]), 1:3) ≈ R.DN_POST_Z atol = 0.05
    end
    @testset "pgas linear_regression" begin
        Random.seed!(0)
        traces = particle_gibbs(linear_regression, lr_args, lr_obs, 10, 1_000; ancestral_sampling=true)
        # chain mixes slowly (posterior sd of intercept ≈ 1), with 20k samples PG/PGAS/PIMH are within 0.1.
        # Across seeds the estimates have sd ≈ 0.1 (slope) and ≈ 0.35 (intercept), tolerances are ≈ 3 sd.
        # (More particles barely help: 30 particles give sd ≈ 0.26 for the intercept at 3x the cost.)
        slope, intercept = lr_means(subset(traces, 101:1000))
        @test slope ≈ R.LR_POST_MEAN[1] atol = 0.3
        @test intercept ≈ R.LR_POST_MEAN[2] atol = 1.0
    end
    @testset "particle_IMH normal_normal" begin # C3
        Random.seed!(0)
        traces = particle_IMH(normal_normal, (), nn_obs, 10, 1_000)
        @test mean(burn(traces[:μ])) ≈ R.NN_POST_MEAN atol = 0.05
        @test std(burn(traces[:μ])) ≈ R.NN_POST_SD atol = 0.05
    end
end


# ------------------------------------------- importance sampling / MH with proposal programs

@ppl static function nn_is_proposal()
    μ ~ Normal(1., 1.)
end
@ppl static function nn_rw_proposal(tr::AddressedStaticTrace)
    μ ~ Normal(tr[:μ], 0.5)
end
# independent proposal: ignores current trace
@ppl static function nn_prior_proposal(tr::AddressedStaticTrace)
    μ ~ Normal(0., R.NN_PRIOR_SD)
end
@ppl static function nn_missing_proposal(tr::AddressedStaticTrace)
    ν ~ Normal(0., 1.)
end
@ppl static function nn_superfluous_proposal(tr::AddressedStaticTrace)
    μ ~ Normal(tr[:μ], 0.5)
    ν ~ Normal(0., 1.)
end
@ppl static function lr_rw_proposal(tr::AddressedStaticTrace)
    slope ~ Normal(tr[:slope], 0.2)
    intercept ~ Normal(tr[:intercept], 0.5)
end
@ppl static function lr_is_proposal()
    slope ~ Normal(R.LR_POST_MEAN[1], 2 * R.LR_POST_SD[1])
    intercept ~ Normal(R.LR_POST_MEAN[2], 2 * R.LR_POST_SD[2])
end

@testset "importance_sampling" begin
    @testset "model as proposal is likelihood weighting: $name" for (name, model, args, obs) in [
        ("normal_normal", normal_normal, (), nn_obs), ("discrete_network", discrete_network, (), dn_obs),
        ("mixed", mixed, (), mx_obs), ("linear_regression", linear_regression, lr_args, lr_obs)]
        Random.seed!(0)
        traces_lw, logw_lw, log_Z_lw = likelihood_weighting(model, args, obs, 1_000)
        Random.seed!(0)
        traces_is, logw_is, log_Z_is = importance_sampling(model, args, obs, model, args, 1_000)
        @test traces_is.addresses_to_ix == traces_lw.addresses_to_ix
        @test traces_is.data == traces_lw.data
        @test retvals(traces_is) == retvals(traces_lw)
        @test logw_is ≈ logw_lw
        @test log_Z_is ≈ log_Z_lw
    end
    @testset "proposal program normal_normal" begin
        Random.seed!(0)
        traces, logw, log_Z = importance_sampling(normal_normal, (), nn_obs, nn_is_proposal, (), 50_000)
        @test sum(exp, logw) ≈ 1
        @test wmean(traces[:μ], logw) ≈ R.NN_POST_MEAN atol = 0.02
        @test wstd(traces[:μ], logw) ≈ R.NN_POST_SD atol = 0.02
        @test log_Z ≈ R.NN_LOG_EVIDENCE atol = 0.01
    end
    @testset "proposal program linear_regression" begin
        Random.seed!(0)
        traces, logw, log_Z = importance_sampling(linear_regression, lr_args, lr_obs, lr_is_proposal, (), 50_000)
        @test [wmean(traces[:slope], logw), wmean(traces[:intercept], logw)] ≈ R.LR_POST_MEAN atol = 0.05
        @test log_Z ≈ R.LR_LOG_EVIDENCE atol = 0.02
    end
    @testset "guide with parameters as proposal" begin
        q = E.make_guide(normal_normal_guide, (), E.get_address_to_ix(normal_normal, (), nn_obs))
        q = E.update_params(q, [1., log(0.8)])
        Random.seed!(0)
        traces, logw, log_Z = importance_sampling(normal_normal, (), nn_obs, q, 50_000)
        @test wmean(traces[:μ], logw) ≈ R.NN_POST_MEAN atol = 0.02
        @test log_Z ≈ R.NN_LOG_EVIDENCE atol = 0.01
    end
    @testset "proposal with missing or superfluous addresses" begin
        tr = AddressedStaticTrace([0.], E.Addr2Ix(:μ => 1))
        @test_throws ErrorException importance_sampling(normal_normal, (), nn_obs, nn_missing_proposal, (tr,), 10)
        @test_throws ErrorException importance_sampling(normal_normal, (), nn_obs, nn_superfluous_proposal, (tr,), 10)
    end
end

@testset "AddressedStaticTrace" begin
    X = [0.5, 2.]
    tr = AddressedStaticTrace(X, E.Addr2Ix(:a => 2, :b => 1))
    @test tr[:a] == 2. && tr[:b] == 0.5
    @test haskey(tr, :a) && !haskey(tr, :c)
    @test Set(keys(tr)) == Set([:a, :b]) && length(tr) == 2
    X[2] = 3.
    @test tr[:a] == 3. # no copy
end

@testset "metropolis_hastings" begin
    @testset "random walk proposal normal_normal" begin
        Random.seed!(0)
        traces = metropolis_hastings(normal_normal, (), nn_obs, nn_rw_proposal, (), 50_000)
        @test traces isa StaticTraces && retvals(traces) == traces[:μ]
        @test mean(burn(traces[:μ])) ≈ R.NN_POST_MEAN atol = 0.05
        @test std(burn(traces[:μ])) ≈ R.NN_POST_SD atol = 0.05
    end
    @testset "independent prior proposal normal_normal" begin
        Random.seed!(0)
        traces = metropolis_hastings(normal_normal, (), nn_obs, nn_prior_proposal, (), 50_000)
        @test mean(burn(traces[:μ])) ≈ R.NN_POST_MEAN atol = 0.05
        @test std(burn(traces[:μ])) ≈ R.NN_POST_SD atol = 0.05
    end
    @testset "random walk proposal linear_regression" begin
        Random.seed!(0)
        traces = metropolis_hastings(linear_regression, lr_args, lr_obs, lr_rw_proposal, (), 50_000)
        @test lr_means(subset(traces, 5_001:50_000)) ≈ R.LR_POST_MEAN atol = 0.1
    end
    @testset "proposal with missing or superfluous addresses" begin
        Random.seed!(0)
        @test_throws ErrorException metropolis_hastings(normal_normal, (), nn_obs, nn_missing_proposal, (), 10)
        @test_throws ErrorException metropolis_hastings(normal_normal, (), nn_obs, nn_superfluous_proposal, (), 10)
    end
end

end # module StaticEvaluationTests

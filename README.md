# Reproduction of four NPMLE LFDR figures

This package reconstructs the computational procedure for the four figures
supplied on December 21, 2026. It contains a single Python script, the two
historical firm-level input tables, archived numeric/PNG references, and
newly computed outputs and verification logs. It is not the original
interactive Python execution history. The computations do not depend on
the reference results except to print numerical verification differences.

## Run

Use Python 3.12 (tested) and install the dependencies:

```sh
python -m pip install -r requirements.txt
python reproduce_lfdr.py
```

By default, all four plots and associated CSVs are written to `reproduced/`.
Run just the real-data figures or just the simulations:

```sh
python reproduce_lfdr.py --mode figure1
python reproduce_lfdr.py --mode simulation --reps 1000
python reproduce_lfdr.py --mode simulation --reps 20 --out smoke_test
```

The 20-rep run is a smoke test, not a substitute for the paper figures.
The default simulation uses 1000 observations per replication, 1000 replications,
and single-threaded BLAS. Existing output files are overwritten if you rerun
into the same folder.

## Figure 1a/1b: observed Kline firm data

Inputs: `inputs/figure1_firms.csv`. This is the historical 108-firm table's
Y, sigma and standardized z, extracted at full precision from the saved
August 7 numerical results. z is checked against Y/sigma.

Model: z=Y/sigma | mu ~ N(mu,1), mu=theta/sigma ~ G on [0,infinity).
Fit a fixed grid of 401 points from 0 to max(z) by maximizing the mixture
likelihood, using an active-set SLSQP routine. This replaces the unavailable
original optimizer implementation but reproduces the fitted law and scores
numerically. The exact original REBayes R script was not successfully run; this
is a Python fixed-grid NPMLE, not a call to REBayes.

Use posterior mean of mu and posterior point-mass probability at zero.
For each one-sided p=1-Phi(z) > 0.5 (21 firms), simulate 1000 standard
normal null observations, holding the original fitted G fixed. The same
synthetic sample is used for both statistics. Seed: 20260807, NumPy
default_rng. Fit the weighted natural cubic spline classifier (five equally
spaced internal knots, endpoints at combined score range), with observed
weight 1 and synthetic weight 1/(1000*(1-0.5)). Use the odds C/(1-C);
numerically guard C to [1e-10,1-1e-10]. The sparse extreme PM point can vary
in log-odds but has negligible absolute lfdr.

Figure 1a has the y=x reference; Figure 1b marks the 23rd largest posterior
mean (firm 42) and shows a horizontal dotted line at its estimated lfdr.
The PNG layout is recreated, not pixel-identical.

## Conditional prior and capped simulation

Inputs: `inputs/kline_108_firm_Y_sigma.csv`. This is the later historical
firm-level table, with slightly different numeric rounding than the August 7
table; both are retained for fidelity.

The actual prior in the archived simulation is not a spline-dependent
Gaussian mean. Instead, let
`x = sigma / mean(sigma)` and

    pi0(sigma) = logistic(A*x^2 + B*x + C)
    theta | sigma ~ pi0(sigma)*pointmass(0)
                  + (1-pi0(sigma))*N(mu,tau^2).

Only the null probability depends on sigma; the Gaussian alternative has
constant mean and SD, and can be negative. Estimate using marginal likelihood
Y | sigma ~ mixture of N(0,sigma^2) and N(mu,sigma^2+tau^2).
Ridge penalty is half the penalty times A^2+B^2+C^2. Select by 5-fold
held-out negative log likelihood (seed 20260830; ten penalties 0.02 through
20). The fitted Gamma for sigma is reported, but **not used** to generate
these two figures. The simulation independently samples sigma with replacement
from the 108 firm sigmas and then samples theta conditional on that sigma.
The selected penalty is 0.02. Fitted coefficients:

    mean(sigma) = 0.016555720881563502
    A = -7.797870754860481
    B = -1.8304796602103395
    C = 7.612663113005515
    mu = 0.027034418325293613
    tau = 0.013225290007565147

Generate Y=theta+sigma*Z. Seed 30303, NumPy default_rng, draw in order:
sigma, null indicator, alternative Gaussian for all observations, observation
noise, and synthetic null noise. One continuous RNG stream across replicates.
Working EB model: nonnegative common prior over raw theta (81-point grid,
0 to max(max Y, 0.03), EM with maximum 300 iterations and relative log
likelihood stopping tolerance 2e-6). This differs from the standardized
prior used in Figure 1. It is also intentionally misspecified relative to
the conditional DGP. Efron's statistic is the posterior mass at zero;
PM statistic is posterior mean of theta divided by sigma.

Use lambda=0.5, ten synthetic null scores per p>0.5 case and the original
fitted prior within each replication, without refitting. Fit weighted
logistic classifier in a cubic truncated-power spline basis with three
equally spaced interior knots. Cap all scores at max(synthetic null scores)
both when training and when predicting. This is more restrictive than simply
removing knots beyond the synthetic maximum; estimated C is constant there.
Replicate-level estimated lfdr values are not capped to 1. The plot axis
stops at 1.05, as in the historical images.

The green curve called "True lfdr" in the archived plots is an **oracle
approximation**: compute the Bayesian null probability under the known
conditional DGP at each individual (Y,sigma); regress those probabilities
on the working EB score using cubic splines (small ridge); clip resulting
predictions to [0,1]. This approximates the conditional null probability
given the statistic; it is not an analytical score-density ratio.
Both curves are evaluated only between the observed minimum and maximum
score within each replication. Grid: 121 points from 0 to 7 (PM) or 0 to 0.95
(Efron). Aggregate means, medians and 5%/95% quantiles across available
replicates; plot where at least 200 of 1000 curves are available.
Blue ribbon = estimated 5%–95%; orange ribbon = oracle 5%–95%.
The original capped Efron image did not have a y=x reference, so it is not
added here. The cap is a numerical stabilization, not a proof of calibration.

## Verification and provenance

The archived original numerical tables and images are retained under
`reference/`. They are used only for reference comparisons, never as
simulation outcomes or as fitted parameters for the recomputation. The
earlier combined archive's October reconstruction contained the simulation
seed and core routines. The Figure 1 mathematics was reconstructed using
the original run summary and grid, with the seed verified against both
score curves. The simulation fit and RNG were separately verified against
the original saved replication 17 (the pathological uncapped PM replication).
The code refits the conditional model with CV, not hard-coded fitted
coefficients. See the verification logs for the comparisons.

Python package versions tested are recorded in requirements.txt. Different
SciPy optimizers, BLAS builds, and plotting libraries can change low-order
digits and image rendering. No claim is made of bitwise identical PNGs.

Full verification: both real-data figures were recomputed (maximum estimated
lfdr absolute error < 1e-8). All 1000 simulation replications were rerun,
including the CV fit. The aggregation tables match archived estimates to
about 2.3e-16 maximum absolute error, oracle curves/ribbons to about 1.3e-13,
and contributing replication counts match exactly. Minor plot formatting
differences are intentional reconstruction choices.

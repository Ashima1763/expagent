# Decision Log

Short records of design decisions: what was decided, why, and what it costs.

---

### D-001: Parametric simulator, not agent-based (Day 1)
**Decision:** The marketplace simulator generates sessions from parametric distributions (Poisson demand, Bernoulli conversion, lognormal fares), with treatment effects and pathologies layered on top.
**Why:** Every scenario needs an *exact, known* ground truth to evaluate the agents against. Parametric generation makes that true by construction and runs fast enough to generate hundreds of scenarios.
**Trade-off:** Less realistic dynamics than an agent-based model. Rider–driver spillover is modelled directly instead of emerging on its own.

### D-002: Statistics are implemented in-house on numpy/scipy (Day 1)
**Decision:** Every statistical method (tests, power, CUPED, sequential testing) is a small, typed, unit-tested function built on `numpy`/`scipy`.
**Why:** The LLM decides *which* analysis to run, and deterministic code does the maths. Owning the implementations keeps them auditable and testable against known results, and avoids a heavy dependency.

### D-003: SQLite as the default warehouse (Day 1)
**Decision:** The Data agent queries SQLite, from the Python standard library. DuckDB can be added later as an optional backend behind the same interface.
**Why:** It needs no extra installation, runs anywhere CI runs, and the SQL stays standard enough to move to a real warehouse.

### D-004: Framework-agnostic orchestrator; LangGraph as an optional adapter (Day 1)
**Decision:** The core agent graph is a small typed state machine written in-house. A LangGraph adapter is added as an optional extra (Day 16).
**Why:** The core logic can be tested deterministically without installing a framework, and LangGraph is still supported for people who use it.

### D-005: A provider-agnostic LLM interface with a scripted test double (Day 1)
**Decision:** Agents call an `LLMClient` protocol. Anthropic and OpenAI adapters are optional, and `ScriptedLLM` returns deterministic responses for tests and offline runs.
**Why:** CI never needs API keys, tests are reproducible, and models can be swapped for cost and latency comparisons.

### D-006: Frequentist first, Bayesian later (Day 1)
**Decision:** v0.1 ships frequentist methods (fixed-horizon and group-sequential). A Bayesian A/B module is a stretch goal after v0.1.
**Why:** Frequentist methods are what most marketplace experimentation platforms use in practice, and they keep evaluation against ground truth straightforward.

### D-007: `ride_completed` follows the funnel (Day 2)
**Decision:** `ride_completed` is a per-session rate (request × completion). If a scenario gives it no effect of its own, it inherits the `ride_requested` lift, because the completion rate is unchanged. If it is configured, the simulator backs out the lift on P(complete | request) as `(1 + L_completed) / (1 + L_requested) - 1`. `ExperimentScenario.true_lift` and `ground_truth()` follow the same rule.
**Why:** Treating an unconfigured metric as "zero lift" would force the completion rate to drop whenever requests rise, which isn't what anyone means by "the referral reward lifts requests by 4%".
**Trade-off:** Ground truth for `ride_completed` is no longer just a lookup in `effects`, so it must always be read through `true_lift`.

### D-008: Assignment mechanics and session-level driver matching (Day 2)
**Decision:** Rider and driver units are assigned by independent Bernoulli draws, and city-day clusters by complete randomization (exactly `round(share × K)` treated, at least one per arm). Each session is matched to a random driver from the rider's city when it starts, and under driver randomization that driver's arm is the session's arm.
**Why:** Bernoulli assignment behaves like production hash-based bucketing, so an SRM check has a clean Binomial null. With only tens of city-day clusters, a Bernoulli draw could leave one arm almost empty, which is why switchback designs balance clusters. Matching at session start gives every session (even ones without a request) a driver to attribute it to.
**Trade-off:** Matching ignores supply constraints, so there is no natural interference yet; spillover is injected explicitly on Day 3 (consistent with D-001).

### D-009: Independent random streams per simulation stage (Day 2)
**Decision:** Population, assignment, sessions and outcomes draw from separate generators spawned from one `SeedSequence(scenario.seed)`.
**Why:** Changing the outcome model (for example adding a lift or, later, a pathology) leaves who was assigned where unchanged, so comparisons between scenarios are paired and differences come from the effect, not from reshuffled randomness.

### D-010: SRM is injected as random, one-way misrouting (Day 3)
**Decision:** The correct assignment is drawn first. Then the bug moves units from one arm into the other (never back) until the expected treatment share equals `actual_treatment_share`. Moved units are picked at random: independently per unit for rider and driver designs, and an exact count for city-day designs.
**Why:** One-way moves keep an SRM scenario paired with its clean twin, so tests can attribute every difference to the bug. Random selection means the simulator doesn't bake in a particular bias, and the ground truth stays exact. The point of an SRM scenario is that the analyst should *stop trusting the pipeline* (the expected decision is `iterate`), not that a specific bias can be corrected.
**Trade-off:** Real SRM often comes from selective loss (for example, a crash that drops some treated users from the logs), which does bias the estimate. Selective misrouting can be added later as an option on `SRMConfig` if the benchmark needs it.

### D-011: Spillover scales with exposure; the ground truth is the global effect (Day 3)
**Decision:** A control session's outcomes are scaled by `1 − c·τ·lift`, where `τ` is the treated share of sessions in its city-day, and treated sessions are unaffected. The configured lift stays the ground truth: the effect of shipping the treatment to everyone.
**Why:** Tying interference to the treated share of the shared supply pool makes it behave like real marketplace spillover. A rider-randomized test (τ ≈ ½) overstates the effect by a predictable amount, `(1 + L)/(1 − cL/2) − 1`, which tests check against. A switchback design removes it by construction, which is exactly the design advice the Planner and Critic should give.
**Trade-off:** Spillover follows the treatment lift's sign and decays with novelty, but treated units don't compete with each other, so there is no saturation when the whole market is treated. That is simpler than a supply model, but consistent with D-001.

### D-012: Novelty runs on calendar days; seasonality only moves demand (Day 3)
**Decision:** The novelty factor depends on days since the experiment started (every unit is exposed from day 0), and it multiplies every configured lift. Seasonality multiplies the session rate only, by a weekly cosine with mean 1, and day 0 is always a Monday.
**Why:** Calendar-day novelty is what an analyst sees in a daily-lift plot, and it is the pattern the Critic checks for. Keeping seasonality out of conversion rates means it changes volume and day-level variance but not the true lift, so a full-week read is unbiased while a partial-week read or an early peek is not representative.
**Trade-off:** There is no per-rider "days since first exposure" clock. A rider whose first session comes late in the test sees an already-decayed effect, so the daily-lift curve decays more cleanly than it would in production.

### D-013: Analyse at the randomization unit; ratio metrics use the delta method (Day 4)
**Decision:** Every test treats one randomization unit as one observation. Per-session metrics (requests or completed rides per session, fare per completed ride) are rolled up to unit-level numerator and denominator totals and analysed as a ratio of means with a delta-method standard error, `Var(R) ≈ (s_Y² − 2R·s_XY + R²·s_X²) / (n·X̄²)`, which reduces to `s²/n` when every denominator is 1 (Deng, Knoblich and Lu, 2018).
**Why:** Sessions from the same rider are correlated, so treating them as independent understates the variance. In the clustered A/A simulation in the tests, a naive session-level z-test rejects in 16% of 1,000 runs at alpha = 0.05, while the delta-method test rejects in 5%. The same roll-up also handles switchback designs, where the unit is the city-day.
**Trade-off:** It's a first-order approximation that needs a reasonable number of units. For a switchback with a few dozen city-days the normal approximation is rough; small-cluster corrections are left for later if the benchmark shows they matter.

### D-014: Relative-lift intervals on the log scale; pooled SE for the proportion test only (Day 4)
**Decision:** Every result reports the relative lift `t/c − 1` with a delta-method interval built for `log(t/c)` (`Var ≈ se_t²/t² + se_c²/c²`) and mapped back. It is reported only when both estimates are positive. The two-proportion test uses the pooled SE for the z-statistic and the unpooled SE for the interval.
**Why:** On the log scale the interval stays above −100% and is asymmetric like the sampling distribution of a ratio. The linear delta method was noticeably worse at low base rates: for 100/1,000 vs 130/1,000 it gave (−1.9%, +61.9%) for a result with p = 0.035, while the log-scale interval excludes 0. Pooled-for-test and unpooled-for-interval is the textbook pairing, and the pooled z matches Pearson's chi-square exactly.
**Trade-off:** The relative interval and the p-value come from different approximations, so they can disagree for results right at the threshold, and the same is true of the proportion test's interval. The p-value decides significance; this is documented on `TestResult`.

### D-015: Missing values are rejected, not dropped (Day 4)
**Decision:** The stats functions raise on NaN or infinite inputs instead of silently dropping them. `unit_totals` is the one place that treats NaN as 0, because a NaN fare there means "no completed ride", which adds nothing to the numerator.
**Why:** Which rows are missing is an analysis decision (fares only exist for completed rides, so "mean fare" means per completed ride). Making the caller decide keeps that choice visible to the Critic instead of hiding it inside a helper.

### D-016: Power matched to the test that will run; sizes in randomization units (Day 5)
**Decision:** Power for means is the exact power of the two-sample t-test under normal data with a common SD (noncentral t), and power for proportions is the normal approximation for the pooled two-proportion z-test (pooled variance under the null, unpooled under the alternative, no continuity correction). Sample sizes are the smallest integers per arm that reach the target power, counted in randomization units. The MDE is a positive magnitude: an increase unless the alternative is "less". Ratio metrics are planned as means using the delta-method per-unit SD from pre-period data.
**Why:** The planned test should be the test the Analyst actually runs, so the calculator and the analysis agree on what "80% power" means. These are the textbook forms (Cohen's tables, G*Power, Fleiss), so they can be checked against published values, and simulation confirms the planned power is achieved. Counting units, not sessions, follows D-013.
**Trade-off:** The mean calculation assumes equal SDs in both arms; with very unequal variances and splits the Welch test's power differs slightly. For proportions, a two-sided MDE is reported for an increase, which needs more units than a decrease for baselines under 50%, so it errs on the conservative side there.

### D-017: SRM is a chi-square test on unit counts with a p < 0.001 threshold (Day 5)
**Decision:** The SRM check is Pearson's chi-square goodness-of-fit test on the number of randomization units per arm against the planned split, flagged when p < 0.001. The assignment-table version raises on duplicate units or unknown variant labels instead of dropping them.
**Why:** 0.001 is the usual industry threshold (Fabijan et al., 2019). The check runs on every experiment, so a strict threshold keeps false alarms rare, while real SRMs from broken pipelines tend to have tiny p-values (the example SRM scenario gives about 5e-32). Session counts are correlated within units and would raise false alarms. An unknown label is itself a pipeline problem the Critic should see.
**Trade-off:** At p < 0.001 small imbalances in small tests go unflagged (a 50.5/49.5 split is noise at 10,000 units but clear at 1,000,000). That is the right behaviour for a statistical check, but it means the check can't replace looking at how the assignment pipeline works.

### D-018: A/A validation reports an exact binomial test and p-value uniformity (Day 5)
**Decision:** `simulate_aa` takes any replicate function (a random generator in, a `TestResult` or p-value out), so the same harness validates every test, including ones added later. Results report the false-positive rate with an exact Clopper–Pearson interval, an exact binomial test against alpha (the `is_calibrated` verdict) and a Kolmogorov–Smirnov test of p-value uniformity. `rerandomization_aa` re-splits a fixed set of units with an exact treatment count.
**Why:** A rate alone hides how many simulations it came from; the interval and the binomial test make "4.0% in 1,000 runs" comparable with "5.8% in 1,000 runs". The uniformity test checks the whole p-value distribution, not just the tail at alpha. Re-splitting real pre-period units is how an A/A test is usually run on a warehouse, and an exact count avoids near-empty arms.
**Trade-off:** The KS test is only informative for continuous test statistics; with discrete outcomes and few units, p-values are lumpy and can fail it without the test being wrong, so `is_calibrated` uses only the binomial test.

### D-019: CUPED uses a pooled θ and Welch's test on the adjusted values (Day 6)
**Decision:** θ is estimated as `Cov(Y, X) / Var(X)` over both arms pooled, every unit is adjusted with the same θ and the pooled covariate mean, and the adjusted values go through the existing Welch test. The result keeps the unadjusted test alongside the adjusted one and reports the variance reduction. Units with no pre-period activity get a covariate of 0.
**Why:** This is the original CUPED estimator (Deng, Xu, Kohavi and Walker, 2013). Pooling keeps θ independent of the treatment label, and reusing Welch keeps one code path for intervals, one-sided tests and relative lifts. Reporting both tests lets the Critic see what the adjustment did, and a variance reduction far from ρ² is a warning sign. A rider with no pre-period sessions really had zero rides, so 0 is their true value, not an imputation.
**Trade-off:** Estimating θ from the same data adds an `O(1/n)` bias and ignores one degree of freedom; the simulations show neither matters at these sizes. Pooled θ is slightly less efficient than the within-arm (ANCOVA) slope when the treatment changes the slope, so `theta` can be supplied. Ratio metrics aren't covered yet.

### D-020: The pre-period comes from the same population on its own random stream (Day 6)
**Decision:** `simulate_pre_period` reuses the scenario's riders and drivers and runs the same outcome model with every treatment factor at 1, over days −n to −1. Its city-day shocks, sessions and outcomes come from a sixth child of the scenario's seed, and the shared model code was factored out of `simulate()` without changing the order of its random draws.
**Why:** CUPED only works because users are persistent (heavy riders stay heavy), and in the simulator that persistence is rider activity and request propensity. Reusing the population gives a realistic correlation (about 0.56 for completed rides per rider over 14 days) rather than one picked by hand. A separate stream means the experiment's data, and every result from earlier days, is unchanged.
**Trade-off:** Rider traits are frozen across the two periods, with no churn, new riders or drift, so the correlation is a little optimistic for a real marketplace. City-day designs have no pre-period, since their units are defined by the experiment's own days.

### D-021: Lan–DeMets alpha spending, alpha / 2 per side, efficacy boundaries only (Day 7)
**Decision:** Group-sequential boundaries come from a Lan–DeMets spending function (O'Brien–Fleming type by default, Pocock type as an option), computed by recursive numerical integration rather than Monte Carlo. Two-sided designs are symmetric and spend alpha / 2 on each side, so their boundaries equal those of a one-sided design at alpha / 2. There are no futility boundaries. Looks are described by information fractions, and the monitor accepts t statistics by mapping them to the z value with the same tail probability.
**Why:** Spending functions don't need the number or timing of looks fixed in advance, which matters for experiments that are checked whenever a PM asks: the boundary at a look depends only on the looks so far. O'Brien–Fleming is the default because it almost never stops on early, noisy data (the first of 5 looks needs z ≥ 4.88) and its final boundary stays close to 1.96, so a test that runs to the end loses almost no power (inflation factor 1.025 for 5 looks, against 1.21 for Pocock). Alpha / 2 per side is the convention in gsDesign, rpact and the published tables, so results can be compared with them. Numerical integration is deterministic and reproduces the textbook tables to three decimals, which a simulation-based boundary couldn't.
**Trade-off:** Without futility boundaries a clearly losing test runs to the end unless someone stops it, which wastes traffic but never inflates the error rate. The information fraction is the caller's estimate (units or variance observed over planned); if the final sample overshoots the plan the last boundary is slightly conservative.

### D-022: Holm is the default FWER correction; Benjamini–Hochberg for exploratory families (Day 7)
**Decision:** `adjust_p_values` offers Bonferroni, Holm and Benjamini–Hochberg, defaults to Holm, and reports adjusted p-values with rejection at `p_adj ≤ alpha`. The intended use is Holm for decision metrics and guardrails, and BH for exploratory scans such as segment cuts.
**Why:** Holm gives the same family-wise guarantee as Bonferroni under any dependence and is never less powerful, so there's no reason to default to Bonferroni. BH controls the false discovery rate for independent or positively correlated tests (metrics from one experiment usually are), and in the simulations it had 65% power against Holm's 50%. Adjusted p-values let one table answer the question at any level, and the inclusive `≤` matches the textbook rules (`p ≤ alpha / m`, `p_(i) ≤ i·alpha / m`).
**Trade-off:** BH's guarantee doesn't formally cover negatively correlated tests (Benjamini–Yekutieli would), and a family has to be defined before looking at the results for any correction to mean anything; the Critic will check that the family was declared in the plan.

### D-023: The warehouse holds only observable data, keyed by experiment (Day 8)
**Decision:** `Warehouse.load` writes what a real experimentation warehouse would hold: the registered design (hypothesis, unit, planned split, primary and guardrail metrics, length), riders and drivers with their city, the assignment log and session events, plus optional pre-period sessions. The configured effects, injected pathologies, expected decision, scenario description, seed and latent traits (rider activity and request propensity, driver speed) stay in Python. Every table carries `experiment_id`, so one database holds many experiments, and each load is one transaction.
**Why:** The benchmark measures whether the agents *find* SRM, novelty and spillover. If the answer sat in a table, an agent could read it instead of detecting it, and the evaluation would measure nothing. Keying by experiment lets the Day 14 benchmark run 50 scenarios against one file, and an all-or-nothing load means a failed load can't leave a half-written experiment for an agent to analyse.
**Trade-off:** The scenario description, which sometimes hints at the answer, is not available to agents even where a real PM's brief would explain the change. Ground truth for scoring has to be joined back from the scenario objects, outside SQL.

### D-024: A metric is a ratio of two session sums per unit; names match the simulator (Day 8)
**Decision:** Every catalog metric is `SUM(numerator) / SUM(denominator)` over a unit's sessions, where both are session columns and the denominator may be the session count. Definitions are validated against the schema's metric columns, record the direction of improvement, owner and tags, and guardrails must state a maximum tolerated relative degradation. The four simulator metrics keep their names in the catalog (`ride_requested`, `ride_completed`, `fare`, `wait_time`), next to `completion_rate` and `revenue_per_session`. SQL is generated only from validated fields, and the analysis query returns per-arm sufficient statistics (n, sums, sums of squares and cross-products) rather than one row per unit.
**Why:** One shape covers every metric a ride-hailing test usually reads (per-session rates, per-ride averages, revenue per session) and maps straight onto the delta-method test that D-013 already validated, so a metric can't be defined in a way the toolkit can't analyse. Matching names means a scenario's `primary_metric` is a catalog key with no mapping table. Generating SQL from enumerated columns makes injection through a metric definition impossible. Sufficient statistics keep the data that leaves the database to two rows per metric, within the SQL tool's row limit, and agree with the pandas path to about 1e-14 relative.
**Trade-off:** Metrics that aren't sums over sessions (percentiles such as p90 wait time, distinct counts, unit-level retention) can't be expressed yet. Computing variances from raw sums loses a few digits to cancellation; the tests bound that at 1e-8 relative on fare-sized totals, which is far below sampling error.

### D-025: Layered guardrails on agent-written SQL (Day 8)
**Decision:** The SQL tool opens its own connection and stacks three independent safety layers: a static check (one statement, starting with SELECT or WITH, a length cap, no write or admin keywords outside comments and strings), a read-only connection (`mode=ro` for files and `PRAGMA query_only` always), and a SQLite authorizer that allows only reads, SELECT, recursive CTEs and functions other than `load_extension`. Results stop at a row limit and say they were truncated, a progress handler interrupts queries past a wall-clock timeout, and `query_frame` refuses a truncated result. Errors are typed (`UnsafeQueryError`, `QueryTimeoutError`, `QueryError`) with messages an agent can act on.
**Why:** The SQL comes from an LLM, so no single check can be trusted to anticipate every trick. The static check gives a clear message, the authorizer is enforced by SQLite itself when each statement is compiled, and read-only mode holds even if both of those are switched off (the tests bypass or switch off the other layers to show each one blocking writes by itself). Silently truncated data would bias any statistic computed from it, which is worse than an error.
**Trade-off:** The keyword check can reject a legitimate query that uses a forbidden word as a bare identifier (a column called `update`); quoting the identifier fixes it. The timeout is checked every 10,000 virtual-machine instructions, so it can overshoot slightly, and it can't stop a single very slow step inside SQLite.

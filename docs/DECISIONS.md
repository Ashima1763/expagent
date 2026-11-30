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

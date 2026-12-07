# Devlog

Newest entries first.

---

## Day 17: Release 0.1.0 (2026-12-07)

**Built**
- The README rewritten around what exists: the results table with its caveat, the architecture as built (agents, their typed outputs and the review loop), what each part contains, a quick start whose commands were run and whose printed decisions are the actual output, structure, limitations and the completed roadmap.
- Version 0.1.0 in `pyproject.toml` and `expagent.__version__`, a `CHANGELOG.md`, and a release test that the two versions and the `expagent` entry point agree.
- The design doc's status is now "implemented in v0.1.0".
- The annotated tag `v0.1.0`.

**Tests** (1 new, 1,079 total; 5 skipped where the optional SDKs, LangGraph and Streamlit aren't installed).

**Milestone 6 (interfaces and write-up) is complete, and so is the build plan.**

**Open after 0.1.0:** benchmark real models through the adapters (the design doc's last open question), a data-based spillover check for switchback or two-level designs, CUPED for ratio metrics, futility boundaries, percentile metrics in the catalog, and a Bayesian A/B module (D-006).

---

## Day 16: Interfaces (2026-12-07)

**Built**
- The orchestrator now exposes its state machine: `start(question)` returns a public `RunState`, `step(state)` runs one stage and moves to the next (with the same failure handling and transition checks), `result(state)` builds the `RunResult`, and `run` is a loop over `step`.
- `expagent.pipeline`: `load_scenario_into`, `make_models` (`offline`, `offline-thorough`, `anthropic`, `openai`; the real providers need a model name and the `llm` extra) and `run_scenario`, which simulates a scenario, optionally as an interim snapshot or in a SQLite file, and runs any pipeline on it (D-042).
- The `expagent` command (registered in `pyproject.toml`): `expagent run --scenario path.yaml [--pipeline full|no_critic|baseline] [--observed-days N] [--llm ...] [--model ...] [--memo out.md] [--trace out.jsonl] [--db file]` prints the decision memo, the stages taken and the scenario's expected decision; `expagent bench ...` runs the benchmark. Errors such as a missing file or a provider without a model exit with code 2 and a message.
- `expagent.demo` and `app/streamlit_app.py`: a Streamlit demo (the `app` extra) to build a scenario from a few controls (lift, primary metric, unit, market size, wait-time change, SRM, novelty, spillover) or pick an example, choose the pipeline and the days of data, and read the decision, the estimated against the true lift, the memo, the Critic's reviews and the trace.
- `expagent.agents.langgraph_adapter`: `build_graph(orchestrator)` and `run_with_langgraph(orchestrator, question)`, with LangGraph imported lazily (D-043).

**Tests** (18 new, 1,078 total; 5 skipped: the two SDK tests from Day 9, the two LangGraph equivalence tests and the Streamlit smoke test, because those packages aren't installed here)
- The orchestrator can be stepped one stage at a time, gives a partial result mid-run, and refuses to step a finished run.
- `make_models` for every provider, including clear errors for a missing model name and a missing SDK; `run_scenario` with the full and baseline pipelines (an SRM scenario is `iterate` and `ship` respectively), a custom question, a SQLite file and an interim read; switchbacks get no pre-period.
- CLI: `run` on the SRM example prints the memo, the stages and the expected decision, and writes the memo and a trace with every event kind; `--pipeline baseline` ships it; a provider without a model and a missing file exit with code 2; `bench` writes the tables; `--version` and the help work.
- Demo helpers: the four examples are found, custom scenarios carry every control, and the issue and trace tables match the run.
- LangGraph: building a graph without LangGraph raises an error naming the extra. The equivalence test (same stages and decision as the core orchestrator, for the full and baseline pipelines) is skipped here.

**Decisions:** D-042 (interfaces are thin layers over shared helpers, offline by default), D-043 (the LangGraph adapter drives the core state machine).

**Not verified here:** the Streamlit app and the LangGraph adapter have not been run, because neither package could be installed (no network access). Both are covered by tests that will run where the extras are installed.

**Next (Day 17):** release: the final README with results, architecture and quick start, version 0.1.0 and the `v0.1.0` tag.

---

## Day 15: Results and ablations (2026-12-07)

**Built**
- `expagent.eval.report`: `run_seeds` runs every system on the benchmark generated from each seed (one in-memory warehouse per seed, case ids prefixed with the seed), `accuracy_by_seed`, `tables_markdown`, `plot_results` (two bar charts in the reference categorical palette; matplotlib is imported only here) and `write_results` (scores CSV, tables, figures).
- `python -m expagent.eval --seeds ... --out ... [--scale] [--per-category]` runs it and prints the summary.
- `markdown_table` takes `percent_digits`, so lifts are shown to a tenth of a percent.
- Ran seeds 2026, 2027 and 2028 (150 cases, four systems, about 8 minutes) and wrote `docs/results/` (scores, tables, figures) and `docs/RESULTS.md` (D-041).

**Results** (offline policies, not a language model; details and caveats in `docs/RESULTS.md`)
- Decision accuracy: full pipeline 90%, naive analyst alone 39%, pipeline without the Critic 39%, thorough analyst alone 73%. Per seed the full pipeline scored 94%, 88% and 88%.
- The structure alone changes nothing: without the Critic, the Planner's and Data agent's findings are never acted on, so the decisions match the baseline, at 8 model calls per case instead of 3.
- The Critic fixes every SRM, novelty and spillover case, 15 of 18 early reads and 13 of 18 underpowered tests, with 0.59 revisions per case and never more than one. Beyond what the thorough single analyst achieves, it adds the interference (100% against 0%) and power (72% against 0%) checks, both of which need the Planner's design spec.
- Cost: the design-level interference rule flags all 6 clean wins on completed rides, which is the full pipeline's whole 10% false-alarm rate on clean cases (D-033).
- The remaining misses have arguable labels: early reads that crossed their O'Brien–Fleming boundary were shipped (both careful systems allow the early stop), underpowered tests that came out significant by luck were shipped with a winner's-curse warning (estimates 3.5–5.4% against a true 2%), and one driver-randomized clean win was declined by every system after a false-positive guardrail breach.
- Effects: novelty more than doubles the pooled lift (4.9% against 2.0%, 0% CI coverage) and spillover inflates it by about a third (8.1% against 6.2%, 61% coverage), while clean cases have 94–100% coverage.

**Tests** (6 new, 1,060 total, 2 skipped): seeds are merged with unique ids; accuracy by seed equals the per-case scores; the tables document has every section; results files are written; figures are written when matplotlib is installed (`importorskip`); the command line runs a 9-case benchmark end to end.

**Decisions:** D-041 (three seeds of offline policies; generated tables, hand-written reading). The design doc's question on which model to use where stays open, because no API access was available to run real models.

**Milestone 5 (evaluation harness, benchmark results and ablations) is complete.**

**Next (Day 16):** interfaces: an `expagent` CLI, a Streamlit demo as an optional extra, and an optional LangGraph adapter for the orchestrator.

---

## Day 14: Benchmark suite (2026-12-07)

**Built**
- `expagent.eval.benchmark`: `generate_benchmark(seed, counts, scale)` returns 50 `BenchmarkCase`s by default, in nine categories (D-039). Each case holds a full `ExperimentScenario` with its ground truth, the question asked, the days of data available when it is asked (early reads only), the expected decision and the problem a careful analyst should flag. `scale` shrinks every market for quick tests.
- `expagent.eval.scoring`: `score_case` turns a `RunResult` into a `CaseScore` (decision, estimate and interval of the primary relative lift, problems flagged by the Critic or the Analyst's own checks, revisions, model calls, wall-clock time, error) with `correct`, `abs_error`, `covered`, `detected` and `false_alarms` (D-040). `summarise`, `accuracy_by_category`, `detection_by_problem` and `effect_error_by_category` aggregate the scores.
- `expagent.eval.runner`: `load_cases` simulates every case into one warehouse (14-day pre-periods; early reads loaded as snapshots), `System` pairs a `PipelineConfig` with a model factory, `default_systems()` defines the ablation (the naive analyst alone, in the pipeline without a Critic, and in the full pipeline, plus the thorough analyst alone for reference), `run_benchmark` runs them and returns a `BenchmarkReport`, and `markdown_table` renders results without needing `tabulate`.

**Tests** (14 new, 1,054 total, 2 skipped)
- Generator: 50 cases with unique ids and the default counts, labels consistent with the categories and with the Critic's issue codes, deterministic for a seed and different across seeds, every category's parameters in range (clean wins on both rider and driver units, guardrail breaches raising wait time by at least 7%, SRM shares of 53–56%, 50,000-rider novelty tests, spillover and supply wins on completed rides inheriting the request lift, early reads at 3–5 days, underpowered tests under 4,000 riders), `scale` and `counts`, and validation of inconsistent cases.
- Scores: correctness, absolute error, coverage, detection and false alarms on hand-built scores, including failed runs and cases without a problem.
- Runner, on a small benchmark (one clean win, one SRM case, one early read, at a quarter of the market size, against the baseline and full systems): the early read is loaded with exactly its observed days; every run succeeds; the full pipeline detects SRM and peeking and decides correctly while the baseline misses the SRM; the summary's accuracy, recall and effect error equal the per-case scores; the tables have the expected shape; the Markdown table formats percentages and missing values.

**First full run** (to check the runner before writing up results on Day 15): loading the 50 cases takes about a minute and running four systems about another 1.5 minutes. One clean win (driver-randomized) is declined by every system because its wait-time guardrail came out significant by chance (+4.6%, p = 0.010, true lift 0): a genuine false positive that stays in the benchmark.

**Decisions:** D-039 (one category per thing worth testing, honest labels), D-040 (what is scored and how). The design doc's open question on scoring memo quality is closed for v0.1: decisions, effects and problems are scored, the prose is not.

**Next (Day 15):** run the systems on the benchmark over several seeds and write `docs/RESULTS.md`.

---

## Day 13: Reporter and orchestrator (2026-12-07)

**Built**
- `expagent.agents.reporter`: `ReporterAgent` turns the final analysis, its review, the design spec and the dataset into a `DecisionMemo`. The decision comes from `final_decision` and the numbers from the analysis; the model writes a `MemoDraft` (headline, summary, next steps), retried on bad JSON, and the Critic's fixes for blocking issues lead the next steps (D-037). `to_markdown()` renders the decision, the question, a results table (control, treatment, lift, 95% CI and p-value for the primary metric and each guardrail, with breaches marked), the design and data summaries, the issues raised in review, next steps, and how the decision was reached (review rounds, whether the review changed the Analyst's recommendation, steps the agents ran themselves).
- `expagent.agents.orchestrator`: a typed state machine (`Stage`, `TRANSITIONS`) running Planner → Data → Analyst ⇄ Critic → Reporter, recording a typed `Handoff` for every edge and every model call, tool call and hand-off in a `Trace` (D-038). `PipelineConfig.baseline()`, `no_critic()` and `full(max_revisions)` define the ablations; `AgentModels` gives each agent its own client, with `single()` and `offline()` (every agent on its policy). `RunResult` holds the spec, dataset, every analysis and critique, the memo, the decision, the hand-offs, the error if the run failed, total token usage and the trace.
- `ReporterPolicy`: a templated draft for offline runs.

**Tests** (26 new, 1,040 total, 2 skipped)
- Offline pipeline on the four examples under all three configurations (12 runs). The baseline and the no-critic pipeline ship the SRM example and decline the spillover example (because its fare guardrail breaches); the full pipeline returns `iterate` for both after one revision. The clean example ships everywhere. The novelty example (20,000 riders) ships everywhere, because the daily-lift test can't see its novelty at that size (D-029), so this is a known miss.
- A full run on the SRM example visits plan, data, analyze, critique, analyze, critique, report, done; its seven hand-offs carry a `DesignSpec`, a `Dataset`, two `Analysis` and two `Critique` objects and a `DecisionMemo` in that order; the revision note names SRM; every transition taken is in the table; usage on the result equals the trace's.
- The review cap with a scripted analyst that always ships: two analyses, decision `iterate`, and the memo says the review changed the decision.
- Failures: an unknown experiment ends in `plan → failed` with a `PlannerError` and no memo; the baseline without an experiment id fails; a model that runs out of script fails the run; a handler that returns an illegal stage raises; a config with a Critic but no Planner is rejected.
- Reporter: the spillover memo leads with the switchback fix and marks the breached fare guardrail; a model draft saying "Ship it now!" doesn't change the decision; unparseable drafts raise after the retries.
- End to end with a separate `ScriptedLLM` per agent, including an analyst whose verdict reacts to the SRM tool output: decision `iterate` with no revision, the untested metrics filled in by the agent, and every script used exactly.

**Decisions:** D-037 (the memo's decision and numbers are fixed before the model writes), D-038 (the orchestrator as an explicit state machine).

**Milestone 4 (multi-agent graph) is complete.**

**Next (Day 14):** the benchmark: about 50 generated scenarios with ground-truth decisions, and scoring for decision accuracy, effect error, CI coverage and problem-detection recall.

---

## Day 12: Critic agent (2026-12-07)

**Built**
- `expagent.agents.critic`:
  - `Issue` (code, severity, message, fix, the decision the evidence requires, whether the analysis already reaches it), `Critique` (issues blocking-first in a fixed priority order, open issues, an approve/revise verdict, feedback lines, and the Critic's own SRM, daily-lift and interim results).
  - `CriticAgent.review(spec, analysis, dataset)` runs nine checks: DATA_QUALITY (the Data agent's report), SRM (recomputed from the assignment log), PEEKING (interim reads against an O'Brien–Fleming boundary at the observed information fraction; a crossed boundary is only a warning), INTERFERENCE (shared-supply designs with a significant effect; a warning on a null), NOVELTY (the daily-lift test on the primary metric, recomputed), UNDERPOWERED (a flat result from a test too small for the MDE; a winner's-curse warning on a significant one), GUARDRAIL, UNSUPPORTED_SHIP and MULTIPLICITY (Holm over the non-guardrail metrics a ship rests on, with the non-primary p-values recomputed from the warehouse) (D-035, D-036).
  - An LLM-as-judge hook: an optional judge model sees the design, the analysis and the issues already raised, and returns extra issues as JSON; they are warnings unless marked blocking with a decision, and an unparseable judge reply becomes a warning.
  - `review_loop` (analyse, review, send the open issues back as feedback, up to `max_revisions`) returning a `ReviewResult` with every round, and `final_decision`, which keeps the Analyst's recommendation unless a blocking issue is still open, in which case the most serious one decides.

**Tests** (20 new, 1,014 total, 2 skipped)
- Every rule on real simulated data: the clean example is approved with no issues; SRM blocks the naive ship and is resolved by the thorough analysis; a 3-day snapshot is blocked for peeking (z = 3.07 against a boundary of 4.70) while a 6-day snapshot that crossed its boundary only warns; the spillover example's significant effect raises INTERFERENCE and, with a ship, GUARDRAIL; a flat rider-level test on completed rides warns about interference and blocks as underpowered; a significant result planned for a 0.5% MDE warns about the winner's curse; a novelty test (40,000 riders) is blocked for the naive analyst and approved for the thorough one; shipping a flat result is UNSUPPORTED_SHIP; a ship resting on a marginal primary (p = 0.04) plus an unrelated metric fails Holm (adjusted 0.08), while one metric of evidence or a guardrail among it doesn't count as a family; a failed data report blocks.
- Ordering and decisions: issues are blocking-first in priority order; with interference and a breached guardrail both open the decision is `iterate`, and without the interference flag it is `dont_ship`; with no critique the recommendation stands.
- Revise loop: the naive analyst is corrected in one revision on the SRM example (its second request carries the SRM feedback); the clean example needs none; a stubborn scripted analyst hits the cap after three rounds and the open SRM issue decides; with no revisions allowed, the critique still decides.
- Judge: a blocking issue with a decision blocks, its prompt includes the analysis, its usage and call are recorded in the trace; blocking without a decision, an unparseable reply, and an empty list don't block.

**Decisions:** D-035 (each blocking issue names the decision the evidence allows; priority order; retry cap), D-036 (underpowered applies to flat results; interim reads use the observed information fraction).

**Next (Day 13):** the Reporter (decision memo) and the state-machine orchestrator connecting Planner → Data → Analyst ⇄ Critic → Reporter, with an end-to-end test.

---

## Day 11: Planner and Data agents (2026-12-07)

**Built**
- `expagent.warehouse.planning`: `plan_power` sizes a catalog metric for a relative MDE from the pre-period's per-unit moments (or the control arm for switchbacks), with the units required and assigned per arm and the MDE the assigned units can detect, as a frozen `PowerPlan` with `adequately_powered` and `summary()` (D-032). `pooled_moments_sql` / `fetch_pooled_moments` give one row of unit moments without an arm split.
- `expagent.warehouse.validation`: `run_data_checks` returns a `DataReport` (units assigned and active and sessions per arm, days observed) with five named checks, each a count of offending rows: sessions under their unit's assigned arm, sessions from assigned units only, days inside the planned window, consistent outcomes (no fare or wait time without a completed ride, no completion without a request, no negative values), and data in both arms (D-034).
- The catalog tags completed rides, completion rate and wait time as `shared-supply`.
- `expagent.agents.planner`: `PlannerAgent` turns a `Question` into a `DesignSpec`: the registered design, the relative MDE (3% unless the question states one), the power plan for the primary metric, the interim flag and `through_day`, and the interference risk, which `interference_risk` decides from the unit and the primary metric's tag (D-033). The model chooses the experiment and the MDE; the plan is recomputed if the model's tool call used other settings, and a plan for a different experiment from the one the question names is refused. `DesignSpec.analysis_request()` builds the Analyst's request.
- `expagent.agents.data`: `DataAgent` runs the checks (or has them run if the model doesn't), test-runs the primary metric's per-arm moments query (with `day <= :max_day` for interim reads) and returns a `Dataset` that is `ready` only if the model agrees, every check passed and the query returned both arms.
- Tools `power_plan` and `data_checks`; policies `PlannerPolicy` (uses the question's experiment id, or matches the question against the registered hypotheses; reads an MDE from the question) and `DataPolicy`.

**Tests** (33 new, 994 total, 2 skipped)
- Planning: for three metrics, the baseline and per-unit SD equal a pandas delta-method estimate on the pre-period rows, the required sizes equal `sample_size_means` and the achievable MDE equals `mde_means`; a smaller MDE needs more units; the switchback falls back to the control arm; pooled moments cover every pre-period unit.
- Data checks: clean experiments of all three unit types pass with arm counts that match pandas; each of five corruptions (a session under the wrong arm, an unassigned unit, a day outside the window, a completed ride without a fare, a completion without a request) fails exactly the right check; an empty arm fails.
- Planner: plans for a named experiment and finds one from the question's wording, reads MDEs from five phrasings, flags interference for the spillover example and never for city-day designs, marks a 5-day snapshot as an interim read through day 4, refills a missing or stale power plan, and refuses unknown experiments and plans for the wrong one.
- Data agent: the clean example is ready with a two-arm analysis query; the interim query stops at day 4; with a corrupted row, a model that says "ready" is overruled and the failed check is named.

**Decisions:** D-032 (power from the pre-period, control-arm fallback), D-033 (interference as a design-level risk), D-034 (the Data agent can't overrule checks; SRM isn't a data check).

**Finding worth recording:** before settling on D-033 I tried to detect spillover from inside a rider-randomized test by comparing control riders with their own pre-period. Across three seeds the drift in completed rides was between −1.5% and +0.6% with spillover on and between −0.3% and +2.0% without it: city-day demand shocks swamp the 1.25% contamination. So interference is flagged by design review, not measured.

**Next (Day 12):** the Critic agent: rule checks for SRM, power, peeking, multiplicity, novelty and interference, an LLM-as-judge hook, and a reject/revise loop with a retry cap.

---

## Day 10: Analyst agent, the single-agent baseline (2026-12-07)

**Built**
- Interim reads and per-day aggregates in the warehouse: `metric_test`, `fetch_arm_moments` and the new `fetch_daily_moments` take `max_day`, `daily_arm_moments_sql` aggregates each unit's sessions per day and arm, `Warehouse.load(..., observed_days=k)` loads a snapshot of a test that is still running, and `fetch_design` reads the registered design back with the number of days observed (`RegisteredDesign`, with `complete` and `summary()`).
- `expagent.stats.trend`: `daily_lift` (log lift on one day from each arm's unit moments, with a delta-method SE) and `lift_trend`, which tests the first `early_days` days against the rest at alpha = 0.01 and reports the late-window lift and a descriptive slope. A "fading" lift is the novelty pattern (D-029).
- Three new tools: `describe_experiment`, `daily_lift` and `interim_check` (the primary metric's z on the data so far against an O'Brien–Fleming boundary for the observed information fraction, using the Day 7 code). `metric_test` takes `through_day`.
- `expagent.agents.analyst`:
  - `AnalysisRequest` (experiment, question, primary and guardrail metrics with directions and tolerances, alpha, planned days, `through_day` for an interim read, Critic feedback), built from the registered design with `from_design`.
  - `AnalystAgent`: runs the tool loop with seven tools and a system prompt, parses an `AnalystVerdict` (retrying with a correction when the JSON doesn't parse), and assembles an `Analysis` whose numbers all come from tool values, filling in any primary or guardrail test the model skipped (D-030). `assess_guardrail` applies the breach rule.
  - `run_analyst_baseline`: the single-agent baseline (the Analyst alone on the registered design).
- `expagent.agents.policies`: deterministic stand-ins for a model (D-031), with helpers to read the request block and the tool calls and results from a conversation, and `AnalystPolicy` in a naive and a thorough version.

**Tests** (56 new, 961 total, 2 skipped as before)
- Trend: the contrast, its p-value and the window lifts match a hand computation, the slope and its SE match `numpy.polyfit(..., cov="unscaled")`, the order of days doesn't matter, a shared offset on every day leaves the test unchanged, 4,000 null series with a shared random offset reject at a rate an exact binomial test accepts, an exponential decay is flagged in more than 80% of 500 synthetic series, and growing or recovering lifts are classified correctly. On simulated data (40,000 riders, novelty multiplier 8), the warehouse's daily lifts equal pandas on the session rows, the novelty experiment is flagged and its clean twin is not.
- Interim reads: for all three unit types and three cut-off days, the warehouse test equals the pandas test on the first days' sessions; daily moments match the session rows; a snapshot load keeps only the observed days and the full assignment log, and refuses days outside the plan.
- Tools: `describe_experiment`, `metric_test` with `through_day`, `daily_lift`, and `interim_check` (information fraction 7/14 and the published 2.963 boundary at half the information; a final read is refused). Every experiment-level tool reports an unknown experiment the same way.
- Analyst: the request is built from the registered design (final and interim), the guardrail rule is checked in six cases, the numbers in the `Analysis` equal direct warehouse tests, a skipped guardrail is filled in and recorded, tests with a different alternative or day range are not used, a verdict that doesn't parse is retried with a correction and the agent gives up after the retry cap, and the prompt carries the request, the Critic's feedback and the output schema.
- Policies on the examples: the naive policy ships the SRM example and a 3-day snapshot of the clean example; the thorough policy returns `iterate` for both (SRM detected; interim z = 3.07 doesn't cross the boundary), ships the clean example and doesn't ship the spillover example (its fare guardrail falls 12%). Feedback makes the naive policy run the requested check.

**Decisions:** D-029 (novelty as an early-vs-rest contrast), D-030 (numbers from tools, filled-in tests, guardrail breach rule), D-031 (deterministic policies stand in for a model offline).

**Findings worth recording:** the novelty example (20,000 riders) is not flagged by the daily-lift test, so the pooled lift of +1.9% (truth +1%) looks like a clean win even to the thorough policy. Novelty detection needs larger tests; the Day 14 benchmark will size novelty scenarios accordingly. The spillover example is caught only by accident here (its fare guardrail breaches); nothing yet checks interference.

**Milestone 3 (single-agent baseline) is complete.**

**Next (Day 11):** the Planner (question → design spec with metrics, unit, MDE, power and duration) and the Data agent (design spec → validated dataset).

---

## Day 9: Agent core (2026-12-07)

**Built**
- `expagent.agents`, the layer every agent will be built on:
  - `messages`: frozen pydantic types for the conversation between an agent and its model (`Message` with `user` / `assistant` / `tool_result` constructors, `ToolCall`, `ToolSpec`, `LLMRequest`, `LLMResponse`, `StopReason`, `Usage`). `LLMRequest` validates the conversation before it is sent: it starts with a user turn, every tool call is answered exactly once in the turn right after it, tool names are unique and the temperature is in [0, 1] (D-026).
  - `llm`: the `LLMClient` protocol (one method, `complete(request) -> LLMResponse`).
  - `adapters`: `AnthropicClient` (Messages API: system field, `tool_use` / `tool_result` blocks with `is_error`, same-role turns merged so all results for one turn arrive together) and `OpenAIClient` (Chat Completions: system message, function tools, JSON-encoded arguments, `ERROR:` prefix for failed results). Both take an injected SDK client or import their SDK lazily, require an explicit model name, normalise stop reasons and usage, and turn arguments that aren't a JSON object into a `parse_error` instead of raising. Importing `expagent.agents` imports neither SDK.
  - `scripted`: `ScriptedLLM`, a deterministic test double that plays back fixed responses, text replies or functions of the request, records every request, renumbers tool call ids, refuses tools the request didn't offer and estimates token usage; plus `reply`, `tool_use` and `last_tool_results` helpers (D-028).
  - `tools`: `Tool` (a function with one strict pydantic argument model, whose JSON schema is what the model sees) and `ToolRegistry` (register or decorate, `specs`, `subset` per agent, `execute`). Unknown tools, invalid or unparseable arguments and exceptions inside a tool come back as error outcomes the model can act on; successful outcomes keep the raw value, and long outputs are capped at 8,000 characters with a note (D-027).
  - `toolkit`: `warehouse_toolkit(sql_tool)` wraps existing, tested code as five tools: `describe_schema`, `list_metrics`, `run_sql` (row limit clamped to the SQL tool's guardrail), `srm_check` (unit counts per arm from the assignment log against the registered split) and `metric_test` (the warehouse-side delta-method test of a catalog metric). Unknown experiments are reported with the list of loaded ones.
  - `loop`: `run_tool_loop` asks the model, runs its tool calls, feeds the results back and repeats until the model ends its turn, with a cap on model calls (`max_steps`). A reply cut off by `max_tokens` stops the loop without running its possibly incomplete tool calls. Returns a frozen `LoopResult` with the conversation, responses, tool outcomes, total usage and the stop reason.
  - `structured`: `extract_json` (whole reply, fenced block, or the first decodable object), `parse_model` (raises a `StructuredOutputError` whose message lists the bad fields so it can be sent back as a correction) and `schema_instructions` for prompts.
  - `handoff` and `trace`: `Handoff[Payload]`, a typed envelope between named agents (`AgentName`), with `Question` as the pipeline's input; and `Trace`, an ordered record of model calls, tool calls and hand-offs with per-agent usage and JSON-lines export.

**Tests** (154 new, 905 total, of which 2 are skipped here because the `anthropic` and `openai` packages aren't installed)
- Messages: every invalid shape is rejected (tool calls on a user turn, a tool result without its call id, an empty assistant turn, duplicate call ids), and so are conversations with an unanswered call, a result for no call, a result answering twice and a user turn interrupting pending calls. Typed hand-offs round-trip through JSON and reject the wrong payload type, unknown agents and self hand-offs.
- Adapters: for a conversation with text, parallel tool calls and a failed result, the Anthropic and OpenAI request kwargs equal the documented shapes exactly and are plain JSON; responses parse identically from dicts and from SDK-style attribute objects; every stop and finish reason is mapped; malformed arguments become parse errors; and the full tool loop runs through `AnthropicClient` with a fake SDK client, with tool results arriving as `tool_result` blocks. Building a client with the real SDKs is tested with `pytest.importorskip`.
- Registry: the decorator infers name, model and description; the spec equals the model's JSON schema; unknown tools, missing, mistyped and extra arguments, parse errors and exceptions inside a tool all come back as error outcomes with the right `error_type`; output is truncated with a note while the raw value is kept.
- Loop: results are fed back in order, errors reach the model and it can recover, `max_steps` stops a model that never finishes while leaving every call answered, truncated tool calls are never run, refusals and empty replies end cleanly, and the trace records every call and tool result in order.
- Toolkit: `srm_check` through the tool equals `srm_check_from_assignments` on the simulator's assignment log for rider, driver and city-day designs; `metric_test` through the tool equals the warehouse function for three metrics, and a one-sided test gives half the two-sided p-value; unsafe SQL is refused and the warehouse is unchanged.
- End to end: a scripted analyst policy (run the SRM check; stop if it fails, otherwise test the primary metric) stops on `surge_banner_srm` after one tool call, and on `referral_reward_clean` returns a lift whose interval covers the 4% ground truth.

**Decisions:** D-026 (one message format, translated at the edge, validated before sending), D-027 (tool failures go back to the model, raw values stay with the caller), D-028 (scripted policies with estimated token counts).

**Not done yet:** the adapters are checked against the APIs' documented shapes, not live calls (that comes with the real-model benchmark on Day 15). The common message format has no images, extended thinking or prompt caching. There are no CUPED, power or sequential tools yet; they will be added with the Analyst, which needs them.

**Next (Day 10):** the Analyst agent, the single-agent baseline: a system prompt, a tool subset (SRM, metric tests, CUPED, guardrails), and a structured analysis output parsed with `parse_model`, tested end to end with `ScriptedLLM`.

---

## Day 8: Warehouse and metric catalog (2026-12-06)

**Built**
- `expagent.warehouse`, the data layer the Data agent will query:
  - `schema`: six documented tables (`experiments`, `riders`, `drivers`, `assignments`, `sessions`, `pre_period_sessions`), all keyed by `experiment_id`, with CHECK constraints, primary keys and indexes on `(experiment_id, unit_id)` and `(experiment_id, day)`. `schema_text()` describes every column for an agent's prompt.
  - `Warehouse`: a SQLite database in a file or in memory (a named shared-cache database, so read-only tools can open their own connection). `load(result, pre_period=...)` writes one simulated experiment in a single transaction: booleans as 0/1, missing fares and wait times as NULL, city and day for city-day units. Ground truth, pathologies and latent traits are never written (D-023). `build_warehouse(scenarios, pre_period_days=...)` simulates and loads a list of scenarios. The default 20,000-rider example plus a 14-day pre-period (336,674 sessions) loads in about a second.
  - `MetricCatalog` / `MetricDefinition`: typed metric definitions loaded from YAML, with the default catalog (`metrics.yaml`) shipped as package data. Each metric is a ratio of two session sums per unit with a direction, an owner and tags; guardrails state a maximum relative degradation and `is_degraded()` applies it in the right direction. Six metrics: `ride_requested`, `ride_completed`, `completion_rate` (guardrail, 1%), `fare`, `revenue_per_session` and `wait_time` (guardrail, 2%). Unknown names raise with close-match suggestions (D-024).
  - `ReadOnlySQLTool`: runs agent-written SQL behind a static SELECT-only check, a read-only connection (`mode=ro` and `PRAGMA query_only`) and a SQLite authorizer; results are capped at `max_rows` with a `truncated` flag, and a progress handler stops queries past `timeout_s`. Returns a frozen `QueryResult` (`to_frame()`, `to_text()` for an agent's context) and raises typed `UnsafeQueryError`, `QueryTimeoutError` or `QueryError` (D-025).
  - `queries`: `unit_totals_sql` and `arm_moments_sql` compile a catalog metric into parameterised SQL, and `metric_test` runs the delta-method test from the two per-arm aggregate rows.
- `expagent.stats`: `UnitMoments`, `ratio_estimate_from_moments` and `delta_method_ratio_test_from_moments`, the ratio test from per-arm sufficient statistics (count, sums, sums of squares and cross-products). The existing functions now share private helpers; their results are unchanged.

**Tests** (182 new, 751 total)
- Agreement with the pandas path: for every catalog metric under rider, driver and city-day randomization, the SQL per-unit totals equal `stats.unit_totals` row for row, and `metric_test` equals `ratio_test_from_sessions` (estimates to 1e-10, SE, statistic, p-value and lift to 1e-7; in practice about 1e-14). Pre-period totals match pandas exactly.
- Moments form: matches the raw-totals ratio estimate and test for all three alternatives, including fare-sized totals with sums of squares around 1e10 (SE to 1e-8), reduces to `s/√n` with unit denominators, and rejects too few units, a zero or negative denominator sum and non-finite sums.
- Loader: every column of `sessions` round-trips exactly for all three unit types (NULL exactly where no ride was completed), the session arm always matches the assignment log, city-day assignments carry their city and day, the experiment row holds only the registered design, and no schema column could leak ground truth. A load that fails on its last row leaves the warehouse empty, duplicate ids are refused, a pre-period from another population is refused, and file warehouses persist across reopening.
- SQL tool: 12 read-only queries accepted (keywords inside strings, comments and quoted identifiers, `replace()`, a trailing `;`) and 12 rejected (writes, PRAGMA, ATTACH, stacked statements, `WITH ... DELETE`). With the static check bypassed, the authorizer refuses DELETE, UPDATE, INSERT, DROP, CREATE, ATTACH, PRAGMA and `load_extension`; with the authorizer off, `query_only` still refuses writes; with both off, a file warehouse's `mode=ro` connection still does. A recursive CTE that never ends is stopped at the 0.5 s timeout and the tool keeps working; row limits truncate and say so, and `query_frame` refuses truncated results.
- Catalog: loads, is frozen, covers every simulator metric and every metric the example scenarios use, round-trips through YAML, and rejects unknown or injected columns, identical numerator and denominator, guardrails without a tolerance, duplicate names and extra fields.
- End to end: counting units per arm in SQL and running `srm_check` flags `surge_banner_srm` and not `referral_reward_clean`, and the clean example's primary metric read through the warehouse is significant with an interval that covers the 4% ground truth.

**Decisions:** D-023 (observable data only, keyed by experiment), D-024 (metrics as ratios of session sums, simulator names, sufficient statistics from SQL), D-025 (layered SQL guardrails). The design doc's open question on the scope of the metric catalog is closed.

**Carry-over:** the catalog can't express percentile or distinct-count metrics, and there is no SQL path for CUPED yet (the pre-period unit totals are there, the join and adjustment will come with the Analyst). Futility boundaries and CUPED for ratio metrics are still open from Days 6–7.

**Next (Day 9):** agent core: typed pydantic messages between agents, a provider-agnostic `LLMClient` (Anthropic and OpenAI adapters as optional extras), a deterministic `ScriptedLLM` for tests, and a tool registry that will wrap the stats toolkit and the SQL tool.

---

## Day 7: Sequential testing and multiple comparisons (2026-12-05)

**Built**
- `expagent.stats.sequential`: group-sequential designs with Lan–DeMets alpha spending.
  - `alpha_spent` with O'Brien–Fleming-type (`2 − 2Φ(z_{1−α/2}/√t)`) and Pocock-type (`α·ln(1 + (e − 1)t)`) spending functions.
  - `group_sequential_design(looks, alpha, alternative, spending)`: efficacy boundaries for equally spaced looks (an int) or any increasing information fractions. Returns a frozen `GroupSequentialDesign` with the z boundaries, the equivalent nominal p-value thresholds, the cumulative alpha and `to_frame()` / `summary()`. Two-sided designs spend alpha / 2 per side with symmetric boundaries.
  - The numerical engine is the recursive integration of Armitage, McPherson and Rowe: the density of the score process on the continuation region is carried from look to look on a Simpson grid (24 points per SD of the smallest increment). `boundary_crossing_probabilities` exposes it for any boundaries and drift, and the boundary at each look is found with Brent's method.
  - `sequential_power` and `inflation_factor` (how much bigger the maximum sample must be than the fixed-horizon plan from the Day 5 calculators).
  - `sequential_test(statistics, design)`: compares the statistics seen so far (z values or `TestResult`s) with the boundaries and returns a `SequentialDecision` (`reject_null`, `continue` or `fail_to_reject`, and the look it stopped at). `z_statistic` maps a t statistic to the z value with the same tail probability.
- `expagent.stats.multiplicity`: `adjust_p_values` with Bonferroni, Holm (the default) and Benjamini–Hochberg, plus a wrapper for each. It takes raw p-values or `TestResult`s, as a list or a label → value mapping, and returns a frozen `MultipleTestingResult` with adjusted p-values and decisions in input order.

**Tests** (101 new, 569 total)
- Textbook values: repeated testing at |z| ≥ 1.96 gives 0.083, 0.107, 0.126, 0.142, 0.193, 0.248 and 0.320 for 2–50 looks (Jennison and Turnbull, Table 1.1); the classical Pocock and O'Brien–Fleming constants for 2–10 looks match their Tables 2.1 and 2.3 to three decimals; the Lan–DeMets boundaries for 5 equal looks at two-sided 0.05 are 4.877, 3.357, 2.680, 2.290, 2.031 (O'Brien–Fleming) and 2.438, 2.427, 2.410, 2.397, 2.386 (Pocock), as published.
- Independent checks: crossing probabilities agree with scipy's multivariate normal CDF to 2e-5 for two- and one-sided boundaries with and without drift, designs with irregular looks spend exactly alpha by that check, per-look crossing rates match 400,000 simulated paths, and doubling the grid resolution moves no boundary by more than 1e-6.
- Peeking: on 200,000 simulated paths with 5 looks, stopping at the first p < 0.05 gives 14.0% false positives, while the O'Brien–Fleming and Pocock boundaries give 4.94% and 4.96%. In 2,000 A/A tests on skewed (exponential) data with 10 looks, analysed with the toolkit's Welch test, naive peeking gives 19.9% and the boundaries give 5.35% and 4.75%, both accepted by an exact binomial test against 5%.
- Power: for 5 looks the inflation factor is 1.025 (O'Brien–Fleming) and 1.212 (Pocock), and simulated power at the inflated sample is 80.0% for both, while without inflation it is 79.0% and 71.5%. End to end, `sample_size_means` plans 394 units per arm for d = 0.2, inflation raises the maximum to 404, and over 1,000 simulated tests with Welch tests at each look the design rejected in 79.2% and used 326 units per arm on average (17% fewer than the fixed design).
- Multiplicity: on the worked example in Benjamini and Hochberg (1995), BH rejects 4 hypotheses and Bonferroni and Holm reject 3; BH adjusted p-values match `scipy.stats.false_discovery_control`; hand-worked adjustments for all three methods; BH ≤ Holm ≤ Bonferroni on random families. In 4,000 simulated families of 10 null tests, no correction gives 41.1% family-wise errors and Bonferroni, Holm and BH give 5.2% each (consistent with the exact 4.9%, 4.9% and 5%). With 15 nulls and 5 real effects, Bonferroni and Holm keep the family-wise error at 3.1% and 3.7% with 49.0% and 50.4% power, and BH's FDR is 3.83% (theory: 3.75%) with 65.2% power. With equicorrelated metrics (ρ = 0.5), BH's FDR is 3.45%.

**Decisions:** D-021 (Lan–DeMets spending, alpha / 2 per side, efficacy boundaries only), D-022 (Holm as the default FWER correction, BH for exploratory families).

**Milestone 2 (statistics toolkit) is complete.**

**Carry-over:** no futility boundaries, and the monitor uses the information fractions it's given. For ratio metrics and CUPED those should be computed from units observed (or variance) rather than calendar days; the Planner and Analyst will set them. CUPED for ratio metrics is still open from Day 6.

**Next (Day 8):** load simulator output into SQLite, a YAML metric catalog (definitions, guardrail flags, owners) and a read-only SQL tool with guardrails (SELECT-only, row limit, timeout).

---

## Day 6: CUPED (2026-12-04)

**Built**
- `expagent.simulator.simulate_pre_period`: the same riders and drivers over the days *before* the experiment (14 by default, days −14 to −1), with nothing treated, so SRM, novelty and spillover don't apply while the weekly seasonality cycle continues backwards. It draws its shocks, sessions and outcomes from a sixth random stream, so it can't change the experiment itself. City-day designs raise an error, because their units don't exist before the test starts.
  - To share the generative model, `simulate()` now builds the population, sessions and outcomes through small helpers (`_draw_population`, `_draw_sessions`, `_draw_outcomes`). The random draws happen in the same order, and a fingerprint of every example scenario under all three units was **bit-identical** before and after the refactor.
- `expagent.stats.cuped`:
  - `cuped_theta`: `θ = Cov(Y, X) / Var(X)`, the OLS slope of outcome on covariate, estimated from both arms pooled.
  - `cuped_adjust`: `Y − θ(X − X̄)` with one shared θ and one pooled mean for both arms.
  - `cuped_ttest`: Welch's test on the adjusted per-unit values. It returns a frozen `CUPEDResult` with the adjusted test (`TestKind.CUPED_WELCH_T`), the unadjusted test on the same units, θ, the pooled correlation, the variance reduction (`1 − se_adj² / se_raw²`), `effective_sample_multiplier` and a one-line `summary()`. A supplied `theta` overrides the estimate (`theta=0` gives the plain Welch test).
  - `cuped_from_sessions`: per-unit totals straight from experiment and pre-period session rows. Units with no pre-period sessions get a covariate of 0, which is their true pre-period total.
  - `cuped_planning_sd`: `sd · sqrt(1 − ρ²)`, so the Day 5 calculators can plan a CUPED-analysed test.

**Tests** (42 new, 468 total)
- Closed forms: θ matches `scipy.stats.linregress`'s slope. `theta=0` reproduces `welch_ttest` field for field. With θ set to the within-arm slope, the CUPED effect equals the treatment coefficient of the OLS regression `Y ~ 1 + T + X` (to 1e-10). The adjusted means and effect match the formula.
- Theory: with ρ = 0.6 and 100,000 units, the variance reduction is 0.360 (ρ² = 0.36). With an independent covariate it is under 0.5%, and a badly chosen θ makes the variance larger, which `variance_reduction` reports as negative.
- Monte Carlo (3,000 runs, ρ = 0.7): the CUPED estimate is unbiased (0.97 Monte Carlo SEs from the truth), its variance is 0.506 of the raw estimate's (theory: 0.51) and its 95% intervals cover 94.7%. When treatment gets heavier users by chance, the raw error tracks the imbalance with slope ≈ ρ, while CUPED's slope is about 0.
- A/A on skewed Poisson–gamma counts: 5.9% false positives in 2,000 runs, which the exact binomial check accepts.
- Power: `cuped_planning_sd` cuts the plan for d = 0.2 from 394 to 253 units per arm. At 253 per arm, CUPED rejected in 79.4% of 2,000 runs (target 80%), while the raw test on the same data rejected in 59.8%, in line with the calculator's 61.2%.
- Simulator: over 40 seeds of a rider-randomized test (+5% requests), the CUPED relative lift averages 5.02% (truth 5%) with an SD of 2.2 points against 2.8 for the raw estimate. Each run removes about ρ² of the variance (32% on average), and the interval covers the truth in 38 of 40 runs. On `referral_reward_clean`, CUPED removes 31.5% of the variance.
- Pre-period: the schema and calendar, the same population as the experiment, determinism, base rates that match the marketplace, no difference between future arms before the test (even with a 25% lift during it), a per-rider correlation with the test period of about 0.56, and seasonality that continues backwards.

**Decisions:** D-019 (pooled θ and a Welch test on the adjusted values), D-020 (pre-period simulated from the same population on its own random stream).

**Carry-over:** CUPED for ratio metrics (delta method on the adjusted numerator and denominator) isn't built yet. The per-unit-total version covers the primary metrics in the example scenarios; the Analyst can add the ratio version if the benchmark needs it.

**Next (Day 7):** group-sequential O'Brien–Fleming boundaries with alpha spending, Bonferroni and Benjamini–Hochberg, with tests that the error rate stays controlled when peeking.

---

## Day 5: Design checks (2026-12-03)

**Built**
- `expagent.stats.power`: power, sample size and MDE for the two metric families the toolkit tests, returning a frozen `PowerAnalysis` (sizes per arm, absolute and relative MDE, target and achieved power, `summary()`).
  - Means: exact power of the two-sample t-test from the noncentral t distribution (`power_means`), `sample_size_means` (the smallest integer size that reaches the target, found by exponential search plus bisection) and `mde_means` (root-finding on the power curve).
  - Proportions: normal approximation for the pooled two-proportion z-test, with the pooled variance under the null and the unpooled variance under the alternative (`power_proportions`, `sample_size_proportions`, `mde_proportions`).
  - Effects can be given as an absolute `mde` or a `relative_mde` with a baseline, and unequal splits via `treatment_share`.
  - Ratio metrics are planned as means: `RatioEstimate.unit_standard_deviation` (`se · sqrt(n)`) turns a pre-period delta-method estimate into the per-unit SD the calculator needs.
- `expagent.stats.srm`: `srm_check` (Pearson chi-square of unit counts against the planned split, flagged at p < 0.001) and `srm_check_from_assignments`, which works on one row per unit and refuses duplicate units or unknown variant labels. Returns a frozen `SRMResult`.
- `expagent.stats.aa`: `simulate_aa` runs any test on any data generator many times, `rerandomization_aa` re-splits one fixed set of units into fake arms, and `summarise_p_values` reports the false-positive rate with an exact Clopper–Pearson interval, an exact binomial test against alpha and a KS test of p-value uniformity (`AASimulationResult`).
- **Bug fix (Day 4 code):** the log-scale relative-lift interval overflowed (`OverflowError`) when the control mean was positive but tiny, which an A/A test on mean-zero data hit. The SE now uses `math.hypot` and an overflowing upper bound becomes `+inf`. Regression test added.

**Tests** (99 new, 426 total)
- Textbook values: Cohen's table for two-sided alpha 0.05 and power 0.8 (d = 0.2, 0.5, 0.8 → 394, 64, 26 per arm, and one size fewer misses the target), one-sided d = 0.5 → 51, and the Fleiss formula for 20% → 25% (1,093.74 → 1,094 per arm). Large-n and unequal-split sizes match the closed-form normal formulas.
- Power vs simulation: the noncentral-t power matches the rejection rate of 20,000 simulated `scipy` t-tests within 3.5 SE, for equal and unequal arms and one-sided tests. Planning with `sample_size_means` and testing with the toolkit's Welch test gave 79.4% power in 2,000 runs for an 80% target. The two-proportion power matches 3,000 runs of `two_proportion_ztest`.
- Ratio-metric planning end to end: the delta-method SD from a 200,000-unit pilot of clustered data gave a plan of 6,295 units per arm for a 5% lift in conversion per session, and the delta-method test then rejected in 80.2% of 1,000 simulated experiments.
- MDE inverts power (to 1e-9), round-trips with the sample size, shrinks as 1/sqrt(n), and is smaller for one-sided tests.
- SRM: the statistic and p-value match `scipy.stats.chisquare` (including uneven planned splits), are within 0.002 of the exact binomial test at 10,000 units, and the null false-positive rate over 20,000 binomial draws is consistent with alpha. On the example scenarios, `surge_banner_srm` is flagged (p ≈ 5e-32) and the other three are not. A switchback split is exactly balanced (χ² = 0).
- A/A harness: Welch on skewed data, one-sided tests, the two-proportion test and rerandomized simulator output (delta method, 5.8% in 1,000 re-splits) are all calibrated. It flags the two classic failures: a session-level z-test on clustered data (16.0% false positives) and stopping at the first of five peeks with p < 0.05 (15.2%).

**Decisions:** D-016 (how power is computed and which sizes are reported), D-017 (SRM on units at p < 0.001), D-018 (A/A validation with exact binomial and uniformity checks).

**Next (Day 6):** CUPED: variance reduction with a pre-period covariate and θ estimation, tested for lower variance and no bias on simulated data.

---

## Day 4: Stats core (2026-12-02)

**Built**
- `expagent.stats`, a new package with no dependency on the simulator:
  - `TestResult`: a frozen pydantic model shared by every test. It holds per-arm estimates, the absolute effect (treatment − control) with its interval, the statistic, df, p-value, and the relative lift with its interval, plus `significant`, `ci`, `relative_ci` and a one-line `summary()` for logs and memos. Validators check that each interval contains its estimate.
  - `welch_ttest` (raw samples) and `welch_ttest_from_stats` (per-arm mean, variance, n), which is the form an agent will use after aggregating in SQL. Uses Welch–Satterthwaite df.
  - `two_proportion_ztest`: pooled standard error for the test, unpooled (Wald) standard error for the interval.
  - Ratio metrics: `ratio_estimate` (ratio of unit-level means with a delta-method SE), `delta_method_ratio_test`, and `unit_totals` / `ratio_test_from_sessions`, which roll the simulator's session rows up to the randomization unit (rider, driver or city-day).
  - All tests support `two-sided`, `greater` and `less`. One-sided tests get one-sided intervals with an infinite end.
- Bug caught by a test: pydantic writes `inf` to JSON as `null`, which can't be read back, so one-sided results didn't survive a round trip. `TestResult` now writes `"Infinity"` (still valid JSON).

**Tests** (238 new, 327 total)
- Against scipy: Welch statistic, df, p-value and CI match `ttest_ind(equal_var=False)` for all three alternatives, and the summary-stats form matches `ttest_ind_from_stats`. For the two-proportion test, z² and the p-value match Pearson's chi-square (`chi2_contingency`, no continuity correction).
- Hand-worked examples: a small Welch example (t = 2.376, df = 6.972) and a 100/1,000 vs 130/1,000 conversion example (z = 2.103, p = 0.0355). Normal and t quantiles are checked against table values.
- Monte Carlo: 95% intervals for the absolute effect and the relative lift cover the truth 93–97% of the time on skewed (exponential) data, binomial data and clustered ratio data. The two-proportion test's A/A false-positive rate is 4–6%. The delta-method SE matches the Monte Carlo spread of the ratio within 8%.
- Clustering: in an A/A simulation with heterogeneous units, a naive session-level z-test rejects in 16% of 1,000 runs, while the delta-method test rejects in 5%.
- On simulator output: in a rider-randomized test, the delta-method interval for completed rides per session covers the ground-truth lift in 39 of 40 seeds. With the default marketplace (about 4 sessions per rider per week), the delta-method SE is only about 7% larger than the naive one, so the bigger gap above needs heavier users.
- The interval excludes 0 exactly when p < alpha for the Welch and ratio tests, and when the control estimate isn't positive the relative lift is `None`.

**Decisions:** D-013 (unit-level analysis and the delta method for ratio metrics), D-014 (log-scale delta-method interval for the relative lift; pooled vs unpooled SEs), D-015 (missing values are rejected, not dropped).

**Next (Day 5):** power, sample size and MDE calculators, the SRM chi-square check, and an A/A false-positive-rate simulation.

---

## Day 3: Injected pathologies (2026-12-01)

**Built**
- `expagent.simulator.pathologies`: one small, pure function per pathology, wired into `simulate()` at the stage where it acts.
  - **Seasonality** scales the session rate by `1 + A cos(2π(weekday − peak)/7)`, which averages exactly 1 over a week, so both arms move together and the lift is unchanged.
  - **SRM** (`misassign`) runs after the correct assignment and moves randomly chosen units one way between arms until the expected treatment share is the buggy one. Cluster designs move an exact number of city-days.
  - **Novelty** multiplies every lift on day `d` by `1 + (m0 − 1)·2^(−d/half_life)`.
  - **Spillover** scales control outcomes by `1 − c·τ·lift`, where `τ` is the treated share of the session's city-day (its exposure through shared drivers). Under city-day randomization, `τ = 0` in control clusters, so the bias disappears by construction.
- Feasibility checks now cover every lift factor a session can reach once novelty and spillover are applied, and reject non-positive factors as well as probabilities above 1.
- The SRM bug draws from a fifth random stream. `SeedSequence.spawn(5)` gives the same first four children as `spawn(4)`, so every clean scenario is **bit-identical** to simulator v1 (checked against the Day 2 engine on all three units), and the v1 "not injected yet" warning is gone.
- Two new example scenarios: `home_screen_redesign_novelty` (long-run +1%, five times that on day 0) and `rider_discount_spillover` (rider-randomized discount with shared supply and a weekly cycle). Both are labelled `iterate`.

**Tests** (41 new, 89 total). Each pathology has unit tests for its function and a detection test on simulated data:
- SRM: a 55/45 split over 3,000 units fails a chi-square SRM check (p < 0.001) for rider and driver units, while the clean twin passes. Only control units move. Random SRM leaves the lift unbiased over 30 seeds.
- Novelty: averaged over 30 seeds, the realised lift on each day matches `L·nov(d)` within 4 SE. A single run shows a significantly negative trend in daily lift (p < 0.01), the clean twin shows none, and the pooled estimate overstates the truth.
- Spillover: compared with its clean twin, treated outcomes are identical and only control drops. The rider-level estimate converges to the analytic `(1 + L)/(1 − cL/2) − 1` (z = 0.3 from it, 17 SE above the truth). Switchback data is identical to the clean twin, and the two designs' estimates disagree by more than 3 SE.
- Seasonality: weekday session counts peak on the configured day, reject uniformity, and follow the cosine within 5%. Weekly volume and lift are unchanged.

**Decisions:** D-010 (SRM as random one-way misrouting), D-011 (exposure-scaled spillover; ground truth is the global effect), D-012 (novelty on calendar days, seasonality on demand only).

**Milestone 1 (simulator) is complete.**

**Next (Day 4):** the stats core: Welch's t-test, the two-proportion z-test, ratio metrics with the delta method, confidence intervals and a typed `TestResult`, all checked against `scipy`.

---

## Day 2: Simulator v1 (2026-11-30)

**Built**
- `simulate(scenario)` in `expagent.simulator.engine`: riders and drivers with mean-1 heterogeneity (rider activity, rider request propensity, driver speed), Poisson sessions per rider per day, a shared city-day demand shock, and a random local driver matched to each session.
- Assignment by `rider` or `driver` (independent Bernoulli draws, so the split is Binomial as in hash-based assignment) or by `city_day` (complete randomization of clusters, so both arms always have clusters).
- Outcomes `ride_requested`, `ride_completed`, `fare` (lognormal) and `wait_time` (gamma), with multiplicative treatment lifts. Every multiplier is mean 1 and independent of assignment, so the population lift equals the configured ground truth exactly.
- A tidy `sessions` DataFrame (one row per session) plus `riders`, `drivers` and `assignments`, wrapped in a frozen `SimulationResult`.
- `variant_summary` and `realised_lifts` for descriptive per-arm checks (inference comes with the stats toolkit on Day 4).
- Feasibility checks that reject lifts which would push a probability above 1, and a warning when a scenario enables pathologies that v1 doesn't inject yet.

**Tests** (30 new, 48 total): schema and invariants (completed implies requested, fare and wait only on completed rides, drivers come from the rider's city), determinism per seed, assignment independent of the outcome model, Binomial split for rider assignment, cluster consistency for city-day, baseline rates matching the config, and the main check: over 50 seeds, the mean realised lift of every metric is within 4 standard errors of the ground truth for all three units, and within sampling error of zero in an A/A test.

**Decisions:** D-007 (funnel semantics for `ride_completed`), D-008 (assignment mechanics and session-level driver matching), D-009 (independent random streams).

**Next (Day 3):** inject the pathologies: SRM, novelty decay, rider–driver spillover and weekly seasonality, each with a test that it is detectable. This also removes the v1 "not injected yet" warning.

---

## Day 1: Project scaffolding (2026-11-30)

**Built**
- Package layout (`src/expagent`), `pyproject.toml` with minimal core dependencies and optional extras (`llm`, `langgraph`, `app`, `dev`).
- Typed, immutable pydantic configs for the simulator: `MarketplaceConfig`, `TreatmentEffect`, and one config per pathology (SRM, novelty, spillover, seasonality), all wrapped in `ExperimentScenario` with a ground-truth `expected_decision`.
- A YAML scenario loader and two example scenarios: a clean referral test (→ ship) and a surge banner test with SRM (→ iterate).
- Tests for validation rules, e.g. the primary metric can't also be a guardrail, SRM must actually change the treatment share, and configs are immutable.
- GitHub Actions CI running ruff and pytest on Python 3.11–3.13.

**Decisions**: see `DECISIONS.md` D-001 to D-006. In short: parametric simulator, statistics implemented in-house, SQLite, a framework-agnostic orchestrator, a provider-agnostic LLM interface, and frequentist methods first.

**Next (Day 2):** simulator v1, which generates sessions and outcomes with the configured ground-truth lift.

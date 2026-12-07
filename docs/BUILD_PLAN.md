# ExpAgent: Build Plan

The project is built in small daily increments. Each day leaves `main` working: the tests pass, CI is green, and the devlog has an entry.
The next day to build is the **first unchecked box** below.

**Rules for every day**
- Build only that day's scope. If something is left over, carry it into the next day's entry rather than rushing it.
- Every new module comes with `pytest` tests, and `python -m pytest` must pass before committing.
- Keep the core dependencies minimal: `numpy`, `scipy`, `pandas`, `pydantic`. Anything else is an optional extra, and its tests use `pytest.importorskip`.
- Add a short entry to `docs/DEVLOG.md` (what was built, decisions made, what's next).
- Write small, descriptive commits, the way you would on a normal working day.

---

## Milestone 1: Foundations and marketplace simulator
- [x] **Day 1: Project scaffolding.** `pyproject.toml`, `src/` layout, CI (GitHub Actions + pytest), pydantic config schemas for the simulator and experiment scenarios, devlog and decision log.
- [x] **Day 2: Simulator v1.** Generate riders, drivers and sessions over N days; random assignment to control/treatment by unit (rider, driver or city-day); outcome metrics (`ride_requested`, `ride_completed`, `fare`, `wait_time`) with a known ground-truth treatment lift. Output is tidy pandas DataFrames. Tests check that the realised lift matches ground truth within sampling error.
- [x] **Day 3: Injected pathologies.** Sample ratio mismatch (biased assignment), novelty decay (the effect fades over days), rider–driver spillover (treatment changes control outcomes through shared supply), and weekly seasonality. Each one has its own config, and tests confirm it's detectable.

## Milestone 2: Statistics toolkit (deterministic and unit-tested)
- [x] **Day 4: Core tests.** Welch's t-test, two-proportion z-test, ratio metrics (delta method), confidence intervals, and a typed `TestResult` model. Tests compare against `scipy` and textbook examples.
- [x] **Day 5: Design checks.** Power, sample size and minimum detectable effect (MDE) calculators; SRM chi-square check; A/A-test false-positive-rate simulation.
- [x] **Day 6: CUPED.** Variance reduction using a pre-period covariate, with θ estimation. Tests show reduced variance with an unbiased estimate on simulated data.
- [x] **Day 7: Sequential testing and multiple comparisons.** Group-sequential O'Brien–Fleming boundaries (alpha spending), plus Bonferroni and Benjamini–Hochberg corrections. Tests confirm the false-positive rate stays controlled when peeking.

## Milestone 3: Data layer and agent foundations
- [x] **Day 8: Warehouse and metric catalog.** Load simulator output into SQLite; a YAML metric catalog (definitions, guardrail flags, owners); a read-only SQL tool with guardrails (SELECT-only, row limits, timeouts).
- [x] **Day 9: Agent core.** Typed pydantic messages between agents, a provider-agnostic `LLMClient` interface (Anthropic and OpenAI adapters as optional extras), a deterministic `ScriptedLLM` for tests, and a tool registry.
- [x] **Day 10: Analyst agent (single-agent baseline).** Picks and runs the right stats tools for a question and returns a structured analysis.

## Milestone 4: Multi-agent system
- [x] **Day 11: Planner and Data agents.** Hypothesis → design spec (metrics, unit, MDE, duration); design spec → validated SQL and a dataset.
- [x] **Day 12: Critic agent.** Rule-based checks (SRM, power, peeking, multiplicity, novelty, interference), an LLM-as-judge hook, and a reject/revise loop with a retry cap.
- [x] **Day 13: Reporter and orchestrator.** Decision-memo generator (ship / don't ship / iterate) and a state-machine orchestrator connecting Planner → Data → Analyst ⇄ Critic → Reporter, with a full end-to-end test using `ScriptedLLM`.

## Milestone 5: Evaluation
- [x] **Day 14: Benchmark suite.** About 50 generated scenarios with ground-truth decisions, plus scoring: decision accuracy, effect error, CI coverage, problem-detection recall.
- [x] **Day 15: Results and ablations.** Run the baseline vs. the full system, with and without the critic; write results tables and plots to `docs/RESULTS.md`.

## Milestone 6: Demo and release
- [x] **Day 16: Interfaces.** CLI (`expagent run --scenario …`), a Streamlit demo app (optional extra), and an optional LangGraph adapter for the orchestrator.
- [x] **Day 17: Release.** Final README with results, architecture and quick-start; tag `v0.1.0`.

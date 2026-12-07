# ExpAgent: Design Doc (v0, draft)

**Status:** Implemented in v0.1.0 · **Last updated:** 7 Dec 2026

## 1. Goal
Build an agentic system that takes an experimentation question in plain language ("Did the new referral reward increase driver activations?") and produces a statistically sound, reviewable decision memo, with every step traceable.

## 2. Non-goals (for v1)
- Running experiments in production or changing live traffic
- Write access to any database (all queries are read-only)
- Replacing human sign-off. The agent recommends and a human decides.

## 3. Key design decisions
| Decision | Choice | Why |
|---|---|---|
| Orchestration | Typed state machine (LangGraph adapter optional) | Explicit control flow, retries and a critic loop. Easier to debug than free-form agent chat, and testable without a framework |
| Agent I/O | Pydantic schemas | Every hand-off is typed and validated, so no free-text drift between agents |
| Statistics | Deterministic Python tools | The LLM decides *what* to run. Tested code does the maths, so the LLM never does arithmetic |
| Data layer | SQLite (DuckDB optional) | No install, runs in CI, and standard SQL ports easily to a real warehouse |
| Evaluation | Simulator with ground truth | The only way to measure whether the agent's conclusions are actually *correct* |

## 4. Problems the Critic must catch
- Sample ratio mismatch (chi-square test on assignment counts)
- Underpowered tests and "significant" results at tiny sample sizes
- Peeking without a sequential correction
- Multiple metrics or segments without a correction (Bonferroni / Benjamini–Hochberg)
- Rider–driver interference (recommends switchback or cluster randomization)
- Novelty or primacy effects (treatment effect decaying over time)

## 5. Open questions
- [x] ~~Simulator: agent-based or parametric?~~ Parametric (see D-001 in [DECISIONS.md](DECISIONS.md))
- [x] ~~Bayesian alongside frequentist?~~ Frequentist first, Bayesian as a stretch goal (D-006)
- [x] ~~Data layer~~: SQLite by default, DuckDB optional (D-003)
- [ ] Which LLM(s): one strong model, or a cheaper model for the Data agent? Still open: the Day 15 benchmark ran on offline policies because the build environment had no API access (D-041). `AgentModels` already lets each agent use its own client, so the comparison needs only API keys and a run of `python -m expagent.eval` with real clients.
- [x] ~~Scope of the metric catalog for v1~~: ratios of session sums per unit, with simulator metric names, owners and guardrail tolerances (D-024)
- [x] ~~How to score memo quality~~: v0.1 scores the decision, the effect estimate, its interval and the problems found, not the prose (D-040). A rubric for the memo text is left for when real models are benchmarked.

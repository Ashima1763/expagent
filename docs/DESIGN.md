# ExpAgent: Design Doc (v0, draft)

**Status:** Draft · **Last updated:** Nov 2026

## 1. Goal
Build an agentic system that takes an experimentation question in plain language ("Did the new referral reward increase driver activations?") and produces a statistically sound, reviewable decision memo, with every step traceable.

## 2. Non-goals (for v1)
- Running experiments in production or changing live traffic
- Write access to any database (all queries are read-only)
- Replacing human sign-off. The agent recommends and a human decides.

## 3. Key design decisions
| Decision | Choice | Why |
|---|---|---|
| Orchestration | LangGraph state machine | Explicit control flow, retries and a critic loop. Easier to debug than free-form agent chat |
| Agent I/O | Pydantic schemas | Every hand-off is typed and validated, so no free-text drift between agents |
| Statistics | Deterministic Python tools | The LLM decides *what* to run. Tested code does the maths, so the LLM never does arithmetic |
| Data layer | DuckDB on Parquet | Fast locally, no infrastructure, and the SQL ports easily to a real warehouse |
| Evaluation | Simulator with ground truth | The only way to measure whether the agent's conclusions are actually *correct* |

## 4. Problems the Critic must catch
- Sample ratio mismatch (chi-square test on assignment counts)
- Underpowered tests and "significant" results at tiny sample sizes
- Peeking without a sequential correction
- Multiple metrics or segments without a correction (Bonferroni / Benjamini–Hochberg)
- Rider–driver interference (recommends switchback or cluster randomization)
- Novelty or primacy effects (treatment effect decaying over time)

## 5. Open questions (to discuss)
- [ ] Which LLM(s): one strong model, or a cheaper model for the Data agent?
- [ ] Should the simulator be agent-based, or a simpler parametric generator?
- [ ] Scope of the metric catalog for v1
- [ ] How to score memo quality: a rubric with LLM-as-judge, or human review?
- [ ] Should Bayesian A/B analysis be included alongside frequentist methods?

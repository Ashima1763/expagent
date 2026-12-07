"""ExpAgent demo: simulate an A/B test, run the agents on it, read the memo.

Run with ``pip install -e ".[app]"`` and ``streamlit run app/streamlit_app.py``. The
agents use the offline policies (no API key needed); the logic lives in
:mod:`expagent.demo` and :mod:`expagent.pipeline`.
"""

from __future__ import annotations

import streamlit as st

from expagent.demo import critique_frame, custom_scenario, example_scenarios, trace_frame
from expagent.pipeline import make_models, run_scenario

st.set_page_config(page_title="ExpAgent demo", layout="wide")
st.title("ExpAgent: an AI analyst for marketplace A/B tests")
st.caption(
    "Simulate an experiment with a known true effect, then let the Planner, Data agent, "
    "Analyst, Critic and Reporter decide. The agents run on deterministic offline policies."
)

with st.sidebar:
    st.header("Experiment")
    examples = example_scenarios()
    source = st.radio("Scenario", ["Build one", *examples], index=0)
    if source == "Build one":
        lift = st.slider("True lift in ride requests", -0.05, 0.10, 0.04, 0.005, format="%.3f")
        primary = st.selectbox("Primary metric", ["ride_requested", "ride_completed"])
        unit = st.selectbox("Randomization unit", ["rider", "driver"])
        n_riders = st.select_slider("Riders", [5_000, 10_000, 20_000, 40_000], value=20_000)
        wait = st.slider("True change in wait time", 0.0, 0.15, 0.0, 0.01)
        srm = st.checkbox("Inject SRM (54% in treatment)")
        novelty = st.checkbox("Inject novelty (6x lift on day 0)")
        spill = st.checkbox("Inject rider-driver spillover")
        scenario = custom_scenario(
            lift=lift,
            primary_metric=primary,
            unit=unit,
            n_riders=n_riders,
            wait_time_lift=wait,
            srm_share=0.54 if srm else None,
            novelty_multiplier=6.0 if novelty else None,
            spillover=0.5 if spill else None,
        )
    else:
        scenario = examples[source]
        st.write(scenario.description or scenario.hypothesis)
    observed = st.slider("Days of data when asked", 1, scenario.marketplace.n_days, 14)
    st.header("Pipeline")
    pipeline = st.selectbox("Agents", ["full", "no_critic", "baseline"])
    thorough = st.checkbox("Thorough analyst policy", value=False)
    go = st.button("Run the agents", type="primary")

if go:
    with st.spinner("Simulating and analysing..."):
        result = run_scenario(
            scenario,
            pipeline=pipeline,
            models=make_models("offline-thorough" if thorough else "offline"),
            observed_days=None if observed >= scenario.marketplace.n_days else observed,
        )
    if not result.succeeded:
        st.error(f"The run failed: {result.error}")
    else:
        truth = scenario.true_lift(scenario.primary_metric)
        left, middle, right = st.columns(3)
        left.metric("Decision", str(result.decision).replace("_", " "))
        middle.metric("Estimated lift", f"{result.final_analysis.primary.relative_lift:+.2%}")
        right.metric("True (global) lift", f"{truth:+.2%}")
        st.markdown(result.memo.to_markdown())
        with st.expander("Critic's reviews"):
            st.dataframe(critique_frame(result), use_container_width=True)
        with st.expander("Trace: every model call, tool call and hand-off"):
            st.dataframe(trace_frame(result), use_container_width=True)

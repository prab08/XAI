"""
AI-Driven Dynamic SATCOM Resource Allocation
=============================================
A Streamlit simulation of a modern satellite communications network
operations center: multi-beam traffic forecasting (AI/ML) feeding a
dynamic, optimization-based resource allocator, with injectable
real-world operational scenarios (rain fade, demand surges, LEO beam
handover, RF interference, emergency prioritization).

Run with:  streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from satcom_core.traffic_simulator import (
    default_beam_config,
    generate_history,
    next_true_demand,
    apply_scenario,
    PRIORITY_WEIGHTS,
)
from satcom_core.predictor import BeamTrafficPredictor
from satcom_core.allocator import (
    allocate,
    jains_fairness_index,
    utilization,
    unmet_demand,
    estimate_latency_ms,
    estimate_packet_loss_pct,
)

# ---------------------------------------------------------------------------
# Page config & styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="SATCOM Dynamic Resource Allocation",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0b0f19; }
    .metric-card {
        background: linear-gradient(135deg, #131a2b 0%, #1a2138 100%);
        border: 1px solid #2a3352;
        border-radius: 10px;
        padding: 14px 18px;
    }
    h1, h2, h3 { color: #e8ecf7; }
    .stTabs [data-baseweb="tab"] { font-size: 15px; }
    div[data-testid="stMetricValue"] { font-size: 1.6rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

SCENARIOS = [
    "Normal Operations",
    "Rain Fade (Weather)",
    "Demand Surge (Event/Disaster)",
    "Beam Handover (LEO Pass)",
    "RF Interference / Jamming",
    "Emergency Override",
]

ALLOC_METHODS = ["AI-Optimized (LP)", "Priority-Weighted", "Proportional Fair", "Equal Split"]


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------

def init_state(n_beams: int, seed: int):
    beams = default_beam_config(n_beams=n_beams, seed=seed)
    history = generate_history(beams, periods=24 * 10, freq_minutes=60, seed=seed + 1)
    st.session_state.beams = beams
    st.session_state.history = history
    st.session_state.sim_time = history["timestamp"].max() + pd.Timedelta(hours=1)
    st.session_state.predictor = BeamTrafficPredictor()
    st.session_state.trained = False
    st.session_state.metrics = {}
    st.session_state.log = pd.DataFrame(
        columns=[
            "timestamp", "beam_id", "region", "priority", "demand_mbps",
            "allocated_mbps", "derate", "scenario", "utilization",
            "latency_ms", "packet_loss_pct",
        ]
    )
    st.session_state.rng = np.random.default_rng(seed + 2)
    st.session_state.initialized = True


if "initialized" not in st.session_state:
    init_state(n_beams=8, seed=42)


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------

st.sidebar.title("🛰️ Mission Control")

with st.sidebar.expander("Constellation Setup", expanded=False):
    n_beams = st.slider("Number of spot beams", 4, 16, len(st.session_state.beams))
    seed = st.number_input("Random seed", value=42, step=1)
    if st.button("🔄 Rebuild constellation"):
        init_state(n_beams, seed)
        st.rerun()

capacity_total = st.sidebar.slider(
    "Total satellite capacity (Mbps)", 1000, 20000, 6000, step=250,
    help="Total downlink throughput budget shared dynamically across all beams.",
)

alloc_method = st.sidebar.selectbox("Allocation algorithm", ALLOC_METHODS, index=0)

st.sidebar.markdown("---")
st.sidebar.subheader("🎬 Scenario Injection")
scenario = st.sidebar.selectbox("Active scenario", SCENARIOS)

beam_ids = [b.beam_id for b in st.session_state.beams]
scenario_params = {}

if scenario == "Rain Fade (Weather)":
    scenario_params["affected_beams"] = st.sidebar.multiselect(
        "Beams under storm cells", beam_ids, default=beam_ids[:2]
    )
    scenario_params["intensity"] = st.sidebar.slider("Storm intensity", 0.0, 1.0, 0.6)

elif scenario == "Demand Surge (Event/Disaster)":
    scenario_params["target_beam"] = st.sidebar.selectbox("Beam experiencing surge", beam_ids)
    scenario_params["multiplier"] = st.sidebar.slider("Demand multiplier", 1.0, 6.0, 3.0)

elif scenario == "Beam Handover (LEO Pass)":
    scenario_params["outgoing_beam"] = st.sidebar.selectbox("Outgoing beam", beam_ids, index=0)
    scenario_params["incoming_beam"] = st.sidebar.selectbox(
        "Incoming beam", beam_ids, index=min(1, len(beam_ids) - 1)
    )
    scenario_params["progress"] = st.sidebar.slider("Handover progress", 0.0, 1.0, 0.5)

elif scenario == "RF Interference / Jamming":
    scenario_params["affected_beams"] = st.sidebar.multiselect(
        "Beams affected", beam_ids, default=beam_ids[:1]
    )
    scenario_params["severity"] = st.sidebar.slider("Interference severity", 0.0, 1.0, 0.5)

elif scenario == "Emergency Override":
    scenario_params["emergency_multiplier"] = st.sidebar.slider(
        "Emergency traffic multiplier", 1.0, 4.0, 2.0
    )

st.sidebar.markdown("---")
st.sidebar.subheader("⏱️ Simulation")
col_a, col_b = st.sidebar.columns(2)
step_clicked = col_a.button("▶ Step +1h", use_container_width=True)
auto_steps = col_b.number_input("Auto-run steps", 1, 48, 6, label_visibility="collapsed")
auto_clicked = st.sidebar.button(f"⏩ Run {auto_steps} steps", use_container_width=True)
retrain_clicked = st.sidebar.button("🧠 Train / Retrain AI predictor", use_container_width=True)
reset_clicked = st.sidebar.button("♻️ Reset simulation", use_container_width=True)

if reset_clicked:
    init_state(len(st.session_state.beams), seed)
    st.rerun()


# ---------------------------------------------------------------------------
# Core step function
# ---------------------------------------------------------------------------

def run_step():
    beams = st.session_state.beams
    rng = st.session_state.rng
    ts = st.session_state.sim_time

    true_demand = {b.beam_id: next_true_demand(b, ts, rng) for b in beams}
    adj_demand, derate = apply_scenario(true_demand, beams, scenario, scenario_params)

    priorities = {b.beam_id: b.priority for b in beams}

    if st.session_state.trained and len(st.session_state.predictor.models) > 0:
        pred_rows = []
        for b in beams:
            if b.beam_id in st.session_state.predictor.models:
                f = st.session_state.predictor.predict_next(
                    st.session_state.history, b.beam_id, steps=1
                )
                pred_rows.append((b.beam_id, float(f["predicted_mbps"].iloc[0])))
            else:
                pred_rows.append((b.beam_id, adj_demand[b.beam_id]))
        predicted_demand = dict(pred_rows)
    else:
        predicted_demand = adj_demand

    allocation = allocate(alloc_method, predicted_demand, capacity_total, priorities, derate)

    served = {b: min(allocation.get(b, 0.0), adj_demand[b]) for b in adj_demand}
    load_ratio = sum(allocation.values()) / capacity_total if capacity_total else 0
    fairness = jains_fairness_index(list(allocation.values()))
    latency = estimate_latency_ms(load_ratio)
    ploss = estimate_packet_loss_pct(load_ratio)

    new_hist_rows = []
    new_log_rows = []
    for b in beams:
        bid = b.beam_id
        new_hist_rows.append(
            {"timestamp": ts, "beam_id": bid, "region": b.region,
             "priority": b.priority, "demand_mbps": adj_demand[bid]}
        )
        beam_load = allocation.get(bid, 0.0) / max(1e-6, capacity_total / len(beams) * len(beams))
        new_log_rows.append(
            {
                "timestamp": ts, "beam_id": bid, "region": b.region, "priority": b.priority,
                "demand_mbps": adj_demand[bid], "predicted_mbps": predicted_demand.get(bid, adj_demand[bid]),
                "allocated_mbps": allocation.get(bid, 0.0), "served_mbps": served[bid],
                "derate": derate.get(bid, 1.0), "scenario": scenario,
                "utilization": load_ratio, "fairness_index": fairness,
                "latency_ms": latency, "packet_loss_pct": ploss,
            }
        )

    st.session_state.history = pd.concat(
        [st.session_state.history, pd.DataFrame(new_hist_rows)], ignore_index=True
    )
    st.session_state.log = pd.concat(
        [st.session_state.log, pd.DataFrame(new_log_rows)], ignore_index=True
    )
    st.session_state.sim_time = ts + pd.Timedelta(hours=1)


if step_clicked:
    run_step()
if auto_clicked:
    for _ in range(int(auto_steps)):
        run_step()
if retrain_clicked:
    with st.spinner("Training gradient-boosted forecasting models per beam..."):
        metrics = st.session_state.predictor.fit(st.session_state.history)
        st.session_state.metrics = metrics
        st.session_state.trained = True
    st.sidebar.success(f"Trained on {len(metrics)} beams.")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title("🛰️ AI-Driven Dynamic SATCOM Resource Allocation")
st.caption(
    "Multi-beam demand forecasting (gradient-boosted ML) + dynamic bandwidth "
    "allocation (LP optimization) with live operational scenario injection."
)

log = st.session_state.log
beams = st.session_state.beams

tab_dash, tab_pred, tab_alloc, tab_scenario, tab_analytics = st.tabs(
    ["🏠 Live Dashboard", "📈 AI Traffic Prediction", "⚖️ Resource Allocation",
     "🎬 Scenario Impact", "📊 Analytics & History"]
)

# ---------------------------------------------------------------------------
# TAB 1: Live Dashboard
# ---------------------------------------------------------------------------
with tab_dash:
    if log.empty:
        st.info("Click **▶ Step +1h** or **⏩ Run N steps** in the sidebar to start the simulation.")
    else:
        latest_ts = log["timestamp"].max()
        latest = log[log["timestamp"] == latest_ts]

        total_demand = latest["demand_mbps"].sum()
        total_allocated = latest["allocated_mbps"].sum()
        util_pct = latest["utilization"].iloc[0] * 100
        fairness = latest["fairness_index"].iloc[0]
        latency = latest["latency_ms"].iloc[0]
        ploss = latest["packet_loss_pct"].iloc[0]

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Demand", f"{total_demand:,.0f} Mbps")
        c2.metric("Total Allocated", f"{total_allocated:,.0f} Mbps",
                   f"{total_allocated - total_demand:,.0f}" if total_demand else None)
        c3.metric("Network Utilization", f"{util_pct:.1f}%")
        c4.metric("Fairness (Jain's Index)", f"{fairness:.3f}")
        c5.metric("Est. Latency", f"{latency:.0f} ms", f"pkt loss {ploss:.1f}%")

        st.markdown(f"**Simulated time:** {latest_ts}  |  **Scenario:** `{scenario}`  |  **Allocator:** `{alloc_method}`")

        st.markdown("### Beam Coverage Map")
        map_df = latest.merge(
            pd.DataFrame([{"beam_id": b.beam_id, "lat": b.lat, "lon": b.lon, "users": b.users} for b in beams]),
            on="beam_id",
        )
        map_df["load_pct"] = 100 * map_df["allocated_mbps"] / map_df["demand_mbps"].replace(0, np.nan)
        fig_map = px.scatter_geo(
            map_df, lat="lat", lon="lon", size="demand_mbps", color="derate",
            hover_name="beam_id",
            hover_data={"region": True, "priority": True, "demand_mbps": ":.0f",
                        "allocated_mbps": ":.0f", "derate": ":.2f", "lat": False, "lon": False},
            color_continuous_scale="RdYlGn", range_color=[0, 1],
            projection="natural earth",
        )
        fig_map.update_layout(
            paper_bgcolor="#0b0f19", geo=dict(bgcolor="#0b0f19", landcolor="#1a2138",
                                               showcountries=True, countrycolor="#2a3352"),
            font_color="#e8ecf7", margin=dict(l=0, r=0, t=10, b=0), height=430,
            coloraxis_colorbar_title="Capacity<br>usable",
        )
        st.plotly_chart(fig_map, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### Demand vs. Allocation (current step)")
            fig_bar = go.Figure()
            fig_bar.add_bar(name="Demand", x=latest["beam_id"], y=latest["demand_mbps"], marker_color="#5b6ee1")
            fig_bar.add_bar(name="Allocated", x=latest["beam_id"], y=latest["allocated_mbps"], marker_color="#38d39f")
            fig_bar.update_layout(
                barmode="group", paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19",
                font_color="#e8ecf7", height=380, legend=dict(orientation="h", y=1.1),
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        with col2:
            st.markdown("### Priority Class Mix")
            pri_summary = latest.groupby("priority")["allocated_mbps"].sum().reset_index()
            fig_pie = px.pie(pri_summary, names="priority", values="allocated_mbps", hole=0.45,
                              color="priority",
                              color_discrete_map={"Emergency/Govt": "#e15b5b", "Maritime/Aero": "#e1b95b",
                                                   "Enterprise": "#5b8ee1", "Consumer Broadband": "#5be1a3"})
            fig_pie.update_layout(paper_bgcolor="#0b0f19", font_color="#e8ecf7", height=380)
            st.plotly_chart(fig_pie, use_container_width=True)

        st.markdown("### Beam Detail Table")
        show_cols = ["beam_id", "region", "priority", "demand_mbps", "predicted_mbps",
                     "allocated_mbps", "served_mbps", "derate"]
        st.dataframe(
            latest[show_cols].round(1).sort_values("demand_mbps", ascending=False),
            use_container_width=True, hide_index=True,
        )

# ---------------------------------------------------------------------------
# TAB 2: AI Traffic Prediction
# ---------------------------------------------------------------------------
with tab_pred:
    st.markdown("### AI-Based Multi-Beam Traffic Forecasting")
    st.write(
        "Per-beam **Gradient Boosted Regression Trees** trained on engineered temporal "
        "features (cyclic hour-of-day, day-of-week, autoregressive lags, rolling statistics) "
        "forecast near-term demand. This mirrors how commercial SATCOM demand-based dynamic "
        "resource allocation (DRA) systems forecast beam load ahead of each scheduling epoch."
    )

    if not st.session_state.trained:
        st.warning("Model not trained yet. Click **🧠 Train / Retrain AI predictor** in the sidebar.")
    else:
        metrics_df = pd.DataFrame(st.session_state.metrics).T.reset_index().rename(columns={"index": "beam_id"})
        st.markdown("#### Model Performance vs. Naive Seasonal Baseline")
        st.dataframe(
            metrics_df.round(2).sort_values("improvement_pct", ascending=False),
            use_container_width=True, hide_index=True,
        )
        avg_improve = metrics_df["improvement_pct"].mean()
        st.caption(
            f"On average the AI model reduces forecast error by **{avg_improve:.1f}%** "
            "versus repeating last week's same-hour value."
        )

        sel_beam = st.selectbox("Inspect beam forecast", [b.beam_id for b in beams])
        horizon = st.slider("Forecast horizon (hours)", 1, 48, 12)

        hist = st.session_state.history[st.session_state.history["beam_id"] == sel_beam].sort_values("timestamp")
        forecast = st.session_state.predictor.predict_next(
            st.session_state.history, sel_beam, steps=horizon
        )

        fig = go.Figure()
        fig.add_scatter(
            x=hist["timestamp"].tail(96), y=hist["demand_mbps"].tail(96),
            name="Actual (history)", line=dict(color="#5b6ee1"),
        )
        fig.add_scatter(
            x=forecast["timestamp"], y=forecast["predicted_mbps"],
            name="AI forecast", line=dict(color="#38d39f", dash="dash"),
        )
        fig.update_layout(
            paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font_color="#e8ecf7",
            height=420, legend=dict(orientation="h", y=1.1),
            yaxis_title="Demand (Mbps)",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.info(
            "This forecast feeds directly into the **AI-Optimized (LP)** allocator in the "
            "Resource Allocation tab, enabling the network to pre-position capacity ahead "
            "of anticipated demand rather than reacting after congestion occurs."
        )

# ---------------------------------------------------------------------------
# TAB 3: Resource Allocation
# ---------------------------------------------------------------------------
with tab_alloc:
    st.markdown("### Dynamic Resource Allocation Comparison")
    st.write(
        "Compares four allocation strategies on the **current** demand snapshot: "
        "equal split, proportional-fair, priority-weighted, and an AI-optimized "
        "linear program that maximizes priority-weighted served traffic subject to "
        "a total capacity budget and minimum per-beam guarantees (no beam is fully starved)."
    )

    if log.empty:
        st.info("Run at least one simulation step to see allocation comparisons.")
    else:
        latest_ts = log["timestamp"].max()
        latest = log[log["timestamp"] == latest_ts]
        demand_snapshot = dict(zip(latest["beam_id"], latest["demand_mbps"]))
        derate_snapshot = dict(zip(latest["beam_id"], latest["derate"]))
        priorities = {b.beam_id: b.priority for b in beams}

        comp_rows = []
        for method in ALLOC_METHODS:
            alloc = allocate(method, demand_snapshot, capacity_total, priorities, derate_snapshot)
            fairness = jains_fairness_index(list(alloc.values()))
            served_total = sum(min(alloc[b], demand_snapshot[b]) for b in alloc)
            for bid, val in alloc.items():
                comp_rows.append({"method": method, "beam_id": bid, "allocated_mbps": val})
            comp_rows.append({"method": method, "beam_id": "__TOTAL_SERVED__", "allocated_mbps": served_total})

        comp_df = pd.DataFrame(comp_rows)
        totals = comp_df[comp_df.beam_id == "__TOTAL_SERVED__"].set_index("method")["allocated_mbps"]
        fairness_by_method = {
            m: jains_fairness_index(
                list(allocate(m, demand_snapshot, capacity_total, priorities, derate_snapshot).values())
            )
            for m in ALLOC_METHODS
        }

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Total Served Traffic by Method")
            fig_tot = px.bar(totals.reset_index(), x="method", y="allocated_mbps", color="method",
                              labels={"allocated_mbps": "Served Mbps"})
            fig_tot.update_layout(paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19",
                                   font_color="#e8ecf7", height=360, showlegend=False)
            st.plotly_chart(fig_tot, use_container_width=True)
        with c2:
            st.markdown("#### Fairness (Jain's Index) by Method")
            fair_df = pd.DataFrame({"method": list(fairness_by_method.keys()),
                                     "fairness": list(fairness_by_method.values())})
            fig_fair = px.bar(fair_df, x="method", y="fairness", color="method", range_y=[0, 1])
            fig_fair.update_layout(paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19",
                                    font_color="#e8ecf7", height=360, showlegend=False)
            st.plotly_chart(fig_fair, use_container_width=True)

        st.markdown("#### Per-Beam Allocation by Method")
        per_beam = comp_df[comp_df.beam_id != "__TOTAL_SERVED__"]
        fig_grp = px.bar(per_beam, x="beam_id", y="allocated_mbps", color="method", barmode="group")
        fig_grp.update_layout(paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19",
                               font_color="#e8ecf7", height=420, legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig_grp, use_container_width=True)

        st.caption(
            "Note: the **AI-Optimized (LP)** method typically serves the most priority-weighted "
            "traffic while **Equal Split** ignores both demand and priority, making it the least "
            "efficient but simplest baseline."
        )

# ---------------------------------------------------------------------------
# TAB 4: Scenario Impact
# ---------------------------------------------------------------------------
with tab_scenario:
    st.markdown(f"### Scenario: `{scenario}`")

    descriptions = {
        "Normal Operations": "Baseline diurnal traffic pattern, no degradation.",
        "Rain Fade (Weather)": (
            "Rain attenuates Ku/Ka-band signals. Attenuation is modeled from storm intensity "
            "and each beam's ITU-R rain climate zone, derating usable capacity (dB loss → "
            "linear capacity fraction)."
        ),
        "Demand Surge (Event/Disaster)": (
            "A news event, natural disaster, or large gathering causes a sharp, localized "
            "demand spike on one beam that the allocator must absorb without starving others."
        ),
        "Beam Handover (LEO Pass)": (
            "As a LEO satellite passes overhead, traffic must hand off from an outgoing beam "
            "to an incoming beam. Progress 0→1 models the smooth capacity transfer."
        ),
        "RF Interference / Jamming": (
            "Co-channel interference or hostile jamming reduces the effective SNR and usable "
            "capacity fraction on affected beams."
        ),
        "Emergency Override": (
            "Emergency/government traffic is boosted and protected; other traffic classes are "
            "gracefully derated to preserve mission-critical capacity."
        ),
    }
    st.info(descriptions[scenario])

    if log.empty:
        st.info("Run a simulation step to see the scenario's live effect on the network.")
    else:
        latest_ts = log["timestamp"].max()
        latest = log[log["timestamp"] == latest_ts].sort_values("demand_mbps", ascending=False)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Usable Capacity Fraction per Beam (derate)")
            fig_der = px.bar(latest, x="beam_id", y="derate", color="derate",
                              color_continuous_scale="RdYlGn", range_y=[0, 1])
            fig_der.update_layout(paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19",
                                   font_color="#e8ecf7", height=380, coloraxis_showscale=False)
            st.plotly_chart(fig_der, use_container_width=True)
        with col2:
            st.markdown("#### Demand Shift vs. Historical Average")
            hist_avg = (
                st.session_state.history.groupby("beam_id")["demand_mbps"].mean().reset_index()
                .rename(columns={"demand_mbps": "avg_demand"})
            )
            merged = latest.merge(hist_avg, on="beam_id")
            merged["delta_pct"] = 100 * (merged["demand_mbps"] - merged["avg_demand"]) / merged["avg_demand"]
            fig_delta = px.bar(merged, x="beam_id", y="delta_pct", color="delta_pct",
                                color_continuous_scale="RdBu_r", color_continuous_midpoint=0)
            fig_delta.update_layout(paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19",
                                     font_color="#e8ecf7", height=380, coloraxis_showscale=False,
                                     yaxis_title="% vs. historical avg")
            st.plotly_chart(fig_delta, use_container_width=True)

        st.markdown("#### Unmet Demand (beams still under-served after allocation)")
        latest = latest.copy()
        latest["unmet_mbps"] = (latest["demand_mbps"] - latest["allocated_mbps"]).clip(lower=0)
        fig_unmet = px.bar(latest.sort_values("unmet_mbps", ascending=False),
                            x="beam_id", y="unmet_mbps", color="priority",
                            color_discrete_map={"Emergency/Govt": "#e15b5b", "Maritime/Aero": "#e1b95b",
                                                 "Enterprise": "#5b8ee1", "Consumer Broadband": "#5be1a3"})
        fig_unmet.update_layout(paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19",
                                 font_color="#e8ecf7", height=380)
        st.plotly_chart(fig_unmet, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 5: Analytics & History
# ---------------------------------------------------------------------------
with tab_analytics:
    st.markdown("### Network KPI Trends")
    if log.empty:
        st.info("Run simulation steps to build up history for trend analysis.")
    else:
        trend = log.groupby("timestamp").agg(
            total_demand=("demand_mbps", "sum"),
            total_allocated=("allocated_mbps", "sum"),
            utilization=("utilization", "first"),
            fairness_index=("fairness_index", "first"),
            latency_ms=("latency_ms", "first"),
            packet_loss_pct=("packet_loss_pct", "first"),
        ).reset_index()

        fig1 = go.Figure()
        fig1.add_scatter(x=trend.timestamp, y=trend.total_demand, name="Total Demand", line=dict(color="#5b6ee1"))
        fig1.add_scatter(x=trend.timestamp, y=trend.total_allocated, name="Total Allocated", line=dict(color="#38d39f"))
        fig1.update_layout(paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font_color="#e8ecf7",
                            height=360, legend=dict(orientation="h", y=1.1), title="Demand vs. Allocated over time")
        st.plotly_chart(fig1, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            fig2 = px.line(trend, x="timestamp", y="utilization", title="Network Utilization")
            fig2.update_layout(paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font_color="#e8ecf7", height=320)
            st.plotly_chart(fig2, use_container_width=True)
            fig3 = px.line(trend, x="timestamp", y="fairness_index", title="Fairness Index (Jain's)")
            fig3.update_layout(paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font_color="#e8ecf7", height=320)
            st.plotly_chart(fig3, use_container_width=True)
        with c2:
            fig4 = px.line(trend, x="timestamp", y="latency_ms", title="Estimated Latency (ms)")
            fig4.update_layout(paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font_color="#e8ecf7", height=320)
            st.plotly_chart(fig4, use_container_width=True)
            fig5 = px.line(trend, x="timestamp", y="packet_loss_pct", title="Estimated Packet Loss (%)")
            fig5.update_layout(paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font_color="#e8ecf7", height=320)
            st.plotly_chart(fig5, use_container_width=True)

        st.markdown("### Full Simulation Log")
        st.dataframe(log.round(2), use_container_width=True, hide_index=True, height=300)
        st.download_button(
            "⬇️ Download log as CSV",
            data=log.to_csv(index=False).encode("utf-8"),
            file_name="satcom_simulation_log.csv",
            mime="text/csv",
        )

st.markdown("---")
st.caption(
    "Simulation only — synthetic traffic, simplified physical models (ITU-R-style rain "
    "attenuation, Shannon-derived capacity, M/M/1-style queueing latency). Not for operational use."
)
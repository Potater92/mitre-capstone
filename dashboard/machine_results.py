from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px

ROOT = Path(__file__).resolve().parents[1]

@st.cache_data
def load_csv(path, modified_time):
    return pd.read_csv(path)

def render_machine_results(model="v4"):
    machine_dir = ROOT / "output" / f"machine_{model}"

    model_name = {
        "aaron": "ARGUS",
        "v4": "LYNCEUS",
    }[model]
    st.header("Machine Security & Functionality")

    st.caption(
        "Machine-level security alerts and functionality "
        f"indicators generated using the {model_name} model."
    )
    summary_path = machine_dir / "machine_summary.csv"
    hourly_path = machine_dir/ "machine_hourly.csv"

    if not summary_path.exists() or not hourly_path.exists():
        st.warning("Machine scoring results are not available.")
        return
    
    summary = load_csv(
        summary_path, summary_path.stat().st_mtime_ns
    )

    hourly = load_csv(
        hourly_path, hourly_path.stat().st_mtime_ns
    )

    # Machine overview
    total_machines = len(summary)

    high_risk = (
        summary["compromise_level"] == "high"
    ).sum()

    quiet_machines = (
        summary["functioning_status_last_hour"]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("unusually_quiet")
        .sum()
    )

    insufficient = (
        summary["functioning_status_last_hour"]
        == "insufficient_data"
    ).sum()

    a, b, c, d = st.columns(4)

    a.metric(":color[Machines with Alerts]{foreground='#40C4FF'}", f":color[{total_machines:,}]{{foreground='#40C4FF'}}")
    b.metric(":color[High-Tier Machines]{foreground='#FF1744'}", f":color[{high_risk:,}]{{foreground='#FF1744'}}")
    c.metric(":color[Unusually Quiet]{foreground='#FF9100'}", f":color[{quiet_machines:,}]{{foreground='#FF9100'}}")
    d.metric(":color[Insufficient Data]{foreground='#B0BEC5'}", f":color[{insufficient:,}]{{foreground='#B0BEC5'}}")

    st.caption(
        "Functionality status is measured at the final "
        "hour of the selected dataset."
    )

    # Compromise level distribution
    st.subheader("Machine Compromise Levels")

    levels = (
        summary["compromise_level"]
        .value_counts()
        .reindex(["low", "medium", "high"], fill_value=0)
        .rename_axis("Level")
        .reset_index(name="Machines")
    )

    fig = px.bar(
        levels,
        x="Level",
        y="Machines",
        color="Level",
        text="Machines",
        color_discrete_map={
            "low": "#EAB308",
            "medium": "#F97316",
            "high": "#DC2626",
        },
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(fig, use_container_width=True)

    # Machine summary table
    st.subheader("Machine Summary")

    display = summary[
        [
            "machine",
            "compromise_level",
            "alerts",
            "alerted_users",
            "min_p_functioning_after_first_alert",
            "p_functioning_last_hour",
            "functioning_status_last_hour",
        ]
    ].copy()

    display["min_p_functioning_after_first_alert"] *= 100
    display["p_functioning_last_hour"] *= 100

    display.columns = [
        "Machine",
        "Compromise Level",
        "Alerts",
        "Flagged Users",
        "Lowest Functioning (%)",
        "Latest Functioning (%)",
        "Functioning Status",
    ]

    sort_by = st.selectbox(
        "Sort machine by",
        [
            "Lowest Functioning (%)",
            "Latest Functioning (%)",
            "Alerts",
            "Flagged Users",
        ],
    )

    ascending = sort_by in [
        "Lowest Functioning (%)",
        "Latest Functioning (%)",
    ]

    display = display.sort_values(
        sort_by,
        ascending=ascending,
        na_position="last",
    )

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Lowest Functioning (%)": st.column_config.NumberColumn(
                format="%.6f %%"
            ),
            "Latest Functioning (%)": st.column_config.NumberColumn(
                format="%.6f %%"
            ),
        },
    )

    #Individual machine inspection
    st.subheader("Machine Activity Over Time")

    selected_machine = st.selectbox(
        "Select a machine",
        display["Machine"].tolist(),
    )

    selected = summary[
        summary["machine"] == selected_machine
    ].iloc[0]

    history = hourly[
        hourly["machine"] == selected_machine
    ].copy().sort_values("hour")

    latest = selected["p_functioning_last_hour"]

    lowest = selected[
        "min_p_functioning_after_first_alert"
    ]

    a, b, c = st.columns(3)

    a.metric(
        "Compromise Level",
        str(selected["compromise_level"]).title(),
    )

    b.metric(
        "Latest Functioning",
        f"{latest * 100:.4f}%"
        if pd.notna(latest) else "N/A",
    )

    c.metric(
        "Lowest Functioning After Alert",
        f"{lowest * 100:.4f}%"
        if pd.notna(lowest) else "N/A",
    )

    history["Functioning (%)"] = history["p_functioning"] * 100
    fig = px.line(
        history,
        x="hour",
        y="Functioning (%)",
        title=f"Machine Functioning Over Time",
        labels={"hour": "LANL Dataset Hour"},
    )

    fig.update_traces(connectgaps=False)
    fig.update_yaxes(range=[0, 100])

    fig.add_hline(
        y=1,
        line_dash="dash",
        line_color="red",
        annotation_text="Unusually Quiet Threshold",
    )

    st.plotly_chart(fig, use_container_width=True)

    # Actual activity versus baseline
    fig = px.line(
        history,
        x="hour",
        y=["activity", "baseline_activity"],
        title=f"Observed Logon Activity vs. Baseline",
        labels={
            "hour": "LANL Dataset Hour",
            "value": "Logon Activity",
            "variable": "Activity Type",
        },
    )

    st.plotly_chart(fig, use_container_width=True)

    #Alerts over time
    fig = px.bar(
        history,
        x="hour",
        y="alerts",
        title=f"Machine Alerts Over Time",
        labels={
            "hour": "LANL Dataset Hour",
            "alerts": "Alert Count",
        },
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Compromise levels represent model alert tiers, "
        "not confirmed machine compromise. Functionality "
        "scores measure logon activity relative to a "
        "historical baseline and do not prove whether "
        "a machine is functioning correctly."
    )
"""Display saved LSTM predictions in the Streamlit dashboard."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

BEHAVIORS = {
    "New destination computer": "f_dst_new",
    "New computer connection": "f_edge_new",
    "New source computer": "f_src_new",
    "Rapid authentication (60 sec)": "rapid_login",
    "Many recent new destinations": "many_new_destinations",
}

@st.cache_data(show_spinner="Loading LSTM predictions...")
def load_predictions(
    prediction_path,
    prediction_modified,
    info_path,
    info_modified,
):
    predictions = pd.read_csv(prediction_path)

    predictions = predictions.rename(
        columns={"score": "attack_score"},
    )
    info = pd.read_csv(info_path, dtype=str)

    thresholds = {
        float(row["key"].replace("fpr_", "")): float(row["value"])
        for _, row in info.iterrows()
        if row["section"] == "thresholds"
    }

    required = {
        "f_dst_new",
        "f_edge_new",
        "f_src_new",
        "event_id",
        "label",
        "attack_score",
        "src_user",
        "src_comp",
        "dst_comp",
        "auth_type",
        "time",
        "seconds_since_previous",
        "f_new_rate",
    }
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(
            f"Missing prediction columns: {sorted(missing)}"
        )

    predictions["rapid_login"] = (
        predictions["seconds_since_previous"] <= 60
    ).astype(int)
    predictions["many_new_destinations"] = (
        predictions["f_new_rate"] >= 0.5
    ).astype(int)
    total_events = len(predictions)
    known_attacks = int((predictions["label"] == 1).sum())

    summary = {
        "split": 2,
        "total_scored_events": total_events,
        "known_red_team_events": known_attacks,
        "other_events": total_events - known_attacks,
        "thresholds": thresholds,
    }
    return predictions, summary

def render_model_results(selected_split, model="aaron"):

    PRED_FILE = (
        ROOT / "output" / f"lstm_predictions_{model}.csv"
    )
    META_FILE = (
        ROOT / "output" / f"machine_{model}" / "run_info.csv"
    )

    st.divider()

    st.subheader("LSTM Attack Detection Results")

    if selected_split != 2:
        st.info(
            "Model predictions currently cover the Testing "
            "dataset only. Select Testing above."
        )
        return

    if not PRED_FILE.exists() or not META_FILE.exists():
        st.info(
            "Predictions have not been exported yet. "
            "Run `run_pipeline.py` (it scores both models and "
            "exports these files) to generate the model results."
        )
        return

    try:
        df, summary = load_predictions(
            str(PRED_FILE),
            PRED_FILE.stat().st_mtime_ns,
            str(META_FILE),
            META_FILE.stat().st_mtime_ns,
        )

    except (
        OSError,
        ValueError,
        KeyError,
        json.JSONDecodeError,
    ) as error:
        st.error(f"Unable to load predictions: {error}")
        return

    if int(summary["split"]) != 2:
        st.error(
            "Prediction file is not from the testing dataset."
        )
        return

    thresholds = {
        float(key): float(value)
        for key, value in summary["thresholds"].items()
    }

    options = sorted(thresholds)

    default_index = min(
        range(len(options)),
        key=lambda i: abs(options[i] - 0.001),
    )

    selected_fpr = st.selectbox(
        "Detection setting",
        options,
        index=default_index,
        format_func=lambda value: f"Target FPR {value:g}",
    )

    threshold = thresholds[selected_fpr]

    known_attack = df["label"] == 1

    flagged = df["attack_score"] >= threshold

    detected = int(
        (known_attack & flagged).sum()
    )

    missed = int(
        (known_attack & ~flagged).sum()
    )

    unconfirmed = int(
        (~known_attack & flagged).sum()
    )

    total_known = int(
        summary["known_red_team_events"]
    )

    if int(known_attack.sum()) != total_known:
        st.error(
            "Some known red-team predictions are missing. "
            "Regenerate the prediction export."
        )
        return

    recall = (
        detected / total_known
        if total_known > 0
        else float("nan")
    )

    other_events = int(summary["other_events"])

    not_flagged_other = other_events - unconfirmed

    if not_flagged_other < 0:
        st.error("The prediction counts are inconsistent.")
        return

    # Dashboard summary metrics
    total_events = int(summary["total_scored_events"])

    def format_percentage(count, total):
        return f"{count / total:.3%}" if total > 0 else "N/A"

    a, b, c = st.columns(3)

    a.metric(
        "Total Test Events",
        f"{total_events:,}",
    )

    b.metric(
        "Known Attack Detection Rate",
        format_percentage(detected, total_known),
    )

    c.metric(
        "Known Attacks vs Total Events",
        format_percentage(total_known, total_events),
    )

    st.subheader("Detection Outcome Summary")

    a, b, c, d = st.columns(4)

    a.metric(
        ":color[True Positives (TP)]{foreground='#00E676'}",
        f":color[{detected:,}]{{foreground='#00E676'}}",
    )
    a.caption(
        f"{format_percentage(detected, total_known)} of known attacks"
    )

    b.metric(
        ":color[False Positives (FP)]{foreground='#FF9100'}",
        f":color[{unconfirmed:,}]{{foreground='#FF9100'}}",
    )
    b.caption(
        f"{format_percentage(unconfirmed, other_events)} of unmatched events"
    )

    c.metric(
        ":color[False Negatives (FN)]{foreground='#FF1744'}",
        f":color[{missed:,}]{{foreground='#FF1744'}}",
    )
    c.caption(
        f"{format_percentage(missed, total_known)} of known attacks"
    )

    d.metric(
        ":color[True Negatives (TN)]{foreground='#00E5CC'}",
        f":color[{not_flagged_other:,}]{{foreground='#00E5CC'}}",
    )
    d.caption(
        f"{format_percentage(not_flagged_other, other_events)} of unmatched events"
    )

    st.caption(
        "*FP and TN are based on available LANL labels. "
        "Unmatched events are not independently verified as benign"
    )

    st.caption(f"Detection threshold {threshold:.4f}")

    # Authentication behavior heatmap
    st.subheader(
        "Authentication Behavior in AI Detection Results"
    )

    st.write("Compare authentication behaviors across detection outcomes.")

    groups = {
        "Known attacks detected (TP)": df[
            known_attack & flagged
        ],
        "Known attacks missed (FN)": df[
            known_attack & ~flagged
        ],
        "Unconfirmed alerts (FP)": df[
            ~known_attack & flagged
        ],
        "Unflagged unmatched events (TN)": df[
            ~known_attack & ~flagged
        ],
    }

    columns = list(groups.keys())

    heatmap_values = []
    heatmap_labels = []
    heatmap_hover = []
    for behavior_name, feature_column in BEHAVIORS.items():

        values_row = []
        labels_row = []
        hover_row = []

        for group_name, events in groups.items():

            total = len(events)

            count = int(
                (events[feature_column] == 1).sum()
            )

            if total > 0:

                percentage = 100 * count / total

                values_row.append(percentage)

                labels_row.append(
                    f"{percentage:.1f}%"
                )

                hover_row.append(
                    f"{behavior_name}<br>"
                    f"{group_name}<br>"
                    f"{count:,} of {total:,} events "
                    f"({percentage:.1f}%)"
                )

            else:

                values_row.append(None)
                labels_row.append("N/A")

                hover_row.append(
                    f"{behavior_name}<br>"
                    f"{group_name}<br>"
                    "No events in this category"
                )

        heatmap_values.append(values_row)
        heatmap_labels.append(labels_row)
        heatmap_hover.append(hover_row)

    fig = go.Figure(
        go.Heatmap(
            z=heatmap_values,
            x=columns,
            y=list(BEHAVIORS.keys()),
            text=heatmap_labels,
            texttemplate="%{text}",
            customdata=heatmap_hover,
            hovertemplate="%{customdata}<extra></extra>",
            colorscale="Blues",
            zmin=0,
            zmax=100,
            colorbar=dict(
                title="% of events"
            ),
            xgap=3,
            ygap=3,
            hoverongaps=False,
        )
    )

    fig.update_layout(
        height=370,
        margin=dict(
            l=0,
            r=0,
            t=18,
            b=10,
        ),
        xaxis=dict(side="top"),
        yaxis=dict(autorange="reversed"),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.caption("Darker blue = more frequent behavior | N/A = no events")

    # Flagged user activity
    st.divider()
    st.subheader("Flagged User Activity")

    flagged_events = df.loc[
        flagged, ["src_user", "time", "label", "attack_score"]
    ].copy()
    total_users = df["src_user"].nunique()
    flagged_users = flagged_events["src_user"].nunique()

    known_users = df.loc[
        known_attack, "src_user"
    ].nunique()

    detected_known_users = flagged_events.loc[
        flagged_events["label"] == 1, "src_user"
    ].nunique()
    a, b, c = st.columns(3)

    a.metric(
        ":color[Total Evaluated Users]{foreground='#40C4FF'}",
        f":color[{total_users:,}]{{foreground='#40C4FF'}}",
    )

    b.metric(
        ":color[Flagged Users]{foreground='#FF9100'}",
        f":color[{flagged_users:,}]{{foreground='#FF9100'}}",
    )

    c.metric(
        ":color[Red-Team Users Detected]{foreground='#00E676'}",
        f":color[{detected_known_users}/{known_users}]{{foreground='#00E676'}}"
    )

    if flagged_events.empty:
        st.info("No users flagged at the selected threshold.")
    else:
        # User-level alert summary
        user_summary = (
            flagged_events.groupby("src_user")
            .agg(
                Alerts=("attack_score", "size"),
                Known_Attacks_Detected=("label", "sum"),
                Highest_Score=("attack_score", "max"),
            )
            .reset_index()
            .rename(columns={
                "src_user": "User",
                "Known_Attacks_Detected": "Known Attacks Detected",
                "Highest_Score": "Highest Score",
            })
            .sort_values("Alerts", ascending=False)
        )
        st.subheader("Flagged Users Summary")

        st.dataframe(
            user_summary,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Highest Score":
                    st.column_config.NumberColumn(
                        format="%.6f"
                    ),
            },
        )

        # Flagged users versus time
        st.subheader("Flagged Users vs. Time")

        alert_type = st.selectbox(
            "Activity to display",
            [
                "All flagged events",
                "Known attacks detected",
                "Unconfirmed alerts",
            ],
        )
        activity = flagged_events.copy()

        if alert_type == "Known attacks detected":
            activity = activity[activity["label"] == 1]
        elif alert_type == "Unconfirmed alerts":
            activity = activity[activity["label"] == 0]

        if activity.empty:
            st.info("No events in this category.")
        else:
            top_n = st.slider(
                "Maximum number of users",
                min_value=5,
                max_value=50,
                value=15,
                step=5,
            )

            top_users = (
                activity["src_user"]
                .value_counts()
                .head(top_n)
                .index
            )

            activity = activity[
                activity["src_user"].isin(top_users)
            ].copy()

            activity["day"] = (
                activity["time"] // 86400
            ).astype(int)

            heatmap = pd.crosstab(
                activity["src_user"],
                activity["day"],
            )

            all_days = range(
                int(df["time"].min() // 86400),
                int(df["time"].max() // 86400) + 1,
            )

            heatmap = heatmap.reindex(
                index=top_users,
                columns=all_days,
                fill_value=0,
            )

            fig = go.Figure(
                go.Heatmap(
                    z=heatmap.to_numpy(),
                    x=heatmap.columns.tolist(),
                    y=heatmap.index.tolist(),
                    colorscale=[
                        [0.0, "#182232"],
                        [0.25, "#784719"],
                        [0.5, "#C66A12"],
                        [0.75, "#FF9100"],
                        [1.0, "#FFD180"],
                    ],
                    colorbar=dict(title="Alerts"),
                    hovertemplate=(
                        "User: %{y}<br>"
                        "Dataset day: %{x}<br>"
                        "Flagged events: %{z}"
                        "<extra></extra>"
                    ),
                    xgap=2,
                    ygap=2,
                    zmin=0,
                )
            )

            fig.update_layout(
                height=max(400, len(heatmap) * 25 + 100),
                xaxis_title="LANL Dataset Day (0-based)",
                yaxis_title="Source User",
                yaxis=dict(autorange="reversed"),
                xaxis=dict(dtick=1),
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Brighter orange indicates more flagged events. "
                "Time represents when authentication activity "
                "occurred in the LANL dataset, not model "
                "detection latency."
            )
from pathlib import Path
import json
import streamlit as st
from model_results import render_model_results
from machine_results import render_machine_results

LOGO = Path(__file__).resolve().parent / "assets" / "lateral_eye_logo.png"
st.set_page_config(
    page_title="Lateral Eye",
    page_icon=str(LOGO),
    layout="wide",
)

logo_col, title_col = st.columns([1, 7])
with logo_col:
    st.image(str(LOGO), width=180)
with title_col:
    st.title("Lateral Eye")
    st.write("AI-powered authentication threat detection")
model_names = {
    "aaron": "ARGUS",
    "v4": "LYNCEUS",
}

selected_model = st.selectbox(
    "Select Detection Model",
    ["aaron", "v4"],
    format_func=lambda x: model_names[x],
)

# Read the saved LSTM testing summary instead of the large dataset (one per model)
SUMMARY_FILE = (
    Path(__file__).resolve().parents[1]
    / "output"
    / f"lstm_predictions_{selected_model}_summary.json"
)

if not SUMMARY_FILE.exists():
    st.error(f"Model summary not found: {SUMMARY_FILE}")
    st.stop()

with SUMMARY_FILE.open("r", encoding="utf-8") as file:
    summary = json.load(file)

# Dashboard displays held-out testing results
split = 2

total_events = int(summary["total_scored_events"])
known_attacks = int(summary["known_red_team_events"])
other_events = int(summary["other_events"])

st.subheader("Authentication Activity Overview")
col1, col2, col3 = st.columns(3)
col1.metric("Total Authentication Events", f"{total_events:,}")
col2.metric("Known Red-Team Events", f"{known_attacks:,}")
col3.metric("No Known Attack Match", f"{other_events:,}")

st.caption(
    "Other events have no known red-team match. "
    "They are not necessarily verified benign"
)

render_model_results(split, selected_model) 
render_machine_results(selected_model)
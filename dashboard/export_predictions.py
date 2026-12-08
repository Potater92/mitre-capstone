"""Prepare scored events for the Streamlit dashboard (model_results.py).

This does NOT run any model. score_new_data.py already scored the events; this script validates that file,
puts the columns in the order the dashboard expects, and writes

    <output-dir>/lstm_predictions_<name>.csv
    <output-dir>/lstm_predictions_<name>_summary.json   (event totals shown at the top of app.py)

Keep EVERY scored event. The dashboard computes its totals, true negatives and the "unflagged" column of
the behavior heatmap from the full file, so trimming it to alerts only would make those numbers wrong.

Example:
    python export_predictions.py --events results/aaron/scored_events.csv --name aaron --output-dir output
"""
import argparse
import json
from pathlib import Path

import pandas as pd

REQUIRED = [
    "event_id", "time", "src_user", "src_comp", "dst_comp", "auth_type",
    "label", "score",
    "f_dst_new", "f_edge_new", "f_src_new", "f_new_rate", "seconds_since_previous",
]
OPTIONAL = ["logon_type", "f_same"]
OUT_ORDER = [
    "event_id", "time", "src_user", "src_comp", "dst_comp", "auth_type", "logon_type", "label",
    "attack_score", "f_dst_new", "f_edge_new", "f_src_new", "f_same", "seconds_since_previous", "f_new_rate",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", required=True, help="scored_events.csv written by score_new_data.py")
    ap.add_argument("--name", required=True, help="model name used in the dashboard, e.g. aaron or v4")
    ap.add_argument("--output-dir", default="output")
    args = ap.parse_args()

    header = pd.read_csv(args.events, nrows=0).columns
    missing = [c for c in REQUIRED if c not in header]
    if missing:
        raise SystemExit(
            f"{args.events} is missing {missing}. Use the current score_new_data.py, which writes the "
            "dashboard columns (event_id, f_dst_new, f_edge_new, f_src_new, f_new_rate, seconds_since_previous)."
        )

    df = pd.read_csv(args.events, usecols=[c for c in REQUIRED + OPTIONAL if c in header])
    df = df.rename(columns={"score": "attack_score"})
    if df.empty:
        raise SystemExit("No scored events to export.")
    if not df["attack_score"].between(0, 1).all():
        raise SystemExit("attack_score has values outside [0, 1]; is --events really a scored_events file?")
    if not df["label"].isin([0, 1]).all():
        raise SystemExit("label must be 0/1.")

    df = df[[c for c in OUT_ORDER if c in df.columns]].sort_values(["time", "src_user", "event_id"])
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"lstm_predictions_{args.name}.csv"
    df.to_csv(out, index=False)

    known = int(df["label"].sum())
    summary = {                      # split 2 = the held-out test split, the only one the dashboard shows
        "split": 2,
        "total_scored_events": int(len(df)),
        "known_red_team_events": known,
        "other_events": int(len(df)) - known,
    }
    summary_path = out_dir / f"lstm_predictions_{args.name}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"wrote {out}: {len(df):,} events, {int(df['label'].sum())} labelled red team, "
          f"{df['src_user'].nunique():,} users, {out.stat().st_size / 1e6:,.0f} MB")
    if df["label"].sum() == 0:
        print("Warning: no red team labels in this data. The dashboard will show 0 known attacks. "
              "Pass --redteam to prepare_data.py (or use a CSV that already has labels).")


if __name__ == "__main__":
    main()

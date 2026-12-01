
"""Turn scored events into machine-level CSV tables for the dashboard.

How to run:
    python machine_scores.py --events scored_events_v4.csv --model model/supervised_lstm_v4.pt --activity ../../data/host_activity_hourly.csv --out-dir export            

Inputs
    --events    scored_events.csv from score_new_data.py
                Required columns: time, src_user, src_comp, dst_comp, score
    --model     Saved PyTorch model bundle, used to read alert thresholds
    --activity  OPTIONAL host_activity_hourly.csv from host_activity_counts.py

Outputs (in --out-dir)
    machine_hourly.csv   One row per machine per hour
    machine_summary.csv  One row per machine that had at least one alert
    run_info.csv         Thresholds, tier definitions, parameters, time ranges,
                         and caveats

Both confidences are heuristics, not calibrated probabilities:

  * compromise_tier:
      0-3 = event score below / above the model's thresholds for
      1e-2, 1e-3, 1e-4 false positive rates.

  * p_functioning:
      Poisson lower-tail probability of this machine's logon activity
      against its own median hour-of-day baseline.

Usage
    python machine_scores.py --events scored_events.csv
        --model models/supervised_lstm.pt
        --activity host_activity_hourly.csv
        --out-dir exports
"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import poisson


HOUR = 3600

TIER_NAMES = ["none", "low", "medium", "high"]

ROLL_HOURS = 3
MIN_LAMBDA = 1.0
MIN_BASELINE_DAYS = 3
QUIET_P = 0.01


# ---------------------------------------------------------------------
# Threshold loading
# ---------------------------------------------------------------------

def load_thresholds(model_path):
    """Load alert thresholds from the saved PyTorch model bundle."""

    ckpt = torch.load(
        model_path,
        map_location="cpu",
        weights_only=False
    )

    return {
        float(k): float(v)
        for k, v in ckpt["thresholds"].items()
    }


# ---------------------------------------------------------------------
# Compromise tables
# ---------------------------------------------------------------------

def compromise_tables(events, cuts):
    """Generate hourly and per-machine compromise tables."""

    ev = events[events["score"] >= cuts[0]].copy()

    ev["hour"] = (ev["time"] // HOUR).astype(int)
    ev["event_id"] = np.arange(len(ev))

    cols = ["event_id", "hour", "score", "src_user"]

    src = ev[cols].assign(
        machine=ev["src_comp"],
        role="source"
    )

    nz = ev["dst_comp"] != ev["src_comp"]

    dst = ev.loc[nz, cols].assign(
        machine=ev.loc[nz, "dst_comp"],
        role="target"
    )

    both = pd.concat([src, dst], ignore_index=True)

    def role_max(by):
        r = both.pivot_table(
            index=by,
            columns="role",
            values="score",
            aggfunc="max"
        )

        r = r.reindex(columns=["source", "target"])
        r.columns = ["max_score_source", "max_score_target"]

        return r

    hourly = (
        both.groupby(["machine", "hour"])
        .agg(
            alerts=("event_id", "nunique"),
            alerted_users=("src_user", "nunique"),
            max_score=("score", "max")
        )
        .join(role_max(["machine", "hour"]))
        .reset_index()
    )

    hourly["compromise_tier"] = np.digitize(
        hourly["max_score"],
        cuts
    )

    summary = (
        both.groupby("machine")
        .agg(
            alerts=("event_id", "nunique"),
            alerted_users=("src_user", "nunique"),
            max_score=("score", "max"),
            first_alert_hour=("hour", "min"),
            last_alert_hour=("hour", "max")
        )
        .join(role_max("machine"))
        .join(
            hourly.groupby("machine")
            .size()
            .rename("hours_with_alerts")
        )
        .reset_index()
    )

    summary["compromise_tier"] = np.digitize(
        summary["max_score"],
        cuts
    )

    summary["compromise_level"] = np.array(TIER_NAMES)[
        summary["compromise_tier"]
    ]

    return hourly, summary



def functioning_grid(
    activity_path,
    machines,
    base_h0,
    score_h0,
    score_h1
):
    """Generate machine-hour activity and functioning estimates."""

    a = pd.read_csv(activity_path)

    if a["hour"].max() < score_h1 - 1:
        print(
            f"Warning: activity file ends at hour {a['hour'].max()} "
            f"but scoring runs to hour {score_h1 - 1}. "
            "Missing hours are being treated as silence."
        )

    a = a[a["machine"].isin(machines)]

    wide = (
        a.groupby(["machine", "hour"])["logons"]
        .sum()
        .unstack(fill_value=0)
    )

    wide = wide.reindex(
        index=machines,
        columns=range(score_h1),
        fill_value=0
    )

    obs = wide.to_numpy(np.float64)

    # Hour-of-day baseline
    lam = np.zeros((len(machines), 24))

    for hod in range(24):
        cols = [
            h for h in range(base_h0, score_h0)
            if h % 24 == hod
        ]

        if len(cols) >= MIN_BASELINE_DAYS:
            lam[:, hod] = np.median(
                obs[:, cols],
                axis=1
            )

    lam_h = lam[:, np.arange(score_h1) % 24]

    def roll(x, k):
        c = np.cumsum(x, axis=1)
        out = c.copy()
        out[:, k:] = c[:, k:] - c[:, :-k]
        return out

    obs_r = roll(obs, ROLL_HOURS)
    lam_r = roll(lam_h, ROLL_HOURS)

    ok = lam_r >= MIN_LAMBDA

    p = np.where(
        ok,
        poisson.cdf(
            obs_r,
            np.where(ok, lam_r, 1.0)
        ),
        np.nan
    )

    hours = np.arange(score_h0, score_h1)

    nm = len(machines)
    nh = len(hours)

    grid = pd.DataFrame({
        "machine": np.repeat(
            np.asarray(machines, dtype=object),
            nh
        ),
        "hour": np.tile(hours, nm),
        "activity": obs[:, score_h0:].ravel(),
        "baseline_activity": lam_h[:, score_h0:].ravel(),
        "p_functioning": p[:, score_h0:].ravel()
    })

    grid["functioning_status"] = np.select(
        [
            grid["p_functioning"].isna(),
            grid["p_functioning"] < QUIET_P
        ],
        [
            "insufficient_data",
            "unusually_quiet"
        ],
        default="normal"
    )

    return grid


# ---------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------

def write_csv(df, out_dir, name):
    """Write a DataFrame to CSV."""

    path = out_dir / f"{name}.csv"

    df.to_csv(path, index=False)

    print(f"Wrote {path} ({len(df):,} rows)")




def write_run_info(
    out_dir,
    args,
    thresholds,
    fprs,
    score_h0,
    score_h1
):
    """Write run metadata as a two-column CSV."""

    rows = []

    def add(section, key, value):
        rows.append({
            "section": section,
            "key": key,
            "value": str(value)
        })

    # General information
    add("metadata", "created", datetime.now().isoformat(timespec="seconds"))
    add("inputs", "events", args.events)
    add("inputs", "activity", args.activity or "")
    add("inputs", "model", args.model)

    # Thresholds
    for fpr in fprs:
        add(
            "thresholds",
            f"fpr_{fpr:g}",
            thresholds[fpr]
        )

    # Compromise tier definitions
    add(
        "tiers",
        "0",
        "no alert (score below the 1e-2 FPR threshold)"
    )

    for i, fpr in enumerate(fprs):
        add(
            "tiers",
            str(i + 1),
            f"score >= threshold for FPR {fpr:g}"
        )

    # Time range
    add("time_range", "first_scored_hour", score_h0)
    add("time_range", "last_scored_hour", score_h1 - 1)
    add(
        "time_range",
        "time_unit",
        "seconds since the start of the dataset; hour = time // 3600"
    )

    # Functioning parameters
    if args.activity:
        add("functioning", "baseline_start_hour", args.baseline_start_hour)
        add("functioning", "baseline_end_hour", score_h0 - 1)
        add("functioning", "rolling_window_hours", ROLL_HOURS)
        add("functioning", "min_expected_logons", MIN_LAMBDA)
        add("functioning", "min_baseline_days", MIN_BASELINE_DAYS)
        add("functioning", "unusually_quiet_if_p_below", QUIET_P)
    else:
        add("functioning", "status", "not computed")

    # Caveats
    notes = [
        "compromise_tier is an alert level, not a calibrated probability.",
        "source role = where the alerted session started.",
        "target role = host that was accessed.",
        "p_functioning measures logon activity, not proof a system works correctly.",
        "machines with an all-zero or thin baseline get insufficient_data.",
        "the baseline period may include red team activity; medians reduce but do not remove its effect."
    ]

    for i, note in enumerate(notes, start=1):
        add("notes", f"note_{i}", note)

    info = pd.DataFrame(
        rows,
        columns=["section", "key", "value"]
    )

    write_csv(info, out_dir, "run_info")


def main():

    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    ap.add_argument("--events", required=True)

    ap.add_argument(
        "--model",
        default="models/supervised_lstm.pt"
    )

    ap.add_argument(
        "--activity",
        default=None,
        help="host_activity_hourly.csv (optional)"
    )

    ap.add_argument(
        "--score-from",
        type=float,
        default=None,
        help="Seconds; default = first scored event"
    )

    ap.add_argument(
        "--score-to",
        type=float,
        default=None,
        help="Seconds; default = last scored event"
    )

    ap.add_argument(
        "--baseline-start-hour",
        type=int,
        default=0
    )

    ap.add_argument(
        "--all-machines",
        action="store_true",
        help="Include every machine in the activity file"
    )

    ap.add_argument(
        "--out-dir",
        default="exports"
    )

    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load thresholds
    thr = load_thresholds(args.model)

    fprs = sorted(thr, reverse=True)
    cuts = [thr[f] for f in fprs]

    if cuts != sorted(cuts):
        raise SystemExit(
            f"Thresholds are not increasing as FPR decreases: {thr}"
        )

    # Load scored events
    events = pd.read_csv(
        args.events,
        usecols=[
            "time",
            "src_user",
            "src_comp",
            "dst_comp",
            "score"
        ]
    )

    score_t0 = (
        args.score_from
        if args.score_from is not None
        else events["time"].min()
    )

    score_t1 = (
        args.score_to
        if args.score_to is not None
        else events["time"].max() + 1
    )

    score_h0 = int(score_t0 // HOUR)
    score_h1 = int(np.ceil(score_t1 / HOUR))

    events = events[
        (events["time"] >= score_t0) &
        (events["time"] < score_t1)
    ]

    print(
        f"{len(events):,} scored events, "
        f"hours {score_h0}..{score_h1 - 1}"
    )

    # Compromise calculations
    hourly_alerts, summary = compromise_tables(events, cuts)

    print(
        f"{len(summary):,} machines with at least one alert"
    )

    # Functioning calculations
    if args.activity:

        machines = set(summary["machine"])

        if args.all_machines:
            machines |= set(
                pd.read_csv(
                    args.activity,
                    usecols=["machine"]
                )["machine"]
            )

        machines = sorted(machines)

        grid = functioning_grid(
            args.activity,
            machines,
            args.baseline_start_hour,
            score_h0,
            score_h1
        )

        hourly = grid.merge(
            hourly_alerts,
            on=["machine", "hour"],
            how="left"
        )

    else:

        hourly = hourly_alerts.copy()

        for c in [
            "activity",
            "baseline_activity",
            "p_functioning"
        ]:
            hourly[c] = np.nan

        hourly["functioning_status"] = "not_computed"

    # Fill missing alert values
    for c in [
        "alerts",
        "alerted_users",
        "compromise_tier"
    ]:
        hourly[c] = hourly[c].fillna(0).astype(int)

    hourly["compromise_level"] = np.array(TIER_NAMES)[
        hourly["compromise_tier"]
    ]

    hourly["bucket_start"] = hourly["hour"] * HOUR
    hourly["day"] = hourly["hour"] // 24
    hourly["hour_of_day"] = hourly["hour"] % 24

    hourly = hourly[[
        "machine",
        "hour",
        "bucket_start",
        "day",
        "hour_of_day",
        "compromise_tier",
        "compromise_level",
        "max_score",
        "max_score_source",
        "max_score_target",
        "alerts",
        "alerted_users",
        "activity",
        "baseline_activity",
        "p_functioning",
        "functioning_status"
    ]].sort_values(["machine", "hour"])

    # Per-machine functioning summary
    if args.activity:

        g = hourly[
            hourly["machine"].isin(summary["machine"])
        ].merge(
            summary[["machine", "first_alert_hour"]],
            on="machine"
        )

        after = g[
            g["hour"] >= g["first_alert_hour"]
        ]

        last = (
            g.sort_values("hour")
            .groupby("machine")
            .tail(1)
            .set_index("machine")
        )

        summary = summary.merge(
            after.groupby("machine")["p_functioning"]
            .min()
            .rename("min_p_functioning_after_first_alert"),
            on="machine",
            how="left"
        )

        summary["p_functioning_last_hour"] = (
            summary["machine"].map(last["p_functioning"])
        )

        summary["functioning_status_last_hour"] = (
            summary["machine"].map(last["functioning_status"])
        )

    summary = summary.sort_values(
        ["compromise_tier", "max_score"],
        ascending=False
    )

    # Write CSV outputs
    write_csv(hourly, out_dir, "machine_hourly")
    write_csv(summary, out_dir, "machine_summary")

    write_run_info(
        out_dir,
        args,
        thr,
        fprs,
        score_h0,
        score_h1
    )

    print("\nCSV export complete.")


if __name__ == "__main__":
    main()


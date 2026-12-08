"""Score new authentication data with a saved supervised LSTM bundle.

Usage::

    python score_new_data_features.py --data ../../data/auth_attack_final.csv --score-from 1123200 --out scored_events_features.csv

The input file and output name can be changed when running this script on its
own. ``--score-from`` is the time (in seconds) where the test split starts.

Input CSV: same format as ``auth_attack_final.csv``, i.e. LogOn events only, with
automated/machine accounts already removed. Required columns: ``time``,
``src_user``, ``src_comp``, ``dst_comp``, ``auth_type``, ``logon_type``. A
``label`` column is optional; if present, recall and false alerts are reported
too. ``split`` is ignored.

Include some history before ``--score-from`` (a few days is plenty). That history
feeds the per-user features (new destination, events in the last hour, ...) and
the LSTM window, but only events with ``time >= --score-from`` are scored and
reported.

Keep this file in the same folder as ``per_user_lstm_supervised_features.py``,
which defines the model and preprocessing and must be the same version used for
training.
"""
import argparse
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import per_user_lstm_supervised_features as m

REQUIRED = ["time", "src_user", "src_comp", "dst_comp", "auth_type", "logon_type"]
ID_COLS = ["time", "src_user", "src_comp", "dst_comp", "auth_type", "logon_type"]
SCORE_SPLIT = 1   # arbitrary split id used to mark the rows being scored (v4-style make_windows)


def load_model(path):
    """Load the bundle and configure the training module to match what the model was trained with."""
    needed = ["EMB_DIMS", "FEATS", "COL_EVENT", "add_features", "build_vocabs"]
    missing = [n for n in needed if not hasattr(m, n)]
    if missing:
        raise SystemExit(
            f"{m.__file__} is not the version of the training script that produced this model "
            f"(missing {missing}). Point the import at the file you trained with."
        )
    # weights_only=False because the bundle holds dicts / numpy arrays; only load files you trust
    ckpt = torch.load(path, map_location=m.device, weights_only=False)

    # The model class and window builder read these module-level settings
    m.FEATS = list(ckpt["feats"])
    m.COL_EVENT = list(ckpt["col_event"])
    m.WINDOW = ckpt["window"]
    m.EMB_DIMS = list(ckpt["emb_dims"])
    m.HIDDEN = ckpt["hidden"]
    m.LAYERS = ckpt["layers"]
    m.DROPOUT = ckpt["dropout"]

    model = m.SupervisedAttackLSTM(ckpt["vocab_sizes"]).to(m.device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def load_new_data(path):
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    has_labels = m.COL_LABEL in df.columns
    if not has_labels:
        df[m.COL_LABEL] = 0
    df = df.sort_values([m.COL_USER, m.COL_TIME], kind="stable").reset_index(drop=True)
    return m.add_features(df), has_labels


def score(df, model, ckpt, score_from=None):
    """Return a dataframe of scored events (``time >= score_from``) with a ``score`` column.

    Works with both ``make_windows`` styles:

    - ``make_windows(df, vocabs)``: one sample per row (original version)
    - ``make_windows(df, vocabs, target_split)``: only rows whose ``split`` equals
      ``target_split`` (v4)
    """
    keep = np.ones(len(df), bool) if score_from is None else df[m.COL_TIME].to_numpy() >= score_from
    if not keep.any():
        raise SystemExit("No events at or after --score-from; nothing to score.")

    # Windows and features use ALL rows as history; only the `keep` rows become scored samples
    if "target_split" in inspect.signature(m.make_windows).parameters:
        # Overwrite any `split` column from the CSV: rows to score get SCORE_SPLIT, the rest are history
        df[m.COL_SPLIT] = np.where(keep, SCORE_SPLIT, -1)
        X, F, _ = m.make_windows(df, ckpt["vocabs"], SCORE_SPLIT)   # already only the scored rows
    else:
        X, F, _ = m.make_windows(df, ckpt["vocabs"])
        X, F = X[keep], F[keep]
    F = ((F - ckpt["mu"]) / ckpt["sd"]).astype(np.float32)
    scores = m.predict_probs(model, X, F, np.zeros(len(X), np.float32))

    # Additional behavioral features for the dashboard
    df["seconds_since_previous"] = (
        df.groupby(m.COL_USER)[m.COL_TIME]
        .diff()
        .fillna(1e5)
    )
    dashboard_features = [
        "f_dst_new",
        "f_edge_new",
        "f_src_new",
        "f_same",
        "seconds_since_previous",
        "f_new_rate",
    ]
    out = df.loc[
        keep,
        ID_COLS + [m.COL_LABEL] + dashboard_features
    ].reset_index(drop=True)
    out = out.rename_axis("event_id").reset_index()
    if len(out) != len(scores):
        raise RuntimeError(f"{len(scores)} scores for {len(out)} events; windows and rows are misaligned")
    out["score"] = scores
    return out


def user_summary(out, thr):
    g = out.groupby(m.COL_USER)
    summary = g.agg(events=("score", "size"), max_score=("score", "max"))
    alerts = out[out["score"] >= thr]
    summary["alerts"] = alerts.groupby(m.COL_USER).size().reindex(summary.index).fillna(0).astype(int)
    summary["first_alert_time"] = alerts.groupby(m.COL_USER)[m.COL_TIME].min().reindex(summary.index)
    return summary.sort_values("max_score", ascending=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(m.ROOT / "analysis" / "ml"/ "model" / "supervised_lstm.pt"))
    ap.add_argument("--data", required=True, help="CSV of new LogOn events")
    ap.add_argument("--score-from", type=float, default=None,
                    help="only score events with time >= this; earlier rows are history/warm-up")
    ap.add_argument("--fpr", type=float, default=1e-3,
                    help="target FPR; picks the matching threshold saved in the model bundle")
    ap.add_argument("--threshold", type=float, default=None, help="override the saved threshold")
    ap.add_argument("--out", default="scored_events_features.csv", help="per-event output; users go to *_users.csv")
    args = ap.parse_args()

    print(f"Using device: {m.device}")
    model, ckpt = load_model(args.model)

    if args.threshold is not None:
        thr = args.threshold
    elif args.fpr in ckpt["thresholds"]:
        thr = ckpt["thresholds"][args.fpr]
    else:
        raise SystemExit(f"No saved threshold for FPR {args.fpr}. Available: {sorted(ckpt['thresholds'])}")
    print(f"Alert threshold: {thr:.4f}")

    df, has_labels = load_new_data(args.data)
    if args.score_from is None:
        print("Warning: --score-from not set; scoring every row, including the start of each user's history.")
    out = score(df, model, ckpt, args.score_from)
    out["alert"] = out["score"] >= thr

    users = user_summary(out, thr)
    out_path = Path(args.out)
    out.sort_values("score", ascending=False).to_csv(out_path, index=False)
    users_path = out_path.with_name(out_path.stem + "_users.csv")
    users.to_csv(users_path)

    n_alert_users = int((users["alerts"] > 0).sum())
    print(f"\nScored {len(out):,} events from {len(users):,} users")
    print(f"Alerts: {int(out['alert'].sum()):,} events across {n_alert_users:,} users")
    print(f"Wrote {out_path} (events, highest score first) and {users_path} (per-user summary)")

    if has_labels:
        y = out[m.COL_LABEL].to_numpy()
        s = out["score"].to_numpy()
        alerts = s >= thr
        n_red = int(y.sum())
        print(f"\nLabels found: {n_red} red team events")
        if n_red:
            tp = int((alerts & (y == 1)).sum())
            fp = int((alerts & (y == 0)).sum())
            print(f"caught {tp}/{n_red} red events | false alerts {fp:,} | "
                  f"actual FPR {fp / (y == 0).sum():.5f}")
            u = m.user_level(out[m.COL_USER].to_numpy(), out[m.COL_TIME].to_numpy(), s, y, thr)
            print(f"user-level: flagged {u['flagged']}/{u['total']} red users | "
                  f"clean users alerted {u['ben_alerted']}/{u['ben_total']}")


if __name__ == "__main__":
    main()


"""
Runs the data preparation, scoring, and machine scoring scripts
for both ARGUS and LYNCEUS, then launches the dashboard.

Pipeline:
    1. prepare_data.py
    2. host_activity_counts.py (optional)
    3. Score ARGUS
    4. Generate ARGUS machine tables
    5. Score LYNCEUS
    6. Generate LYNCEUS machine tables
    7. Launch dashboard

Example:
    python run_pipeline2.py --input data/auth_attack_final2.csv --argus-model analysis/ml/model/supervised_lstm.pt --lynceus-model analysis/ml/model/supervised_lstm_v4.pt --score-from 1123200 --out-dir analysis/ml/export

Example with skipped steps:
    python run_pipeline.py --input data/auth_attack_final2.csv --already-prepared --argus-model analysis/ml/model/supervised_lstm.pt --lynceus-model analysis/ml/model/supervised_lstm_v4.pt --score-from 1123200 --activity data/host_activity_hourly.csv --out-dir analysis/ml/export
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run_step(name, script, args, dry_run):
    cmd = [sys.executable, str(HERE / script), *map(str, args)]

    print(f"\n=== {name} ===")
    print(subprocess.list2cmdline(cmd), flush=True)

    if dry_run:
        return

    t0 = time.time()

    if subprocess.run(cmd).returncode != 0:
        raise SystemExit(
            f"\nStep '{name}' failed. Fix the error above and rerun; "
            "files from earlier steps are kept."
        )

    print(f"({name} finished in {time.time() - t0:.0f}s)")


def main():

    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    ap.add_argument("--input", required=True,
                    help="Raw auth data or cleaned CSV with --already-prepared")

    ap.add_argument("--argus-model", required=True,
                    help="ARGUS saved model bundle")

    ap.add_argument("--lynceus-model", required=True,
                    help="LYNCEUS v4 saved model bundle")

    ap.add_argument("--score-from", type=int, required=True,
                    help="Time (seconds) when scoring starts")

    ap.add_argument("--out-dir", default="results")

    ap.add_argument("--fpr", type=float, default=1e-3,
                    help="Alert threshold FPR")

    # Data preparation
    g = ap.add_argument_group("data preparation")

    g.add_argument("--already-prepared", action="store_true",
                   help="Input is already a cleaned CSV")

    g.add_argument("--redteam", default=None,
                   help="Optional redteam.txt for labels")

    g.add_argument("--sample-percent", type=float, default=5.0,
                   help="Percent of users to keep")

    # Host activity
    a = ap.add_argument_group("host activity")

    a.add_argument("--activity", default=None,
                   help="Existing host_activity_hourly.csv")

    a.add_argument("--skip-activity", action="store_true",
                   help="Skip host activity calculations")

    a.add_argument("--baseline-start-hour", type=int, default=0)

    # Other options
    ap.add_argument("--cleanup", action="store_true",
                    help="Delete cleaned CSV when finished")

    ap.add_argument("--dry-run", action="store_true",
                    help="Print commands without executing")

    args = ap.parse_args()

    out_dir = Path(args.out_dir)

    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Validate inputs
    for label, path in [
        ("input", args.input),
        ("ARGUS model", args.argus_model),
        ("LYNCEUS model", args.lynceus_model),
        ("red team file", args.redteam),
        ("activity file", args.activity)
    ]:
        if path and not Path(path).exists():
            raise SystemExit(f"{label} not found: {path}")

    # --------------------------------------------------
    # 1. Prepare data
    # --------------------------------------------------

    if args.already_prepared:
        clean = Path(args.input)
        print("\n=== 1. Prepare data === skipped")

    else:
        clean = out_dir / "auth_clean.csv"

        step = [
            "--input", args.input,
            "--out", clean,
            "--sample-percent", args.sample_percent
        ]

        if args.redteam:
            step += ["--redteam", args.redteam]

        run_step(
            "1. Prepare data",
            "data/prepare_data.py",
            step,
            args.dry_run
        )

    # --------------------------------------------------
    # 2. Host activity
    # --------------------------------------------------

    activity = None

    if args.activity:
        activity = Path(args.activity)
        print(f"\n=== 2. Host activity === reusing {activity}")

    elif args.skip_activity:
        print("\n=== 2. Host activity === skipped")

    elif args.already_prepared:
        print(
            "\n=== 2. Host activity === skipped: "
            "raw data required. Pass --activity to reuse existing counts."
        )

    else:
        activity = "host_activity_hourly.csv"

        run_step(
            "2. Host activity counts",
            "data/host_activity_counts.py",
            [
                "--input", args.input,
                "--out", activity
            ],
            args.dry_run
        )

    # --------------------------------------------------
    # 3-6. Run both models
    # --------------------------------------------------

    models = {
        "aaron": {
            "model": args.argus_model,
            "script": "analysis/ml/score_new_data_features.py"
        },
        "v4": {
            "model": args.lynceus_model,
            "script": "analysis/ml/score_new_data_v4.py"
        }
    }

    for name, config in models.items():

        print(f"\n{'=' * 55}")
        print(f"RUNNING MODEL: {name.upper()}")
        print(f"{'=' * 55}")

        model_out = out_dir / name

        if not args.dry_run:
            model_out.mkdir(parents=True, exist_ok=True)

        model = config["model"]
        score_script = config["script"]

        # Score events
        scored = model_out / "scored_events.csv"

        step = [
            "--model", model,
            "--data", clean,
            "--score-from", args.score_from,
            "--fpr", args.fpr,
            "--out", scored
        ]

        run_step(
            f"{name}: Score events",
            score_script,
            step,
            args.dry_run
        )

        # Generate machine tables
        step = [
            "--events", scored,
            "--model", model,
            "--score-from", args.score_from,
            "--out-dir", model_out,
            "--baseline-start-hour", args.baseline_start_hour
        ]

        if activity:
            step += ["--activity", activity]

        run_step(
            f"{name}: Machine scores",
            "analysis/ml/machine_scores.py",
            step,
            args.dry_run
        )

    # --------------------------------------------------
    # 7. Cleanup
    # --------------------------------------------------

    if args.cleanup and not args.already_prepared and not args.dry_run:
        clean.unlink(missing_ok=True)

    # --------------------------------------------------
    # 8. Launch dashboard
    # --------------------------------------------------

    if args.dry_run:
        print("\nDry run only: nothing was executed.")
        return

    print("\nBoth models finished successfully.")

    dashboard_script = HERE / "dashboard" / "app.py"

    if not dashboard_script.exists():
        raise SystemExit(f"Dashboard not found: {dashboard_script}")

    print("\n=== 8. Launch Lateral Eye Dashboard ===")

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(dashboard_script)
    ]

    print(subprocess.list2cmdline(cmd), flush=True)

    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

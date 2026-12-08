"""Stream the full LANL ``auth.txt.gz`` and keep only hourly per-machine logon counts.

Nothing is uncompressed to disk and nothing is sampled: every user, including
machine accounts (names ending in ``$``), is counted. The output is a few hundred
MB at most (usually much smaller), instead of the ~78 GB raw file.

Output columns:

- ``hour``: ``time // 3600`` (hours since the start of the dataset)
- ``machine``: the machine name
- ``role``: ``dst`` (logons to the machine) or ``src`` (logons originating
  from the machine)
- ``logons``: number of logons in that hour

Only hours and machines with at least one logon are written. Missing rows mean
zero, so reindex before using the counts.
"""
import gzip
from collections import defaultdict

import requests

URL = "https://lanl.ma.ic.ac.uk/data/cyber1/auth.txt.gz"
LOCAL_GZ = None                 # set to a local path to the .gz to skip the download, e.g. r"auth.txt.gz"
OUT = "host_activity_hourly.csv"
MAX_T = 2_225_000               # match the end of your test split
BUCKET = 3600


def flush(hour, dst, src, out):
    for comp, n in dst.items():
        out.write(f"{hour},{comp},dst,{n}\n")
    for comp, n in src.items():
        out.write(f"{hour},{comp},src,{n}\n")


def run(f, out):
    out.write("hour,machine,role,logons\n")
    cur = None
    dst, src = defaultdict(int), defaultdict(int)
    n_lines = 0
    for line in f:
        n_lines += 1
        if n_lines % 50_000_000 == 0:
            print(f"{n_lines:,} lines read, now at t={cur * BUCKET if cur is not None else 0:,}", flush=True)
        p = line.split(",")
        t = int(p[0])
        if t >= MAX_T:      # the file is sorted by time, so we can stop here
            break
        if p[7] != "LogOn":
            continue
        h = t // BUCKET
        if h != cur:        # the file is time-ordered, so only one hour is held in memory
            if cur is not None:
                flush(cur, dst, src, out)
            cur, dst, src = h, defaultdict(int), defaultdict(int)
        dst[p[4]] += 1
        src[p[3]] += 1
    if cur is not None:
        flush(cur, dst, src, out)
    print(f"done: {n_lines:,} lines read")


if __name__ == "__main__":
    with open(OUT, "w") as out:
        if LOCAL_GZ:
            with gzip.open(LOCAL_GZ, "rt") as f:
                run(f, out)
        else:
            with requests.get(URL, stream=True) as r, gzip.open(r.raw, "rt") as f:
                run(f, out)

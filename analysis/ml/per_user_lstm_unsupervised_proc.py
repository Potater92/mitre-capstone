import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "data" / "proc_attack_final.csv"
COL_TIME = "time"
COL_USER = "user"
COL_COMP = "computer"
COL_PROC = "process"
COL_LABEL = "label"   # used ONLY for evaluation, never for training or checkpointing
COL_SPLIT = "split"

# Context for the event being predicted. These must NOT depend on the target process
# (otherwise the model could read the answer off the features).
CTX = ["f_comp_new", "f_dt", "f_hs", "f_hc", "f_cnt_5m", "f_comp_users"]

WINDOW = 10                   # previous events the LSTM sees
MAX_VOCAB = 20000
MIN_COUNT = 5                 # processes seen fewer times in train become UNK
MASK_P = 0.05                 # random input token -> UNK masking during training
EMB_DIM = 32
HIDDEN, LAYERS = 128, 1
DROPOUT = 0.3
BATCH, EPOCHS, LR = 1024, 15, 1e-3
BASELINE_ALPHA = 20.0         # smoothing strength for the per-user frequency baseline
FPR_TARGETS = [1e-2, 1e-3, 1e-4]
PAD, UNK = 0, 1

device = "cuda" if torch.cuda.is_available() else "cpu"


# features
def window_features(users, times, items, win_distinct=3600, win_count=300):
    """Per-user sliding-window features. Inputs must be sorted by (user, time).
    Returns (distinct items in last `win_distinct` s incl. current, events in previous `win_count` s)."""
    n = len(times)
    distinct = np.zeros(n, np.float32)
    count = np.zeros(n, np.float32)
    users, times, items = users.tolist(), times.tolist(), items.tolist()
    counts, lo_h, lo_c = {}, 0, 0
    for i in range(n):
        if i > 0 and users[i] != users[i - 1]:
            counts, lo_h, lo_c = {}, i, i
        t, d = times[i], items[i]
        counts[d] = counts.get(d, 0) + 1
        while times[lo_h] <= t - win_distinct:
            dd = items[lo_h]
            counts[dd] -= 1
            if counts[dd] == 0:
                del counts[dd]
            lo_h += 1
        while times[lo_c] <= t - win_count:
            lo_c += 1
        distinct[i] = len(counts)
        count[i] = i - lo_c
    return distinct, count


def add_context_features(df):
    """df must be sorted by (user, time) with a RangeIndex. Only past/current-computer info is used."""
    df["f_comp_new"] = (df.groupby([COL_USER, COL_COMP]).cumcount() == 0).astype(np.float32)
    df["f_dt"] = np.log1p(df.groupby(COL_USER)[COL_TIME].diff().fillna(1e5)) / 12
    hour = (df[COL_TIME] % 86400) / 3600
    df["f_hs"] = np.sin(2 * np.pi * hour / 24)
    df["f_hc"] = np.cos(2 * np.pi * hour / 24)

    # distinct prior users per computer (needs global time order)
    order = np.argsort(df[COL_TIME].to_numpy(), kind="stable")
    tdf = df.iloc[order]
    first = (~tdf.duplicated(subset=[COL_COMP, COL_USER])).astype(np.int32)
    prior_users = first.groupby(tdf[COL_COMP]).cumsum() - first
    df["f_comp_users"] = np.log1p(prior_users)

    comp_codes = pd.factorize(df[COL_COMP])[0]
    _, count = window_features(df[COL_USER].to_numpy(), df[COL_TIME].to_numpy(), comp_codes)
    df["f_cnt_5m"] = np.log1p(count)

    df[CTX] = df[CTX].astype(np.float32)
    return df


def add_baselines(df):
    """Simple non-neural surprise scores (higher = more anomalous), for comparison with the LSTM.
    b_global: -log P(process) from split-0 frequencies.
    b_user:   -log of the user's own causal process frequency, smoothed toward the global one."""
    train = df[df[COL_SPLIT] == 0]
    counts = train[COL_PROC].value_counts()
    n, v = counts.sum(), len(counts)
    p_glob = (df[COL_PROC].map(counts).fillna(0) + 1) / (n + v + 1)
    df["b_global"] = (-np.log(p_glob)).astype(np.float32)
    prev_up = df.groupby([COL_USER, COL_PROC]).cumcount()
    prev_u = df.groupby(COL_USER).cumcount()
    p_user = (prev_up + BASELINE_ALPHA * p_glob) / (prev_u + BASELINE_ALPHA)
    df["b_user"] = (-np.log(p_user)).astype(np.float32)
    return df


def load(path):
    df = pd.read_csv(path)
    '''
    red = df[df.label == 1]
    print(red.process.value_counts().head(20))
    print(df[df.label == 0].process.value_counts(normalize=True).head(20))
    print(df[df.user.isin(red.user)].groupby("user").label.agg(["mean", "sum", "size"]))
    '''
    df = df.sort_values([COL_USER, COL_TIME], kind="stable").reset_index(drop=True)
    # Features are computed on the full sorted frame, including warm-up rows (split == -1)
    df = add_context_features(df)
    return add_baselines(df)


def build_vocab(train_df):
    """Process vocab. Rare values (< MIN_COUNT in train) fall through to UNK."""
    counts = train_df[COL_PROC].value_counts()
    counts = counts[counts >= MIN_COUNT].head(MAX_VOCAB - 2)
    return {v: i + 2 for i, v in enumerate(counts.index)}


def make_windows(df, vocab):
    """Built on the FULL sorted frame so windows at split boundaries still see real history.
    Returns X (n, WINDOW): the previous WINDOW process ids (NOT including the target),
    and t (n,): the target process id of each row."""
    ids = df[COL_PROC].map(vocab).fillna(UNK).astype(np.int32).to_numpy()
    users = df[COL_USER].to_numpy()
    change = np.flatnonzero(users[1:] != users[:-1]) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(df)]

    Xs = []
    for s, e in zip(starts, ends):
        seg = ids[s:e]
        padded = np.concatenate([np.full(WINDOW, PAD, dtype=np.int32), seg])
        w = sliding_window_view(padded, WINDOW)[: len(seg)]   # row j = events j-WINDOW .. j-1
        Xs.append(w)
    X = np.ascontiguousarray(np.concatenate(Xs))
    return X, ids.astype(np.int64)


class NextProcLSTM(nn.Module):
    """Predicts the next process from the previous WINDOW processes plus context for the target event."""

    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, EMB_DIM, padding_idx=PAD)
        self.drop = nn.Dropout(DROPOUT)
        self.lstm = nn.LSTM(EMB_DIM, HIDDEN, LAYERS, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(HIDDEN + len(CTX), HIDDEN),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, vocab_size),
        )

    def forward(self, x, f):
        h, _ = self.lstm(self.drop(self.emb(x.long())))
        return self.head(torch.cat([h[:, -1], f], dim=1))


def loader(X, F, t, shuffle):
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(F), torch.from_numpy(t))
    return DataLoader(ds, batch_size=BATCH, shuffle=shuffle, pin_memory=(device == "cuda"))


@torch.no_grad()
def score_nll(model, X, F, t):
    """Anomaly score = negative log-likelihood of the process that actually happened."""
    model.eval()
    out = []
    for xb, fb, tb in loader(X, F, t, shuffle=False):
        logits = model(xb.to(device), fb.to(device))
        out.append(Fn.cross_entropy(logits, tb.to(device), reduction="none").cpu().numpy())
    return np.concatenate(out)


def train(model, Xtr, Ftr, ttr, Xva, Fva, tva):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best_val, best_state = float("inf"), None

    for epoch in range(EPOCHS):
        model.train()
        total, n = 0.0, 0
        for xb, fb, tb in loader(Xtr, Ftr, ttr, shuffle=True):
            xb, fb, tb = xb.to(device), fb.to(device), tb.to(device)
            # Randomly turn real input tokens into UNK so the model learns to cope with unseen processes
            mask = (torch.rand(xb.shape, device=device) < MASK_P) & (xb != PAD)
            xb = xb.masked_fill(mask, UNK)
            opt.zero_grad()
            loss = Fn.cross_entropy(model(xb, fb), tb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(xb)
            n += len(xb)

        val_nll = float(score_nll(model, Xva, Fva, tva).mean())
        print(f"epoch {epoch + 1}: train NLL {total / n:.4f} | val NLL {val_nll:.4f}")
        # Checkpoint on validation NLL: no labels involved
        if val_nll < best_val:
            best_val = val_nll
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model


# evaluation
def user_level(users, times, scores, labels, thr):
    """Did we flag each compromised user, how fast, and how many clean users did we bother?"""
    d = pd.DataFrame({"u": users, "t": times, "s": scores, "y": labels})
    red = d[d.y == 1]
    red_users = red.u.unique()
    hits = red[red.s >= thr]
    first_red = red.groupby("u").t.min()
    first_hit = hits.groupby("u").t.min()
    delay_min = (first_hit - first_red.loc[first_hit.index]) / 60
    benign = d[~d.u.isin(red_users)]
    ben_alerted = benign.loc[benign.s >= thr, "u"].nunique()
    return {
        "flagged": len(first_hit),
        "total": len(red_users),
        "median_delay_min": float(delay_min.median()) if len(delay_min) else float("nan"),
        "ben_alerted": ben_alerted,
        "ben_total": benign.u.nunique(),
    }


def minute_level(df, cols):
    """Collapse events into (user, computer, minute) buckets: max score, max label.
    This matches how the labels were built (same user + computer within a time window)."""
    g = df.assign(m=df[COL_TIME] // 60).groupby([COL_USER, COL_COMP, "m"])
    return g[cols + [COL_LABEL]].max().reset_index()


def evaluate(val, test):
    """val/test are DataFrames with a 'score' column plus baselines. Labels are used only here.
    Thresholds come from the score distribution of ALL validation events (attacks are ~0.05%
    of events, so no label is needed to calibrate)."""
    cols = ["score", "b_global", "b_user"]
    names = {"score": "LSTM next-process NLL", "b_global": "global frequency   ",
             "b_user": "per-user frequency "}
    y = test[COL_LABEL].to_numpy()
    print(f"\nTest set: {len(y):,} events, {int(y.sum())} red team")
    print("Event-level:")
    for c in cols:
        print(f"  {names[c]} ROC-AUC {roc_auc_score(y, test[c]):.4f} | "
              f"PR-AUC {average_precision_score(y, test[c]):.4f}")

    mv, mt = minute_level(val, cols), minute_level(test, cols)
    ym = mt[COL_LABEL].to_numpy()
    print(f"Minute-level ((user, computer, minute) buckets): {len(ym):,} buckets, {int(ym.sum())} red")
    for c in cols:
        print(f"  {names[c]} ROC-AUC {roc_auc_score(ym, mt[c]):.4f} | "
              f"PR-AUC {average_precision_score(ym, mt[c]):.4f}")

    print("\nLSTM at fixed false-positive rates (thresholds from validation scores):")
    for fpr in FPR_TARGETS:
        thr = np.quantile(val["score"], 1 - fpr)
        alerts = test["score"].to_numpy() >= thr
        tp = int((alerts & (y == 1)).sum())
        fp = int((alerts & (y == 0)).sum())
        print(f"target FPR {fpr:g}: threshold {thr:.3f} | caught {tp}/{int(y.sum())} red events | "
              f"false alerts {fp:,} | actual FPR {fp / (y == 0).sum():.5f}")
        u = user_level(test[COL_USER].to_numpy(), test[COL_TIME].to_numpy(),
                       test["score"].to_numpy(), y, thr)
        print(f"    user-level: flagged {u['flagged']}/{u['total']} red users "
              f"(median time to first flag {u['median_delay_min']:.1f} min) | "
              f"clean users alerted {u['ben_alerted']}/{u['ben_total']}")

        mthr = np.quantile(mv["score"], 1 - fpr)
        malerts = mt["score"].to_numpy() >= mthr
        mtp = int((malerts & (ym == 1)).sum())
        mfp = int((malerts & (ym == 0)).sum())
        print(f"    minute-level: caught {mtp}/{int(ym.sum())} red buckets | "
              f"false alerts {mfp:,} | actual FPR {mfp / (ym == 0).sum():.5f}")


# main
def main():
    print(f"Using device: {device}")
    df = load(PATH)

    # Train only on split 0. Labels are not used for training, vocab, or checkpointing.
    vocab = build_vocab(df[df[COL_SPLIT] == 0])
    vocab_size = len(vocab) + 2
    print("process vocab size:", vocab_size)

    X_all, t_all = make_windows(df, vocab)
    F_all = df[CTX].to_numpy(np.float32)

    # Standardize context features using train statistics only
    tr = (df[COL_SPLIT] == 0).to_numpy()
    mu, sd = F_all[tr].mean(axis=0), F_all[tr].std(axis=0)
    sd[sd < 1e-6] = 1.0
    F_all = ((F_all - mu) / sd).astype(np.float32)

    parts, data = {}, {}
    for s in (0, 1, 2):
        m = (df[COL_SPLIT] == s).to_numpy()
        parts[s] = df[m].reset_index(drop=True)
        data[s] = (X_all[m], F_all[m], t_all[m])
        print(f"split {s}: {m.sum():,} events ({int(parts[s][COL_LABEL].sum())} red team, "
              f"{parts[s].loc[parts[s][COL_LABEL] == 1, COL_USER].nunique()} red users)")

    model = NextProcLSTM(vocab_size).to(device)
    model = train(model, *data[0], *data[1])

    for s in (1, 2):
        parts[s]["score"] = score_nll(model, *data[s])
    evaluate(parts[1], parts[2])

    out = ROOT / "ml" / "model" / "unsup_lstm_proc.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    thresholds = {fpr: float(np.quantile(parts[1]["score"], 1 - fpr)) for fpr in FPR_TARGETS}
    '''torch.save(
        {
            "state_dict": model.state_dict(),
            "vocab": vocab,
            "vocab_size": vocab_size,
            "mu": mu,
            "sd": sd,
            "ctx": CTX,
            "window": WINDOW,
            "emb_dim": EMB_DIM,
            "hidden": HIDDEN,
            "layers": LAYERS,
            "dropout": DROPOUT,
            "thresholds": thresholds,
        },
        out,
    )'''
    print("saved model to", out)


if __name__ == "__main__":
    main()
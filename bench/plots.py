"""results/raw/*.jsonl -> results/plots/*.png + results/summary.md. Medians over repetitions; bars show min-max.

    python bench/plots.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
RAW, PL = os.path.join(R, "raw"), os.path.join(R, "plots")
os.makedirs(PL, exist_ok=True)
plt.rcParams.update({"figure.dpi": 140, "font.size": 9, "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False})
OR, BL, GR, GY, YE = "#b0502a", "#2f4a8a", "#3f7d3f", "#8a93a3", "#d4a017"


def load(n):
    p = os.path.join(RAW, n)
    return pd.DataFrame([json.loads(x) for x in open(p) if x.strip()]) if os.path.exists(p) else pd.DataFrame()


def agg(d, by):
    g = d.assign(ms=d.step_time_s * 1e3).groupby(by)
    return g.agg(runs=("ms", "size"), step_ms=("ms", "median"), min_ms=("ms", "min"), max_ms=("ms", "max"),
                 img_per_s=("throughput_img_s", "median")).reset_index()


def err(d):
    return [d.step_ms - d.min_ms, d.max_ms - d.step_ms]


def save(fig, n):
    fig.tight_layout(); fig.savefig(os.path.join(PL, n)); plt.close(fig)


runs, S = load("runs.jsonl"), {}
if len(runs):
    # E1: synchronisation strategies against the no-communication floor
    e = runs[runs.tag.str.startswith("e1")]
    if len(e):
        a = agg(e, ["world", "tag"])
        floor = a[a.tag == "e1_nosync"].set_index("world").step_ms
        base = a[a.tag == "e1_naive"].set_index("world").step_ms
        a["overhead_vs_floor_pct"] = (a.step_ms / a.world.map(floor) - 1) * 100
        a["time_saved_vs_baseline_pct"] = (1 - a.step_ms / a.world.map(base)) * 100
        comm = e.assign(c=e.comm_wait_s * 1e3).groupby(["world", "tag"]).c.median().reset_index()
        a = a.merge(comm.rename(columns={"c": "blocking_comm_ms"}))
        S["E1 Synchronisation strategy (64 images per rank)"] = a
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
        names = [("e1_nosync", "no sync (floor)", GY), ("e1_naive", "baseline: per tensor", OR),
                 ("e1_flat", "one flat buffer", YE), ("e1_ddp", "DDP buckets + overlap", BL), ("e1_ddp_fp16", "DDP + FP16", GR)]
        Ps = sorted(a.world.unique())
        for j, (t, lab, c) in enumerate(names):
            d = a[a.tag == t].sort_values("world")
            x = [Ps.index(p) + (j - 2) * .16 for p in d.world]
            ax[0].bar(x, d.step_ms / d.world, .15, color=c, label=lab, yerr=[v / d.world for v in err(d)], error_kw={"lw": .8})
        ax[0].set_xticks(range(len(Ps)), [f"P={p}" for p in Ps])
        ax[0].set(title="Time per 64 images (median, min-max)", ylabel="ms"); ax[0].set_ylim(0, 320); ax[0].legend(fontsize=6.5, loc="upper center", ncol=3)
        for t, lab, c in names[1:3]:
            d = a[a.tag == t].sort_values("world")
            ax[1].plot(d.world, d.blocking_comm_ms, "o-", color=c, label=lab)
        ax[1].set(title="Blocking all-reduce time per step", xlabel="processes P", ylabel="ms", xticks=Ps); ax[1].legend(fontsize=7)
        save(fig, "e1_sync.png")
    # E2: threads
    e = runs[runs.tag.str.startswith("e2")]
    if len(e):
        a = agg(e, ["world", "tag"]); S["E2 Threads per rank"] = a
        fig, ax = plt.subplots(figsize=(5, 3.2)); Ps = sorted(a.world.unique())
        for j, (t, lab, c) in enumerate([("e2_all_cores_per_rank", "every rank uses all cores", OR), ("e2_cores_div_P", "threads = cores / P", BL)]):
            d = a[a.tag == t].sort_values("world")
            ax.bar([i + (j - .5) * .36 for i in range(len(d))], d.step_ms, .34, color=c, label=lab, yerr=err(d), error_kw={"lw": .8})
        ax.set_xticks(range(len(Ps)), [f"P={p}" for p in Ps]); ax.set(title="CPU oversubscription", ylabel="step time (ms)"); ax.legend(fontsize=7)
        save(fig, "e2_threads.png")
    for tag, by, title in [("e3", ["world", "bucket_mb"], "E3 DDP bucket size (MB)"), ("e4", ["world", "compress"], "E4 Gradient compression"),
                           ("e5", ["accum"], "E5 Gradient accumulation (P=2)"), ("e6", ["straggle_ms"], "E6 Straggler (P=2)")]:
        e = runs[runs.tag == tag]
        if len(e):
            S[title] = agg(e, by)
    if "E5 Gradient accumulation (P=2)" in S and "E6 Straggler (P=2)" in S:
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.1))
        d = S["E5 Gradient accumulation (P=2)"]; ax[0].bar(d.accum.astype(str), d.img_per_s, color=BL)
        ax[0].set(title="Accumulation, P=2", xlabel="micro-steps per all-reduce", ylabel="images / s")
        d = S["E6 Straggler (P=2)"]; ax[1].plot(d.straggle_ms, d.step_ms, "o-", color=OR, label="measured")
        ax[1].plot(d.straggle_ms, d.step_ms.iloc[0] + d.straggle_ms, "k--", lw=.8, label="no-delay time + delay")
        ax[1].set(title="One slow rank delays everyone", xlabel="delay on rank 1 (ms)", ylabel="step time (ms)"); ax[1].legend(fontsize=7)
        save(fig, "e5_e6.png")
ar = load("allreduce.jsonl")
if len(ar):
    d = ar[ar.algo != "fit"]; Ps = sorted(d.P.unique())
    fig, ax = plt.subplots(1, len(Ps), figsize=(3.5 * len(Ps), 3), squeeze=False)
    for i, p in enumerate(Ps):
        for al, lab, c in [("ps", "parameter server (ours)", OR), ("ring", "ring (ours)", GR), ("rd", "recursive doubling (ours)", YE), ("mpi", "MPI_Allreduce", BL)]:
            x = d[(d.P == p) & (d.algo == al)].groupby("bytes").time_s.median().reset_index()
            ax[0, i].loglog(x.bytes, x.time_s * 1e3, "o-", ms=3, color=c, label=lab)
        ax[0, i].set(title=f"All-reduce, P={p}", xlabel="bytes", ylabel="ms"); ax[0, i].legend(fontsize=7)
    save(fig, "e7_allreduce.png")
    S["E7 All-reduce, 4 KB (us)"] = (d[d.bytes == d.bytes.min()].assign(us=lambda t: t.time_s * 1e6).pivot_table(index="P", columns="algo", values="us", aggfunc="median").reset_index())
    S["E7 All-reduce, 32 MB (ms)"] = (d[d.bytes == d.bytes.max()].assign(ms=lambda t: t.time_s * 1e3).pivot_table(index="P", columns="algo", values="ms", aggfunc="median").reset_index())
    S["E7 Ring alpha-beta fit"] = ar[ar.algo == "fit"].groupby("P")[["alpha_us", "beta_GBs"]].median().reset_index()
m = load("mpi_train.jsonl")
if len(m):
    S["E8 MPI + PyTorch trainer (blocking comm, ms)"] = m.assign(step_ms=m.step_time_s * 1e3, comm_ms=m.comm_s * 1e3).groupby(["world", "allreduce"]).agg(
        runs=("step_ms", "size"), step_ms=("step_ms", "median"), comm_ms=("comm_ms", "median"), in_sync=("weights_in_sync", "all")).reset_index()
q = load("equivalence.jsonl")
if len(q):
    S["E0 Exactness: P ranks vs one process, same global batch"] = q.assign(max_abs_diff=q.max_abs_diff.map("{:.1e}".format), rel_l2=q.rel_l2.map("{:.1e}".format))
c = load("convergence.jsonl")
if len(c):
    S["E10 Accuracy (P=2)"] = c[["tag", "epochs", "test_acc"]]
with open(os.path.join(R, "summary.md"), "w") as f:
    for k, v in S.items():
        f.write(f"## {k}\n\n{v.round(3).to_markdown(index=False)}\n\n")
print(open(os.path.join(R, "summary.md")).read())

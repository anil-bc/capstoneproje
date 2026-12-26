"""Automated scenario tests: python tests/run_scenarios.py [S01 S02 ...]

Every scenario has a pass rule fixed in the code. Results go to results/scenarios.json; a rerun of
some scenarios replaces only those. Needs the dataset (bash get_data.sh). About 25 minutes on 2 cores.
"""
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
TMP = tempfile.mkdtemp()
ENV = dict(os.environ, OMP_NUM_THREADS="1", TORCH_CPP_LOG_LEVEL="ERROR",
           OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
OPENMPI = "open" in subprocess.run(["mpirun", "--version"], capture_output=True, text=True).stdout.lower()
SC = []


def scenario(i, group, title, why, rule):
    def deco(f):
        SC.append(dict(id=i, group=group, title=title, why=why, rule=rule, fn=f))
        return f
    return deco


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, env=ENV, timeout=900)


def ddp(p, *a, launcher=()):
    out = os.path.join(TMP, f"{time.time_ns()}.jsonl")
    r = sh([sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={p}", *launcher,
            "src/train_ddp.py", "--out", out, *map(str, a)])
    rec = json.loads(open(out).readlines()[-1]) if os.path.exists(out) else None
    return r, rec


def mpi(p, *a):
    return sh(["mpirun", *(["--oversubscribe"] if OPENMPI else []), "-np", str(p), sys.executable, *map(str, a)])


def last_json(r):
    rows = [x for x in r.stdout.splitlines() if x.startswith("{")]
    assert rows, r.stderr[-400:]
    return json.loads(rows[-1])


def equiv(dtype):
    return [last_json(mpi(p, "src/check_equivalence.py", "--dtype", dtype, "--out", os.devnull)) for p in (2, 4)]


@scenario("S01", "Correctness", "Data parallel equals one process (FP64)", "The core claim: splitting a batch must not change the answer.", "Relative weight difference below 1e-12 after 100 steps, P = 2 and 4")
def s01():
    d = [x["rel_l2"] for x in equiv("float64")]
    return max(d) < 1e-12, f"relative difference {d[0]:.1e} (P=2), {d[1]:.1e} (P=4)"


@scenario("S02", "Correctness", "Same test in FP32", "Shows the size of normal rounding drift, so it is not mistaken for a bug.", "Difference above FP64 level but below 0.1")
def s02():
    d = [x["rel_l2"] for x in equiv("float32")]
    return 1e-12 < min(d) and max(d) < .1, f"relative difference {d[0]:.3f} (P=2), {d[1]:.3f} (P=4)"


@scenario("S03", "Correctness", "Our all-reduce algorithms give the right sums", "A wrong sum would silently corrupt training.", "Parameter server, ring and recursive doubling match MPI_Allreduce at P = 2, 4, 8")
def s03():
    rs = [mpi(p, "src/mpi_allreduce_bench.py", os.devnull) for p in (2, 4, 8)]
    return all(r.returncode == 0 for r in rs), "all sums matched" if all(r.returncode == 0 for r in rs) else rs[-1].stderr[-200:]


@scenario("S04", "Correctness", "Process count that is not a power of two (P = 3)", "Real clusters lose nodes; 3, 5 or 6 workers are normal.", "Benchmark and ring trainer finish; replicas identical")
def s04():
    r, t = mpi(3, "src/mpi_allreduce_bench.py", os.devnull), last_json(mpi(3, "src/train_mpi.py", "--allreduce", "ring", "--steps", 5, "--out", os.devnull))
    return r.returncode == 0 and t["weights_in_sync"], f"benchmark exit {r.returncode}, replicas identical: {t['weights_in_sync']} (recursive doubling is skipped)"


@scenario("S05", "Correctness", "MPI + PyTorch trainer keeps replicas identical", "Ranks start with different random weights on purpose; the broadcast must fix that.", "Weight checksum equal on all ranks for both all-reduce choices, P = 2 and 4")
def s05():
    ok = [last_json(mpi(p, "src/train_mpi.py", "--allreduce", a, "--steps", 5, "--out", os.devnull))["weights_in_sync"] for p in (2, 4) for a in ("mpi", "ring")]
    return all(ok), f"{sum(ok)} of {len(ok)} runs identical"


@scenario("S06", "Learning", "Baseline and DDP learn the same", "An optimisation that hurts accuracy is not an optimisation.", "Test accuracy within 1 point after one epoch, both above 25% (chance is 10%)")
def s06():
    a, b = [ddp(2, "--mode", m, "--epochs", 1)[1]["test_acc"] for m in ("naive", "ddp")]
    return abs(a - b) < .01 and min(a, b) > .25, f"baseline {a:.1%}, DDP {b:.1%}"


@scenario("S07", "Learning", "16-bit gradient compression still learns", "Halving the bytes loses precision.", "Accuracy above 25% after one epoch with FP16 and with BF16")
def s07():
    a, b = [ddp(2, "--mode", "ddp", "--compress", c, "--epochs", 1)[1]["test_acc"] for c in ("fp16", "bf16")]
    return min(a, b) > .25, f"FP16 {a:.1%}, BF16 {b:.1%}"


@scenario("S08", "Performance", "Too many threads per process", "The default on a shared server: every process grabs every core.", "P = 4: threads = cores / P at least 1.3x faster than all cores per rank")
def s08():
    n = os.cpu_count()
    bad, good = [ddp(4, "--threads", t, "--steps", 10)[1]["step_time_s"] * 1e3 for t in (n, 0)]
    return bad / good > 1.3, f"{bad:.0f} ms vs {good:.0f} ms per step: {bad / good:.2f}x faster"


@scenario("S09", "Performance", "One slow worker (straggler)", "An overheating or busy node in a cluster.", "Delaying one of two ranks by 200 ms adds 120 to 280 ms to every step")
def s09():
    a, b = [ddp(2, "--straggle-rank", 1, "--straggle-ms", m, "--steps", 15)[1]["step_time_s"] * 1e3 for m in (0, 200)]
    return 120 < b - a < 280, f"{a:.0f} ms to {b:.0f} ms (+{b - a:.0f} ms)"


def train_and_kill(ck):
    """Start a 1-epoch run, SIGKILL one worker once a checkpoint exists. Returns seconds until the job ended."""
    p = subprocess.Popen([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", "src/train_ddp.py",
                          "--epochs", "1", "--ckpt", ck, "--ckpt-every", "60", "--out", os.path.join(TMP, "k.jsonl")],
                         env=ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t = time.time()
    while not os.path.exists(ck):
        assert p.poll() is None and time.time() - t < 300, "no checkpoint appeared"
        time.sleep(.5)
    time.sleep(3)
    kids = subprocess.run(["pgrep", "-P", str(p.pid)], capture_output=True, text=True).stdout.split()
    os.kill(int(kids[-1]), signal.SIGKILL)
    t = time.time(); p.wait(timeout=120)
    return time.time() - t, p.returncode


@scenario("S10", "Failure", "A worker is killed, then the job is restarted", "Spot instance reclaimed, out-of-memory kill, node reboot.", "Job stops within 60 s with an error; the restart continues from the checkpoint and ends with the same accuracy as an uninterrupted run (within 0.1 point)")
def s10():
    ck = os.path.join(TMP, "s10.pt")
    dt, code = train_and_kill(ck)
    r, rec = ddp(2, "--epochs", 1, "--ckpt", ck, "--ckpt-every", 60)
    ref = ddp(2, "--epochs", 1)[1]["test_acc"]
    m = re.search(r"\[resume\] from step (\d+).*skipping (\d+)", r.stdout)
    return code != 0 and dt < 60 and m is not None and int(m[2]) > 0 and abs(rec["test_acc"] - ref) < .001, \
        f"stopped {dt:.0f} s after the kill; resumed at step {m and m[1]}; accuracy {rec['test_acc']:.2%} vs {ref:.2%} uninterrupted"


@scenario("S11", "Failure", "Automatic restart", "Nobody is awake at 3 a.m. to restart the job.", "torchrun --max-restarts=1 recovers from one killed worker without help and finishes the epoch")
def s11():
    ck, out = os.path.join(TMP, "s11.pt"), os.path.join(TMP, "s11.jsonl")
    log = open(os.path.join(TMP, "s11.log"), "w+")
    p = subprocess.Popen([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", "--max-restarts=1", "src/train_ddp.py",
                          "--epochs", "1", "--ckpt", ck, "--ckpt-every", "60", "--out", out], env=ENV, stdout=log, stderr=subprocess.STDOUT)
    while not os.path.exists(ck):
        assert p.poll() is None, "job ended early"
        time.sleep(.5)
    time.sleep(3)
    os.kill(int(subprocess.run(["pgrep", "-P", str(p.pid)], capture_output=True, text=True).stdout.split()[-1]), signal.SIGKILL)
    p.wait(timeout=600); log.seek(0); m = re.search(r"\[resume\] from step (\d+)", log.read())
    return p.returncode == 0 and m is not None and os.path.exists(out), f"exit code {p.returncode}, resumed by itself at step {m and m[1]}"


@scenario("S12", "Failure", "Restart with a different number of processes", "After a failure fewer machines may be available.", "Checkpoint written by 2 ranks resumes on 1 rank, continues inside the epoch and finishes")
def s12():
    ck = os.path.join(TMP, "s12.pt")
    train_and_kill(ck)
    r, rec = ddp(1, "--epochs", 1, "--ckpt", ck)
    m = re.search(r"skipping (\d+)", r.stdout)
    return r.returncode == 0 and m is not None and int(m[1]) > 0, f"skipped {m and m[1]} finished batches, accuracy {rec and rec['test_acc']:.1%}"


@scenario("S13", "Failure", "Crash while a checkpoint is being written", "Power loss half-way through a save.", "A damaged .tmp file is ignored and the previous checkpoint is used")
def s13():
    ck = os.path.join(TMP, "s13.pt")
    ddp(2, "--steps", 6, "--ckpt", ck, "--ckpt-every", 5)
    open(ck + ".tmp", "wb").write(b"half a file")
    r, rec = ddp(2, "--steps", 3, "--ckpt", ck, "--ckpt-every", 1000)
    return r.returncode == 0 and "[resume] from step" in r.stdout, "resumed from the previous checkpoint"


@scenario("S14", "Usability", "Dataset not downloaded", "First thing a reviewer may hit.", "Runs on synthetic images and records synthetic = true")
def s14():
    r, rec = ddp(2, "--steps", 3, "--data", "no/such/folder")
    return r.returncode == 0 and rec["synthetic"], f"exit code {r.returncode}, synthetic = {rec['synthetic']}"


@scenario("S15", "Usability", "A failing experiment is reported", "A hidden failure leaves a gap in the results that nobody notices.", "run_all.sh prints FAILED and exits with an error when runs fail")
def s15():
    r = subprocess.run(["bash", "bench/run_all.sh", "e6"], capture_output=True, text=True, env=dict(ENV, REPS="1", STEPS="not-a-number"), timeout=300)
    return r.returncode != 0 and "FAILED" in r.stdout, f"{r.stdout.count('FAILED')} failures reported, exit code {r.returncode}"


def main():
    pick, path = set(sys.argv[1:]), "results/scenarios.json"
    done = {x["id"]: x for x in json.load(open(path))} if os.path.exists(path) else {}
    for s in SC:
        if pick and s["id"] not in pick:
            continue
        t = time.time()
        try:
            ok, got = s["fn"]()
        except Exception as e:  # a crash in a scenario is a failed scenario
            ok, got = False, f"{type(e).__name__}: {e}"[:300]
        done[s["id"]] = {**{k: v for k, v in s.items() if k != "fn"}, "passed": bool(ok), "result": got, "seconds": round(time.time() - t)}
        print("PASS" if ok else "FAIL", s["id"], s["title"], "|", got, flush=True)
        json.dump([done[k] for k in sorted(done)], open(path, "w"), indent=1)
    sys.exit(any(not x["passed"] for x in done.values()))


if __name__ == "__main__":
    main()

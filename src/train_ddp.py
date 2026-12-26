"""Data-parallel CIFAR-10 training on CPU processes with PyTorch distributed (gloo backend).

Launch with torchrun, e.g.
    torchrun --standalone --nproc_per_node=2 src/train_ddp.py --mode ddp --bucket-mb 25

Gradient-synchronisation modes (the experiment knob of this project):
    nosync: no gradient sync at all. NOT valid training; it is the compute-only floor used to
            measure communication overhead = step(mode) - step(nosync)
    naive : no DDP. After backward, one blocking all_reduce per parameter tensor  (BASELINE)
    flat  : no DDP. After backward, all gradients flattened into ONE all_reduce   (bucketing, no overlap)
    ddp   : DistributedDataParallel: gradients bucketed (--bucket-mb) and all-reduced
            *during* backward, overlapping communication with computation          (OPTIMISATION 1)
Extra optimisations:
    --compress fp16|bf16 : DDP communication hook that halves the bytes on the wire (OPTIMISATION 2)
    --accum K            : gradient accumulation with no_sync(), one all-reduce every K micro-steps
    --threads N          : intra-op threads per rank (0 = cores // ranks, avoids oversubscription)
Robustness / study switches: --ckpt (atomic checkpoint + resume), --straggle-rank/--straggle-ms,
--profile (torch.profiler trace on rank 0), --epochs (full convergence run with test accuracy).
"""
import argparse
import contextlib
import json
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.dirname(__file__))
from data import ShardedLoader, load_cifar10, normalise  # noqa: E402
from model import CifarCNN, n_params  # noqa: E402


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["nosync", "naive", "flat", "ddp"], default="ddp")
    p.add_argument("--bucket-mb", type=float, default=25.0)
    p.add_argument("--compress", choices=["none", "fp16", "bf16"], default="none")
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--threads", type=int, default=0, help="0 = cores//world (recommended); N>0 = N threads per rank")
    p.add_argument("--batch", type=int, default=64, help="per-rank micro-batch")
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--steps", type=int, default=30, help="timed steps (benchmark mode)")
    p.add_argument("--epochs", type=int, default=0, help=">0: convergence run instead of benchmark")
    p.add_argument("--synthetic", type=int, default=0, help="use N synthetic images instead of CIFAR-10")
    p.add_argument("--data", default="data/cifar-10-batches-bin")
    p.add_argument("--straggle-rank", type=int, default=-1)
    p.add_argument("--straggle-ms", type=float, default=0.0)
    p.add_argument("--ckpt", default="")
    p.add_argument("--ckpt-every", type=int, default=100)
    p.add_argument("--profile", default="", help="path prefix for profiler output (rank 0)")
    p.add_argument("--tag", default="")
    p.add_argument("--out", default="results/raw/runs.jsonl")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rep", type=int, default=0, help="repetition index (recorded only)")
    return p.parse_args()


def sync_grads_naive(model, world):
    for prm in model.parameters():
        if prm.grad is not None:
            dist.all_reduce(prm.grad)
            prm.grad.div_(world)


def sync_grads_flat(model, world):
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    flat = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(flat)
    flat.div_(world)
    off = 0
    for g in grads:
        n = g.numel(); g.copy_(flat[off:off + n].view_as(g)); off += n


def make_compress_hook(dtype, world):
    """DDP communication hook: send each gradient bucket as 16-bit, decompress after the all-reduce.

    PyTorch's built-in bf16_compress_hook requires NCCL (GPU); this version works on CPU with gloo.
    Halves the bytes on the wire; the division by world size happens before the cast so the
    16-bit sum cannot overflow.
    """
    def hook(state, bucket):
        buf = bucket.buffer()
        small = buf.div(world).to(dtype)
        fut = dist.all_reduce(small, async_op=True).get_future()

        def decompress(f):
            buf.copy_(f.value()[0])
            return buf
        return fut.then(decompress)
    return hook


def save_ckpt(path, model, opt, step, epoch, images_seen=0):
    sd = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
    tmp = path + ".tmp"
    torch.save({"model": sd, "opt": opt.state_dict(), "step": step, "epoch": epoch,
                "images_seen": images_seen, "rng": torch.get_rng_state()}, tmp)
    os.replace(tmp, path)  # atomic: a crash mid-write never corrupts the last good checkpoint


def main():
    a = parse()
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    cores = os.cpu_count() or 1
    if a.threads == 0:
        torch.set_num_threads(max(1, cores // world))
    elif a.threads > 0:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)  # identical initial weights on every rank

    xtr, ytr, xte, yte = load_cifar10(a.data, a.synthetic)
    loader = ShardedLoader(xtr, ytr, a.batch, rank, world, seed=a.seed)
    model = CifarCNN()
    if a.mode == "ddp":
        model = DDP(model, bucket_cap_mb=a.bucket_mb)
        if a.compress != "none":
            model.register_comm_hook(None, make_compress_hook(torch.float16 if a.compress == "fp16" else torch.bfloat16, world))
    else:
        for prm in model.parameters():  # same start point as DDP's broadcast
            dist.broadcast(prm.data, 0)
    opt = torch.optim.SGD(model.parameters(), lr=a.lr * world ** 0.5, momentum=0.9, weight_decay=5e-4)
    lossf = nn.CrossEntropyLoss()

    start_step, start_epoch = 0, 0
    if a.ckpt and os.path.exists(a.ckpt):
        ck = torch.load(a.ckpt, map_location="cpu")
        (model.module if isinstance(model, DDP) else model).load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"]); start_step, start_epoch = ck["step"], ck["epoch"]
        # continue inside the epoch; counted in images, so the process count may change
        loader.skip = ck["images_seen"] // (a.batch * world)
        torch.set_rng_state(ck["rng"])  # same dropout masks as an uninterrupted run
        if rank == 0:
            print(f"[resume] from step {start_step} epoch {start_epoch}, skipping {loader.skip} batches", flush=True)

    t_data = t_comp = t_comm = 0.0
    timed = 0
    step = start_step
    bench = a.epochs == 0
    total_epochs = a.epochs if not bench else 10 ** 9
    prof_ctx = contextlib.nullcontext()
    if a.profile and rank == 0:
        from torch.profiler import ProfilerActivity, profile, schedule
        prof_ctx = profile(activities=[ProfilerActivity.CPU], record_shapes=False,
                           schedule=schedule(wait=2, warmup=2, active=6, repeat=1))
    dist.barrier()
    wall0 = None
    done = False
    with prof_ctx as prof:
        for epoch in range(start_epoch, total_epochs):
            loader.set_epoch(epoch)
            model.train()
            skipped, micro = loader.skip, 0
            it = iter(loader)
            while True:
                t0 = time.perf_counter()
                try:
                    xb, yb = next(it)
                except StopIteration:
                    break
                t1 = time.perf_counter()
                micro += 1
                last_micro = micro % a.accum == 0
                ctx = model.no_sync() if (isinstance(model, DDP) and not last_micro) else contextlib.nullcontext()
                with ctx:
                    loss = lossf(model(xb), yb) / a.accum
                    loss.backward()
                if rank == a.straggle_rank and a.straggle_ms > 0:
                    time.sleep(a.straggle_ms / 1000)
                t2 = time.perf_counter()
                if last_micro:
                    if a.mode == "naive":
                        sync_grads_naive(model, world)
                    elif a.mode == "flat":
                        sync_grads_flat(model, world)
                    t3 = time.perf_counter()
                    opt.step(); opt.zero_grad(set_to_none=True)
                    step += 1
                    if a.ckpt and step % a.ckpt_every == 0 and rank == 0:
                        save_ckpt(a.ckpt, model, opt, step, epoch, (skipped + micro) * a.batch * world)
                else:
                    t3 = t2
                t4 = time.perf_counter()
                if prof is not None:
                    prof.step()
                if bench:
                    if step == start_step + a.warmup_steps and last_micro and wall0 is None:
                        dist.barrier(); wall0 = time.perf_counter(); t_data = t_comp = t_comm = 0.0; timed = 0
                        continue
                    if wall0 is not None:
                        t_data += t1 - t0; t_comp += (t2 - t1) + (t4 - t3); t_comm += t3 - t2
                        if last_micro:
                            timed += 1
                            if timed >= a.steps:
                                done = True
                                break
            if done:
                break
            if not bench and rank == 0:
                print(f"epoch {epoch + 1}/{a.epochs} loss {loss.item() * a.accum:.3f}", flush=True)
            if not bench and a.ckpt and rank == 0:
                save_ckpt(a.ckpt, model, opt, step, epoch + 1)

    dist.barrier()
    wall = time.perf_counter() - (wall0 if wall0 is not None else time.perf_counter())
    stats = {"data": t_data, "comp": t_comp, "comm": t_comm}
    allstats = [None] * world
    dist.all_gather_object(allstats, stats)

    acc = None
    if not bench and rank == 0:
        m = model.module if isinstance(model, DDP) else model
        m.eval(); correct = 0
        with torch.no_grad():
            for i in range(0, len(xte), 500):
                correct += (m(normalise(xte[i:i + 500])).argmax(1) == yte[i:i + 500]).sum().item()
        acc = correct / len(xte)

    if rank == 0:
        n = max(timed, 1)
        rec = {
            "tag": a.tag, "rep": a.rep, "mode": a.mode, "world": world, "bucket_mb": a.bucket_mb, "compress": a.compress,
            "accum": a.accum, "threads": torch.get_num_threads(), "batch": a.batch, "steps": timed,
            "global_batch": a.batch * a.accum * world,
            "step_time_s": wall / n,
            "throughput_img_s": a.batch * a.accum * world * timed / wall if bench and wall > 0 else None,
            "data_s": max(s["data"] for s in allstats) / n,
            "compute_s": max(s["comp"] for s in allstats) / n,
            "comm_wait_s": max(s["comm"] for s in allstats) / n,
            "rank_comm_s": [round(s["comm"] / n, 5) for s in allstats],
            "straggle_rank": a.straggle_rank, "straggle_ms": a.straggle_ms,
            "params": n_params(model.module if isinstance(model, DDP) else model),
            "epochs": a.epochs, "test_acc": acc, "synthetic": bool(a.synthetic) or not os.path.exists(a.data),
        }
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
        if a.profile and prof is not None:
            os.makedirs(os.path.dirname(a.profile) or ".", exist_ok=True)
            with open(a.profile + "_table.txt", "w") as f:
                f.write(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=25))
            prof.export_chrome_trace(a.profile + "_trace.json")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

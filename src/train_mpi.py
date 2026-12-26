"""Data-parallel CIFAR-10 training where PyTorch computes and *MPI* (mpi4py) synchronises.

    mpirun -np 2 python src/train_mpi.py --steps 30 --allreduce mpi|ring

This is the "MPI + PyTorch" path of the project: no torch.distributed at all.
Rank 0's initial weights are broadcast with MPI_Bcast; after each backward pass every rank
flattens its gradients into one contiguous buffer (bucketing) and all-reduces it, either with
the library MPI_Allreduce or with our own ring all-reduce from mpi_allreduce_bench.py.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from mpi4py import MPI

sys.path.insert(0, os.path.dirname(__file__))
from data import ShardedLoader, load_cifar10  # noqa: E402
from model import CifarCNN  # noqa: E402
import mpi_allreduce_bench as rb  # noqa: E402

comm = MPI.COMM_WORLD
rank, P = comm.Get_rank(), comm.Get_size()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--allreduce", choices=["mpi", "ring"], default="mpi")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--data", default="data/cifar-10-batches-bin")
    p.add_argument("--synthetic", type=int, default=0)
    p.add_argument("--out", default="results/raw/mpi_train.jsonl")
    a = p.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 1) // P))
    torch.manual_seed(rank)  # deliberately different, then fixed by the broadcast below

    xtr, ytr, _, _ = load_cifar10(a.data, a.synthetic)
    loader = ShardedLoader(xtr, ytr, a.batch, rank, P)
    model = CifarCNN()
    params = list(model.parameters())
    flat = torch.cat([q.data.reshape(-1) for q in params]).numpy()
    comm.Bcast(flat, root=0)  # identical starting weights everywhere
    off = 0
    for q in params:
        n = q.numel(); q.data.copy_(torch.from_numpy(flat[off:off + n]).view_as(q)); off += n
    opt = torch.optim.SGD(params, lr=0.05, momentum=0.9)
    lossf = nn.CrossEntropyLoss()
    red = rb.allreduce_mpi if a.allreduce == "mpi" else rb.allreduce_ring

    tc = tm = 0.0
    it = iter(loader)
    for s in range(a.warmup_steps + a.steps):
        if s == a.warmup_steps:
            comm.Barrier(); w0 = MPI.Wtime(); tc = tm = 0.0
        xb, yb = next(it)
        t0 = time.perf_counter()
        loss = lossf(model(xb), yb); loss.backward()
        t1 = time.perf_counter()
        g = torch.cat([q.grad.reshape(-1) for q in params]).numpy()
        g = red(g) / P
        off = 0
        for q in params:
            n = q.numel(); q.grad.copy_(torch.from_numpy(g[off:off + n]).view_as(q.grad)); off += n
        t2 = time.perf_counter()
        opt.step(); opt.zero_grad()
        tc += (t1 - t0) + (time.perf_counter() - t2); tm += t2 - t1
    comm.Barrier(); wall = MPI.Wtime() - w0
    # all ranks must hold identical weights after training: verify (cheap checksum)
    chk = np.array([sum(q.data.double().sum().item() for q in params)])
    allchk = np.empty(P); comm.Allgather(chk, allchk)
    rec = {"world": P, "allreduce": a.allreduce, "step_time_s": wall / a.steps,
           "throughput_img_s": a.batch * P * a.steps / wall, "compute_s": tc / a.steps,
           "comm_s": tm / a.steps, "weights_in_sync": bool(np.allclose(allchk, allchk[0]))}
    rec = comm.bcast(rec, root=0)
    if rank == 0:
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec))


if __name__ == "__main__":
    main()

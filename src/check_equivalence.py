"""Prove that data-parallel training is exact.

    mpirun -np 4 python src/check_equivalence.py --dtype float64

Rank 0 also trains a reference copy alone on the full global batch. After N steps we compare the
weights. In FP64 the difference must be at rounding level; in FP32 it is larger because sums are
added in a different order. Uses a CNN without BatchNorm and dropout: BatchNorm statistics depend
on the per-rank batch, so with it the two runs are not mathematically identical.
"""
import argparse
import json
import os
import sys

import torch
import torch.nn as nn
from mpi4py import MPI

sys.path.insert(0, os.path.dirname(__file__))
from data import load_cifar10, normalise  # noqa: E402
from mpi_allreduce_bench import allreduce_ring  # noqa: E402

comm = MPI.COMM_WORLD
rank, P = comm.Get_rank(), comm.Get_size()


def make(dtype):
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, stride=2, padding=1),
                         nn.ReLU(), nn.Flatten(), nn.Linear(32 * 64, 10)).to(dtype)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    a.add_argument("--steps", type=int, default=100)
    a.add_argument("--global-batch", type=int, default=128)
    a.add_argument("--data", default="data/cifar-10-batches-bin")
    a.add_argument("--out", default="results/raw/equivalence.jsonl")
    a = a.parse_args()
    torch.set_num_threads(1)
    dt = getattr(torch, a.dtype)
    x, y, _, _ = load_cifar10(a.data)
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(1))
    lossf, n = nn.CrossEntropyLoss(), a.global_batch // P
    dp, ref = make(dt), make(dt) if rank == 0 else None
    od = torch.optim.SGD(dp.parameters(), lr=0.05, momentum=0.9)
    os_ = torch.optim.SGD(ref.parameters(), lr=0.05, momentum=0.9) if rank == 0 else None
    for s in range(a.steps):
        idx = order[s * a.global_batch:(s + 1) * a.global_batch]
        mine = idx[rank * n:(rank + 1) * n]
        od.zero_grad(); lossf(dp(normalise(x[mine]).to(dt)), y[mine]).backward()
        ps = list(dp.parameters())
        g = torch.from_numpy(allreduce_ring(torch.cat([p.grad.reshape(-1) for p in ps]).numpy()) / P)
        for p, piece in zip(ps, g.split([p.numel() for p in ps])):
            p.grad.copy_(piece.view_as(p))
        od.step()
        if rank == 0:
            os_.zero_grad(); lossf(ref(normalise(x[idx]).to(dt)), y[idx]).backward(); os_.step()
    if rank == 0:
        w1 = torch.cat([p.data.reshape(-1) for p in dp.parameters()])
        w0 = torch.cat([p.data.reshape(-1) for p in ref.parameters()])
        rec = {"dtype": a.dtype, "P": P, "steps": a.steps, "max_abs_diff": (w1 - w0).abs().max().item(),
               "rel_l2": ((w1 - w0).norm() / w0.norm()).item()}
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec))


if __name__ == "__main__":
    main()

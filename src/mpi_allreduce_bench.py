"""Benchmark all-reduce implementations with mpi4py and fit the alpha-beta cost model.

    mpirun -np 4 python src/mpi_allreduce_bench.py

Compares, for message sizes 4 KB .. 32 MB (float32):
    ps    : parameter server: gather to rank 0, sum, broadcast      O(P) traffic on rank 0
    ring  : our ring all-reduce = reduce-scatter + all-gather       2(P-1)/P * n bytes per rank
    rd    : recursive doubling: log2(P) steps, full message each   fewest steps, for small messages
    mpi   : the library's MPI_Allreduce (tuned algorithm selection)
Ring cost model:  T(n) = 2(P-1)*alpha + 2(P-1)/P * n * beta ; alpha, beta fitted by least squares.
"""
import json
import sys

import numpy as np
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank, P = comm.Get_rank(), comm.Get_size()


def allreduce_ps(x):
    buf = np.empty((P, x.size), dtype=x.dtype) if rank == 0 else None
    comm.Gather(x, buf, root=0)
    out = buf.sum(axis=0) if rank == 0 else np.empty_like(x)
    comm.Bcast(out, root=0)
    return out


def allreduce_ring(x):
    """Ring all-reduce in 2(P-1) steps; every rank sends/receives one chunk per step."""
    if P == 1:
        return x.copy()
    chunks = np.array_split(x.copy(), P)
    right, left = (rank + 1) % P, (rank - 1) % P
    # reduce-scatter: after P-1 steps rank r owns the full sum of chunk (r+1) % P
    for s in range(P - 1):
        send_i, recv_i = (rank - s) % P, (rank - s - 1) % P
        recv = np.empty_like(chunks[recv_i])
        comm.Sendrecv(chunks[send_i], dest=right, recvbuf=recv, source=left)
        chunks[recv_i] += recv
    # all-gather: circulate the finished chunks
    for s in range(P - 1):
        send_i, recv_i = (rank - s + 1) % P, (rank - s) % P
        recv = np.empty_like(chunks[recv_i])
        comm.Sendrecv(chunks[send_i], dest=right, recvbuf=recv, source=left)
        chunks[recv_i] = recv
    return np.concatenate(chunks)


def allreduce_rd(x):
    """Recursive doubling: at step k exchange the whole buffer with the rank 2^k away. P must be 2^m."""
    assert P & (P - 1) == 0, "recursive doubling needs a power-of-two rank count"
    acc, recv, d = x.copy(), np.empty_like(x), 1
    while d < P:
        comm.Sendrecv(acc, dest=rank ^ d, recvbuf=recv, source=rank ^ d)
        acc += recv
        d *= 2
    return acc


def allreduce_mpi(x):
    out = np.empty_like(x)
    comm.Allreduce(x, out, op=MPI.SUM)
    return out


ALGOS = [("ps", allreduce_ps), ("ring", allreduce_ring), ("rd", allreduce_rd), ("mpi", allreduce_mpi)]
if P & (P - 1):  # recursive doubling only works for 2, 4, 8, ... ranks
    ALGOS = [x for x in ALGOS if x[0] != "rd"]


def timeit(fn, x, reps):
    fn(x); comm.Barrier()
    t0 = MPI.Wtime()
    for _ in range(reps):
        fn(x)
    comm.Barrier()
    return (MPI.Wtime() - t0) / reps


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "results/raw/allreduce.jsonl"
    rng = np.random.default_rng(rank)
    # correctness check first
    x = rng.standard_normal(100_003).astype(np.float32)
    ref = allreduce_mpi(x)
    for name, fn in [x for x in ALGOS if x[0] != "mpi"]:
        assert np.allclose(fn(x), ref, rtol=1e-4, atol=1e-4), name
    rows = []
    for kb in [4, 16, 64, 256, 1024, 4096, 16384, 32768]:
        n = kb * 1024 // 4
        x = rng.standard_normal(n).astype(np.float32)
        reps = max(3, min(200, int(2e7 // (kb * 1024))))
        for name, fn in ALGOS:
            t = timeit(fn, x, reps)
            rows.append({"P": P, "algo": name, "bytes": n * 4, "time_s": t,
                         "busbw_GBs": (2 * (P - 1) / P * n * 4 / t / 1e9) if P > 1 else None})
    if rank == 0 and P > 1:
        ring = [r for r in rows if r["algo"] == "ring"]
        A = np.array([[2 * (P - 1), 2 * (P - 1) / P * r["bytes"]] for r in ring])
        b = np.array([r["time_s"] for r in ring])
        w = 1.0 / b  # relative-error weighting so small messages (latency) count as much as big ones
        (alpha, beta), *_ = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)
        fit = {"P": P, "algo": "fit", "alpha_us": alpha * 1e6, "beta_GBs": 1 / beta / 1e9 if beta > 0 else None}
        rows.append(fit)
        with open(out_path, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(json.dumps(fit))
        for r in rows[:-1]:
            print(f"P={P} {r['algo']:5s} {r['bytes']/1024:8.0f} KB  {r['time_s']*1e3:9.3f} ms")


if __name__ == "__main__":
    main()

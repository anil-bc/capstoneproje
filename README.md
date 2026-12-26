# Distributed Deep Learning Using MPI and PyTorch

IIT Bombay, Certificate in AI Engineering and MLOps, July 2026 batch. Capstone project 4.
Author: Anil Raja Mateti

Data-parallel training of a CNN on CIFAR-10 across several processes. Gradient synchronisation is
written from scratch on MPI and compared with `MPI_Allreduce` and PyTorch DDP. The project proves the
training is exact, profiles it, applies HPC optimisations and measures each one.

**Full write-up:** [report/Capstone_Report.pdf](report/Capstone_Report.pdf)
**Test scenarios:** [report/SCENARIOS.md](report/SCENARIOS.md), 15 of 15 passed

## Results (2-vCPU machine, medians of repeated runs)

| Optimisation | Before | After | Gain |
|---|---:|---:|---:|
| Threads matched to cores, P = 4 | 1326 ms/step | 678 ms/step | **1.96x** |
| Threads matched to cores, P = 2 | 527 ms/step | 367 ms/step | **1.44x** |
| Gradient accumulation, k = 4, P = 2 | 438 images/s | 497 images/s | **+14%** |
| DDP buckets + overlap, P = 8 | 1585 ms/step | 1399 ms/step | **12% less time** |
| DDP buckets + overlap, P = 4 | 714 ms/step | 636 ms/step | **11% less time** |
| Ring instead of parameter server, 32 MB, P = 8 | 184 ms | 117 ms | **1.57x** |

FP16/BF16 compression gave no gain on one machine; the report explains why.

## How the project meets the capstone expectations

| Expectation | Where |
|---|---|
| 1. Working baseline | `src/train_ddp.py`: one process (`--nproc_per_node=1`), and `--mode naive` for several |
| 2. Bottlenecks found by profiling | `--profile` (torch.profiler), per-phase timers, no-communication floor, all-reduce sweep |
| 3. At least two HPC optimisations | Thread/core matching, gradient bucketing + overlap, gradient accumulation, ring all-reduce, 16-bit compression |
| 4. Benchmarked improvements | `results/summary.md`, `results/plots/` |
| 5. Code, plots, report | This repository; `report/Capstone_Report.pdf` |

## Run it

Linux or WSL2:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
bash get_data.sh                      # CIFAR-10, 162 MB, checksum verified
bash bench/run_all.sh                 # all experiments (over an hour on 2 cores)
python bench/plots.py                 # results/summary.md and results/plots/
```

Test every scenario (correctness, performance, crashes and restarts; about 25 minutes):

```bash
python tests/run_scenarios.py
```

Quick checks:

```bash
mpirun -np 4 python src/check_equivalence.py --dtype float64      # data parallel = one process
torchrun --standalone --nproc_per_node=2 src/train_ddp.py --mode ddp --epochs 1
mpirun -np 2 python src/train_mpi.py --allreduce ring --steps 20
REPS=1 STEPS=10 PS="1 2" bash bench/run_all.sh e1 e2              # selected experiments
```

New results are appended to `results/raw/*.jsonl`. On a new machine, move the old files away first so
the medians do not mix two machines.

## Files

| Path | Role |
|---|---|
| `src/data.py`, `src/model.py` | CIFAR-10 loader with per-rank sharding; 1.44 M parameter CNN |
| `src/mpi_allreduce_bench.py` | Parameter server, ring and recursive doubling on MPI Sendrecv/Gather/Bcast; sweep; alpha-beta fit |
| `src/check_equivalence.py` | Exactness proof in FP64 and FP32 |
| `src/train_mpi.py` | MPI + PyTorch trainer |
| `src/train_ddp.py` | torch.distributed trainer with every optimisation switch, checkpoint/resume, profiler |
| `bench/run_all.sh`, `bench/plots.py` | Experiments E0-E9 and figures |
| `tests/run_scenarios.py`, `tests/make_doc.py` | 15 automated scenarios and the page generated from them |
| `results/` | Raw measurements, summary tables, plots, profiler tables |

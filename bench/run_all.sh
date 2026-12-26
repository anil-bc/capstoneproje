#!/usr/bin/env bash
# Reproduce every benchmark in the report.
#   bash bench/run_all.sh                 all experiments
#   bash bench/run_all.sh e1 e4           only some
#   REPS=3 PS="1 2 4 8" STEPS=30 bash bench/run_all.sh e1
# Each configuration is repeated REPS times, interleaved (A B C A B C ...), and the plots use the
# median, because shared cloud VMs drift by tens of percent over minutes.
# Results are appended to results/raw/*.jsonl; afterwards run: python bench/plots.py
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/raw
SECTIONS=${*:-e0 e1 e2 e3 e4 e5 e6 e7 e8 e9}
want() { [[ " $SECTIONS " == *" $1 "* ]]; }
export OMP_NUM_THREADS=1 TORCH_CPP_LOG_LEVEL=ERROR OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
CORES=$(nproc --all)            # nproc alone honours OMP_NUM_THREADS
MPIRUN="mpirun"; if mpirun --version 2>&1 | grep -qi "open.*mpi"; then MPIRUN="mpirun --oversubscribe"; fi   # MPICH has no such flag
REPS=${REPS:-3}
STEPS=${STEPS:-30}
PS=${PS:-"1 2 4 8"}
LOG=$(mktemp); FAILED=0
run() { local p=$1; shift   # one training run; a failure is reported and counted, not hidden
  if python -m torch.distributed.run --standalone --nproc_per_node=$p src/train_ddp.py --steps $STEPS "$@" >"$LOG" 2>&1
  then grep '^{' "$LOG" | cut -c1-110
  else echo "FAILED: P=$p $*"; grep -m3 Error "$LOG" || true; FAILED=$((FAILED + 1)); fi; }

want e0 && { echo "== E0 exactness: data parallel equals single process =="
for t in float64 float32; do for p in 2 4; do $MPIRUN -np $p python src/check_equivalence.py --dtype $t; done; done; }
want e1 && { echo "== E1 scaling: compute floor, baseline, optimisations =="
for r in $(seq 1 $REPS); do for p in $PS; do
  run $p --mode nosync --tag e1_nosync --rep $r
  run $p --mode naive  --tag e1_naive  --rep $r
  run $p --mode flat   --tag e1_flat   --rep $r
  run $p --mode ddp --bucket-mb 25 --tag e1_ddp --rep $r
  run $p --mode ddp --bucket-mb 25 --compress fp16 --tag e1_ddp_fp16 --rep $r
done; done; }
want e2 && { echo "== E2 CPU oversubscription (threads per rank) =="
for r in $(seq 1 $REPS); do for p in 1 2 4; do
  run $p --mode ddp --threads $CORES --tag e2_all_cores_per_rank --rep $r
  run $p --mode ddp --threads 0      --tag e2_cores_div_P --rep $r
done; done; }
want e3 && { echo "== E3 DDP bucket size =="
for r in $(seq 1 $REPS); do for p in 2 4; do for b in 0.25 1 5 25 100; do
  run $p --mode ddp --bucket-mb $b --tag e3 --rep $r
done; done; done; }
want e4 && { echo "== E4 gradient compression =="
for r in $(seq 1 $REPS); do for p in 2 4; do for c in none fp16 bf16; do
  run $p --mode ddp --compress $c --tag e4 --rep $r
done; done; done; }
want e5 && { echo "== E5 gradient accumulation =="
for r in $(seq 1 $REPS); do for k in 1 2 4; do run 2 --mode ddp --accum $k --tag e5 --rep $r; done; done; }
want e6 && { echo "== E6 straggler =="
for ms in 0 50 100 200; do run 2 --mode ddp --straggle-rank 1 --straggle-ms $ms --tag e6; done; }
want e7 && { echo "== E7 MPI all-reduce algorithms =="
for r in $(seq 1 $REPS); do for p in 2 4 8; do $MPIRUN -np $p python src/mpi_allreduce_bench.py results/raw/allreduce.jsonl | grep fit; done; done; }
want e8 && { echo "== E8 MPI + PyTorch training =="
for r in $(seq 1 $REPS); do for p in 2 4; do for a in mpi ring; do
  $MPIRUN -np $p python src/train_mpi.py --steps $STEPS --allreduce $a | grep '^{' | cut -c1-110
done; done; done; }
want e9 && { echo "== E9 profiler =="
python -m torch.distributed.run --standalone --nproc_per_node=2 src/train_ddp.py --mode naive --steps 12 \
  --profile results/profile_naive_p2 --tag e9 --out results/raw/profile_runs.jsonl 2>&1 | grep '^{' | cut -c1-110 || true
python -m torch.distributed.run --standalone --nproc_per_node=2 src/train_ddp.py --mode ddp --steps 12 \
  --profile results/profile_ddp_p2 --tag e9 --out results/raw/profile_runs.jsonl 2>&1 | grep '^{' | cut -c1-110 || true; }
echo "done, failed runs: $FAILED"
[ "$FAILED" -eq 0 ]

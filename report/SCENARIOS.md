# Test scenarios and results

**15 of 15 scenarios passed.** Each scenario is an automated test with a pass rule written in `tests/run_scenarios.py`. This page is generated from `results/scenarios.json`.

Tested on a 2-vCPU cloud VM with Python 3.13, PyTorch 2.16 (CPU) and MPICH 5.0.3, installed from `requirements.txt`. P is the number of processes.

## Overview

| ID | Area | Scenario | Result |
|---|---|---|---|
| S01 | Correctness | Data parallel equals one process (FP64) | Pass |
| S02 | Correctness | Same test in FP32 | Pass |
| S03 | Correctness | Our all-reduce algorithms give the right sums | Pass |
| S04 | Correctness | Process count that is not a power of two (P = 3) | Pass |
| S05 | Correctness | MPI + PyTorch trainer keeps replicas identical | Pass |
| S06 | Learning | Baseline and DDP learn the same | Pass |
| S07 | Learning | 16-bit gradient compression still learns | Pass |
| S08 | Performance | Too many threads per process | Pass |
| S09 | Performance | One slow worker (straggler) | Pass |
| S10 | Failure | A worker is killed, then the job is restarted | Pass |
| S11 | Failure | Automatic restart | Pass |
| S12 | Failure | Restart with a different number of processes | Pass |
| S13 | Failure | Crash while a checkpoint is being written | Pass |
| S14 | Usability | Dataset not downloaded | Pass |
| S15 | Usability | A failing experiment is reported | Pass |

## Correctness

### S01. Data parallel equals one process (FP64)

- **Why it matters:** The core claim: splitting a batch must not change the answer.
- **Pass rule:** Relative weight difference below 1e-12 after 100 steps, P = 2 and 4.
- **Measured:** relative difference 5.9e-16 (P=2), 5.9e-16 (P=4)
- **Result:** Pass (18 s)

### S02. Same test in FP32

- **Why it matters:** Shows the size of normal rounding drift, so it is not mistaken for a bug.
- **Pass rule:** Difference above FP64 level but below 0.1.
- **Measured:** relative difference 0.032 (P=2), 0.030 (P=4)
- **Result:** Pass (10 s)

### S03. Our all-reduce algorithms give the right sums

- **Why it matters:** A wrong sum would silently corrupt training.
- **Pass rule:** Parameter server, ring and recursive doubling match MPI_Allreduce at P = 2, 4, 8.
- **Measured:** all sums matched
- **Result:** Pass (13 s)

### S04. Process count that is not a power of two (P = 3)

- **Why it matters:** Real clusters lose nodes; 3, 5 or 6 workers are normal.
- **Pass rule:** Benchmark and ring trainer finish; replicas identical.
- **Measured:** benchmark exit 0, replicas identical: True (recursive doubling is skipped)
- **Result:** Pass (11 s)

### S05. MPI + PyTorch trainer keeps replicas identical

- **Why it matters:** Ranks start with different random weights on purpose; the broadcast must fix that.
- **Pass rule:** Weight checksum equal on all ranks for both all-reduce choices, P = 2 and 4.
- **Measured:** 4 of 4 runs identical
- **Result:** Pass (33 s)

## Learning

### S06. Baseline and DDP learn the same

- **Why it matters:** An optimisation that hurts accuracy is not an optimisation.
- **Pass rule:** Test accuracy within 1 point after one epoch, both above 25% (chance is 10%).
- **Measured:** baseline 38.5%, DDP 38.5%
- **Result:** Pass (359 s)

### S07. 16-bit gradient compression still learns

- **Why it matters:** Halving the bytes loses precision.
- **Pass rule:** Accuracy above 25% after one epoch with FP16 and with BF16.
- **Measured:** FP16 48.2%, BF16 48.4%
- **Result:** Pass (357 s)

## Performance

### S08. Too many threads per process

- **Why it matters:** The default on a shared server: every process grabs every core.
- **Pass rule:** P = 4: threads = cores / P at least 1.3x faster than all cores per rank.
- **Measured:** 1403 ms vs 732 ms per step: 1.92x faster
- **Result:** Pass (47 s)

### S09. One slow worker (straggler)

- **Why it matters:** An overheating or busy node in a cluster.
- **Pass rule:** Delaying one of two ranks by 200 ms adds 120 to 280 ms to every step.
- **Measured:** 373 ms to 577 ms (+204 ms)
- **Result:** Pass (28 s)

## Failure

### S10. A worker is killed, then the job is restarted

- **Why it matters:** Spot instance reclaimed, out-of-memory kill, node reboot.
- **Pass rule:** Job stops within 60 s with an error; the restart continues from the checkpoint and ends with the same accuracy as an uninterrupted run (within 0.1 point).
- **Measured:** stopped 0 s after the kill; resumed at step 60; accuracy 38.49% vs 38.49% uninterrupted
- **Result:** Pass (294 s)

### S11. Automatic restart

- **Why it matters:** Nobody is awake at 3 a.m. to restart the job.
- **Pass rule:** torchrun --max-restarts=1 recovers from one killed worker without help and finishes the epoch.
- **Measured:** exit code 0, resumed by itself at step 60
- **Result:** Pass (177 s)

### S12. Restart with a different number of processes

- **Why it matters:** After a failure fewer machines may be available.
- **Pass rule:** Checkpoint written by 2 ranks resumes on 1 rank, continues inside the epoch and finishes.
- **Measured:** skipped 120 finished batches, accuracy 42.3%
- **Result:** Pass (176 s)

### S13. Crash while a checkpoint is being written

- **Why it matters:** Power loss half-way through a save.
- **Pass rule:** A damaged .tmp file is ignored and the previous checkpoint is used.
- **Measured:** resumed from the previous checkpoint
- **Result:** Pass (13 s)

## Usability

### S14. Dataset not downloaded

- **Why it matters:** First thing a reviewer may hit.
- **Pass rule:** Runs on synthetic images and records synthetic = true.
- **Measured:** exit code 0, synthetic = True
- **Result:** Pass (7 s)

### S15. A failing experiment is reported

- **Why it matters:** A hidden failure leaves a gap in the results that nobody notices.
- **Pass rule:** run_all.sh prints FAILED and exits with an error when runs fail.
- **Measured:** 4 failures reported, exit code 1
- **Result:** Pass (11 s)

## Problems the tests found, now fixed

| Problem | Fix | Covered by |
|---|---|---|
| The all-reduce benchmark crashed when P was not a power of two | Recursive doubling is skipped for those P | S04 |
| Resuming inside an epoch trained again on images already seen | The checkpoint stores the position in the epoch and the random state | S10, S12 |
| The runner hid failed experiments | Failures are printed and counted, and the script exits with an error | S15 |
| `--out file.jsonl` without a folder crashed when saving | The current folder is used | manual check |

## Run the tests

```bash
bash get_data.sh
python tests/run_scenarios.py            # all, about 25 minutes on 2 cores
python tests/run_scenarios.py S01 S10    # only some
python tests/make_doc.py                 # rebuild this page
```

## What these tests do not cover

- Several machines, a real network or GPUs: everything ran on one 2-core machine.
- Speed-up from adding processes: 2 cores are too few to show it.
- S08 and S09 are single timing runs with wide pass limits. The measured results in the report use repeated runs.
- Accuracy after one epoch shows that learning works. It is not the model's final accuracy.

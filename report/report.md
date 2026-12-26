**Anil Raja Mateti** · IIT Bombay, Certificate in AI Engineering and MLOps, July 2026 batch · Capstone project 4

## Summary

Data-parallel training gives every process a copy of the model and a different slice of each batch, then averages the gradients with an all-reduce. This project implements that with MPI and with PyTorch DDP, proves it exact, finds where the time goes, and measures five HPC optimisations on real CIFAR-10 data.

| Optimisation | Before | After | Gain |
|---|---:|---:|---:|
| Threads matched to cores, P = 4 | 1326 ms/step | 678 ms/step | 1.96x |
| Gradient accumulation, k = 4, P = 2 | 438 images/s | 497 images/s | +14% |
| DDP buckets + overlap, P = 8 | 1585 ms/step | 1399 ms/step | 12% less time |
| Ring instead of parameter server, 32 MB, P = 8 | 184 ms | 117 ms | 1.57x |
| FP16/BF16 gradient compression, P = 2 and 4 | 259 / 542 ms | 259 / 537 ms (FP16) | none measurable |

**The main limit of these numbers:** the test machine has 2 cores, so P = 4 and P = 8 share them. The results compare strategies at the same P. They do not show parallel speed-up, because a single process already uses both cores.

## 1. Setup and method

- **Machine:** cloud VM, 2 vCPUs (Intel Xeon, 2.3 GHz), 7 GB RAM. PyTorch 2.16 (CPU, gloo), Open MPI 5.0.11.
- **Workload:** CIFAR-10, a CNN with 1,440,298 parameters (5.8 MB of FP32 gradients per step), 64 images per process.
- **Timing:** the first 5 steps are dropped; 30 steps are timed (20 at P = 8).
- **Repetition:** 2 or 3 interleaved runs per configuration, median reported. The straggler test ran once.
- **Noise:** repeats of one configuration often differed by 10-30% on this shared machine, so differences under about 10% are not claimed as findings.
- **No-communication floor:** an extra mode skips synchronisation. It is not valid training, but step time minus this floor is the true cost of communication.

## 2. Baseline and correctness

The baseline trains in one process, then in P processes with one blocking all-reduce per parameter tensor.

For a batch split into P equal shards, the average of the shard gradients equals the full-batch gradient. We tested this by training 100 steps with P ranks and our own ring all-reduce, and with one process on the same global batch of 128:

| Precision | P | Largest weight difference | Relative L2 difference |
|---|---:|---:|---:|
| FP64 | 2 | 3.3e-16 | 5.9e-16 |
| FP64 | 4 | 3.1e-16 | 5.9e-16 |
| FP32 | 2 | 0.022 | 0.032 |
| FP32 | 4 | 0.021 | 0.030 |

FP64 agrees to machine precision, so the method and code are exact. The FP32 gap is rounding: numbers are added in a different order and training amplifies the difference. This test uses a small CNN without BatchNorm, whose statistics depend on the per-process batch.

On the full CNN at P = 2, the baseline and DDP reached the same test accuracy after one epoch (38.5%) from the same seed.

## 3. Finding the bottlenecks

**Computation.** At P = 2, torch.profiler puts 53% of rank 0's CPU time in convolutions (36% backward, 17% forward) and 12% in max-pooling.

**Communication.** In the baseline, blocking all-reduce time per step grew from 47 ms (P = 2) to 133 ms (P = 4) and 359 ms (P = 8). Part of that is waiting for processes that share a core. Against the floor, synchronisation added 11% at P = 4 and 12% at P = 8.

**Threads.** If every process starts one thread per core, ranks x threads exceeds the cores, and threads compete at every parallel region.

## 4. Optimisations

### 4.1 Matching threads to cores

![](../results/plots/e2_threads.png)

Setting threads = cores / P cut the step from 527 to 367 ms at P = 2 (1.44x) and from 1326 to 678 ms at P = 4 (1.96x). The ranges of the two settings do not overlap. This was the largest gain, from one line of code.

### 4.2 Gradient bucketing and overlap

![](../results/plots/e1_sync.png)

DDP groups gradients into buckets (fewer messages) and sends them while backward is still running (overlap).

| P | Floor | Baseline | One flat buffer | DDP, 25 MB buckets |
|---:|---:|---:|---:|---:|
| 2 | 359 ms | 346 ms | 337 ms | 358 ms |
| 4 | 641 ms | 714 ms | 674 ms | 636 ms |
| 8 | 1414 ms | 1585 ms | 1407 ms | 1399 ms |

At P = 4 and 8, DDP removes the overhead: it is level with the floor. Its slowest run beat the fastest baseline run at both. At P = 2 the noise is larger than the effect, so no gain is claimed. Bucket sizes from 1 to 100 MB were within noise of each other.

### 4.3 All-reduce algorithm

![](../results/plots/e7_allreduce.png)

| 32 MB message | P = 2 | P = 4 | P = 8 |
|---|---:|---:|---:|
| Parameter server (ours) | 34.6 ms | 69.3 ms | 183.9 ms |
| Recursive doubling (ours) | 13.8 ms | 48.8 ms | 169.3 ms |
| Ring (ours) | 17.6 ms | 46.7 ms | 117.3 ms |
| MPI_Allreduce | 10.2 ms | 34.6 ms | 90.7 ms |

Rank 0 of the parameter server handles everyone's data, so its time grows fastest. The ring sends 2(P-1)/P times the message per rank whatever P is, and is the fastest of our versions at P = 8 (at P = 4 it is level with recursive doubling). The cost model T = 2(P-1)a + 2(P-1)/P x n/b, fitted to the ring, gives a = 5 us, b = 3.4 GB/s at P = 2, and a = 33 us, b = 0.66 GB/s at P = 8, where 8 processes share 2 cores. For 4 KB messages the ring is the slowest at every P, because it takes the most steps.

### 4.4 Gradient accumulation

![](../results/plots/e5_e6.png)

Synchronising once every k micro-batches raised throughput from 438 (k = 1) to 480 (k = 2) and 497 images/s (k = 4). The effective batch grows with k, so the learning rate must be re-tuned; that was not done here.

### 4.5 16-bit gradient compression: no gain here

FP16 took 259 ms against 259 ms uncompressed at P = 2, and 537 against 542 ms at P = 4. BF16 was similar. Processes on one machine exchange data through shared memory, so halving 5.8 MB saves less than the noise. Compression is meant for slow links between servers. PyTorch's own BF16 hook refuses to run without a GPU, so we wrote one for CPU.

## 5. Stragglers

Delaying one rank by 200 ms made every step 207 ms longer (264 to 471 ms). A synchronous step is as slow as its slowest process, so one unhealthy node slows a whole cluster.

## 6. Failure and robustness tests

15 automated scenarios cover correctness, learning, performance and failures; all pass (`report/SCENARIOS.md`). The main failure results:

- **Killed worker:** with one of two processes killed mid-epoch, the job stopped, was restarted from its checkpoint at step 60, and ended at 38.49% accuracy, the same as an uninterrupted run.
- **Automatic restart:** `torchrun --max-restarts=1` recovered from a killed worker without help.
- **Fewer processes:** a checkpoint written by 2 processes resumed on 1.

## 7. Conclusions

1. Profile first. The biggest win was thread placement, not communication.
2. Bucketing with overlap hid the synchronisation cost once P reached 4.
3. The best all-reduce depends on message size and process count: ring for large messages, fewer steps for small ones.
4. An optimisation has a regime. Compression did nothing on shared memory.

**Limits and next steps.** One 2-core machine, no GPU, no real network. Scaling efficiency needs a machine with at least 8 physical cores, and compression needs a real network between nodes.

## Reproducing

```
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
bash get_data.sh && bash bench/run_all.sh && python bench/plots.py
```

Raw measurements are in `results/raw/`, and every table is in `results/summary.md`.

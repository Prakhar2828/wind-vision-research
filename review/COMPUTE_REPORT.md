# Computational engineering report

The new measurements use one Apple M5 with 10 physical and logical cores, Torch 2.8.0, and one inter-op thread. For each thread setting the unchanged v6 synthetic stochastic harness ran both precisions, with three warmups and nine repetitions. The common-innovation reference and exact track and antithetic-mean gates passed. The local input digests match exactly between thread arms. They differ from the historical Colab digests even though the harness, seeds and shapes match. The archive contains the Colab digests rather than separate raw fixture arrays, so the source of the difference was not isolated. The recorded times measure full generation and output requirements of the stated boundary. On CPU, the host output path performs input validation and materializes host tensors without a device transfer. Timing ranges and all cases are in the JSON records.

| Precision and configuration | Host output, 1 thread (ms) | Host output, 4 threads (ms) | Resident, 1 thread (ms) | Resident, 4 threads (ms) |
|---|---:|---:|---:|---:|
| FP32, 1 field / 4 pairs | 1.674 | 1.603 | 1.647 | 1.587 |
| FP32, 4 fields / 16 pairs | 13.646 | 8.414 | 14.261 | 8.340 |
| FP64, 1 field / 4 pairs | 3.556 | 3.533 | 3.372 | 3.528 |
| FP64, 4 fields / 16 pairs | 16.002 | 11.493 | 15.843 | 11.472 |

At 128 members, the local FP32 host-output median dropped by 38% with four intra-op threads. Small batches showed little benefit. Matched boundary names do not equate different devices, host hardware, software or clock conditions.

## Historical accelerator evidence

- The preserved Colab T4 synthetic stochastic result was 2.094 ms resident and 8.800 ms with copies for 128 FP32 members. Its **matched single-thread Colab host** measured 42.438 ms with host output. The new Mac measurements neither replace that host nor isolate a GPU speedup against a multithreaded matched host. Archived synthetic FP32/FP64 gates remain numerical regression tolerances.
- The older deterministic T4 batch-64 component study measured FP32 complex transfer at 0.213 ms batched versus 6.880 ms looped. Its full deterministic path with transfers was 2.075 ms versus 6.415 ms on matched host. That component instrumentation excludes stochastic member generation. The stochastic harness exposes common-innovation arithmetic and native pipeline boundaries; it does not sum per-stage isolated timings.
- The portable FP64 mean / FP32 residual path passed its unchanged 20 µm/s realization tolerance on three CPU fixtures. The FP32 failure and mixed remedy are CPU evidence. Actual-model CUDA, matched T4/L4 sampler timings and physical multi-GPU scaling remain unmeasured. The separate scaling harness exercised CPU workers.
- Historical L4 VAE optimizer median times were 268.195 / 266.880 ms (original PyTorch / PhysicsNeMo) and 48.577 / 48.360 ms after applying shared coherence-target vectorization. The 5.55× ratio compares original PyTorch with optimized PhysicsNeMo and primarily reflects the shared vectorization. Optimized PhysicsNeMo had 0.217 ms lower median latency (0.45% relative to optimized PyTorch). The PhysicsNeMo-specific 2× target, an isolated framework effect, and a full-training speedup remain unverified.

No accelerator resources were used for this response. The benchmark records preserve input digests, output checks, threads, precision, boundaries and timing replicates.

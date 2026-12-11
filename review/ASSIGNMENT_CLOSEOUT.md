# PhysicsNeMo assignment closeout

James E. Warner was the principal investigator. Prakhar Pandey led the PhysicsNeMo investigation. The milestone wording follows Prakhar’s supplied scope because an exact authorized copy of the proposal was unavailable locally. Bao Pham’s separately assigned objectives are outside this matrix.

| Milestone | Implementation and evidence | Status and limitation |
|---|---|---|
| W1. Set up PhysicsNeMo and reproduce baseline C-LFM on a 2D wind field | Reference code and checkpoint recovery, scoped parity and inference, Cell 32 replay acceptance. | Partial. Cell 32 used an existing environment and skipped original neural replay. The 16-field simulator known-answer gate failed. A complete clean reproduction of original training is unverified. |
| W2. Map C-LFM to PhysicsNeMo and implement the VAE and constraints | Audited notebook Cells C–E run VAE parity and constrained training, checkpoint restoration, then the latent flow. Historical matched benchmark reports exact weights, gradients and Adam moments across 20 optimizer updates. | Implemented and tested for the recorded tasks. Numerical agreement for those updates establishes neither equality across architectures nor physical quality. |
| W3. Integrate flow matching and run end-to-end training | Audited notebook Cells E–F record a trusted epoch-ten VAE checkpoint, 32 latent-flow training steps and RK4-32 generation. Later Flow V3 checkpoint evaluations are preserved. | Working training-to-generation pilot. The original dopri5 solver and complete VAE-plus-flow training reproduction were outside the pilot evidence. |
| W4. Benchmark against PyTorch and document at least a 2× speedup | One L4, four warmups, 16 full VAE optimizer-step timings. Median original PyTorch 268.195 ms, original PhysicsNeMo 266.880 ms, optimized PyTorch 48.577 ms, optimized PhysicsNeMo 48.360 ms. | The 5.55× original-PyTorch-to-optimized-PhysicsNeMo step speedup primarily reflects shared coherence-target vectorization. Optimized PhysicsNeMo used 0.217 ms less than optimized PyTorch (0.45% lower median latency). The PhysicsNeMo-specific 2× target and full-training speedup remain unverified. |

The historical implementation notebooks preserve the C-LFM integration code and generation outputs. The benchmark and demonstration evidence remains in the archive. The [computational engineering report](COMPUTE_REPORT.md) gives the benchmark scope and attribution. The later sparse spectral estimator contributes a separate statistical baseline and does not satisfy a neural milestone.

See the [claim register](CLAIMS.md) for exact historical locators.

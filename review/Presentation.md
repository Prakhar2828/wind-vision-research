# Wind VISION research briefing
: Prakhar Pandey · Research handoff for James E. Warner · December 2026
> Sparse wind reconstruction under matched observation noise
* Archived wind favors frequency-resolved conditioning over the tested spatial and short-window baselines.
* Separately generated Gaussian fields favor separable kriging. The covariance model matters to the ranking.
~ Scope: fixed-mask, complete-window reconstruction. The archived cohorts were exposed in earlier work. The Gaussian control is new synthetic evidence and does not validate the historical simulator.

# Equal-noise conditioning preserves the archival gain
: 64 exposed development fields and 256 disjoint, previously exposed fields
@ comparison
* At 0.5 m/s noise on the 64 fields, spectral RMSE was 0.60592 m/s and spatial RMSE was 0.63425 m/s.
* At 1.0 m/s, the corresponding RMSEs were 0.61600 and 0.68657 m/s. Both methods received the same noise covariance.
~ The panel on the left shows matched improvements and field-bootstrap intervals. Positive values favor spectral; the intervals condition on fixed seeds. The right panel shows kriging minus spectral RMSE. Negative values favor kriging.

# A three-sample predictor narrows the gain
: Same 448 fit fields and 64 exposed development fields · 0.5 m/s white noise
> 0.6064 · 0.6184 · 0.6345 m/s
* The values are pooled RMSE for spectral, three-sample covariance and instantaneous spatial conditioning.
* The paired advantage was 0.0121 m/s against the three-sample predictor, with a paired interval of 0.0100 to 0.0141 m/s.
* Under the tested correlated-error condition, spectral RMSE was 0.6127 m/s with known covariance and 0.6170 m/s assuming independence.
~ The comparison is comparator minus spectral. The short-window baseline uses observed times t−1, t and t+1. The robustness design evaluates seven predetermined cases without tuning on development truth.

# Separable kriging leads on the Gaussian control
: Two independently generated final cohorts · 96 fields in each
> 0.3882 vs 0.3920 m/s
* Matched process RMSE for separable kriging and per-frequency spectral conditioning, respectively.
* Under the prescribed spatial mismatch, the corresponding RMSEs were 0.4213 and 0.4256 m/s. Both paired intervals favored kriging.
* The oracle remained near nominal coverage. The learned estimates lost coverage under mismatch.
~ Training and development were separate from both final cohorts. Both estimators received known noise variance. The control describes a separate Gaussian process, with neither historical simulator parity nor measured wind.

# Cross-fitted coverage improves modestly
: Two folds · 256 previously exposed fields · Gaussian marginal proxy
> 89.24% → 90.02%
* Mean width grew from 1.498 to 1.532 m/s. Weighted interval score improved by about 0.025%.
* The archived phase sampler combines a regularized spectral gain with a separately fitted prior covariance. It defines an approximate ensemble.
* Empirical bands from 16 draws achieved lower coverage than analytical Gaussian intervals.
~ Cross-fit scale is estimated in the opposite fold. Antithetic members share innovations. V energy is an empirical ensemble score. The U estimate is reserved for iid draws. The prior lineage check found no overlap with calibration parents.

# Transfer boundaries change the timing
: Measured synthetic stochastic FP32 results · One Tesla T4 and its matched one-thread host
@ batching
* For 4 fields, 16 pairs and chunk size 16 (128 members), T4 medians were 2.094 ms resident and 8.800 ms with copies. Matched host output took 42.438 ms.
* The separate Apple M5 CPU study measured 13.646 ms at one thread and 8.414 ms at four. Mac and Colab fixture digests differ.
~ The T4 plot is historical. The Mac thread comparison matched local fixture digests. The archive has no matched multithreaded T4 host or portable-model CUDA timing. Local mixed precision is CPU evidence.

# 5.55× step gain from shared coherence-target vectorization
: Historical workstream W1–W4 · One L4 full VAE optimizer step
> 48.577 ms vs 48.360 ms
* Original PyTorch took 268.195 ms. Optimized PhysicsNeMo took 48.360 ms. Shared coherence-target vectorization drove most of the gain.
* Optimized PyTorch: 48.577 ms. Optimized PhysicsNeMo: 48.360 ms. The observed 0.217 ms (0.45%) median difference does not establish a framework effect.
* W1–W3 recovered reference evidence and demonstrated a scoped flow-training and generation pilot.
* W4’s PhysicsNeMo-specific 2× target and a full-training speedup remain unverified.
~ The historical four-arm comparison used one L4 with four warmups and 16 timed steps. Original PyTorch and PhysicsNeMo medians were 268.195 and 266.880 ms. Optimized medians were 48.577 and 48.360 ms. The 5.55× ratio crosses both framework and optimization settings. The 0.45% latency difference uses optimized PyTorch as the denominator. Complete original C-LFM training reproduction remains uncertified.

# Evidence available for researcher review
: Current scope and preserved negative findings
* The original simulator missed all 16 known-answer tolerances. The independent Gaussian control is separately reproducible.
* The neural adapter pilot failed its paired error criteria. Its follow-up was never run. The adaptive spread result was zero gain.
* The package includes protocols and a locally tested synthetic example. The release includes trained factors and notebook sources. Original wind fields remain separately held.
~ The 872-field set remains sealed. The software and evidence inventory distinguishes point replay, retrospective evaluation, synthetic regeneration and original neural retraining. Release assets include the portable model and frozen evidence.

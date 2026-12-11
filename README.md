# Wind VISION · Sparse wind reconstruction under observation noise

Can noisy velocity histories at 40 sensors recover the histories at 60 missing locations on a simulated wind plane? We compared a full-window estimator that learns a covariance at each Fourier frequency with estimators that pool observations in space or over three successive samples. On previously analyzed simulator fields, the frequency-resolved estimate retained an advantage when both methods received the same sensor-noise variance. In a separately generated Gaussian experiment, pooling spatial covariance across frequencies gave lower error on both test cohorts.

[Manuscript](review/Manuscript.pdf) · [Supplement](review/Supplement.pdf) · [Briefing](review/Presentation.pdf) · [Experiment index](docs/EXPERIMENTS.md) · [Reproduction guide](docs/REPRODUCTION.md)

![Paired RMSE differences in m/s. Spatial minus spectral is positive on archived wind. Kriging minus spectral is negative on both Gaussian cohorts. Bars are 95% field-bootstrap intervals.](review/figures/comparison.png)

**Figure 1.** Positive values favor spectral conditioning on archived simulated wind (left). Negative values favor separable kriging on independently generated Gaussian fields (right). The panels have different scales. [Vector figure](review/figures/comparison.pdf) · [Numerical evidence](metrics/frozen_summary.json)

## Findings and methods

- **Equal noise information.** At sensor-noise standard deviations of 0.5 and 1.0 m/s on 64 exposed simulated fields, spectral versus instantaneous spatial root-mean-square error was 0.606 versus 0.634 and 0.616 versus 0.687 m/s. A disjoint but previously exposed 256-field cohort gave similar differences. The same 448 fit fields, noisy observations and clean targets were used across methods. [Matched comparison](docs/EXPERIMENTS.md)
- **Comparator choice.** At 0.5 m/s the three-sample comparator narrowed the paired advantage to 0.0121 m/s in a separate two-seed sensitivity run. On the independent Gaussian control, separable kriging beat per-frequency fitting by 0.00374 and 0.00427 m/s on the matched and mismatched 96-field cohorts. [Claims and evidence](review/CLAIMS.md)
- **Uncertainty.** Cross-fitted constant scaling moved nominal 90% marginal coverage from 89.24% to 90.02% on the exposed 256 fields. Mean interval width increased, and weighted interval score improved by about 0.025%. The archived finite phase ensembles approximate a conditional law. [Supplement](review/Supplement.pdf)
- **Performance.** Shared coherence-target vectorization accounts for most of a historical 5.55× VAE optimizer-step comparison on one L4. Optimized PyTorch and PhysicsNeMo medians were 48.577 and 48.360 ms. Their 0.45% median gap does not establish a causal framework advantage. [Four-arm closeout](review/ASSIGNMENT_CLOSEOUT.md)

The spectral implementation centers orthonormal real Fourier coefficients, estimates complex covariance blocks on training fields, and solves a regularized linear system at each frequency. It adds observation-noise covariance in normalized units. Evaluation pools squared errors before taking the root and resamples entire paired fields. The archived comparison combines differences in temporal context, training means and covariance structure. [Implementation](src/windvision/noise.py) · [Scoring](src/windvision/metrics.py)

## Install and reproduce a result

From this repository root in a clean checkout or extraction, run the following on CPU with Python 3.12. Install the pinned dependencies from an approved package source. The quick start requires no model or wind archive.

```sh
python3.12 -B qa/verify.py
WORK=$(mktemp -d)
python3.12 -m venv "$WORK/env"
PY="$WORK/env/bin/python"
"$PY" -m pip install -r requirements-cpu.txt
"$PY" -m pip install --no-deps artifacts/wheels/windvision-0.4.2-py3-none-any.whl
"$PY" -B experiments/gaussian/example.py
"$PY" -B experiments/gaussian/verify_synthetic.py
```

The six-field example prints **0.3855 m/s** pooled RMSE. The second command regenerates the frozen Gaussian experiment and checks **57 numerical values** at absolute and relative tolerances of **1e-12**. To run the complete standalone suite, use `"$PY" -B -m unittest discover -v -s tests`. The installed `windvision-app` serves the observation-only interface on loopback with the downloadable portable model. [Model and application commands](docs/REPRODUCTION.md)

## Repository map

| Material | Entry point |
|---|---|
| Installable library, CLI and loopback app | [Source](src/windvision) · [Package metadata](pyproject.toml) · [App](src/windvision/app.py) |
| Scientific protocols, configurations, original IDs and evidence keys | [Experiment index](docs/EXPERIMENTS.md) · [Configuration pins](configs/index.json) · [Gaussian experiment](experiments/gaussian) · [Historical replay layout](experiments/historical) |
| Aggregates, model requirements and provenance | [Numerical summary](metrics/frozen_summary.json) · [Data and model inventory](data/README.md) |
| Reports, editable documents, figures and generators | [Documents](review) · [Figures](review/figures) · [Build instructions](docs/REPRODUCTION.md) |
| Benchmarks and tests | [Stochastic harness](benchmarks/benchmark_stochastic.py) · [Automated tests](tests) · [Local verification](qa/verify.py) |
| Historical artifacts, releases and integrity | [Archive index](archive/README.md) · [Release manifest](RESEARCH_MANIFEST.json) · [Checksums](SHA256SUMS) |
| Reproduction status and changes | [Acceptance record](docs/ACCEPTANCE.md) · [Changelog](CHANGELOG.md) |

## Limits, availability and citation

The archived evaluation uses one fixed geometry and complete time windows. There is no validation on measured atmospheric wind or downstream aerodynamic loads. The original simulator missed all 16 known-answer checks. The neural adapter pilot failed its paired error gates, its follow-up was unexecuted, and adaptive spread scaling yielded no gain. The original neural training pipeline remains unreproduced. The T4 results use synthetic workloads and depend on timing boundaries. The 872-field evaluation remains sealed. [Scientific limits](review/Manuscript.pdf) · [Computing evidence](review/COMPUTE_REPORT.md)

## Research release

The [versioned release](https://github.com/Prakhar2828/wind-vision-research/releases/tag/wind-vision-research-2026-12-11) contains the canonical snapshot and seven research archives. Download the portable model and example for the interactive app, or inspect the historical notebook sources, raw scores, checkpoints and CPU/GPU measurements. [Download inventory](data/README.md#research-archives) · [Extraction and reproduction](docs/REPRODUCTION.md#using-the-supplements) · [Research chronology](https://github.com/Prakhar2828/wind-vision-research/blob/ae7c8b5f15a0795eed36b617e9fdbb74b1e1ec82/docs/scientific-curation/CHRONOLOGY_AND_STAGE_LEDGER.md)

Prakhar Pandey led the PhysicsNeMo investigation. James E. Warner was principal investigator. The manuscript discloses OpenAI Codex assistance. Independently authored software is under BSD-3-Clause. Researcher-owned scientific documents and figures are under CC BY 4.0. [Citation](CITATION.cff) · [Attribution and licensing](docs/ATTRIBUTION.md)

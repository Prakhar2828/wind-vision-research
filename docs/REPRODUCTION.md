# Reproduction capabilities

| Capability | Included material | Additional dependency and scope |
|---|---|---|
| Install Wind VISION and access CLI help | `pyproject.toml`, `src/`, verified `artifacts/wheels/windvision-0.4.2-py3-none-any.whl`, and pinned base requirements | Python 3.12 and compatible NumPy/h5py. Verified with Apple ARM64. Install dependencies from an approved source. |
| Run standalone example | `experiments/gaussian/example.py`, `experiments/gaussian/synthetic.py`, pinned NumPy | No archive, GPU or research model. |
| Regenerate the independent Gaussian experiment | `experiments/gaussian/synthetic.py`, `experiments/gaussian/PROTOCOL_SYNTHETIC.md`, `experiments/gaussian/expected_summary.json` | Run `"$ENV_DIR/bin/python" -B experiments/gaussian/verify_synthetic.py` from the repository root to replay and compare all 57 values. Absolute and relative tolerances are each `1e-12`. The check generates its result outside the extraction. |
| Replay a saved result | `metrics/frozen_summary.json` contains previously computed aggregate numbers. `experiments/gaussian/expected_summary.json` gives synthetic verification targets. | Aggregate reading supplies provenance and verification targets. Independent rescoring of archived wind requires the original prediction/truth or approved per-field score records. |
| Run observation-only app and portable inference | Install the toolkit and use the app or CLI. | Model manifest and NPZ, and a geometry-matched observation input or example from the portable release archive. The original input paths are listed in the [controlled asset inventory](../data/OPTIONAL_ASSETS.tsv). The app is local-only. |
| Run synthetic CUDA, CPU or architecture benchmarks | `benchmarks/benchmark_stochastic.py`, installed benchmark and architecture entry points, archived aggregate medians. | Install an approved PyTorch build and match driver/runtime for CUDA. Benchmark results depend on workload, synchronization, timing boundary, CPU threading and devices. A new remote run requires separate authorization. |
| Reproduce retrospective wind evaluation | `experiments/historical/` contains the protocol/scripts plus supporting v6 JSON and diagnostics source. | Needs the separately authorized wind512 archive, the model bundle and, for the 256-field analyses, both pinned calibration exports. The probability analysis also requires the exact separately authorized Cell 19 file. The frozen v6 reproduction comparison needs its original per-field record. |
| Regenerate original wind or retrain original neural pipeline | Original notebooks, model records and benchmark attribution are indexed separately. | Original wind simulator failed 16 of 16 known-answer checks. Neural training reproduction remains incomplete. Selected checkpoints and source notebooks are in the research archives. Sealed historical evaluation remains excluded. |

## Install and smoke check on CPU

Start in a pristine extraction. Run strict integrity verification before initializing Git, installing dependencies, or generating outputs. Set `ENV_DIR` to an absolute path outside the snapshot. Use a separate working copy for Git and place generated outputs outside the verified extraction.

```sh
python3.12 -B qa/verify.py
WORK=$(mktemp -d)
ENV_DIR="$WORK/env"
python3.12 -m venv "$ENV_DIR"
"$ENV_DIR/bin/python" -m pip install -r requirements-cpu.txt
"$ENV_DIR/bin/python" -m pip install --no-deps artifacts/wheels/windvision-0.4.2-py3-none-any.whl
"$ENV_DIR/bin/windvision-predict" --help
"$ENV_DIR/bin/windvision-app" --help
"$ENV_DIR/bin/python" -B experiments/gaussian/example.py
"$ENV_DIR/bin/python" -B -m unittest discover -v -s tests
```

Use an absolute path for `ENV_DIR` in the commands above. See the fresh Gaussian run below. Discovery runs all 60 tests. An absent optional model bundle skips only the tests that depend on it. A present, incomplete or corrupt bundle still fails the original checks. The standalone integrity test creates its own temporary fixture. The optional PyTorch backend enables a CPU-only synthetic parity test. To exercise the portable tests, supply the matching release model and examples under `model/`.

### CPU benchmark software check

From the repository root, use the wheel environment with compatible PyTorch installed. The historical thread driver imports a helper shipped under `benchmarks`. The command runs the driver's software smoke path using the helper's small fixture at both precisions. Use a new output path outside the extraction. No historical thread sweep is needed for this check.

```sh
RESULT_FILE="$WORK/cpu-smoke.json"
PYTHONPATH="$PWD/benchmarks" "$ENV_DIR/bin/python" -B experiments/historical/referee-response/cpu.py --threads 1 --smoke --out "$RESULT_FILE"
```

For a separately authorized historical run, use the same PYTHONPATH and the driver's documented `--threads` and `--out` arguments. The synthetic reproduction uses frozen inputs. Pinned NumPy on Apple ARM may emit matrix-multiply warnings. The verifier checks the finiteness and agreement of all 57 reported values.

## Run the approved model

Supply `BUNDLE_DIR` and `INPUT_NPZ` explicitly and set `OUTPUT_NPZ="$WORK/reconstruction.npz"`. Use the frozen 40-track geometry and time grid. Run the app on the loopback URL it prints.

```sh
"$ENV_DIR/bin/windvision-predict" --bundle "$BUNDLE_DIR" --input "$INPUT_NPZ" --out "$OUTPUT_NPZ" --pairs 8 --seed 490701
"$ENV_DIR/bin/windvision-app" --bundle "$BUNDLE_DIR" --example "$INPUT_NPZ"
```

## Restore relative paths for archive-based scripts

Copy the contents of `experiments/historical/` to a scratch repository root, preserving its directory structure. Copy the individually approved v6 model files to `release/windvision-reviewed-internal-v6/model/` under that scratch root. For the 256-field analysis place the two approved exports at `experiments/phase-a/calibration-20261207-153216/`. Set the archive root via `--archive`. Use the installed toolkit in the scratch Python environment. Run the three historical commands from that scratch root. Set each output to a distinct new filename. The retained v6 manifest pins source records for these scripts. The partial v6 tree inside the scratch directory serves as an evidence input and has no independent release status.

Once all named inputs are cleared and placed in the scratch tree, run the appropriate command there with `ARCHIVE_ROOT` set to an absolute path and `WORK` the external scratch output directory:

```sh
"$ENV_DIR/bin/python" -B referee-response/point.py --archive "$ARCHIVE_ROOT" --out "$WORK/point-scores.json"
"$ENV_DIR/bin/python" -B referee-response/robustness.py --archive "$ARCHIVE_ROOT" --out "$WORK/robustness-scores.json"
"$ENV_DIR/bin/python" -B referee-response/probability.py --archive "$ARCHIVE_ROOT" --out "$WORK/probability-scores.json"
```

Use a different new path for each command. Copy the individually approved v6 supporting JSON listed in the [controlled asset inventory](../data/OPTIONAL_ASSETS.tsv) to the corresponding scratch-relative locations. The canonical acceptance check did not execute archived-data experiments.

## Editable documents

From `review/`, use an installed XeLaTeX or LuaLaTeX distribution with fontspec, amsmath, amssymb, geometry, graphicx and hyperref. Compile each of `Manuscript.tex` and `Supplement.tex` in a scratch copy. The PDFs delivered here were generated with the local proof scripts. The reference macro is named `\WVReference` to avoid the cross-reference command `\Ref`. No conference template is asserted.

For the proof workflow, create an empty work directory outside the scratch copy. Run `python make_equations.py "$WORK"`, then `python typeset_proof.py "$WORK" --fonts "$FONT_DIR"` and `python build_presentation.py "$WORK" --fonts "$FONT_DIR"`. These require Matplotlib, ReportLab and PyMuPDF. Supply a directory with licensed Times New Roman, Bold and Italic, and Arial and Arial Bold TTFs. Fonts are not distributed. The scripts write PDFs and notes beside the editable sources.

## Reading a saved result

From the repository root, standard-library Python can display a stored experiment result without generating fields or fitting a model.

```sh
python3 -c 'import json; r=json.load(open("metrics/frozen_summary.json"))["point"]["development"]["levels"]["0.5"]["methods"]; print(round(r["noise_aware"]["rmse_mps"], 6), round(r["noise_aware_spatial"]["rmse_mps"], 6))'
```

Expected output is `0.605921 0.634249` m/s, rounded for display. These are two saved aggregate numbers, not a historical rescore.

## Fresh Gaussian run

After installation, execute the following from the root. The verifier copies the frozen code and protocol to temporary storage, verifies their digests, generates the four independent cohorts, runs the oracle gate and compares the 57 reference values. The matched pooled and spectral RMSEs round to 0.388246 and 0.391989 m/s. Under mismatch they round to 0.421304 and 0.425572 m/s. Fresh per-field output is optional and must use a new path.

```sh
"$ENV_DIR/bin/python" -B experiments/gaussian/verify_synthetic.py
# To retain the experiment output instead:
"$ENV_DIR/bin/python" -B experiments/gaussian/synthetic.py --out "$WORK/gaussian-fieldscores.json"
```

This CPU workflow needs only NumPy, 25 sensors, 64 samples per history and a largest cohort of 192 fields. The development oracle coverage gate is 84–96%. The summary verifier uses absolute and relative tolerances of 1e-12. See [local acceptance results](ACCEPTANCE.md) for measured execution cost.

## Advanced execution boundaries

| Workflow | Environment, expected output and checks | Status |
|---|---|---|
| Portable inference and app | Base CPU environment and matching authorized 40-track observations/model. The predict command above returns an NPZ with mean, bands and samples for 100 tracks and 256 times. Samples preserve input tracks. The frozen model fixture test compares stored arrays exactly. App listens on loopback. | Import and CLI help verified. Inference passed the released model fixture; the interactive app uses this same bundle. |
| Retrospective fits | CPU NumPy/h5py and approved inputs identified above. Each driver writes a new JSON. Match the registered field identities first. Expected 64-field matched-noise gains are 0.028328 and 0.070572 m/s. The point protocol requires historical baseline parity within 1e-7 m/s. Other checks and stopping rules are experiment-specific. | Protocol and code included. Field scores and supporting exports are in the release. Original wind fields remain separately held. Time and memory were not measured in the canonical check. |
| CPU sampler smoke | Optional Torch and CPU, one small field, two pairs, both precisions. Expect an explicit pass in both precisions and a JSON software-check receipt. Internal parity limits are precision-specific in the harness. | Verified locally. |
| GPU stochastic benchmark | On separately authorized compatible CUDA hardware and Torch, run the command below for a new synchronized timing record. Original workload uses three warmups and nine repetitions. Common-innovation correctness gates must pass. No hardware-independent latency threshold. | Historical T4 medians only. Four fields, 16 pairs, chunk 16, FP32: 2.094 ms resident and 8.800 ms with copies. No canonical GPU execution. |
| Original simulator and neural training | Code pins, known-answer failure and notebook locators are documented. Recreating simulator fields needs the historical numerical conventions and random stream. Neural training needs original checkpoints, notebook environment, data and validated training procedure. | No validated reconstruction command, resource estimate or passing tolerance is available for complete historical regeneration or full retraining. |

```sh
# Only on separately approved CUDA resources
"$ENV_DIR/bin/python" -B benchmarks/benchmark_stochastic.py --device cuda:0 --output "$WORK/cuda-stochastic.json"
```

For source installation in a disposable copy, run `"$ENV_DIR/bin/python" -m pip install .` from the root using an approved build dependency source. The prebuilt wheel supports offline installation when NumPy and h5py are available. The data inventory gives individual upstream retrieval and hash checks. Historical evidence requirements exceed the inputs needed by the quick start.

## Figure preparation

The editable Figure 1 script uses the same six effects and paired intervals as the delivered vector panel. From the root, with Matplotlib available, run `python review/figures/plot_comparison.py --output "$WORK/comparison.pdf"`. PNG output is supported by changing the extension. The timing figure source uses the original raw timing replicates for min/max whiskers. With the released historical JSON matching the public file digest, run `python review/figures/plot_batching.py --record "$TIMING_JSON" --output "$WORK/batching.pdf"`. The bundled medians alone cannot regenerate those whiskers. The exact original vector panels are included for reading and document builds.

## Using the supplements

The base snapshot remains independently usable. Execute the install and Gaussian commands above in the snapshot root. The original local acceptance recorded 57/57 matches. For supplementary workflows, create a scratch tree. Set GROUP to the desired archive. Repeat the download block for each group needed. The matching tag and the digest-pinned manifest are required.

```sh
ROOT="$PWD"
WORK=$(mktemp -d)
mkdir -p "$WORK/download" "$WORK/repro"
cp -R experiments/historical/. "$WORK/repro/"
```

Keep this shell and scratch tree. Repeat the following block with the group name from the inventory.

```sh
GROUP=portable
NAME="wind-vision-${GROUP}-v1.zip"
URL=$(python3 -c 'import json,sys; print(json.load(open("RESEARCH_MANIFEST.json"))["supplements"][sys.argv[1]]["url"])' "$NAME")
curl -fL "$URL" -o "$WORK/download/$NAME"
python3 - "$NAME" "$WORK/download/$NAME" <<'PYVERIFY'
import hashlib,json,pathlib,sys
pin=json.load(open("RESEARCH_MANIFEST.json"))["supplements"][sys.argv[1]]["sha256"]
if hashlib.sha256(pathlib.Path(sys.argv[2]).read_bytes()).hexdigest()!=pin: raise SystemExit("Digest mismatch")
PYVERIFY
unzip -q "$WORK/download/$NAME" -d "$WORK/repro"
```

| Task | Required groups and use | Expected result and scope |
|---|---|---|
| CPU prediction, stochastic sampling, interactive application | `portable`. Set `BUNDLE_DIR="$WORK/repro/release/windvision-reviewed-internal-v6/model"` and `INPUT_NPZ="$BUNDLE_DIR/example_observations.npz"`. Use the predict and app commands above after installation. | CPU inference fixture passed with exact equality for mean, sigma, both interval pairs and samples. App uses the same bundle and local loopback. Browser interaction with this extraction was outside the smoke check. |
| Inspect raw field scores and recorded CPU timings | `wind-records` for archived wind, `independent-evidence` for Gaussian and thread results. Run `python3 -m json.tool "$WORK/repro/referee-response/results/point-001.json"` or substitute synthetic-001.json or cpu-threads1-001.json. | Stored JSON including field-level or timing evidence as applicable. Viewing scores requires no refit. |
| Historical wind refit | Extract `portable` and `wind-records`. Set the approved archive root to a directory containing the exact wind512 path in inputs.json. Probability also needs Cell 19 at its original relative path. Use the three scratch-root driver commands above after verifying field identities. | Conditional historical workflow. Wind512 and Cell 19 are separately held. No new historical rescore verified. |
| Figures | Figure 1 uses the base snapshot. For the timing panel extract `compute-records`, set `TIMING_JSON="$WORK/repro/experiments/performance/stochastic-colab-t4-001.json"` and use the plotting command above. | Figure source checks the exact raw replicate file against its registered digest. No benchmark execution required. |
| Historic GPU and PhysicsNeMo investigations | Read `$WORK/repro/history/l4/four_arm_benchmark_v1.json` in `compute-records`. Extract `notebook-sources` for notebook source inspection and `historical-inputs` for files under `approved-history/` with original master-relative paths. Use a JSON viewer for reports or a notebook viewer for sources. | Recorded measurements and inputs for inspection. Checkpoints have historical serialization and dependency requirements. No validated end-to-end training, simulator regeneration or actual-model CUDA replication command. |
| Review earlier calibration, closure and simulator evidence | Extract `phase-a-evidence`; open JSON under `$WORK/repro/experiments/phase-a/` with `python3 -m json.tool FILE`. Inspect NPZ arrays with NumPy and `allow_pickle=False`. | Recorded model diagnostics and generator mismatch measurements. Closed investigations remain closed. |

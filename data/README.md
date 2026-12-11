# Code, data and model availability

| Distributed material | Origin and provenance | Generation and verification |
|---|---|---|
| Gaussian reference summary | Frozen output of the bundled synthetic experiment. The summary records SHA-256 of its generator and protocol. The parent packet is pinned in the research manifest. | [Generator](../experiments/gaussian/synthetic.py), [parameters and seeds](../experiments/gaussian/PROTOCOL_SYNTHETIC.md), [output](../experiments/gaussian/expected_summary.json). Python 3.12 and NumPy 2.2.6 reproduce the 57 numerical values. Histories are generated in memory. |
| Frozen wind and compute aggregates | Selected metrics projected from controlled historical result records. [Aggregate JSON](../metrics/frozen_summary.json). Its sections map to original experiments in the [experiment index](../docs/EXPERIMENTS.md). | Distributed output pinned in SHA256SUMS. Release archives include the original field scores and timing replicates. Historical intervals cannot be reconstructed from pooled RMSE alone. |
| Historical metadata, protocol and prior receipts | Selected files from the reviewed internal v6 release, identified by its original file manifest. [Retained subset](../experiments/historical/release/windvision-reviewed-internal-v6). Package resource inputs.json holds the historical approved-input catalog and parent map. | Use the original manifest to verify selected files. Metadata and parent identities require their own clearance. A digest-verified receipt establishes the bytes of the receipt. |
| Manuscript, supplement, briefing and figures | Final proof PDFs from the researcher handoff. PDFs and editable source are indexed by exact source path and digest in the manifest. | The local proof pipeline uses Matplotlib mathtext, ReportLab, PyMuPDF and locally supplied fonts. Figure 1 can be drawn from the distributed aggregate. Historical timing whiskers need raw replicates. The README PNG is a raster rendering of the delivered comparison PDF. |
| Package and wheel | Authored windvision 0.4.2 Python source, HTML, JS, CSS and input catalog. | The supplied wheel and package resource bytes agree. The wheel is pure Python. The independent checks do not establish byte-for-byte reproducibility of its original build environment. |
| Trained models, original datasets and checkpoints | The repository stores these large materials separately in release assets, except for restricted original wind files. | The [optional asset inventory](OPTIONAL_ASSETS.tsv) identifies roles, controlled locators, approval boundaries and available SHA-256 pins. Use the release archive required by the workflow. Compare file SHA-256 with the inventory before loading. |

## Pinned upstream source

Warner and colleagues' original implementation is separate from the local conditioning toolkit. The catalog pins NASA random_field_c-lfm commit `921e666c8d6060ae13bfd901dcc7f74f819d0eea`. To inspect the two referenced upstream scripts download those individual files to a separate directory. No full dataset checkout is necessary. The commands below verify the catalog SHA-256 values. This preparation did not retrieve upstream files. [Pinned upstream tree](https://github.com/nasa/random_field_c-lfm/tree/921e666c8d6060ae13bfd901dcc7f74f819d0eea)

```sh
UPSTREAM_DIR=$(mktemp -d)
UPSTREAM=https://raw.githubusercontent.com/nasa/random_field_c-lfm/921e666c8d6060ae13bfd901dcc7f74f819d0eea/data/wind_data_generation
(cd "$UPSTREAM_DIR" && curl -fL "$UPSTREAM/generate_wind_data.py" -o generate_wind_data.py && curl -fL "$UPSTREAM/wind_sampler.py" -o wind_sampler.py)
(cd "$UPSTREAM_DIR" && shasum -a 256 -c <<'DIGESTS'
59e6115c26e3d6a8ae8e3ee3c586209db18e592cc7172b98b17e5a44a65194a4  generate_wind_data.py
68d7d9364fb437a45ae4dda7a79c8b51a204df2e5818c780537d6b8417ae8a2e  wind_sampler.py
DIGESTS
)
```

The full wind512 input and prior Cell 19 factor are separately held under local-processing-only permissions. The 872-field evaluation remains sealed. The original simulator and neural training workflow remain unreproduced.

## Research archives

Use the tagged repository with the following release assets. The SHA-256 values identify the compressed downloads. The [member inventory](SUPPLEMENT_MEMBERS.tsv) gives each extraction path, size and digest. The base snapshot contains the aggregate evidence. The supplements provide the following additional material.

| Download | Contents | Bytes | SHA-256 |
|---|---|---:|---|
| [wind-vision-compute-records-v1.zip](https://github.com/Prakhar2828/wind-vision-research/releases/download/wind-vision-research-2026-12-11/wind-vision-compute-records-v1.zip) | Recorded CPU, T4 and L4 timings. Personal account metadata removed from four receipts. | 92927 | `c4517b1273908cb1556a0788b9cf736678542af85597b82994715eca5c64be8b` |
| [wind-vision-historical-inputs-v1.zip](https://github.com/Prakhar2828/wind-vision-research/releases/download/wind-vision-research-2026-12-11/wind-vision-historical-inputs-v1.zip) | Historical checkpoints, predictions, ensemble fixtures, integration code and stage reports. | 32536725 | `9d1d18bb5628e1479ce64020ffe61d97e8565310e224e973e42347355ff8018f` |
| [wind-vision-independent-evidence-v1.zip](https://github.com/Prakhar2828/wind-vision-research/releases/download/wind-vision-research-2026-12-11/wind-vision-independent-evidence-v1.zip) | Independent Gaussian field scores and original CPU thread records. | 13336 | `c652ab75f730770da945f41835b6043dfd3fb3aa7a631ff8e256816549bc5bda` |
| [wind-vision-notebook-sources-v1.zip](https://github.com/Prakhar2828/wind-vision-research/releases/download/wind-vision-research-2026-12-11/wind-vision-notebook-sources-v1.zip) | Seven source-only historical notebooks. | 744092 | `41fc77cdfdb8c70a4adb4551ef3b222baf9db45093e00068fa9afce63ec57dce` |
| [wind-vision-phase-a-evidence-v1.zip](https://github.com/Prakhar2828/wind-vision-research/releases/download/wind-vision-research-2026-12-11/wind-vision-phase-a-evidence-v1.zip) | Earlier calibration, simulator and closure diagnostics and historical scripts. | 18948424 | `7ec2fe4f4296c741448c4c1b5cc6b1338b7315ecb526af2dd78f8f903e3737b5` |
| [wind-vision-portable-v1.zip](https://github.com/Prakhar2828/wind-vision-research/releases/download/wind-vision-research-2026-12-11/wind-vision-portable-v1.zip) | Portable model, observations and frozen stochastic reconstruction fixture. | 18250142 | `b75dfdd63ba282c7093515b613c77eb676eafe3df43a4779960f4fb4ee1cdbb9` |
| [wind-vision-wind-records-v1.zip](https://github.com/Prakhar2828/wind-vision-research/releases/download/wind-vision-research-2026-12-11/wind-vision-wind-records-v1.zip) | Historical score records, calibration exports and v6 supporting records. | 76417948 | `68ba5a4105f3f56617ab92b0ea3e858525efdbcd1a92d02e49b83073f3a5f5bd` |

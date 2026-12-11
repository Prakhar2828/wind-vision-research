# Locked scientific gates

The current sampler failed the realization-level fixture on all 16 training fields. The archived source files match the pinned upstream Git blobs. Source identity does not establish the historical UQpy package, LAPACK basis convention or sample stream. An alternative numerical backend can reproduce the same covariance while changing the law of a fixed-amplitude, independently phased generator when eigenvectors rotate within nearly repeated modes.

Unlock fresh evaluation only with a defensible untouched reference source and a field-level exposure manifest. For simulator-based confirmation, establish the intended original synthesis convention first. Keep the separate 448 fit, 64 historical development and 256 calibration IDs disjoint by parent. The 872-field evaluation is excluded.

The intended fresh split is 128 development and 256 confirmation fields. Freeze exact IDs, source hashes, generation seeds, configuration, scoring code and comparator weights before any scoring. Materialize observations first, hash predictions, then expose withheld truth to the scorer. Per-field bootstrap preserves pairing. If draws share generation randomness, resample the independent generation blocks.

The point criterion is at least 5% pooled RMSE reduction against the observed-height-profile, four-neighbor residual IDW comparator, with a positive paired 95% lower bound. Require the development gate before opening confirmation. Report marginal coverage, interval width, CRPS and joint diagnostics as supporting endpoints. The adaptive branch remains closed after zero improvement under its predefined constraint. Its archived prospective gate required at least 1% WIS improvement, positive paired lower bound and 90%/95% coverage errors within two percentage points.

## Executable point comparison

Use `python -m windvision.confirmation --protocol frozen.json predict --bundle model --observations observations.npz --out predictions.npz`. The CLI prints the prediction digest. Freeze that digest before using `python -m windvision.confirmation --protocol frozen.json score --predictions predictions.npz --predictions-sha256 DIGEST --truth withheld.npz --out scores.json`. Confirmation scoring additionally requires `--development-report development-scores.json` and its digest in the frozen confirmation protocol.

The protocol contains schema version 1, cohort role, ordered globally identifying Unicode field IDs, documented independence evidence, model SHA-256, observation SHA-256, truth SHA-256 and originating reference source SHA-256. Confirmation additionally records development field IDs and development report SHA-256. The observation file contains `field_ids`, `observed`, `sensor_ids`, `coordinates` and `times`. The truth file contains `field_ids`, `withheld_sensor_ids` and `withheld`. Scientific independence requires a reviewed exposure manifest for the originating reference source. The CLI verifies identity and order within each locked protocol.

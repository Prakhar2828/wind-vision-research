"""Field identity and partition isolation."""

import numpy as np


def validated_ids(values):
    ids = np.asarray(values)

    if ids.ndim != 1 or ids.dtype.kind not in "iu":
        raise ValueError("Expected one-dimensional integer IDs")

    if len(ids) == 0:
        raise ValueError("Empty field partition")

    if np.any(ids < 0):
        raise ValueError("Negative field identity")

    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate field identity")

    return ids.astype(np.int64)


def assert_parent_disjoint(**partitions):
    """Partitions must belong to the same parent-ID namespace."""

    checked = {
        name: validated_ids(ids)
        for name, ids in partitions.items()
    }

    names = list(checked)

    for i, left in enumerate(names):
        for right in names[i + 1:]:
            overlap = np.intersect1d(
                checked[left],
                checked[right],
            )

            if overlap.size:
                raise ValueError(
                    f"Parent overlap: {left}/{right}: "
                    f"{overlap[:10].tolist()}"
                )

    return checked


def require_exact_partition(actual, approved):
    actual = validated_ids(actual)
    approved = validated_ids(approved)

    if not np.array_equal(
        np.sort(actual),
        np.sort(approved),
    ):
        raise ValueError("Unapproved fitting partition")

    return actual

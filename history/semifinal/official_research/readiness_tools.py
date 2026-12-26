"""Common validation utilities for a product-level experiment, without fitting."""

from collections.abc import Mapping, Sequence
from math import ceil
from typing import Literal

import numpy as np


Event = Literal['positive', 'negative', 'unknown']


def nested_mcar_masks(observed, rates, *, seed: int) -> dict[float, np.ndarray]:
    """Return Boolean masks of additional hidden cells, nested by rate.

    Each rate uses the same random ordering of originally observed cells.
    Counts are rounded to the nearest cell, with ties rounded upward.
    """
    observed = np.asarray(observed)
    if observed.ndim != 2 or observed.dtype != np.dtype(bool) or not observed.size:
        raise ValueError('observed must be a non-empty 2D Boolean array')
    rates = tuple(float(rate) for rate in rates)
    if not rates or len(set(rates)) != len(rates) or not all(0 <= rate <= 1 for rate in rates):
        raise ValueError('rates must be distinct fractions in [0, 1]')
    observed_positions = np.flatnonzero(observed)
    ordering = np.random.default_rng(seed).permutation(observed_positions)
    masks = {}
    for rate in sorted(rates):
        count = int(len(ordering) * rate + 0.5)
        new_mask = np.zeros(observed.size, dtype=bool)
        new_mask[ordering[:count]] = True
        masks[rate] = new_mask.reshape(observed.shape)
    return masks


def validate_partition(partitions: Mapping[str, Sequence[int]], n_rows: int, *, groups=None) -> None:
    """Verify that subsets exactly partition row positions and never split a group."""
    if n_rows <= 0 or not partitions:
        raise ValueError('a positive row count and at least one partition are required')
    owners = {}
    group_owners = {}
    if groups is not None and (len(groups) != n_rows or any(group is None or group != group for group in groups)):
        raise ValueError('groups must align with all rows and contain no missing keys')
    for name, indices in partitions.items():
        if not len(indices):
            raise ValueError(f'empty partition: {name}')
        for idx in indices:
            if isinstance(idx, (bool, np.bool_)) or not isinstance(idx, (int, np.integer)) or not 0 <= idx < n_rows:
                raise ValueError(f'invalid row position: {idx!r}')
            if idx in owners:
                raise ValueError(f'repeated row {idx} in {owners[idx]} and {name}')
            owners[idx] = name
            if groups is not None:
                group = groups[idx]
                if group_owners.setdefault(group, name) != name:
                    raise ValueError(f'group {group!r} appears in multiple partitions')
    if len(owners) != n_rows:
        raise ValueError('partitions omit rows')


def union_status(events: Sequence[Event]) -> Event:
    """Derive an any-event status from fully specified or unknown components."""
    if not len(events) or any(event not in {'positive', 'negative', 'unknown'} for event in events):
        raise ValueError('provide an event status for every defined component')
    if 'positive' in events:
        return 'positive'
    if 'unknown' in events:
        return 'unknown'
    return 'negative'


def conformal_rank(calibration_size: int, alpha: float) -> int | None:
    """Return the one-based split conformal rank, or None for an infinite cutoff."""
    if isinstance(calibration_size, bool) or not isinstance(calibration_size, int) or calibration_size <= 0 or not 0 < alpha < 1:
        raise ValueError('calibration_size must be a positive integer and alpha in (0, 1)')
    rank = ceil((calibration_size + 1) * (1 - alpha))
    return rank if rank <= calibration_size else None


def directional_change(baseline: float, stressed: float, *, higher_is_better: bool,
                       relative_floor: float | None = None) -> tuple[float, float | None]:
    """Return the loss in performance and an optional relative loss percentage.

    Supply a positive relative_floor only if the metric has a meaningful ratio
    scale. A nonpositive denominator does not have a relative loss.
    """
    if not np.isfinite([baseline, stressed]).all():
        raise ValueError('both scores must be finite')
    if relative_floor is not None and (not np.isfinite(relative_floor) or relative_floor <= 0):
        raise ValueError('relative_floor must be finite and positive when supplied')
    loss = baseline - stressed if higher_is_better else stressed - baseline
    relative = 100 * loss / baseline if relative_floor is not None and baseline >= relative_floor else None
    return loss, relative


"""Compare fixed-lag results on identical central population spike-count distributions."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from scripts.summarize_trajectory import E


def common_counts(lags):
    """Compute exact overlap weights per animal pair without subsampling events.

    The center has five 32 ms windows. At lag zero averaging the two disjoint
    target groups divides the population count by two. A factor of ten recovers
    the full count. No direction score contributes to the weights.
    """
    ref = lags.loc[lags.lag_ms == 0, E + ["target_spikes"]].copy()
    total = 10*ref.pop("target_spikes")
    np.testing.assert_allclose(total, total.round(), atol=1e-8, rtol=0)
    ref["count"] = total.round().astype(int)
    data = lags.merge(ref, on=E, validate="m:1")
    if len(data) != len(lags):
        raise ValueError("incomplete lag panel")
    data["agreement"] = data["dot"]-data.other
    if data.agreement.isna().any():
        raise ValueError("missing other-event control")
    outcomes = ["agreement", "symmetric", "target_spikes"]
    grouped = data.groupby(["task", "animal", "lag_ms", "count"])
    means = grouped[outcomes].mean()
    means["size"] = grouped.size()
    animals = {task: sorted(g.animal.unique()) for task, g in data.groupby("task")}
    rows = []
    for pf, linear, lag in product(animals["pf"], animals["linear"], sorted(data.lag_ms.unique())):
        a, b = means.loc[("pf", pf, lag)], means.loc[("linear", linear, lag)]
        common = a.index.intersection(b.index)
        weights = np.minimum(a.loc[common, "size"], b.loc[common, "size"]).to_numpy()
        if not weights.sum():
            continue
        row = {"open_field": pf, "linear_track": linear, "lag_ms": lag,
               "overlap": weights.sum(), "mean_spikes": np.average(common, weights=weights)}
        for group, table in [("pf", a), ("linear", b)]:
            x = table.loc[common]
            row[group+"_agreement"] = np.average(x.agreement, weights=weights)
            n = weights @ x.target_spikes
            row[group+"_symmetric"] = (weights @ x.symmetric)/(n*np.log(2)) if n else np.nan
        rows.append(row)
    return pd.DataFrame(rows)

"""Audit and summarize the independent directional-continuity experiment.

Each animal has equal weight after averaging its eligible events. The four
primary tests are heading and walk agreement at 32 and 64 ms in the declared
primary task. Their two-sided animal sign tests receive a Holm correction.
Window reversals are a separate one-sided diagnostic of the raw products.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd
from scipy.stats import binomtest

KEY = ["task", "animal", "session", "event"]
SESSION = KEY[:-1]
META = ["bins", "units", "states", "splits", "total", "spikes", "empty_splits"]
DECODERS = ("heading", "walk", "trend")
LAGS = (0, 32, 64, 96, 128)
MODELS = ("redraw", "ms24", "ms96", "ms192", "fixed")
TERMS = tuple(f"w{i}{j}" for i in range(5) for j in range(i, 5))
REFERENCE = tuple(f"other{lag}" for lag in LAGS)
REVERSALS = 9999
SEED = 20261214
TIE = 1e-12
TAIL_RTOL = 1e-10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def holm(values):
    """Keep the declared family size when an uninformative test returns NaN."""
    p = np.asarray(values, dtype=float)
    work = np.where(np.isfinite(p), p, 1.)
    order = np.argsort(work, kind="stable")
    answer = np.empty(len(p))
    answer[order] = np.minimum(1., np.maximum.accumulate(work[order]*np.arange(len(p), 0, -1)))
    answer[~np.isfinite(p)] = np.nan
    return answer


def sign_test(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    positive = int((x > TIE).sum())
    negative = int((x < -TIE).sum())
    n = positive+negative
    return {"positive": positive, "negative": negative, "ties": len(x)-n,
            "animal_sign_p_two_sided": binomtest(positive, n).pvalue if n else np.nan}


def orientation_tail(null, observed):
    """Include numerical ties conservatively in the upper randomization tail.

    Raw products and null products are reconstructed from separately rounded
    CSV columns. Without this guard, a zero-information animal can acquire a
    small p value solely through parser or summation roundoff.
    """
    null = np.asarray(null, dtype=float)
    require(null.ndim == 1 and len(null) and np.isfinite(null).all() and np.isfinite(observed),
            "invalid orientation tail inputs")
    exceed = (null >= observed) | np.isclose(null, observed, rtol=TAIL_RTOL, atol=TIE)
    return (1+np.count_nonzero(exceed))/(1+len(null))


def validate(lags, orders, scores, animals=None):
    """Pair every observation and prove complete decoder/lag coverage."""
    required = [(lags, [*KEY, *META, "decoder", "lag_ms", "dot", "other", "adjusted", "signal_fraction", "occupied_fraction"]),
                (orders, [*KEY, *META, "decoder", *TERMS, *REFERENCE]), (scores, [*KEY, *META, *MODELS])]
    for frame, fields in required:
        require(not frame.empty and set(fields).issubset(frame.columns), "missing score table or fields")
        require(not frame[KEY].isna().any().any(), "missing observation key")
        require(np.isfinite(frame[META].to_numpy(dtype=float)).all(), "nonfinite observation metadata")
        ints = frame[["event", "bins", "units", "states", "splits", "total", "empty_splits"]].to_numpy(dtype=float)
        require(np.array_equal(ints, np.floor(ints)) and (ints >= 0).all(), "invalid integer metadata")
        require(frame.bins.eq(40).all() and frame.splits.eq(5).all(), "wrong windows or splits")
        require(frame.units.ge(2).all() and frame.states.ge(1).all(), "missing cells or grid")
        require(frame.empty_splits.le(5).all() and frame.spikes.ge(0).all() and (frame.spikes <= frame.total+TIE).all(), "invalid spike counts")
        require(frame.groupby(SESSION)[["units", "states"]].nunique().eq(1).all().all(), "changing cells or grid within a session")
    if animals is not None:
        require(len(animals) == len(set(animals)), "repeated declared animal")
        require(set(scores.animal).issubset(animals), "unexpected scored animal")
    require(not scores.duplicated(KEY).any(), "duplicate prediction observations")
    require(not orders.duplicated([*KEY, "decoder"]).any(), "duplicate order observations")
    require(not lags.duplicated([*KEY, "decoder", "lag_ms"]).any(), "duplicate lag observations")
    require(set(lags.decoder) == set(orders.decoder) == set(DECODERS), "wrong decoder set")
    require(set(lags.lag_ms) == set(LAGS), "wrong lag set")
    for frame, multiplicity in [(lags, len(DECODERS)*len(LAGS)), (orders, len(DECODERS))]:
        counts = frame.groupby(KEY).size()
        expected = scores.set_index(KEY).sort_index()
        require(counts.index.equals(expected.index) and counts.eq(multiplicity).all(), "incomplete paired observations")
        aligned = frame[KEY+META].merge(scores[KEY+META], on=KEY, suffixes=("_x", "_y"), validate="many_to_one")
        for field in META:
            np.testing.assert_allclose(aligned[field+"_x"], aligned[field+"_y"], rtol=0, atol=1e-10)
    require(np.isfinite(scores[list(MODELS)]).all().all(), "invalid log scores")
    require(np.isfinite(orders[list(TERMS)]).all().all() and np.isfinite(lags["dot"]).all(), "invalid direction products")
    sizes = scores.groupby(SESSION).size()
    for frame, fields in [(lags, ["other", "adjusted"]), (orders, REFERENCE)]:
        singleton = sizes.reindex(pd.MultiIndex.from_frame(frame[SESSION])).to_numpy() == 1
        for name in fields:
            require(np.array_equal(frame[name].isna(), singleton), "wrong different-event support")
            require(np.isfinite(frame.loc[~singleton, name]).all(), "nonfinite reference")
    np.testing.assert_allclose(lags.adjusted, lags["dot"]-lags.other, rtol=1e-10, atol=1e-11, equal_nan=True)
    require(lags.signal_fraction.between(0, 1).all() and lags.occupied_fraction.between(0, 1).all(), "invalid support fraction")
    require(lags.groupby([*KEY, "lag_ms"]).occupied_fraction.nunique().eq(1).all(), "different count support between decoders")
    unitless = orders.decoder.isin(["heading", "trend"])
    require(orders.loc[unitless, list(TERMS)].abs().le(1+1e-10).all().all(), "unbounded normalized products")
    require(orders.loc[unitless, list(REFERENCE)].stack().abs().le(1+1e-10).all(), "unbounded normalized reference")
    for decoder in DECODERS:
        cross = orders[orders.decoder == decoder].sort_values(KEY)
        for j, lag in enumerate(LAGS):
            frame = lags[(lags.decoder == decoder) & (lags.lag_ms == lag)].sort_values(KEY)
            require(frame[KEY].reset_index(drop=True).equals(cross[KEY].reset_index(drop=True)), "product event mismatch")
            values = cross[[f"w{i}{i+j}" for i in range(5-j)]].mean(axis=1)
            np.testing.assert_allclose(frame["dot"], values, rtol=1e-10, atol=1e-11)
            np.testing.assert_allclose(frame.other, cross[f"other{lag}"], rtol=1e-10, atol=1e-11, equal_nan=True)


def read(inputs, animals=None):
    files, frames, hashes, stems = {}, {}, {}, {}
    for name in ("lags", "orders", "scores"):
        files[name] = sorted(p for p in inputs.rglob(f"*_{name}.csv") if not p.name.startswith("validation_"))
        require(files[name], f"no {name} exports")
        stems[name] = {str(p.relative_to(inputs))[:-len(name)-4] for p in files[name]}
        frames[name] = pd.concat([pd.read_csv(p) for p in files[name]], ignore_index=True)
        for path in files[name]:
            hashes[path.relative_to(inputs).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    require(stems["lags"] == stems["orders"] == stems["scores"], "incomplete export triplets")
    validate(frames["lags"], frames["orders"], frames["scores"], animals)
    observed = sorted(frames["scores"].animal.unique())
    metadata = {"input_sha256": hashes, "declared_animals": sorted(animals) if animals is not None else None,
                "observed_animals": observed, "animals_without_scores": sorted(set(animals or [])-set(observed)),
                "scored_events": len(frames["scores"]), "scored_sessions": len(frames["scores"][SESSION].drop_duplicates()),
                "seed": SEED, "reversals": REVERSALS, "numerical_sign_tie_atol": TIE,
                "orientation_tail_tie_atol": TIE, "orientation_tail_tie_rtol": TAIL_RTOL}
    return frames, metadata


def orientation_draws(orders, seed, n=REVERSALS):
    """Use identical event-window signs for every decoder and lag.

    A global reversal leaves all products unchanged. Fixing the first window
    positive therefore leaves sixteen relative orientations. Each event gets
    its own independent orientation, shared across all neuronal splits.
    """
    signs = np.asarray([(1, *p) for p in product([-1, 1], repeat=4)])
    bank = []
    reference = None
    for decoder in DECODERS:
        frame = orders[orders.decoder == decoder].sort_values(KEY)
        index = frame[KEY].reset_index(drop=True)
        require(len(frame) > 0 and (reference is None or index.equals(reference)), "unpaired orientation inputs")
        reference = index
        columns = []
        for j in range(1, 5):
            values = frame[[f"w{i}{i+j}" for i in range(5-j)]].to_numpy()
            columns.append(values @ (signs[:, :-j]*signs[:, j:]).T/(5-j))
        bank.append(np.stack(columns, axis=2))
    bank = np.stack(bank, axis=2)  # event, pattern, decoder, lag
    rng = np.random.default_rng(seed)
    result = np.empty((n, len(DECODERS), 4))
    size = min(128, max(1, 1_000_000//(len(reference)*len(DECODERS)*4)))
    events = np.arange(len(reference))
    for start in range(0, n, size):
        count = min(n-start, size)
        patterns = rng.integers(16, size=(count, len(reference)), dtype=np.uint8)
        result[start:start+count] = bank[events, patterns].mean(axis=1)
    return result


def animal_lags(lags):
    rows = []
    for (task, decoder, lag, animal), g in lags.groupby(["task", "decoder", "lag_ms", "animal"]):
        y = np.sort(g.adjusted.dropna().to_numpy())
        remove = int(np.ceil(.01*len(y)))
        session = g.groupby("session").adjusted.mean().dropna()
        rows.append({"task": task, "decoder": decoder, "lag_ms": lag, "animal": animal,
                     "events": len(g), "adjusted_events": len(y), "sessions": g.session.nunique(),
                     "adjusted_sessions": len(session), "positive_sessions": int((session > TIE).sum()),
                     "negative_sessions": int((session < -TIE).sum()), "raw": g["dot"].mean(),
                     "adjusted": y.mean() if len(y) else np.nan,
                     "drop_top_1pct": y[:-remove].mean() if len(y) > remove else np.nan,
                     "signal_fraction": g.signal_fraction.mean(), "occupied_fraction": g.occupied_fraction.mean()})
    return pd.DataFrame(rows)


def lag_tables(lags, orders, primary_task, draws=REVERSALS):
    animals = animal_lags(lags)
    require(primary_task in set(animals.task), "primary task has no scored events")
    animal_nulls, task_nulls = {}, {}
    for (task, animal), frame in orders.groupby(["task", "animal"]):
        seed = [SEED, crc32(task.encode()), crc32(animal.encode()), 713]
        null = orientation_draws(frame, seed, draws)
        animal_nulls[task, animal] = null
        task_nulls.setdefault(task, []).append(null)
    animals["orientation_p_one_sided"] = np.nan
    for i, row in animals.iterrows():
        if row.lag_ms:
            col = DECODERS.index(row.decoder)
            null = animal_nulls[row.task, row.animal][:, col, row.lag_ms//32-1]
            animals.loc[i, "orientation_p_one_sided"] = orientation_tail(null, row.raw)
    rows = []
    for (task, decoder, lag), g in animals.groupby(["task", "decoder", "lag_ms"]):
        y = g.adjusted.dropna()
        primary = task == primary_task and decoder in ("heading", "walk") and lag in (32, 64)
        row = {"task": task, "decoder": decoder, "lag_ms": lag, "primary": primary,
               "animals": len(g), "adjusted_animals": len(y), "events": int(g.events.sum()),
               "adjusted_events": int(g.adjusted_events.sum()), "sessions": int(g.sessions.sum()),
               "adjusted_sessions": int(g.adjusted_sessions.sum()), "positive_sessions": int(g.positive_sessions.sum()),
               "negative_sessions": int(g.negative_sessions.sum()), "raw": g.raw.mean(), "adjusted": y.mean(),
               "min_leave_one_animal_out": (y.sum()-y.max())/(len(y)-1) if len(y) > 1 else np.nan,
               "drop_top_1pct": g.drop_top_1pct.mean(), "positive_after_drop": int((g.drop_top_1pct > TIE).sum()),
               "animals_after_drop": int(g.drop_top_1pct.notna().sum()),
               "signal_fraction": g.signal_fraction.mean(), "occupied_fraction": g.occupied_fraction.mean(), **sign_test(y)}
        if lag:
            null = np.mean(task_nulls[task], axis=0)[:, DECODERS.index(decoder), lag//32-1]
            row.update(orientation_p_one_sided=orientation_tail(null, row["raw"]), orientation_null_95pct=np.quantile(null, .95))
        else:
            row.update(orientation_p_one_sided=np.nan, orientation_null_95pct=np.nan)
        rows.append(row)
    summary = pd.DataFrame(rows)
    require(summary.primary.sum() == 4, "incomplete primary test family")
    for source, target in [("animal_sign_p_two_sided", "animal_sign_holm4"), ("orientation_p_one_sided", "orientation_holm4")]:
        summary[target] = np.nan
        summary.loc[summary.primary, target] = holm(summary.loc[summary.primary, source])
    return animals, summary


def prediction_tables(scores):
    """Scores already contain logarithms. Pool score differences before ratios."""
    rows = []
    for (task, animal), g in scores.groupby(["task", "animal"]):
        denominator = g.spikes.sum()*np.log(2.)
        for model in MODELS:
            difference = (g[model]-g.redraw).sum()
            advantage = (g.ms96-g[model]).sum()
            rows.append({"task": task, "animal": animal, "model": model, "events": len(g),
                         "sessions": g.session.nunique(), "spikes": g.spikes.sum(),
                         "gain_vs_redraw": difference/denominator if denominator > 0 else np.nan,
                         "ms96_minus_model": advantage/denominator if denominator > 0 else np.nan})
    animals = pd.DataFrame(rows)
    summary = []
    for (task, model), g in animals.groupby(["task", "model"], sort=False):
        y = g.gain_vs_redraw.dropna()
        summary.append({"task": task, "model": model, "animals": len(g), "scored_animals": len(y),
                        "events": int(g.events.sum()), "spikes": g.spikes.sum(), "gain_vs_redraw": y.mean(),
                        "positive_gain": int((y > TIE).sum()), "ms96_minus_model": g.ms96_minus_model.mean(),
                        "ms96_positive": int((g.ms96_minus_model > TIE).sum())})
    return animals, pd.DataFrame(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--animals", nargs="+")
    parser.add_argument("--primary-task", default="wtrack")
    args = parser.parse_args()
    frames, manifest = read(args.inputs, args.animals)
    animal, lag = lag_tables(frames["lags"], frames["orders"], args.primary_task)
    prediction, score = prediction_tables(frames["scores"])
    args.out.mkdir(exist_ok=True, parents=True)
    for name, table in [("validation_lags", lag), ("validation_animals", animal),
                        ("validation_scores", score), ("validation_predictions", prediction)]:
        table.to_csv(args.out/(name+".csv"), index=False, float_format="%.12g")
    manifest["primary_task"] = args.primary_task
    manifest["primary_contrasts"] = [[decoder, lag] for decoder in ("heading", "walk") for lag in (32, 64)]
    (args.out/"inputs.json").write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n")
    print(lag[lag.primary].to_string(index=False))


if __name__ == "__main__":
    main()

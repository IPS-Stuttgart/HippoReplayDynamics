"""Verify complete paired workflow exports and summarize effects at animal level."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.switch_direction import CONTRASTS
from scripts.switch_kernels import MODELS

EVENT = ["cohort", "animal", "session", "event"]
KEY = EVENT + ["split", "observation", "temperature"]
EXPECTED = {"early": 160, "later": 320, "hc11_dandi": 320, "direction": 320}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(root, suffix, n):
    paths = sorted(root.rglob("*_" + suffix + ".csv"))
    require(len(paths) == n, f"Expected {n} {suffix} files but got {len(paths)}")
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def verify_predictions(frame, names, cohorts, obs):
    require(set(frame.cohort) == set(cohorts) and set(frame.observation) == set(obs), "unexpected cohort or observation")
    require(not frame.duplicated(KEY).any() and not frame[KEY].isna().any().any(), "duplicate or missing key")
    require(np.isfinite(frame[list(names) + ["spikes"]]).all().all(), "missing or nonfinite score")
    require(set(frame.temperature) == {.30, 1.} and set(frame.split) == set(range(5)), "temperature or split mismatch")
    require((frame.groupby(EVENT).size() == len(obs)*10).all(), "incomplete splits")
    for cohort in cohorts:
        sub = frame.loc[frame.cohort == cohort]
        require(sub.animal.nunique() == 4 and sub.session.nunique() == 8, "missing session")
        require((sub.groupby("session").event.nunique() == EXPECTED[cohort]//8).all(), "incomplete event coverage")


def effects(frame, pairs):
    """Mean across splits within event. Rat score is ratio of summed nats to summed spikes in bits."""
    rat_results, totals = [], []
    for (cohort, observation, temperature), block in frame.groupby(["cohort", "observation", "temperature"]):
        for left, right in pairs:
            require(block[[left, right]].notna().all().all(), f"missing {left} or {right}")
            table = block.assign(delta=block[left] - block[right]).groupby(EVENT, as_index=False)[["delta", "spikes"]].mean()
            common = {"cohort": cohort, "observation": observation, "temperature": temperature, "model": left, "comparator": right}
            unit = []
            for animal, rows in table.groupby("animal"):
                require(rows.spikes.sum() > 0, "animal has no held-out spikes")
                unit.append(dict(**common, animal=animal, events=len(rows), nats_event=rows.delta.mean(),
                                 bits_spike=rows.delta.sum()/(rows.spikes.sum()*np.log(2)), median_nats=rows.delta.median(),
                                 wins=int((rows.delta > 1e-9).sum()), ties=int((rows.delta.abs() <= 1e-9).sum())))
            rat_results.extend(unit)
            rat = pd.DataFrame(unit)
            totals.append(dict(**common, events=len(table), positive_animals=int((rat.bits_spike > 0).sum()),
                               bits_spike=rat.bits_spike.mean(), min_animal=rat.bits_spike.min(), max_animal=rat.bits_spike.max(),
                               nats_event=rat.nats_event.mean(), median_nats=table.delta.median(), wins=rat.wins.sum(), ties=rat.ties.sum(),
                               min_omit_one=(rat.bits_spike.sum()-rat.bits_spike.max())/(len(rat)-1),
                               max_omit_one=(rat.bits_spike.sum()-rat.bits_spike.min())/(len(rat)-1)))
    return rat_results, totals


def order_metrics(frame):
    details, combined = [], []
    for cohort, sub in frame.groupby("cohort"):
        group = []
        for animal, block in sub.groupby("animal"):
            stats = {"cohort": cohort, "animal": animal, "events": len(block), "prior": block.prior_switch.mean(),
                         "posterior": block.posterior_switch.mean(), "evidence_increased": int((block.log_bf_imm_fixed > 1e-9).sum()),
                         "mean_log_bf": block.log_bf_imm_fixed.mean(), "median_log_bf": block.log_bf_imm_fixed.median()}
            for key in ("fragmented", "iid"):
                null = block[[f"{key}_shuffle_{i:02d}" for i in range(19)]].mean().to_numpy()
                real = block[key + "_real"].mean()
                require(np.isclose(real-null.mean(), block[key + "_excess"].mean()), "shuffle mismatch")
                stats[key + "_excess"] = real - null.mean()
                stats[key + "_above_null"] = int((block[key + "_excess"] > 0).sum())
            group.append(stats)
        details.extend(group)
        temp = pd.DataFrame(group)
        totals = {"cohort": cohort, "events": len(sub), "prior": temp.prior.mean(), "posterior": temp.posterior.mean(),
                      "evidence_increased": temp.evidence_increased.sum(), "mean_log_bf": temp.mean_log_bf.mean(),
                      "median_log_bf": sub.log_bf_imm_fixed.median()}
        for key in ("fragmented", "iid"):
            totals[key + "_excess"] = temp[key + "_excess"].mean()
            totals[key + "_above_null"] = temp[key + "_above_null"].sum()
            totals[key + "_positive_animals"] = (temp[key + "_excess"] > 0).sum()
        combined.append(totals)
    return details, combined


def bridge_metrics(frame):
    require(len(frame) == 480*5, "incomplete bridge")
    require(not frame.duplicated(EVENT + ["config", "gain", "temperature"]).any(), "duplicate bridge row")
    require((frame.groupby(EVENT).total.nunique() == 1).all(), "different spike totals in bridge")
    require((frame.groupby(EVENT).size() == 5).all(), "unpaired bridge")
    totals = []
    for population in ("early", "later", "combined"):
        obj = frame if population == "combined" else frame.loc[frame.cohort == population]
        for (config, gain, temp), block in obj.groupby(["config", "gain", "temperature"]):
            methods = ["momentum"] if config != "draft_3" else ["legacy_candidate", "momentum"]
            for method in methods:
                models = ["imm", "diffusion", method, "static", "fragmented"]
                require(np.isfinite(block[models]).all().all(), "invalid bridge scores")
                winners = block[models].idxmax(axis=1)
                gap = block[method] - block.imm
                totals.append({"cohort": population, "config": config, "gain": gain, "temperature": temp, "estimator": method,
                                   "events": len(block), "imm_wins": (winners == "imm").sum(), "momentum_wins": (winners == method).sum(),
                                   "diffusion_wins": (winners == "diffusion").sum(), "static_wins": (winners == "static").sum(),
                                   "fragmented_wins": (winners == "fragmented").sum(), "momentum_over_imm": (gap > 0).sum(),
                                   "median_momentum_minus_imm": gap.median(), "mean_momentum_minus_imm": gap.mean()})
    return totals


def summarize(root, out):
    data = read(root, "scores", 24)
    order = read(root, "order", 24)
    direction = read(root, "direction", 8)
    bridge = read(root, "bridge", 8)
    momentum = read(root, "momentum", 8)
    verify_predictions(data, MODELS, ["early", "later", "hc11_dandi"], ["poisson", "identity"])
    verify_predictions(direction, CONTRASTS, ["direction"], ["identity"])
    verify_predictions(momentum, ["imm", "momentum"], ["later"], ["identity"])
    ids = pd.concat([data[EVENT], direction[EVENT]]).drop_duplicates()
    require(not ids.duplicated(["session", "event"]).any(), "overlapping events")
    require(not order.duplicated(EVENT).any() and len(order) == 800, "order coverage")
    require(not order.isna().any().any(), "incomplete shuffle rows")
    def events(x):
        return set(x[EVENT].itertuples(index=False, name=None))
    require(events(order) == events(data), "shuffle selection mismatch")
    require(events(bridge) == events(data.loc[data.cohort != "hc11_dandi"]), "bridge selection mismatch")
    aligned = data.merge(momentum, on=KEY, suffixes=("", "_verify"), validate="one_to_one")
    require(len(aligned) == len(momentum) and np.array_equal(aligned.spikes, aligned.spikes_verify), "momentum cohort mismatch")
    np.testing.assert_allclose(aligned.imm, aligned.imm_verify, atol=1e-8, rtol=0.)
    parts = [effects(data, [("imm", name) for name in MODELS if name != "imm"] + [("drift","diffusion")]),
             effects(aligned, [("imm","momentum"), ("drift","momentum"), ("momentum","diffusion")]),
             effects(direction, [("drift", name) for name in CONTRASTS if name != "drift"])]
    animals = [row for part in parts for row in part[0]]
    overview = [row for part in parts for row in part[1]]
    temp_totals = []
    for block, models in [(data, MODELS), (momentum, ("momentum",)), (direction, CONTRASTS)]:
        matched = [k for k in KEY if k != "temperature"]
        a = block.loc[block.temperature == 1].merge(block.loc[block.temperature == .3], on=matched, validate="one_to_one", suffixes=("", "_sharp"))
        require(len(a)*2 == len(block) and (a.spikes == a.spikes_sharp).all(), "temperature cohorts differ")
        _, contrasts = effects(a, [(name, name + "_sharp") for name in models])
        temp_totals += contrasts
    # Post hoc influence diagnostic, computed after the heading test.
    heading = direction.assign(delta=direction.drift - direction.drift_redraw)
    sessions = []
    for (session, t), sub in heading.groupby(["session", "temperature"]):
        paired = sub.groupby("event")[["delta", "spikes"]].mean().sort_values("delta")
        kept = paired.iloc[:-2]
        sessions.append({"session": session, "temperature": t, "events": len(paired),
                         "bits_spike": paired.delta.sum() / (np.log(2)*paired.spikes.sum()),
                         "omit_two_largest_gains": kept.delta.sum() / (np.log(2)*kept.spikes.sum())})
    detail, group = order_metrics(order)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("heldout", overview), ("heldout_by_animal", animals), ("order", group), ("order_by_animal", detail),
                       ("matched_windows", bridge_metrics(bridge)), ("inference_temperature", temp_totals), ("heading_by_session", sessions)]:
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False, float_format="%.10g")
    meta = {"input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*.csv")) if p.parent != out},
                "disjoint_event_counts": ids.groupby("cohort").size().to_dict(),
                "original_scores": len(data), "paired_momentum_scores": len(momentum), "followup_scores": len(direction),
                "max_imm_repeat_error": float(np.abs(aligned.imm - aligned.imm_verify).max())}
    (out / "checks.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(pd.DataFrame(overview).query("observation=='identity' and temperature==1").round(5).to_string(index=False))
    print(pd.DataFrame(group).round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    summarize(args.root, args.out)

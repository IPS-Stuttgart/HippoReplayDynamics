"""Post hoc descriptive sensitivity of conditional prediction to large gains.

Remove each animal's largest ceil(1% * N) event log-score gains separately for
each model. Recompute the retained log-gain numerator and held-out spike
denominator, then average the resulting ratios equally across animals.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from scripts.independent_summary import MODELS, read

DROP_FRACTION = .01
TIE_NATS = 1e-9


def measurements(events):
    """Events contain paired gain in nats, mean held-out spikes, session and ID."""
    gain = math.fsum(event[0] for event in events)
    spikes = math.fsum(event[1] for event in events)
    denominator = spikes*math.log(2.)
    wins = sum(event[0] > TIE_NATS for event in events)
    losses = sum(event[0] < -TIE_NATS for event in events)
    return {"events": len(events), "held_out_spikes": spikes, "denominator_spikes_ln2": denominator,
            "log_gain_nats": gain, "gain_bits_per_spike": gain/denominator if denominator > 0 else None,
            "wins": wins, "losses": losses, "ties": len(events)-wins-losses}


def equal_animal_summary(records, name):
    parts = [row[name] for row in records]
    gains = [part["gain_bits_per_spike"] for part in parts if part["gain_bits_per_spike"] is not None]
    return {"scored_animals": len(gains), "gain_bits_per_spike": math.fsum(gains)/len(gains) if gains else None,
            "positive_animals": sum(part["log_gain_nats"] > TIE_NATS for part in parts),
            **{field: sum(part[field] for part in parts) for field in ("events", "wins", "losses", "ties")},
            "held_out_spikes": math.fsum(part["held_out_spikes"] for part in parts)}


def calculate(inputs, animals):
    frames, manifest = read(inputs, animals)
    records, groups = [], defaultdict(list)
    for (task, animal), frame in frames["scores"].groupby(["task", "animal"], sort=True):
        count = int(math.ceil(DROP_FRACTION*len(frame)))
        for model in MODELS:
            if model == "redraw":
                continue
            events = [(float(row[model])-float(row["redraw"]), float(row["spikes"]),
                       str(row["session"]), int(row["event"])) for row in frame.to_dict("records")]
            # Resolve equal gains by session/event, without using spike count.
            events.sort(key=lambda event: (event[0], event[2], event[3]))
            kept, removed = events[:-count], events[-count:]
            record = {"task": task, "animal": animal, "model": model, "drop_count": count,
                      "actual_drop_fraction": count/len(events), "full": measurements(events),
                      "kept": measurements(kept), "removed": measurements(removed),
                      "removed_event_ids": [{"session": event[2], "event": event[3]} for event in removed]}
            records.append(record)
            groups[task, model].append(record)
    summary = [{"task": task, "model": model, "animals": len(rows),
                "drop_count": sum(row["drop_count"] for row in rows),
                "full": equal_animal_summary(rows, "full"), "kept": equal_animal_summary(rows, "kept")}
               for (task, model), rows in sorted(groups.items())]
    return {"analysis": "post_hoc_prediction_influence", "reference_model": "redraw",
            "drop_fraction": DROP_FRACTION, "numerical_sign_tie_atol_nats": TIE_NATS,
            "method": "Within each animal and model remove ceil(0.01 * N) events with the largest paired log-score gain over redraw, "
                      "recompute the numerator and corresponding retained spike denominator, then average rat ratios equally. "
                      "Event scores and spike counts already average the same five overlapping cell splits. "
                      "Gain ties in the removal ranking are resolved by session then event ID. "
                      "Wins, losses and ties use the stated absolute tolerance in nats; positive-animal counts apply that tolerance to total log gains.",
            "interpretation": "Post hoc descriptive influence check. Removal sets are model-specific, so retained profiles do not form "
                              "a paired comparison between memory settings. Event sign counts do not represent independent biological replicates. "
                              "No inferential p-values are calculated. Small samples can lose more than 1% of their events through ceiling.",
            "inputs": manifest,
            "source_score_sha256": {path: digest for path, digest in manifest["input_sha256"].items() if path.endswith("_scores.csv")},
            "animals": records, "summary": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output JSON file")
    parser.add_argument("--animals", nargs="+", required=True)
    args = parser.parse_args()
    result = calculate(args.inputs, args.animals)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n")
    for row in result["summary"]:
        print(row["task"], row["model"], "full bits/spike", row["full"]["gain_bits_per_spike"],
              "retained bits/spike", row["kept"]["gain_bits_per_spike"])


if __name__ == "__main__":
    main()

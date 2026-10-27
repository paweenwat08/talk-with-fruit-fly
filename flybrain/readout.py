import numpy as np

from flybrain.models import Reading

TOP_N = 10


def read(rates, baseline, config, weights, comparison=None):
    behaviors = []
    for b in config.behaviors.values():
        groups = [[weights.index_of[r] for r in g["root_ids"]] for g in b.readout]
        allidx = [i for g in groups for i in g]
        cur = float(rates.mean_hz[allidx].mean())
        delta = cur - float(baseline.mean_hz[allidx].mean())
        state, glow = "none", 0.0
        drop = None
        if b.suppressible and comparison is not None:
            drop = float(comparison.mean_hz[allidx].mean()) - cur
        if drop is not None and drop > b.threshold_hz:
            state, glow = "suppressed", float(np.clip(drop / b.glow_full_hz, 0, 1))
        elif delta >= b.threshold_hz:
            state, glow = "up", float(np.clip(delta / b.glow_full_hz, 0, 1))
        behaviors.append({
            "id": b.id, "label": b.label, "region": b.region,
            "state": state, "glow": glow,
            "readout": [
                {"name": g["name"],
                 "rate_hz": float(rates.mean_hz[idx].mean()),
                 "std_hz": float(rates.std_hz[idx].mean()),
                 "baseline_hz": float(baseline.mean_hz[idx].mean())}
                for g, idx in zip(b.readout, groups)
            ],
        })
    d = rates.mean_hz - baseline.mean_hz
    order = np.lexsort((weights.root_ids, -np.abs(d)))[:TOP_N]
    top = [{"root_id": str(int(weights.root_ids[i])), "cell_type": weights.cell_types[i],
            "rate_hz": float(rates.mean_hz[i]), "delta_hz": float(d[i])} for i in order]
    return Reading(behaviors=behaviors, top_neurons=top)

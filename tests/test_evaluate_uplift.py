import pandas as pd

from src.evaluate_uplift import verdict


def test_verdict_rule():
    rows = []
    for m, lo, hi in (("a", 0.001, 0.003), ("b", -0.002, 0.004), ("c", -0.005, -0.001)):
        for metric in ("area", "uplift@10"):
            rows.append({"model": m, "metric": metric, "diff_vs_baseline": (lo + hi) / 2, "diff_lo": lo, "diff_hi": hi})
    v = {(r["model"], r["metric"]): r for r in verdict(pd.DataFrame(rows), ["a", "b", "c"], (0.1,))}
    assert v[("a", "uplift@10")]["beats_baseline"] and not v[("a", "area")]["worse_than_baseline"]
    assert not v[("b", "area")]["beats_baseline"] and not v[("b", "area")]["worse_than_baseline"]
    assert v[("c", "uplift@10")]["worse_than_baseline"]

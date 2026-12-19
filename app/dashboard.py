"""Streamlit campaign simulator.

Run (from the project root):
    streamlit run app/dashboard.py

Tabs
  Campaign simulator  prices + budget -> net value of each targeting policy (test set, doubly robust)
  Segments            persuadables / sure things / lost causes / sleeping dogs
  Score users         score the sample users or your own CSV; download; feature drift check
  A/B test plan       sample size and minimum detectable effect for the rollout test

Uses models/ when the pipeline has been run (plus `python -m src.export_artifacts`), otherwise
the committed demo/ bundle (`python -m src.make_demo_bundle`).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src import simulator as sim
from src.ab_test import minimum_detectable_effect, sample_size_mean_diff
from src.config import load_config
from src.monitoring import drift_report
from src.scoring import InputValidationError, UpliftScorer
from src.segments import SEG_COLORS, SEG_LABELS, SEGMENTS

st.set_page_config(page_title="Campaign targeting simulator", layout="wide")
CFG = load_config()
DEMO = ROOT / "demo"
MODELS = CFG["paths"]["models_dir"] if (CFG["paths"]["models_dir"] / "policy_aggregates.parquet").exists() else DEMO / "models"
METRICS = CFG["paths"]["reports_dir"] / "metrics"
if not (METRICS / "segments.json").exists():
    METRICS = DEMO / "metrics"
USING_DEMO = str(MODELS).startswith(str(DEMO))
RANK_COLORS = {"value": "#6a4ce2", "response_conversion": "#257de0", "response_visit": "#f47230",
               "visit_uplift": "#00b894", "random": "#9c9c9c"}
RANK_ORDER = ["value", "response_conversion", "response_visit", "visit_uplift", "random"]
INK, MUTED = "#191919", "#666666"


@st.cache_resource
def get_scorer():
    return UpliftScorer.load(CFG, MODELS)


@st.cache_data
def get_aggregates():
    return pd.read_parquet(MODELS / "policy_aggregates.parquet")


@st.cache_data
def get_json(path: str):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def money(x: float) -> str:
    return f"{x:,.0f}"


# ---------------- sidebar: business assumptions ----------------
st.sidebar.title("Campaign targeting")
st.sidebar.caption("Business assumptions (scenario values, not Criteo figures)")
d = CFG["decision"]
vc = st.sidebar.select_slider("Value of one incremental conversion", sim.VALUE_PER_CONVERSION_GRID,
                              value=int(d["value_per_conversion"]))
vv = st.sidebar.select_slider("Value of one incremental visit", sim.VALUE_PER_VISIT_GRID, value=float(d["value_per_visit"]))
cost = st.sidebar.slider("Cost per contact", 0.01, 0.20, float(d["cost_per_contact"]), 0.01)
cap = st.sidebar.slider("Cap on share of users contacted", 0.05, 1.0, 0.20, 0.05,
                        help="Guards against the break-even rule contacting almost everyone when contacts are very cheap.")
if USING_DEMO:
    st.sidebar.caption("Running from the bundled demo artifacts (demo/).")
st.sidebar.markdown("[Source code & docs](https://github.com/Litla8/criteo-uplift-modeling)")

try:
    agg = get_aggregates()
    scorer = get_scorer()
except FileNotFoundError as e:
    st.error(f"Artifacts missing: {e}. Run `python -m src.export_artifacts` (or `python -m src.make_demo_bundle`).")
    st.stop()

tab_sim, tab_seg, tab_score, tab_ab = st.tabs(["Campaign simulator", "Segments", "Score users", "A/B test plan"])

# ---------------- tab 1: simulator ----------------
with tab_sim:
    rec = sim.recommend(agg, vc, vv, cost, cap)
    curves = {r: sim.curve(agg, r, vc, vv, cost) for r in RANK_ORDER}
    pol, ev = rec["policy"], rec["contact_everyone"]
    st.subheader("Who should we contact, and what is it worth?")
    st.caption("Measured on the untouched test set (4.19M users from a randomised experiment) with doubly robust "
               "estimates, scaled to 1 million users. Only visits and conversions the ads caused are counted.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Recommended share to contact", f"{rec['recommended_share']:.1%}",
              "capped" if rec["capped"] else "value score > cost", delta_color="off", delta_arrow="off")
    k2.metric("Net value per 1M users", money(pol["net_value"]),
              f"95% CI {money(pol['net_value_lo'])} to {money(pol['net_value_hi'])}", delta_color="off", delta_arrow="off")
    k3.metric("Contact everyone instead", money(ev["net_value"]), f"{money(rec['gain_vs_everyone'])} less", delta_color="off", delta_arrow="off")
    k4.metric("Return on ad spend", f"{pol['roi']:.1f}x" if pol["roi"] is not None else "n/a",
              f"cost / incr. conversion {pol['cost_per_incremental_conversion']:.2f}"
              if pol["cost_per_incremental_conversion"] else "", delta_color="off", delta_arrow="off")
    if rec["capped"]:
        st.warning(f"The break-even rule would contact {rec['rule_share']:.0%} of users: at these prices tiny predicted "
                   f"uplifts clear the bar, so the cap ({cap:.0%}) applies. Step 9 found the rule unreliable in this regime.")

    long = pd.concat([c.assign(ranking=sim.RANKING_LABELS[r]) for r, c in curves.items()])
    long = long[long["fraction"] <= 0.6]
    long["users_targeted_pct"] = long["fraction"] * 100
    domain = [sim.RANKING_LABELS[r] for r in RANK_ORDER]
    color = alt.Color("ranking:N", scale=alt.Scale(domain=domain, range=[RANK_COLORS[r] for r in RANK_ORDER]),
                      legend=alt.Legend(title=None, orient="top", labelLimit=260))
    hover = alt.selection_point(fields=["users_targeted_pct"], nearest=True, on="pointerover", empty=False)
    base = alt.Chart(long).encode(x=alt.X("users_targeted_pct:Q", title="users contacted (%), ranked by each policy"))
    lines = base.mark_line(strokeWidth=2).encode(y=alt.Y("net_value:Q", title="net value per 1M users"), color=color)
    band = alt.Chart(long[long["ranking"] == sim.RANKING_LABELS["value"]]).mark_area(opacity=0.15, color=RANK_COLORS["value"]).encode(
        x="users_targeted_pct:Q", y="net_value_lo:Q", y2="net_value_hi:Q")
    rule = base.mark_rule(color="#c2c2c2").encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("users_targeted_pct:Q", title="% contacted", format=".1f")]).add_params(hover)
    pts = base.mark_point(size=70, filled=True, stroke="white", strokeWidth=2).encode(
        y="net_value:Q", color=color, opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("ranking:N", title="policy"), alt.Tooltip("users_targeted_pct:Q", title="% contacted", format=".1f"),
                 alt.Tooltip("net_value:Q", title="net value", format=",.0f"),
                 alt.Tooltip("incremental_conversions:Q", title="incr. conversions", format=",.0f"),
                 alt.Tooltip("incremental_visits:Q", title="incr. visits", format=",.0f")])
    marker = alt.Chart(pd.DataFrame({"x": [rec["recommended_share"] * 100]})).mark_rule(
        color=RANK_COLORS["value"], strokeDash=[4, 3]).encode(x="x:Q")
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#e7e7e7").encode(y="y:Q")
    st.altair_chart((zero + band + lines + rule + pts + marker).properties(height=380), width="stretch")
    st.caption("Dashed line: recommended share. Shaded band: 95% CI for the value score. Past the peak, each extra "
               "contact costs more than the visits and conversions it adds.")

    budget = st.slider("Compare policies at a fixed budget (% of users contacted)", 1, 60, 10) / 100
    rows = []
    for r in RANK_ORDER:
        a = sim.at_fraction(curves[r], budget)
        b = sim.best(curves[r])
        rows.append({"policy": sim.RANKING_LABELS[r], "net value": a["net_value"], "95% CI": f"{money(a['net_value_lo'])} to {money(a['net_value_hi'])}",
                     "incr. visits": a["incremental_visits"], "incr. conversions": a["incremental_conversions"],
                     "ad cost": a["cost"], "best budget (hindsight)": "" if r == "random" else f"{b['fraction']:.1%} → {money(b['net_value'])}"})
    rows.append({"policy": "Contact everyone", "net value": ev["net_value"], "95% CI": f"{money(ev['net_value_lo'])} to {money(ev['net_value_hi'])}",
                 "incr. visits": ev["incremental_visits"], "incr. conversions": ev["incremental_conversions"], "ad cost": ev["cost"],
                 "best budget (hindsight)": ""})
    st.dataframe(pd.DataFrame(rows).style.format({"net value": "{:,.0f}", "incr. visits": "{:,.0f}",
                                                  "incr. conversions": "{:,.0f}", "ad cost": "{:,.0f}"}),
                 hide_index=True, width="stretch")
    st.caption("CIs here are per policy. Differences between the value score and the conversion-response model are "
               "within about ±1.6k at every budget (paired bootstrap, docs/09_policy.md): in money terms they are tied. "
               "The value score's advantage is the stopping rule: it is in money units, so it says how many to contact.")

# ---------------- tab 2: segments ----------------
with tab_seg:
    seg = get_json(str(METRICS / "segments.json"))
    st.subheader("Who responds to ads?")
    st.caption("Model-based labels (S-learner): baseline = visit probability without ads, uplift = extra visit "
               "probability with ads. Persuadable: uplift ≥ 1 pt. Sleeping dog: uplift < −0.2 pt. Sure thing: baseline ≥ 10%. "
               "Measured uplift is the doubly robust estimate on test users in that group.")
    if seg is None:
        st.info("segments.json not found: run `python -m src.segments`.")
    else:
        t = pd.DataFrame(seg["segments"])
        t["label"] = t["segment"].map(SEG_LABELS)
        c1, c2 = st.columns([3, 2])
        long = t.melt(id_vars=["label", "segment"], value_vars=["share", "share_of_incremental_visits", "share_of_incremental_conversions"],
                      var_name="measure", value_name="value")
        long["seg_order"] = long["segment"].map({s_: i for i, s_ in enumerate(SEGMENTS)})
        long["measure"] = long["measure"].map({"share": "share of users", "share_of_incremental_visits": "share of incremental visits",
                                               "share_of_incremental_conversions": "share of incremental conversions"})
        seg_domain = [SEG_LABELS[s] for s in SEGMENTS]
        chart = alt.Chart(long).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("measure:N", title=None, axis=alt.Axis(labelLimit=260), sort=["share of users", "share of incremental visits", "share of incremental conversions"]),
            x=alt.X("value:Q", stack="normalize", title=None, axis=alt.Axis(format="%")),
            color=alt.Color("label:N", scale=alt.Scale(domain=seg_domain, range=[SEG_COLORS[s] for s in SEGMENTS]),
                            legend=alt.Legend(title=None, orient="bottom", columns=2, labelLimit=200)),
            order=alt.Order("seg_order:Q"),
            tooltip=[alt.Tooltip("label:N", title="segment"), "measure:N", alt.Tooltip("value:Q", format=".1%")])
        c1.altair_chart(chart.properties(height=200), width="stretch")
        p = t[t["segment"] == "persuadable"].iloc[0]
        c2.metric("Persuadables", f"{p['share']:.1%} of users",
                  f"{p['share_of_incremental_visits']:.0%} of incremental visits", delta_color="off", delta_arrow="off")
        c2.metric("Their measured visit uplift", f"+{p['measured_uplift'] * 100:.2f} pts",
                  f"95% CI {p['measured_lo'] * 100:.2f} to {p['measured_hi'] * 100:.2f}", delta_color="off", delta_arrow="off")
        show = t[["label", "users", "share", "baseline_visit", "predicted_uplift", "measured_uplift",
                  "conversion_uplift", "share_of_incremental_visits", "share_of_incremental_conversions"]].copy()
        for c in ("baseline_visit", "predicted_uplift", "measured_uplift", "conversion_uplift"):
            show[c] = show[c] * 100
        show.insert(6, "95% CI", [f"{lo * 100:.2f} to {hi * 100:.2f}" for lo, hi in zip(t["measured_lo"], t["measured_hi"])])
        st.dataframe(show.rename(columns={"label": "segment", "baseline_visit": "baseline visit %", "predicted_uplift": "predicted uplift (pts)",
                                          "measured_uplift": "measured uplift (pts)",
                                          "conversion_uplift": "conversion uplift (pts)", "share_of_incremental_visits": "share of incr. visits",
                                          "share_of_incremental_conversions": "share of incr. conversions"})
                     .style.format({"users": "{:,.0f}", "share": "{:.1%}", "baseline visit %": "{:.1f}", "predicted uplift (pts)": "{:.2f}",
                                    "measured uplift (pts)": "{:.2f}", "conversion uplift (pts)": "{:.3f}",
                                    "share of incr. visits": "{:.0%}", "share of incr. conversions": "{:.0%}"}),
                     hide_index=True, width="stretch")
        st.caption("Sure things gain nothing measurable, so paying to reach them is wasted. Sleeping dogs (0.6%) are not "
                   "supported by the data: their measured uplift is not negative. Nobody's label can be verified individually: "
                   "each user is observed with or without ads, never both.")

# ---------------- tab 3: score users ----------------
with tab_score:
    st.subheader("Score users")
    upload = st.file_uploader("Upload users (CSV with columns f0 to f11, optional user_id)", type=["csv"])
    sample_path = DEMO / "data" / "sample_users.csv"
    if upload is not None:
        users = pd.read_csv(upload)
        st.caption(f"Your file: {len(users):,} rows.")
    elif sample_path.exists():
        users = pd.read_csv(sample_path)
        st.caption("Showing 2,000 sample users from the test split (features only). Upload a CSV to score your own.")
    else:
        st.info("No sample users found. Upload a CSV.")
        st.stop()
    try:
        scored = scorer.score(users, vc, vv, cost)
    except InputValidationError as e:
        st.error("Input rejected: " + "; ".join(e.report["errors"]))
        st.stop()
    for w in scored.attrs["warnings"]:
        st.warning(w)
    out = pd.concat([users.drop(columns=[c for c in scored.columns if c in users.columns]).reset_index(drop=True), scored], axis=1)
    n_contact = int(out["contact"].sum())
    k1, k2, k3 = st.columns(3)
    k1.metric("Users to contact", f"{n_contact:,} of {len(out):,}", f"{n_contact / len(out):.1%} (value score > cost)", delta_color="off", delta_arrow="off")
    k2.metric("Predicted incremental value of contacted users", f"{(out.loc[out.contact, 'value_score'] - cost).sum():,.1f}",
              "value score minus cost, summed", delta_color="off", delta_arrow="off")
    k3.metric("Persuadables in this file", f"{(out['segment'] == 'persuadable').mean():.1%}", delta_color="off", delta_arrow="off")
    st.caption("The value score underestimated measured value on test (33.6k predicted vs 42.6k measured for the top 20%), "
               "so the rule tends to stop slightly early rather than overspend.")
    cols = [c for c in ("user_id",) if c in out.columns] + ["segment_label", "contact", "value_score", "baseline_visit_prob",
                                                             "visit_uplift", "conversion_uplift"]
    st.dataframe(out.sort_values("value_score", ascending=False)[cols].head(500).style.format(
        {"value_score": "{:.4f}", "baseline_visit_prob": "{:.2%}", "visit_uplift": "{:+.2%}", "conversion_uplift": "{:+.3%}"}),
        hide_index=True, width="stretch", height=320)
    st.download_button("Download scored users (CSV)", out.to_csv(index=False).encode(), "scored_users.csv", "text/csv")

    with st.expander("Feature drift vs training data (PSI)"):
        dr = drift_report(users[scorer.features].apply(pd.to_numeric), scorer.reference)
        st.caption("PSI < 0.10 ok, 0.10–0.25 watch, ≥ 0.25 alert. Large drift means the uplift estimates may no longer "
                   "hold: re-test with a randomised holdout before trusting them.")
        st.dataframe(dr.style.format({"psi": "{:.3f}", "reference_mean": "{:.3f}", "current_mean": "{:.3f}"}),
                     hide_index=True, width="stretch")

# ---------------- tab 4: A/B test plan ----------------
with tab_ab:
    st.subheader("Rollout test: is the new targeting policy worth it in real money?")
    st.markdown("Randomise users into **A: current practice**, **B: new policy** (value score > cost, capped) and a small "
                "**H: no-ads holdout**. Primary metric: net value per user = value of visits and conversions minus ad cost. "
                "Untargeted users in A and B both see no ads, so B − A measures the policy difference directly. "
                "Full plan: `docs/10_ab_test_plan.md`.")
    ab = get_json(str(MODELS / "ab_reference.json"))
    sd_default = float(np.sqrt(vc ** 2 * ab["treated"]["conversion_rate"] + vv ** 2 * ab["treated"]["visit_rate"])) if ab else 2.8
    incumbent = st.radio("Current practice (arm A)", ["Contact everyone", "Response model (conversion), same share", "Contact nobody"],
                         horizontal=True)
    if incumbent == "Contact everyone":
        expected = rec["gain_vs_everyone"] / 1e6
    elif incumbent == "Contact nobody":
        expected = pol["net_value"] / 1e6
    else:
        expected = (pol["net_value"] - sim.at_fraction(curves["response_conversion"], rec["recommended_share"])["net_value"]) / 1e6
    c1, c2, c3 = st.columns(3)
    alpha = c1.select_slider("Significance level", [0.01, 0.05, 0.10], value=0.05)
    power = c2.select_slider("Power", [0.7, 0.8, 0.9], value=0.8)
    sd = c3.number_input("Per-user SD of outcome value", value=round(sd_default, 3), min_value=0.01,
                         help="Approximate SD of value of visits + conversions per user, from the experiment's treated arm.")
    st.caption(f"Expected difference B − A from the simulator: **{expected:+.4f} per user** "
               f"({expected * 1e6:+,.0f} per 1M users).")
    if expected > 0:
        n = sample_size_mean_diff(sd, expected, alpha, power)
        k1, k2 = st.columns(2)
        k1.metric("Users per arm (A and B)", f"{n['n_a']:,}")
        k2.metric("Total incl. 10% holdout", f"{int(n['total'] / 0.9):,}")
        if n["n_a"] > 5_000_000:
            st.warning("The expected difference is tiny compared with the noise: a test this size is impractical. "
                       "Step 9 found the two rankings tied in money terms, so choose between them on cost and simplicity "
                       "instead, and test the new policy against current practice that differs more.")
    else:
        st.warning("The simulator expects no gain over this incumbent at these prices, so there is nothing to detect.")
    grid = pd.DataFrame({"users_per_arm": np.geomspace(1e4, 1e7, 60).astype(int)})
    grid["mde"] = [minimum_detectable_effect(sd, n_, n_, alpha, power) for n_ in grid["users_per_arm"]]
    line = alt.Chart(grid).mark_line(strokeWidth=2, color="#257de0").encode(
        x=alt.X("users_per_arm:Q", scale=alt.Scale(type="log"), title="users per arm (log scale)"),
        y=alt.Y("mde:Q", scale=alt.Scale(type="log"), title="smallest detectable gain per user (log scale)"),
        tooltip=[alt.Tooltip("users_per_arm:Q", format=",.0f", title="users per arm"),
                 alt.Tooltip("mde:Q", format=".4f", title="detectable gain / user")])
    exp_rule = alt.Chart(pd.DataFrame({"y": [max(expected, 1e-6)]})).mark_rule(color="#6a4ce2", strokeDash=[4, 3]).encode(y="y:Q")
    st.altair_chart((line + exp_rule).properties(height=300), width="stretch")
    st.caption("Dashed line: expected gain. Where the curve crosses it is the sample size needed. Guardrails: sample ratio "
               "mismatch check, conversion rate in B not below A, complaint / unsubscribe rate, contacts within budget.")

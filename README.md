# Marketing Campaign Intelligence & Uplift Modelling (Criteo)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://criteo-uplift-modeling.streamlit.app/)

**Live app:** https://criteo-uplift-modeling.streamlit.app/ (campaign simulator, segments, user scoring and A/B test planner)

Who should we target with advertising? This project estimates, for each user, how much more
likely they are to visit or convert **because** they are targeted (uplift), and turns that into
a targeting policy under a budget. Built on the Criteo Uplift v2.1 randomised experiment
(13,979,592 users, 85% treated / 15% control).

> Status: **complete (10 of 10 steps)**. Campaign simulator (Streamlit), scoring API (FastAPI),
> A/B test plan, model card, executive summary and technical report included.

[![Campaign simulator](docs/images/app_campaign_simulator.png)](https://criteo-uplift-modeling.streamlit.app/)

**Headline:** contacting only the ~11% of users whose predicted incremental value beats the contact
cost earns **~44k net value per 1M users, about 7× contacting everyone** (6.5k), measured on a
pre-registered 4.19M-user test set with doubly robust estimates. 13% of users ("persuadables")
deliver 87% of incremental visits. See `docs/executive_summary.md`.

## Project structure
```
configs/config.yaml     column roles, experiment design facts, business assumptions, splits
data/raw/               criteo-uplift-v2.1.csv (not committed, see data/README.md)
data/interim/           parquet copy + 10% stratified sample (generated)
data/processed/         train / valid / test splits + dev subsets (generated)
docs/                   problem brief and step write-ups
src/ingestion.py        schema-checked CSV loading, CSV -> parquet, stratified sampling
src/validation.py       data-quality checks + treatment-assignment audit (SRM, balance)
src/eda.py              rates with CIs, binned uplift, SMD, treatment predictability
src/make_eda_notebook.py  generates notebooks/01_eda.ipynb
notebooks/01_eda.ipynb  experiment understanding + EDA (run on the full data)
src/split.py            stratified train / valid / test assignment + split quality report
src/datasets.py         load splits; model-input contract that blocks post-treatment columns
src/experiment.py       ATE: difference in means, Lin regression, IPW, AIPW; targeting economics
src/uplift_metrics.py   uplift curves, area above random, uplift@K (standard + doubly robust)
src/nuisance.py         doubly robust evaluation scores, cross-fitted inside valid / test
src/train_baselines.py  random and response-model targeting baselines
src/uplift_models.py    S-, T-, X- and DR-learners on LightGBM
src/train_uplift.py     train learners, compare with the response baseline on validation
src/evaluate_uplift.py  pre-registered test evaluation with paired bootstrap CIs
src/segments.py         persuadables / sure things / lost causes / sleeping dogs + coverage check
src/policy.py           value score, budget policies, net value with bootstrap CIs, sensitivity
src/simulator.py        binned test results -> net value for any prices / budget (app + API)
src/scoring.py          UpliftScorer: features -> uplift, value score, segment, contact decision
src/monitoring.py       input validation, PSI drift, JSON-lines logs
src/ab_test.py          rollout A/B test: sample size, MDE, SRM, analysis
src/export_artifacts.py reference profile + binned test results for the app
src/make_demo_bundle.py small committed demo/ bundle for Streamlit Cloud / Docker
app/dashboard.py        Streamlit campaign simulator (4 tabs)
app/api.py              FastAPI scoring service (/score, /policy, /health, /model-info)
demo/                   models + binned results + 2,000 sample users (5.8 MB, committed)
tests/                  pytest suite (synthetic data; real-data tests run if data present)
reports/                validation report, metrics, figures
```

## Setup (Windows PowerShell)
```powershell
cd C:\Projects\criteo-uplift-modeling
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.ingestion          # one-off conversion, ~14M rows
python -m src.validation         # writes reports/data_validation.json
python -m src.make_eda_notebook
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
python -m src.split              # writes data/processed/*.parquet + reports/split_summary.json
python -m src.experiment         # average effects with CIs (~4 min)
python -m src.nuisance           # doubly robust scores for valid/test (~5 min)
python -m src.train_baselines    # response baselines (~5 min)
python -m src.train_uplift       # S/T/X/DR-learners for visit + conversion (~17 min)
python -m src.evaluate_uplift    # final test evaluation, paired bootstrap (~17 min)
python -m src.segments           # customer segments on test (~1 min)
python -m src.policy             # targeting policy, net value, sensitivity (~8 min)
python -m src.export_artifacts   # artifacts for the app and API (~1 min)
streamlit run app/dashboard.py   # campaign simulator
uvicorn app.api:app --port 8000  # scoring API, docs at /docs
python -m pytest -q
```
Or run everything with `.\run_pipeline.ps1`.

## Roadmap
| Step | Deliverable | Status |
|---|---|---|
| 1 | Problem brief, config, data dictionary, ingestion, validation, tests | ✅ |
| 2 | Experiment understanding + EDA notebook (assignment, exposure, outcomes, features) | ✅ |
| 3 | Leakage-safe stratified train / validation / test splits | ✅ |
| 4 | Experimental estimates: ATE, relative lift, confidence intervals, balance | ✅ |
| 5 | Response baselines (response model, random targeting) | ✅ |
| 6 | Uplift models: S-, T-, X- and DR-learner | ✅ |
| 7 | Uplift evaluation: Qini, AUUC, uplift@10/20/30%, bootstrap uncertainty | ✅ |
| 8 | Segments: persuadables, sure things, lost causes, sleeping dogs | ✅ |
| 9 | Policy optimisation under budget, net value, sensitivity analysis | ✅ |
| 10 | Streamlit campaign simulator, API, A/B test plan, model card, executive summary | ✅ |

## Key facts
- Assignment ratio and exposure rules check out (treated share 0.8500, no control user exposed),
  but covariate balance is not perfect: the treated group has slightly more users who would visit
  anyway (pooling of several advertisers' tests).
- Average effect of targeting (doubly robust, covariate-adjusted): **visit +0.745 pts (+18%)**,
  **conversion +0.095 pts (+46%)**. The unadjusted difference (+1.03 / +0.115) overstates it by
  28% / 17%. Lin regression, IPW and AIPW agree.
- Targeting everyone barely breaks even under the scenario costs (net +0.005 per user), which
  is the case for targeting only persuadable users.
- A response model is a strong targeting baseline: its top 10% holds 70% of all incremental
  visits (5.3 pts uplift vs 0.75 average). But its very top users are partly "sure things"
  (46% visit anyway, only +14% relative lift), which is where an uplift model can do better.
- **Test set (pre-registered, 4.19M users):** at a 10% budget the S-learner finds +0.99 pts more
  visit uplift per targeted user than the response model (6.03 vs 5.03, +20%; paired 95% CI
  +0.77 to +1.24) and has a larger area above random. At 20-30% budgets they are
  indistinguishable. For conversions no uplift model beats the response model.
- Segments (model-based): **persuadables are 13% of users but 87% of incremental visits** (measured
  uplift +4.9 pts, matching the prediction). Sure things (2.6%) gain nothing measurable. No
  evidence of sleeping dogs.
- Policy (test, per 1M users, scenario values): contacting the top ~11-15% earns **~44k net
  value vs 6.5k for contacting everyone**. Value score and conversion-response ranking are tied
  in money (diff -312, CI -1,561 to +895); the value score's rule "contact if value > cost"
  sizes the campaign itself (11.2%, 44.5k). Details in `docs/09_policy.md`.
- `exposure` is post-treatment and heavily selected, so it is used only for auditing.
- The raw CSV is ordered in blocks (not shuffled): never sample or split by row position.
- Visit uplift varies strongly between users (about 0 to 6 points across feature bins), but it
  correlates with baseline visit rate, so the response-model baseline will be tough to beat.
  Details in `docs/02_experiment_and_eda.md` and `docs/04_experiment_estimates.md`.

## The app
Try it live at **https://criteo-uplift-modeling.streamlit.app/** (runs from the committed `demo/` bundle), or locally with `streamlit run app/dashboard.py`.

| Tab | What it does |
|---|---|
| Campaign simulator | set value per conversion / visit and cost per contact; see the recommended share, net value with CI, and every policy's curve |
| Segments | persuadables / sure things / lost causes / sleeping dogs with measured uplift |
| Score users | score the sample or your own CSV, download, feature-drift (PSI) check |
| A/B test plan | sample size and detectable effect for the rollout test |

Screenshots: `docs/images/`. Deployment: `docs/11_deploy.md`.

## Documents
`docs/executive_summary.md` (non-technical), `docs/technical_report.md`, `docs/model_card.md`,
`docs/10_ab_test_plan.md`, and the step write-ups `docs/01`–`docs/09`.

## Resume bullet
Built an end-to-end uplift-modelling and campaign-targeting system on a 14M-user randomised ad
experiment (Criteo): audited the experiment (SRM, covariate balance, corrected a 28% bias with
doubly robust AIPW), trained S/T/X/DR meta-learners on LightGBM, and evaluated them with
pre-registered, cross-fitted doubly robust metrics and paired bootstrap CIs (+20% visit uplift in
the top decile vs a response model); turned scores into a money-based targeting policy that earns
~7× the net value of blanket targeting, and shipped a Streamlit campaign simulator (live:
criteo-uplift-modeling.streamlit.app), FastAPI scoring service, A/B rollout plan and model card.

## Data and license
Criteo AI Lab, *Criteo Uplift Prediction Dataset* v2.1, CC BY-NC-SA 4.0. Not redistributed here.
See `data/README.md`.

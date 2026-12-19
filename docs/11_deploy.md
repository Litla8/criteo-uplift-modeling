# 11 · Run and Deploy the App and API

## Locally (Windows PowerShell, venv active)
```powershell
pip install -r requirements.txt
python -m src.export_artifacts      # after the pipeline: reference.json, policy_aggregates.parquet, ab_reference.json
streamlit run app/dashboard.py      # http://localhost:8501
uvicorn app.api:app --port 8000     # http://localhost:8000/docs
```
Without `export_artifacts`, both fall back to the committed `demo/` bundle (the sidebar says so).

Example API call:
```powershell
$body = '{"users":[{"user_id":"a","f0":24.38,"f1":10.06,"f2":8.214,"f3":4.68,"f4":10.28,"f5":4.115,"f6":-1.288,"f7":4.834,"f8":3.972,"f9":13.19,"f10":5.300,"f11":-0.1687}]}'
Invoke-RestMethod -Method Post -Uri http://localhost:8000/score -ContentType "application/json" -Body $body
Invoke-RestMethod -Method Post -Uri http://localhost:8000/policy -ContentType "application/json" -Body '{"cost_per_contact":0.05}'
```
Pass features at full precision (see the model card: rounding changes predictions).

## Docker
```powershell
docker compose up --build           # app on :8501, API on :8000 (uses demo/)
```

## Streamlit Community Cloud
Deployed at **https://criteo-uplift-modeling.streamlit.app/** (repo `Litla8/criteo-uplift-modeling`, branch `main`).

Same recipe as Project 6 (`turbofan-rul-predictive-maintenance/docs/07_deploy_streamlit_cloud.md`):
1. Push the project to GitHub (data/, models/ are git-ignored; `demo/` is committed, 5.8 MB).
2. On share.streamlit.io: **New app** → repository `Litla8/criteo-uplift-modeling`, branch `main`,
   main file `app/dashboard.py`.
3. **Advanced settings → Python 3.13** (the bundle and `app/requirements.txt` were built with 3.13,
   scikit-learn 1.10.0, LightGBM 4.7.0). `packages.txt` installs `libgomp1` for LightGBM.
4. To ship your own models instead: `python -m src.export_artifacts`, then
   `python -m src.make_demo_bundle` (re-pins `app/requirements.txt` to your versions) and pick your
   Python version in step 3.

## Data licence
The demo bundle holds 2,000 users' anonymised features and binned sums over the test split
(Criteo Uplift v2.1, CC BY-NC-SA 4.0: attribution, non-commercial, share-alike). Keep the
attribution in the README and the app non-commercial.

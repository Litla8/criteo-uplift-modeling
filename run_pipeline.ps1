# Reproduce the project end to end (Windows PowerShell, from the project root, venv activated)
# Usage:  .\run_pipeline.ps1
$ErrorActionPreference = "Stop"
python -m src.ingestion          # CSV -> data/interim/criteo.parquet + 10% sample (one-off, a few minutes)
python -m src.validation         # data-quality + treatment-assignment audit -> reports/data_validation.json
python -m src.make_eda_notebook   # regenerate + run the EDA notebook (~2 min)
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
python -m src.split              # stratified train / valid / test + dev subsets (~1 min)
python -m src.experiment         # ATE: difference in means, Lin, IPW, AIPW (~4 min)
python -m src.nuisance           # DR evaluation scores, cross-fitted inside valid/test (~5 min)
python -m src.train_baselines    # random + response-model baselines (~5 min)
python -m src.train_uplift       # S/T/X/DR-learners, visit + conversion (~17 min)
python -m src.evaluate_uplift    # final test evaluation, paired bootstrap (~17 min)
python -m src.segments           # customer segments + coverage check (~1 min)
python -m src.policy             # targeting policy, net value, sensitivity (~8 min)
python -m src.export_artifacts   # reference profile + binned test results for the app / API (~1 min)
python -m pytest -q
Write-Host "Done. Start the app with: streamlit run app/dashboard.py   (API: uvicorn app.api:app --port 8000)"

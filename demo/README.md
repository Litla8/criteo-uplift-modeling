# Demo bundle for the hosted app

Created by `python -m src.make_demo_bundle` with Python 3.13.
Select **Python 3.13** in Streamlit Cloud's advanced settings so the pinned packages in `app/requirements.txt` install cleanly.

`data/sample_users.csv` holds 2,000 users' anonymised features from the Criteo Uplift v2.1 test split (CC BY-NC-SA 4.0, Criteo AI Lab; see `data/README.md`). `models/policy_aggregates.parquet` holds only binned sums over 4.19M test users, no individual records.

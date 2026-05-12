# Mini Project B — Time-Series Forecasting Starter

Student: Nabil  
Student ID: 12sss2233

This repository contains a one-file Streamlit starter app for Mini Project B. It loads a prepared time-series slice, audits the dataset, lets the student confirm timestamp and target columns, creates baseline forecasting features, exports evidence files, and includes the fixed AI grader out of 80 points.

## Files

```text
app.py
requirements.txt
README.md
data/dataset_sample.csv
```

## Dataset

The included dataset slice was cleaned minimally and sorted by time.

- Timestamp column: `timestamp`
- Target column: `load_kW`
- Rows in included slice: 250,000
- Slice time coverage: 2025-01-01 00:00:00 to 2025-06-24 03:07:00
- Included columns: timestamp, load_kW, temp_C, wind_kmh

## Run locally

1. Install Python 3.12 or later.
2. From the repository folder, install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
streamlit run app.py
```

## OpenRouter key for AI grader

Do not hardcode an API key in `app.py`.

Use one of these options:

1. Streamlit Community Cloud secrets:
   - App dashboard → Settings → Secrets
   - Add:

```toml
OPENROUTER_API_KEY = "your_key_here"
```

2. Local environment variable:

```bash
export OPENROUTER_API_KEY="your_key_here"
```

3. Sidebar password input in the app.

## Deploy on Streamlit Community Cloud

1. Create a public GitHub repository named `EDA-ProjectB-12sss2233`.
2. Upload exactly these files:
   - `app.py`
   - `requirements.txt`
   - `README.md`
   - `data/dataset_sample.csv`
3. Commit to the `main` branch.
4. In Streamlit Community Cloud, choose:
   - New app
   - Repository: `EDA-ProjectB-12sss2233`
   - Branch: `main`
   - Main file path: `app.py`
5. Deploy.

## What to submit

Submit the following to your instructor:

- Streamlit app URL
- GitHub repository URL
- `submission.json` exported from the app
- `project_card.md` exported from the app
- Required screenshots:
  - first 10 rows preview
  - metrics table after you add modeling work
  - at least one dashboard plot after you add dashboard work

## Student work to add

The starter does not include modeling, training, or metrics by default. Add your own code only under the two marked sections in `app.py`:

- `STUDENT ADDITIONS — MODELING`
- `STUDENT ADDITIONS — DASHBOARD`

The default starter creates baseline features only:
`lag_1`, `lag_24`, `rolling_mean_24`, `hour`, `weekend`, and `month`.

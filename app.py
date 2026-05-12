import json
import os
import re
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st


OPENROUTER_MODEL = "openai/gpt-oss-20b:free"
AI_GRADER_PROMPT_TEMPLATE = r"""# Exact AI Grading Prompt (Hardcode inside app.py)

SYSTEM:
You are a strict academic grader. Return ONLY valid JSON.

USER:
Grade this time-series forecasting Streamlit project OUT OF 80 points using the fixed rubric below.
Be strict: do not award points unless evidence is present in the submitted JSON.
Return ONLY JSON exactly matching the schema.

RUBRIC MAX:
Data & integrity: 20
Feature engineering: 15
Modeling & evaluation: 25
Dashboard quality: 10
Presentation & rigor: 10

STRICT CAPS:
- If the project only uses baseline features/models with no meaningful additions, cap total_80 <= 45.
- If time-based split is missing/unclear, cap Modeling & evaluation <= 12.
- If missing timestamps/outliers/resampling are not discussed or evidenced, cap Data & integrity <= 10.
- If no metrics table is present, cap Modeling & evaluation <= 10.
- If no insights are provided, cap Presentation & rigor <= 5.

Return JSON:
{
  "scores": {
    "Data & integrity": int,
    "Feature engineering": int,
    "Modeling & evaluation": int,
    "Dashboard quality": int,
    "Presentation & rigor": int
  },
  "total_80": int,
  "strengths": [string, ...],
  "weaknesses": [string, ...],
  "actionable_improvements": [string, ...]
}

EVIDENCE JSON:
<insert submission.json contents here>
"""


st.set_page_config(
    page_title="Mini Project B — Time-Series Forecasting Starter",
    layout="wide",
)


def load_dataset(path: str) -> pd.DataFrame:
    """Load a local CSV dataset."""
    return pd.read_csv(path)


def missing_percent_table(df: pd.DataFrame) -> pd.DataFrame:
    return (
        (df.isna().mean() * 100)
        .sort_values(ascending=False)
        .head(10)
        .round(3)
        .reset_index()
        .rename(columns={"index": "column", 0: "missing_percent"})
    )


def dtype_table(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(dtype) for dtype in df.dtypes],
        }
    )


def infer_frequency_label(ts: pd.Series) -> str:
    values = pd.to_datetime(ts, errors="coerce").dropna().sort_values()
    if len(values) < 3:
        return "Not enough valid timestamps"

    sample = values.drop_duplicates().head(5000)
    try:
        inferred = pd.infer_freq(sample)
    except Exception:
        inferred = None

    if inferred:
        return inferred

    diffs = values.diff().dropna()
    if diffs.empty:
        return "Could not infer frequency"

    median_diff = diffs.median()
    return f"Median interval: {median_diff}"


def clean_time_series(
    df: pd.DataFrame,
    timestamp_col: str,
    target_col: str,
) -> tuple[pd.DataFrame, dict]:
    cleaned = df.copy()
    original_rows = len(cleaned)

    cleaned[timestamp_col] = pd.to_datetime(cleaned[timestamp_col], errors="coerce")
    invalid_timestamp_rows = int(cleaned[timestamp_col].isna().sum())

    cleaned[target_col] = pd.to_numeric(cleaned[target_col], errors="coerce")
    invalid_target_rows = int(cleaned[target_col].isna().sum())

    cleaned = cleaned.dropna(subset=[timestamp_col, target_col])
    cleaned = cleaned.sort_values(timestamp_col).reset_index(drop=True)

    audit = {
        "original_rows": int(original_rows),
        "clean_rows": int(len(cleaned)),
        "dropped_rows": int(original_rows - len(cleaned)),
        "invalid_timestamp_rows": invalid_timestamp_rows,
        "invalid_target_rows": invalid_target_rows,
        "duplicate_timestamp_rows": int(cleaned.duplicated(subset=[timestamp_col]).sum()),
        "start_time": str(cleaned[timestamp_col].min()) if len(cleaned) else None,
        "end_time": str(cleaned[timestamp_col].max()) if len(cleaned) else None,
        "inferred_frequency": infer_frequency_label(cleaned[timestamp_col]) if len(cleaned) else None,
    }
    return cleaned, audit


def apply_resampling(
    cleaned: pd.DataFrame,
    timestamp_col: str,
    target_col: str,
    resample_choice: str,
) -> pd.DataFrame:
    if resample_choice == "None":
        return cleaned.copy()

    rule_map = {
        "Hourly mean": "H",
        "Daily mean": "D",
    }
    rule = rule_map.get(resample_choice)
    if rule is None:
        return cleaned.copy()

    numeric_cols = cleaned.select_dtypes(include=[np.number]).columns.tolist()
    if target_col not in numeric_cols:
        numeric_cols.insert(0, target_col)

    resampled = (
        cleaned.set_index(timestamp_col)[numeric_cols]
        .resample(rule)
        .mean()
        .dropna(subset=[target_col])
        .reset_index()
    )
    return resampled


def create_baseline_feature_table(
    prepared: pd.DataFrame,
    timestamp_col: str,
    target_col: str,
    horizon: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, list[str]]:
    feature_df = prepared[[timestamp_col, target_col]].copy()
    feature_df[timestamp_col] = pd.to_datetime(feature_df[timestamp_col], errors="coerce")
    feature_df = feature_df.dropna(subset=[timestamp_col, target_col])
    feature_df = feature_df.sort_values(timestamp_col).reset_index(drop=True)

    feature_df["lag_1"] = feature_df[target_col].shift(1)
    feature_df["lag_24"] = feature_df[target_col].shift(24)
    feature_df["rolling_mean_24"] = feature_df[target_col].shift(1).rolling(window=24, min_periods=3).mean()
    feature_df["hour"] = feature_df[timestamp_col].dt.hour
    feature_df["weekend"] = feature_df[timestamp_col].dt.dayofweek.isin([5, 6]).astype(int)
    feature_df["month"] = feature_df[timestamp_col].dt.month
    feature_df["y_target"] = feature_df[target_col].shift(-int(horizon))

    baseline_features = ["lag_1", "lag_24", "rolling_mean_24", "hour", "weekend", "month"]
    feature_table = feature_df.dropna(subset=baseline_features + ["y_target"]).reset_index(drop=True)

    X = feature_table[baseline_features].copy()
    y = feature_table["y_target"].copy()
    return feature_table, X, y, baseline_features


def safe_records_from_df(df: pd.DataFrame | None) -> list[dict]:
    if not isinstance(df, pd.DataFrame):
        return []
    return json.loads(df.to_json(orient="records", date_format="iso"))


def build_project_card(submission: dict) -> str:
    lines = [
        f"# {submission.get('project_title', 'Mini Project B')}",
        "",
        f"Student: {submission.get('student_name', '')}",
        f"Student ID: {submission.get('student_id', '')}",
        f"Deployed URL: {submission.get('deployed_url', '')}",
        "",
        "## Goal",
        submission.get("goal", ""),
        "",
        "## Dataset and time-series setup",
        f"- Timestamp column: {submission.get('timestamp_column')}",
        f"- Target column: {submission.get('target_column')}",
        f"- Resampling: {submission.get('resampling')}",
        f"- Forecast horizon: {submission.get('forecast_horizon')}",
        "",
        "## Data integrity evidence",
        json.dumps(submission.get("data_integrity", {}), indent=2),
        "",
        "## Feature engineering evidence",
        json.dumps(submission.get("feature_engineering", {}), indent=2),
        "",
        "## Modeling and dashboard evidence",
        f"- Metrics table present: {submission.get('has_metrics_table')}",
        f"- Results rows: {len(submission.get('results_table', []))}",
        "",
        "## Notes and insights",
        submission.get("insights", ""),
    ]
    return "\n".join(lines)


def get_openrouter_key() -> str:
    key = None
    try:
        key = st.secrets.get("OPENROUTER_API_KEY", None)
    except Exception:
        key = None

    if not key:
        key = os.getenv("OPENROUTER_API_KEY")

    if not key:
        key = st.sidebar.text_input(
            "OpenRouter API key",
            type="password",
            help="Used only for the AI grader request. Do not hardcode keys in app.py.",
        )

    return key or ""


def parse_grader_response(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def call_openrouter_grader(api_key: str, evidence_json: str, deployed_url: str, title: str) -> str:
    filled_prompt = AI_GRADER_PROMPT_TEMPLATE.replace(
        "<insert submission.json contents here>",
        evidence_json,
    )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": deployed_url or "http://localhost:8501",
        "X-Title": title or "Mini Project B Time-Series Forecasting",
    }

    payload = {
        "model": OPENROUTER_MODEL,
        "messages": [
            {
                "role": "user",
                "content": filled_prompt,
            }
        ],
        "temperature": 0,
    }

    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    result = response.json()
    return result["choices"][0]["message"]["content"]


st.title("Mini Project B — Time-Series Forecasting Starter")
st.caption("This starter prepares the dataset, baseline feature table, exports, and AI grader. Students add models, metrics, and dashboard improvements under the marked placeholders.")

with st.sidebar:
    st.header("Student information")
    default_name = "Nabil"
    default_id = "12sss2233"
    student_name = st.text_input("Student name", value=default_name)
    student_id = st.text_input("Student ID", value=default_id)
    deployed_url = st.text_input("Deployed Streamlit URL", value="")
    project_title = st.text_input("Project title", value="Energy Load Forecasting")
    goal = st.text_area(
        "Project goal",
        value="Forecast future energy load using a time-series dataset and engineered baseline features.",
        height=100,
    )
    api_key = get_openrouter_key()

st.header("1) Load local dataset")
dataset_path = st.text_input("Dataset path", value="data/dataset_sample.csv")

try:
    raw_df = load_dataset(dataset_path)
except Exception as exc:
    st.error(f"Could not load dataset from {dataset_path}: {exc}")
    st.stop()

st.write(f"Rows: {len(raw_df):,} | Columns: {raw_df.shape[1]:,}")

st.subheader("First 10 rows")
st.dataframe(raw_df.head(10), use_container_width=True)

st.subheader("Dataset audit")
col1, col2 = st.columns(2)
with col1:
    st.write("Columns and dtypes")
    st.dataframe(dtype_table(raw_df), use_container_width=True)
with col2:
    st.write("Missing values, top 10")
    st.dataframe(missing_percent_table(raw_df), use_container_width=True)

st.header("2) Select timestamp and target")
columns = raw_df.columns.tolist()

timestamp_default = columns.index("timestamp") if "timestamp" in columns else 0
timestamp_col = st.selectbox(
    "Timestamp column",
    options=columns,
    index=timestamp_default,
)

target_default = columns.index("load_kW") if "load_kW" in columns else min(1, len(columns) - 1)
target_col = st.selectbox(
    "Target column",
    options=columns,
    index=target_default,
)

cleaned_df, cleaning_audit = clean_time_series(raw_df, timestamp_col, target_col)

if cleaned_df.empty:
    st.error("No valid rows remain after timestamp parsing and numeric target conversion.")
    st.stop()

st.subheader("Cleaned time-series summary")
summary_cols = st.columns(4)
summary_cols[0].metric("Clean rows", f"{cleaning_audit['clean_rows']:,}")
summary_cols[1].metric("Dropped rows", f"{cleaning_audit['dropped_rows']:,}")
summary_cols[2].metric("Invalid timestamps", f"{cleaning_audit['invalid_timestamp_rows']:,}")
summary_cols[3].metric("Invalid targets", f"{cleaning_audit['invalid_target_rows']:,}")

st.json(
    {
        "start_time": cleaning_audit["start_time"],
        "end_time": cleaning_audit["end_time"],
        "inferred_frequency": cleaning_audit["inferred_frequency"],
        "duplicate_timestamp_rows": cleaning_audit["duplicate_timestamp_rows"],
    }
)

st.header("3) Optional resampling and forecast horizon")
resample_choice = st.selectbox(
    "Resampling option",
    options=["None", "Hourly mean", "Daily mean"],
    index=0,
)
prepared_df = apply_resampling(cleaned_df, timestamp_col, target_col, resample_choice)

horizon = st.number_input(
    "Forecast horizon, in prepared time steps",
    min_value=1,
    max_value=max(1, min(10000, len(prepared_df) - 1)),
    value=24 if len(prepared_df) > 25 else 1,
    step=1,
)

st.write(f"Prepared rows after resampling: {len(prepared_df):,}")

st.header("4) Baseline feature table")
feature_table, X, y, baseline_features = create_baseline_feature_table(
    prepared_df,
    timestamp_col,
    target_col,
    int(horizon),
)

st.write(f"Feature table rows: {len(feature_table):,}")
st.write(f"X shape: {X.shape} | y length: {len(y):,}")
st.dataframe(feature_table.head(10), use_container_width=True)

if feature_table.empty:
    st.warning("The feature table is empty. Try a smaller forecast horizon or less aggressive resampling.")

st.header("5) STUDENT ADDITIONS — MODELING")
st.info("Paste your modeling work below this marker in app.py. Create a DataFrame named results_df with your metrics.")
results_df = None

# --- STUDENT ADDITION: time-based modeling comparison ---
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

results_df = None
predictions_df = None

st.subheader("Modeling comparison")

run_modeling = st.checkbox(
    "Run modeling comparison",
    value=False,
    help="Keep this checked before exporting submission.json so the metrics table is included.",
)

if len(X) >= 1000:
    max_model_rows = st.slider(
        "Maximum rows used for modeling",
        min_value=1000,
        max_value=int(min(len(X), 100000)),
        value=int(min(len(X), 50000)),
        step=1000,
        help="Using the most recent rows keeps the app fast on Streamlit Cloud.",
    )
else:
    max_model_rows = int(len(X))

def make_metric_row(model_name, y_true, y_pred, train_rows, test_rows):
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(y_true_arr), 1e-9)

    return {
        "model": model_name,
        "split_type": "time-based 80/20 holdout",
        "train_rows": int(train_rows),
        "test_rows": int(test_rows),
        "MAE": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr))),
        "MAPE_pct": float(np.mean(np.abs((y_true_arr - y_pred_arr) / denom)) * 100),
        "R2": float(r2_score(y_true_arr, y_pred_arr)) if len(y_true_arr) > 1 else np.nan,
        "notes": "Forecasts y_target using baseline lag/calendar features.",
    }

if run_modeling:
    if len(X) < 50:
        st.warning("Not enough feature rows for a reliable time-based train/test split.")
    else:
        # Use the most recent rows so training stays fast and the split is chronological.
        X_model = X.tail(max_model_rows).reset_index(drop=True)
        y_model = y.tail(max_model_rows).reset_index(drop=True)
        model_times = feature_table[timestamp_col].tail(max_model_rows).reset_index(drop=True)

        split_idx = int(len(X_model) * 0.80)

        X_train = X_model.iloc[:split_idx]
        X_test = X_model.iloc[split_idx:]
        y_train = y_model.iloc[:split_idx]
        y_test = y_model.iloc[split_idx:]
        test_times = model_times.iloc[split_idx:].reset_index(drop=True)

        metric_rows = []

        # Model 1: simple persistence baseline.
        lag1_pred = X_test["lag_1"].to_numpy()
        metric_rows.append(
            make_metric_row(
                "Naive lag_1 baseline",
                y_test,
                lag1_pred,
                len(X_train),
                len(X_test),
            )
        )

        # Model 2 and 3: lightweight sklearn models.
        candidate_models = {
            "Ridge regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "Random forest small": RandomForestRegressor(
                n_estimators=30,
                max_depth=10,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1,
            ),
        }

        predictions_df = pd.DataFrame(
            {
                "timestamp": test_times,
                "actual": y_test.to_numpy(),
                "Naive lag_1 baseline": lag1_pred,
            }
        )

        for model_name, model in candidate_models.items():
            with st.spinner(f"Training {model_name}..."):
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)

            metric_rows.append(
                make_metric_row(
                    model_name,
                    y_test,
                    y_pred,
                    len(X_train),
                    len(X_test),
                )
            )
            predictions_df[model_name] = y_pred

        results_df = pd.DataFrame(metric_rows).sort_values("RMSE").reset_index(drop=True)

        st.write(
            f"Time-based split used: first {len(X_train):,} rows for training, "
            f"last {len(X_test):,} rows for testing."
        )
        st.write(f"Best model by RMSE: **{results_df.iloc[0]['model']}**")

        st.subheader("Actual vs predicted preview")
        plot_df = predictions_df.set_index("timestamp").tail(300)
        st.line_chart(plot_df)

if isinstance(results_df, pd.DataFrame):
    st.subheader("Metrics table")
    st.dataframe(results_df, use_container_width=True)
else:
    st.warning("No metrics table yet. Students must add modeling code and create results_df.")

st.header("6) STUDENT ADDITIONS — DASHBOARD")
st.info("Paste extra plots, KPIs, and written insights below this marker in app.py.")

st.code(
    """
# STUDENT ADDITIONS — DASHBOARD
# Add at least one useful plot or KPI here.
# Add written insights explaining forecast behavior, errors, and limitations.
""",
    language="python",
)

st.header("7) Export submission files")
data_quality_notes = st.text_area(
    "Data quality notes",
    value="Discuss missing timestamps, missing target values, duplicates, outliers, and resampling choices here.",
    height=90,
)
modeling_notes = st.text_area(
    "Modeling and evaluation notes",
    value="After adding models, describe the time-based split, compared methods, and metrics here.",
    height=90,
)
dashboard_notes = st.text_area(
    "Dashboard notes",
    value="After adding dashboard elements, describe the plots, KPIs, and what they show here.",
    height=90,
)
insights = st.text_area(
    "Insights and limitations",
    value="Summarize the most important findings and limitations here.",
    height=90,
)

has_metrics_table = isinstance(results_df, pd.DataFrame)
results_table = safe_records_from_df(results_df) if has_metrics_table else []

submission = {
    "student_name": student_name,
    "student_id": student_id,
    "deployed_url": deployed_url,
    "project_title": project_title,
    "goal": goal,
    "generated_at": datetime.utcnow().isoformat() + "Z",
    "dataset_path": dataset_path,
    "dataset_shape": {
        "rows": int(raw_df.shape[0]),
        "columns": int(raw_df.shape[1]),
    },
    "timestamp_column": timestamp_col,
    "target_column": target_col,
    "resampling": resample_choice,
    "forecast_horizon": int(horizon),
    "data_integrity": {
        **cleaning_audit,
        "data_quality_notes": data_quality_notes,
    },
    "feature_engineering": {
        "baseline_features": baseline_features,
        "feature_table_rows": int(len(feature_table)),
        "X_shape": [int(X.shape[0]), int(X.shape[1])],
        "y_length": int(len(y)),
        "student_should_add_more_features": True,
    },
    "has_metrics_table": has_metrics_table,
    "results_table": results_table,
    "modeling_notes": modeling_notes,
    "dashboard_notes": dashboard_notes,
    "insights": insights,
}

submission_json = json.dumps(submission, indent=2, default=str)
project_card_md = build_project_card(submission)

download_col1, download_col2 = st.columns(2)
with download_col1:
    st.download_button(
        "Download submission.json",
        data=submission_json,
        file_name="submission.json",
        mime="application/json",
    )
with download_col2:
    st.download_button(
        "Download project_card.md",
        data=project_card_md,
        file_name="project_card.md",
        mime="text/markdown",
    )

st.header("8) AI grader out of 80")
st.caption(f"Model: {OPENROUTER_MODEL}")

with st.expander("Preview evidence JSON sent to grader"):
    st.code(submission_json, language="json")

if st.button("Run AI grader"):
    if not api_key:
        st.error("Add OPENROUTER_API_KEY using Streamlit Secrets, environment variable, or the sidebar password input.")
    else:
        try:
            raw_output = call_openrouter_grader(api_key, submission_json, deployed_url, project_title)
            try:
                parsed = parse_grader_response(raw_output)
                st.success("Parsed grader JSON")
                st.json(parsed)
            except Exception:
                st.warning("Could not parse grader output as JSON. Showing raw output.")
                st.code(raw_output)
        except Exception as exc:
            st.error(f"AI grader request failed: {exc}")

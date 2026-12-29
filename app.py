"""Bank customer churn prediction and analytics dashboard (Streamlit 1.69)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Page setup (must be the first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Bank Churn Prediction",
    page_icon=":material/monitoring:",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Churn_Modeling.csv"
MODEL_PATH = BASE_DIR / "best_model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"

FEATURE_LABELS = {
    "Credit_Score": "Credit score",
    "Geography": "Geography",
    "Gender": "Gender",
    "Tenure": "Tenure",
    "Balance": "Balance",
    "Num_Of_Products": "Products held",
    "Has_Cred_Card": "Credit card",
    "Is_Active_Member": "Active member",
    "Estimated_Salary": "Estimated salary",
    "Age_log": "Age (log)",
}

FEATURE_ORDER = [
    "Credit_Score",
    "Geography",
    "Gender",
    "Tenure",
    "Balance",
    "Num_Of_Products",
    "Has_Cred_Card",
    "Is_Active_Member",
    "Estimated_Salary",
    "Age_log",
]

CLIP_COLUMNS = [
    "Credit_Score",
    "Age",
    "Tenure",
    "Balance",
    "Num_Of_Products",
    "Estimated_Salary",
]

RENAME_MAP = {
    "RowNumber": "Row_Number",
    "CustomerId": "Customer_Id",
    "CreditScore": "Credit_Score",
    "NumOfProducts": "Num_Of_Products",
    "HasCrCard": "Has_Cred_Card",
    "IsActiveMember": "Is_Active_Member",
    "EstimatedSalary": "Estimated_Salary",
}

GEO_OPTIONS = ["France", "Germany", "Spain"]
GENDER_OPTIONS = ["Female", "Male"]

CUSTOMER_PRESETS: dict[str, dict[str, Any]] = {
    "Low-risk loyalist": {
        "geography": "France",
        "gender": "Male",
        "age": 31,
        "credit_score": 740,
        "tenure": 7,
        "balance": 0.0,
        "num_products": 2,
        "has_card": True,
        "is_active": True,
        "salary": 105000.0,
    },
    "Mid-risk drifting": {
        "geography": "Spain",
        "gender": "Female",
        "age": 44,
        "credit_score": 612,
        "tenure": 3,
        "balance": 112000.0,
        "num_products": 1,
        "has_card": True,
        "is_active": False,
        "salary": 88000.0,
    },
    "High-risk exiting": {
        "geography": "Germany",
        "gender": "Female",
        "age": 54,
        "credit_score": 495,
        "tenure": 2,
        "balance": 148500.0,
        "num_products": 3,
        "has_card": False,
        "is_active": False,
        "salary": 124000.0,
    },
    "Dataset average": {
        "geography": "France",
        "gender": "Male",
        "age": 39,
        "credit_score": 651,
        "tenure": 5,
        "balance": 76486.0,
        "num_products": 2,
        "has_card": True,
        "is_active": True,
        "salary": 100090.0,
    },
}

# Reported test accuracy from bank_churn.ipynb (Cell 129)
NOTEBOOK_BENCHMARKS = pd.DataFrame(
    [
        {
            "Model": "Random Forest (deployed)",
            "Family": "Classical ML",
            "Test Accuracy": 0.904583,
        },
        {
            "Model": "Checkpointed Regularized ANN",
            "Family": "Deep Learning",
            "Test Accuracy": 0.888889,
        },
        {
            "Model": "Regularized ANN",
            "Family": "Deep Learning",
            "Test Accuracy": 0.886692,
        },
        {"Model": "ANN", "Family": "Deep Learning", "Test Accuracy": 0.881042},
        {"Model": "SVM", "Family": "Classical ML", "Test Accuracy": 0.879159},
        {
            "Model": "KerasTuner ANN",
            "Family": "Deep Learning",
            "Test Accuracy": 0.874765,
        },
        {"Model": "KNN", "Family": "Classical ML", "Test Accuracy": 0.864093},
        {"Model": "Decision Tree", "Family": "Classical ML", "Test Accuracy": 0.848713},
        {"Model": "Naive Bayes", "Family": "Classical ML", "Test Accuracy": 0.812618},
        {
            "Model": "Logistic Regression",
            "Family": "Classical ML",
            "Test Accuracy": 0.790960,
        },
    ]
)

REQUIRED_INPUT_COLS = [
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]


# ---------------------------------------------------------------------------
# Cached data & model loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading bank churn dataset...")
def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Status"] = np.where(df["Exited"] == 1, "Churned", "Retained")
    df["Activity"] = np.where(df["IsActiveMember"] == 1, "Active", "Inactive")
    df["AgeBand"] = pd.cut(
        df["Age"],
        bins=[17, 29, 39, 49, 59, 100],
        labels=["18–29", "30–39", "40–49", "50–59", "60+"],
    ).astype(str)
    return df


@st.cache_resource(show_spinner="Loading trained model and preprocessing pipeline...")
def load_artifacts(
    model_path: Path, scaler_path: Path, data_path: Path
) -> dict[str, Any]:
    # joblib.load transparently handles both compressed joblib bundles and plain pickle files
    loaded = joblib.load(model_path)

    if isinstance(loaded, dict) and "model" in loaded:
        model = loaded["model"]
        bundled_scaler = loaded.get("scaler")
        feature_columns = list(loaded.get("feature_columns", FEATURE_ORDER))
        model_name = str(loaded.get("model_name", model.__class__.__name__))
        test_accuracy = (
            float(loaded["test_accuracy"])
            if loaded.get("test_accuracy") is not None
            else None
        )
    else:
        model = loaded
        bundled_scaler = None
        feature_columns = list(FEATURE_ORDER)
        model_name = model.__class__.__name__
        test_accuracy = None

    raw_df = pd.read_csv(data_path)
    prep = raw_df.rename(columns=RENAME_MAP).drop(
        ["Row_Number", "Customer_Id", "Surname"], axis=1
    )
    # Match notebook order: compute Age_log before IQR clipping on numeric cols
    prep["Age_log"] = np.log(prep["Age"])

    iqr_bounds: dict[str, tuple[float, float]] = {}
    for col in CLIP_COLUMNS:
        q1 = float(np.percentile(prep[col], 25))
        q3 = float(np.percentile(prep[col], 75))
        iqr = q3 - q1
        lf = q1 - 1.5 * iqr
        uf = q3 + 1.5 * iqr
        iqr_bounds[col] = (lf, uf)
        prep[col] = np.clip(prep[col], lf, uf)

    geo_encoder = LabelEncoder().fit(prep["Geography"])
    gender_encoder = LabelEncoder().fit(prep["Gender"])
    prep["Geography"] = geo_encoder.transform(prep["Geography"])
    prep["Gender"] = gender_encoder.transform(prep["Gender"])

    # Prefer the fitted StandardScaler bundled inside best_model.pkl
    scaler_source = "bundled"
    if isinstance(bundled_scaler, StandardScaler) and hasattr(bundled_scaler, "mean_"):
        scaler = bundled_scaler
    else:
        scaler_obj = joblib.load(scaler_path) if scaler_path.exists() else None
        if isinstance(scaler_obj, StandardScaler) and hasattr(scaler_obj, "mean_"):
            scaler = scaler_obj
            scaler_source = "scaler.pkl"
        else:
            from imblearn.over_sampling import SMOTEN

            x_base = prep[feature_columns]
            y_base = prep["Exited"]
            x_res, _ = SMOTEN(random_state=42).fit_resample(x_base, y_base)
            scaler = StandardScaler().fit(x_res)
            scaler_source = "rebuilt"

    return {
        "model": model,
        "model_name": model_name,
        "test_accuracy": test_accuracy,
        "feature_columns": feature_columns,
        "scaler": scaler,
        "scaler_source": scaler_source,
        "geo_encoder": geo_encoder,
        "gender_encoder": gender_encoder,
        "iqr_bounds": iqr_bounds,
    }


def preprocess_dataframe(
    df: pd.DataFrame, artifacts: dict[str, Any]
) -> np.ndarray:
    """Apply the exact notebook preprocessing pipeline to raw customer records."""
    work = df.rename(columns=RENAME_MAP).copy()
    work["Age"] = pd.to_numeric(work["Age"], errors="raise").clip(lower=1.0)
    work["Age_log"] = np.log(work["Age"])

    for col in CLIP_COLUMNS:
        lf, uf = artifacts["iqr_bounds"][col]
        work[col] = np.clip(pd.to_numeric(work[col], errors="raise"), lf, uf)

    geo_enc: LabelEncoder = artifacts["geo_encoder"]
    gender_enc: LabelEncoder = artifacts["gender_encoder"]
    work["Geography"] = geo_enc.transform(work["Geography"].astype(str))
    work["Gender"] = gender_enc.transform(work["Gender"].astype(str))
    work["Has_Cred_Card"] = pd.to_numeric(work["Has_Cred_Card"], errors="raise").astype(int)
    work["Is_Active_Member"] = pd.to_numeric(
        work["Is_Active_Member"], errors="raise"
    ).astype(int)

    x_ordered = work[artifacts["feature_columns"]].astype(np.float64)
    return artifacts["scaler"].transform(x_ordered)


def predict_proba(df: pd.DataFrame, artifacts: dict[str, Any]) -> np.ndarray:
    """Return churn probabilities for the positive class (Exited = 1)."""
    x_scaled = preprocess_dataframe(df, artifacts)
    model = artifacts["model"]
    if hasattr(model, "predict_proba"):
        preds = model.predict_proba(x_scaled)[:, 1]
    else:
        preds = model(x_scaled.astype(np.float32), training=False).numpy().ravel()
    return np.clip(preds.astype(np.float64), 0.0, 1.0)


@st.cache_data(show_spinner=False)
def score_full_dataset(
    _df: pd.DataFrame, _artifacts: dict[str, Any], row_count: int
) -> np.ndarray:
    return predict_proba(_df[REQUIRED_INPUT_COLS], _artifacts)


def classify_risk(prob: float, threshold: float) -> tuple[str, str, str]:
    """Return (tier_label, badge_color, material_icon)."""
    if prob >= max(0.75, threshold):
        return "Critical risk", "red", ":material/gpp_bad:"
    if prob >= threshold:
        return "High risk", "orange", ":material/warning:"
    if prob >= max(0.25, threshold * 0.6):
        return "Moderate risk", "yellow", ":material/info:"
    return "Low risk", "green", ":material/verified_user:"


def build_recommendations(profile: dict[str, Any], prob: float, threshold: float) -> list[str]:
    tips: list[str] = []
    if not profile["is_active"]:
        tips.append(
            "Re-engage this inactive customer with personalized digital onboarding, app nudges, or cashback milestones."
        )
    if profile["num_products"] >= 3:
        tips.append(
            "Audit product fit: customers holding 3–4 products show markedly higher churn in historical data; offer consolidation or fee waivers."
        )
    elif profile["num_products"] == 1:
        tips.append(
            "Cross-sell a second complementary product (historical 2-product customers exhibit the lowest churn rate)."
        )
    if profile["geography"] == "Germany" and profile["balance"] > 80000:
        tips.append(
            "Assign a priority relationship check-in: high-balance accounts in Germany carry elevated exit rates."
        )
    if profile["age"] >= 45:
        tips.append(
            "Offer age-appropriate wealth advisory, retirement planning perks, or dedicated branch support."
        )
    if profile["credit_score"] < 550:
        tips.append(
            "Provide credit-health coaching or flexible fee structures to ease financial stress."
        )
    if not tips:
        if prob >= threshold:
            tips.append(
                "Flag for proactive outreach by the retention desk with a tailored loyalty incentive."
            )
        else:
            tips.append(
                "Maintain regular satisfaction touchpoints and reward long-term tenure."
            )
    return tips


def compute_counterfactuals(
    profile: dict[str, Any], base_prob: float, artifacts: dict[str, Any]
) -> pd.DataFrame:
    """Measure exact model sensitivity by shifting one feature at a time."""
    scenarios: list[tuple[str, dict[str, Any]]] = []

    if not profile["is_active"]:
        scenarios.append(("Make active member", {**profile, "is_active": True}))
    else:
        scenarios.append(("If becomes inactive", {**profile, "is_active": False}))

    if profile["num_products"] != 2:
        scenarios.append(("Switch to 2 products", {**profile, "num_products": 2}))
    else:
        scenarios.append(("Add a 3rd product", {**profile, "num_products": 3}))

    if profile["geography"] != "France":
        scenarios.append(("Geography: France", {**profile, "geography": "France"}))
    else:
        scenarios.append(("Geography: Germany", {**profile, "geography": "Germany"}))

    if profile["balance"] > 0:
        scenarios.append(("Zero balance", {**profile, "balance": 0.0}))
    else:
        scenarios.append(("Balance €120k", {**profile, "balance": 120000.0}))

    if profile["age"] >= 35:
        scenarios.append(("Age −10 years", {**profile, "age": max(18, profile["age"] - 10)}))
    else:
        scenarios.append(("Age +15 years", {**profile, "age": min(92, profile["age"] + 15)}))

    target_score = min(850, profile["credit_score"] + 100) if profile["credit_score"] < 750 else max(350, profile["credit_score"] - 150)
    score_label = "Credit score +100" if profile["credit_score"] < 750 else "Credit score −150"
    scenarios.append((score_label, {**profile, "credit_score": target_score}))

    rows = []
    for label, mod in scenarios:
        mod_df = pd.DataFrame(
            [
                {
                    "CreditScore": mod["credit_score"],
                    "Geography": mod["geography"],
                    "Gender": mod["gender"],
                    "Age": mod["age"],
                    "Tenure": mod["tenure"],
                    "Balance": mod["balance"],
                    "NumOfProducts": mod["num_products"],
                    "HasCrCard": int(mod["has_card"]),
                    "IsActiveMember": int(mod["is_active"]),
                    "EstimatedSalary": mod["salary"],
                }
            ]
        )
        new_prob = float(predict_proba(mod_df, artifacts)[0])
        delta_pp = round((new_prob - base_prob) * 100, 1)
        rows.append(
            {
                "Lever": label,
                "Impact (pp)": delta_pp,
                "New Probability (%)": round(new_prob * 100, 1),
            }
        )
    return pd.DataFrame(rows).sort_values("Impact (pp)", ascending=True).reset_index(drop=True)


def init_profile_state() -> None:
    if "profile_initialized" not in st.session_state:
        default = CUSTOMER_PRESETS["Mid-risk drifting"]
        for key, value in default.items():
            st.session_state[f"in_{key}"] = value
        st.session_state["profile_initialized"] = True


def apply_preset(preset_name: str) -> None:
    preset = CUSTOMER_PRESETS[preset_name]
    for key, value in preset.items():
        st.session_state[f"in_{key}"] = value


def reset_eda_filters() -> None:
    st.session_state["eda_geo"] = []
    st.session_state["eda_gender"] = "All"
    st.session_state["eda_active"] = "All"
    st.session_state["eda_age"] = (18, 92)


# ---------------------------------------------------------------------------
# Load data & artifacts with clear error reporting
# ---------------------------------------------------------------------------
missing_files = [p.name for p in (DATA_PATH, MODEL_PATH) if not p.exists()]
if missing_files:
    st.error(
        f"Could not find required file(s) in `{BASE_DIR}`: {', '.join(missing_files)}.",
        title="Required workspace files missing",
        icon=":material/error:",
    )
    st.stop()

try:
    churn_df = load_dataset(DATA_PATH)
    artifacts = load_artifacts(MODEL_PATH, SCALER_PATH, DATA_PATH)
except Exception as exc:  # pragma: no cover - surfaced clearly in UI
    st.error(
        f"Failed to load dataset or model artifacts: {exc}",
        title="Startup error",
        icon=":material/error:",
    )
    st.stop()

init_profile_state()

# ---------------------------------------------------------------------------
# Header & navigation toolbar
# ---------------------------------------------------------------------------
with st.container(horizontal=True, vertical_alignment="center"):
    st.title(
        "Bank Churn Prediction",
        icon=":material/monitoring:",
        anchor=False,
    )
    st.badge(
        f"{len(churn_df):,} customers",
        icon=":material/groups:",
        color="blue",
    )
    st.badge(
        artifacts["model_name"],
        icon=":material/forest:",
        color="green",
    )

st.caption(
    f"Predict individual and batch customer churn risk with the deployed {artifacts['model_name']} model, explore historical portfolio drivers, and inspect evaluation metrics."
)

view = st.segmented_control(
    "Workspace view",
    options=["Predict", "Batch scoring", "Analytics", "Model lab"],
    default="Predict",
    required=True,
    key="nav_view",
    bind="query-params",
    label_visibility="collapsed",
    format_func=lambda v: {
        "Predict": ":material/person_search: Predict",
        "Batch scoring": ":material/upload_file: Batch scoring",
        "Analytics": ":material/insights: Analytics",
        "Model lab": ":material/model_training: Model lab",
    }[v],
)

if artifacts["scaler_source"] == "rebuilt":
    st.caption(
        ":material/info: Note: no fitted `StandardScaler` was found in `best_model.pkl` or `scaler.pkl`, "
        "so this app reconstructed one from `Churn_Modeling.csv` using the notebook's `SMOTEN` pipeline."
    )

# ===========================================================================
# VIEW 1: PREDICT (Individual customer risk studio)
# ===========================================================================
if view == "Predict":
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption("Quick-fill profile:")
        for preset_name in CUSTOMER_PRESETS:
            st.button(
                preset_name,
                key=f"preset_{preset_name}",
                on_click=apply_preset,
                args=(preset_name,),
                size="small",
            )

    col_inputs, col_results = st.columns([1.05, 1.35], gap="medium")

    with col_inputs.card(
        "Customer profile",
        icon=":material/badge:",
        caption="Adjust attributes to score churn probability in real time",
    ):
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            geography = st.segmented_control(
                "Geography",
                GEO_OPTIONS,
                required=True,
                key="in_geography",
            )
        with r1c2:
            gender = st.segmented_control(
                "Gender",
                GENDER_OPTIONS,
                required=True,
                key="in_gender",
            )

        age = st.slider(
            "Age (years)",
            min_value=18,
            max_value=92,
            step=1,
            key="in_age",
        )

        credit_score = st.slider(
            "Credit score",
            min_value=350,
            max_value=850,
            step=1,
            key="in_credit_score",
        )

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            balance = st.number_input(
                "Account balance (€)",
                min_value=0.0,
                max_value=260000.0,
                step=1000.0,
                format="%.2f",
                key="in_balance",
            )
        with r2c2:
            salary = st.number_input(
                "Estimated salary (€)",
                min_value=0.0,
                max_value=210000.0,
                step=1000.0,
                format="%.2f",
                key="in_salary",
            )

        r3c1, r3c2 = st.columns(2)
        with r3c1:
            tenure = st.slider(
                "Tenure (years)",
                min_value=0,
                max_value=10,
                step=1,
                key="in_tenure",
            )
        with r3c2:
            num_products = st.segmented_control(
                "Products held",
                [1, 2, 3, 4],
                required=True,
                key="in_num_products",
            )

        r4c1, r4c2 = st.columns(2)
        with r4c1:
            is_active = st.toggle(
                "Active member",
                key="in_is_active",
                help="Whether the customer actively uses bank services.",
            )
        with r4c2:
            has_card = st.toggle(
                "Has credit card",
                key="in_has_card",
                help="Whether the customer holds a bank-issued credit card.",
            )

        threshold = st.slider(
            "Decision threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            key="in_threshold",
            help="Flag customers as likely to churn when predicted probability meets or exceeds this cutoff.",
        )

    profile = {
        "geography": geography,
        "gender": gender,
        "age": int(age),
        "credit_score": int(credit_score),
        "tenure": int(tenure),
        "balance": float(balance),
        "num_products": int(num_products),
        "has_card": bool(has_card),
        "is_active": bool(is_active),
        "salary": float(salary),
    }

    input_df = pd.DataFrame(
        [
            {
                "CreditScore": profile["credit_score"],
                "Geography": profile["geography"],
                "Gender": profile["gender"],
                "Age": profile["age"],
                "Tenure": profile["tenure"],
                "Balance": profile["balance"],
                "NumOfProducts": profile["num_products"],
                "HasCrCard": int(profile["has_card"]),
                "IsActiveMember": int(profile["is_active"]),
                "EstimatedSalary": profile["salary"],
            }
        ]
    )

    prob = float(predict_proba(input_df, artifacts)[0])
    pct = round(prob * 100, 1)
    will_churn = prob >= threshold
    tier_label, tier_color, tier_icon = classify_risk(prob, threshold)
    base_rate = float(churn_df["Exited"].mean()) * 100
    delta_vs_avg = pct - base_rate

    with col_results:
        with st.card(
            "Prediction outcome",
            icon=":material/speed:",
            caption=f"Threshold set at {threshold * 100:.0f}% · portfolio baseline churn is {base_rate:.1f}%",
            height="content",
        ) as outcome_card:
            outcome_card.header_extras.badge(
                tier_label, icon=tier_icon, color=tier_color
            )

            g_col, m_col = st.columns([1.2, 1], vertical_alignment="center")
            with g_col:
                st.echarts_chart(
                    {
                        "series": [
                            {
                                "type": "gauge",
                                "startAngle": 200,
                                "endAngle": -20,
                                "min": 0,
                                "max": 100,
                                "progress": {"show": True, "width": 16},
                                "axisLine": {"lineStyle": {"width": 16}},
                                "axisTick": {"show": False},
                                "splitLine": {"length": 8, "lineStyle": {"width": 2}},
                                "axisLabel": {"distance": 20, "fontSize": 11},
                                "pointer": {"length": "60%", "width": 5},
                                "detail": {
                                    "valueAnimation": True,
                                    "formatter": "{value}%",
                                    "fontSize": 26,
                                    "fontWeight": 700,
                                    "offsetCenter": [0, "55%"],
                                },
                                "title": {"offsetCenter": [0, "82%"], "fontSize": 12},
                                "data": [{"value": pct, "name": tier_label}],
                            }
                        ]
                    },
                    height=245,
                    alt=f"Churn probability is {pct:.1f} percent, classified as {tier_label} relative to {threshold * 100:.0f} percent threshold",
                )

            with m_col:
                st.metric(
                    "Churn probability",
                    f"{pct:.1f}%",
                    f"{delta_vs_avg:+.1f} pp vs portfolio avg",
                    delta_color="inverse",
                    border=True,
                )
                st.metric(
                    "Retention likelihood",
                    f"{100 - pct:.1f}%",
                    "Likely to exit" if will_churn else "Likely to stay",
                    delta_color="off",
                    border=True,
                )

            if will_churn:
                st.error(
                    f"This customer exceeds your {threshold * 100:.0f}% intervention cutoff ({pct:.1f}% predicted churn risk).",
                    title="Predicted outcome: Likely to churn",
                    icon=":material/warning:",
                )
            else:
                st.success(
                    f"This customer sits below your {threshold * 100:.0f}% intervention cutoff ({pct:.1f}% predicted churn risk).",
                    title="Predicted outcome: Likely to stay",
                    icon=":material/check_circle:",
                )

        with st.card(
            "What-if sensitivity levers",
            icon=":material/tune:",
            caption=f"Exact {artifacts['model_name']} probability shift (percentage points) when changing one attribute",
            height="content",
        ):
            cf_df = compute_counterfactuals(profile, prob, artifacts)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": 140, "right": 36, "top": 12, "bottom": 32},
                    "dataset": {"source": cf_df},
                    "xAxis": {
                        "type": "value",
                        "name": "Δ pp",
                        "nameLocation": "middle",
                        "nameGap": 22,
                    },
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Impact (pp)",
                            "encode": {
                                "x": "Impact (pp)",
                                "y": "Lever",
                                "tooltip": ["Impact (pp)", "New Probability (%)"],
                            },
                            "label": {"show": True, "position": "right", "formatter": "{@Impact (pp)} pp"},
                            "markLine": {"data": [{"xAxis": 0}], "symbol": "none"},
                        }
                    ],
                },
                height=240,
                alt="Single-feature counterfactual sensitivity showing how each attribute change shifts churn probability in percentage points",
            )

    b_col1, b_col2 = st.columns([1.2, 1], gap="medium")

    with b_col1.card(
        "Profile vs. portfolio benchmarks",
        icon=":material/compare_arrows:",
        caption="Normalized comparison against average retained and churned customers",
    ):
        comp_metrics = [
            ("CreditScore", "Credit score", profile["credit_score"]),
            ("Age", "Age", profile["age"]),
            ("Tenure", "Tenure", profile["tenure"]),
            ("Balance", "Balance", profile["balance"]),
            ("NumOfProducts", "Products", profile["num_products"]),
            ("EstimatedSalary", "Salary", profile["salary"]),
        ]
        retained_means = churn_df[churn_df["Exited"] == 0]
        churned_means = churn_df[churn_df["Exited"] == 1]

        def pct_rank(series: pd.Series, value: float) -> float:
            return round(float((series <= value).mean() * 100), 1)

        bench_rows = []
        for col, label, val in comp_metrics:
            bench_rows.append(
                {
                    "Metric": label,
                    "Customer": pct_rank(churn_df[col], val),
                    "Retained avg": pct_rank(churn_df[col], float(retained_means[col].mean())),
                    "Churned avg": pct_rank(churn_df[col], float(churned_means[col].mean())),
                }
            )
        bench_df = pd.DataFrame(bench_rows)

        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "grid": {"left": 45, "right": 18, "top": 36, "bottom": 32},
                "dataset": {"source": bench_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "min": 0, "max": 100, "name": "Percentile"},
                "series": [
                    {"type": "bar", "name": "Customer"},
                    {"type": "bar", "name": "Retained avg"},
                    {"type": "bar", "name": "Churned avg"},
                ],
            },
            height=265,
            alt="Percentile comparison of the selected customer against retained and churned portfolio averages across six numeric metrics",
        )

    with b_col2.card(
        "Recommended retention actions",
        icon=":material/task_alt:",
        caption="Tailored guidance derived from portfolio churn patterns",
    ):
        recs = build_recommendations(profile, prob, threshold)
        for idx, rec in enumerate(recs, start=1):
            st.markdown(f"**{idx}.** {rec}")

        st.space("small")
        st.table(
            {
                ":material/public: Market": f"{profile['geography']} (historical churn {churn_df.loc[churn_df['Geography'] == profile['geography'], 'Exited'].mean() * 100:.1f}%)",
                ":material/inventory_2: Products": f"{profile['num_products']} product(s) (historical churn {churn_df.loc[churn_df['NumOfProducts'] == profile['num_products'], 'Exited'].mean() * 100:.1f}%)",
                ":material/bolt: Engagement": (
                    "Active member" if profile["is_active"] else "Inactive member"
                ),
            },
            border="horizontal",
            width="stretch",
            alt="Segment historical churn reference rates matching the customer profile",
        )

# ===========================================================================
# VIEW 2: BATCH SCORING (CSV upload & sample scorer)
# ===========================================================================
elif view == "Batch scoring":
    with st.card(
        "Batch scoring input",
        icon=":material/upload_file:",
        caption="Upload a CSV with the same feature columns as Churn_Modeling.csv, or score a sample slice",
        height="content",
    ):
        u_col1, u_col2 = st.columns([2, 1], vertical_alignment="bottom")
        with u_col1:
            uploaded = st.file_uploader(
                "Upload customer CSV",
                type=["csv"],
                key="batch_uploader",
                help=f"Required columns: {', '.join(REQUIRED_INPUT_COLS)}",
            )
        with u_col2:
            batch_threshold = st.slider(
                "Churn cutoff",
                min_value=0.10,
                max_value=0.90,
                value=0.50,
                step=0.05,
                key="batch_threshold",
            )

        with st.container(horizontal=True, vertical_alignment="center"):
            use_sample = st.toggle(
                "Use 500-row sample from Churn_Modeling.csv",
                value=uploaded is None,
                key="batch_use_sample",
            )
            template_csv = (
                churn_df[
                    ["CustomerId", "Surname"] + REQUIRED_INPUT_COLS
                ]
                .head(25)
                .to_csv(index=False)
                .encode("utf-8")
            )
            st.download_button(
                "Download CSV template",
                data=template_csv,
                file_name="churn_batch_template.csv",
                mime="text/csv",
                icon=":material/download:",
            )

    batch_df: pd.DataFrame | None = None
    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(
                f"Could not read the uploaded CSV file: {exc}",
                title="Invalid CSV file",
                icon=":material/error:",
            )
    elif use_sample:
        batch_df = churn_df.sample(n=min(500, len(churn_df)), random_state=42).copy()

    if batch_df is not None:
        missing_cols = [c for c in REQUIRED_INPUT_COLS if c not in batch_df.columns]
        if missing_cols:
            st.error(
                f"Uploaded file is missing required column(s): {', '.join(missing_cols)}",
                title="Schema mismatch",
                icon=":material/error:",
            )
        else:
            try:
                probs = predict_proba(batch_df[REQUIRED_INPUT_COLS], artifacts)
            except Exception as exc:
                st.error(
                    f"Scoring failed due to unexpected values: {exc}",
                    title="Scoring error",
                    icon=":material/error:",
                )
                st.stop()

            scored = batch_df.copy()
            scored["Churn_Probability"] = np.round(probs, 4)
            scored["Predicted_Exit"] = np.where(probs >= batch_threshold, "Churn", "Retain")
            scored["Risk_Tier"] = [
                classify_risk(float(p), batch_threshold)[0] for p in probs
            ]

            flagged = scored[scored["Predicted_Exit"] == "Churn"]
            balance_at_risk = float(flagged["Balance"].sum())

            with st.container(horizontal=True):
                st.metric(
                    "Customers scored",
                    f"{len(scored):,}",
                    border=True,
                )
                st.metric(
                    "Predicted churners",
                    f"{len(flagged):,}",
                    f"{len(flagged) / len(scored) * 100:.1f}% flagged",
                    delta_color="off",
                    border=True,
                )
                st.metric(
                    "Average churn probability",
                    f"{probs.mean() * 100:.1f}%",
                    border=True,
                )
                st.metric(
                    "Balance at risk",
                    f"€{balance_at_risk / 1e6:.2f}M",
                    border=True,
                )

            c1, c2 = st.columns(2, gap="medium")
            with c1.card(
                "Probability distribution",
                icon=":material/bar_chart:",
                caption="Customer count across 10% risk deciles",
            ):
                bins = np.linspace(0, 1, 11)
                counts, edges = np.histogram(probs, bins=bins)
                hist_df = pd.DataFrame(
                    {
                        "Band": [
                            f"{int(edges[i] * 100)}–{int(edges[i + 1] * 100)}%"
                            for i in range(len(counts))
                        ],
                        "Customers": counts,
                    }
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "grid": {"left": 48, "right": 16, "top": 18, "bottom": 36},
                        "dataset": {"source": hist_df},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value"},
                        "series": [{"type": "bar", "name": "Customers"}],
                    },
                    height=260,
                    alt="Histogram of predicted churn probabilities across 10-percentage-point bands",
                )

            with c2.card(
                "Risk tier by geography",
                icon=":material/public:",
                caption="Stacked customer counts by market and risk tier",
            ):
                tier_order = ["Low risk", "Moderate risk", "High risk", "Critical risk"]
                pivot = (
                    scored.pivot_table(
                        index="Geography",
                        columns="Risk_Tier",
                        values="Churn_Probability",
                        aggfunc="count",
                        fill_value=0,
                    )
                    .reindex(columns=[t for t in tier_order if t in scored["Risk_Tier"].unique()], fill_value=0)
                    .reset_index()
                )
                st.echarts_chart(
                    {
                        "legend": {"top": 0},
                        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                        "grid": {"left": 48, "right": 16, "top": 36, "bottom": 32},
                        "dataset": {"source": pivot},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value"},
                        "series": [
                            {
                                "type": "bar",
                                "stack": "tier",
                                "name": col,
                                "encode": {"x": "Geography", "y": col},
                            }
                            for col in pivot.columns[1:]
                        ],
                    },
                    height=260,
                    alt="Stacked bar chart of predicted churn risk tiers across France, Germany, and Spain",
                )

            with st.card(
                "Scored customers",
                icon=":material/table_chart:",
                caption="Sorted by highest predicted churn probability",
            ) as table_card:
                tier_filter = table_card.header_extras.pills(
                    "Filter risk tier",
                    ["Low risk", "Moderate risk", "High risk", "Critical risk"],
                    selection_mode="multi",
                    key="batch_tier_filter",
                    label_visibility="collapsed",
                )
                table_card.header_extras.download_button(
                    "Export CSV",
                    data=scored.sort_values("Churn_Probability", ascending=False)
                    .to_csv(index=False)
                    .encode("utf-8"),
                    file_name="churn_predictions_scored.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    type="primary",
                )

                view_df = scored.sort_values("Churn_Probability", ascending=False)
                if tier_filter:
                    view_df = view_df[view_df["Risk_Tier"].isin(tier_filter)]

                display_cols = [
                    c
                    for c in [
                        "CustomerId",
                        "Surname",
                        "Geography",
                        "Gender",
                        "Age",
                        "CreditScore",
                        "Balance",
                        "NumOfProducts",
                        "IsActiveMember",
                        "Churn_Probability",
                        "Predicted_Exit",
                        "Risk_Tier",
                    ]
                    if c in view_df.columns
                ]

                st.dataframe(
                    view_df[display_cols],
                    hide_index=True,
                    height=380,
                    column_config={
                        "Balance": st.column_config.NumberColumn("Balance", format="€%.2f"),
                        "Churn_Probability": st.column_config.ProgressColumn(
                            "Churn prob.", min_value=0.0, max_value=1.0, format="percent"
                        ),
                        "IsActiveMember": st.column_config.CheckboxColumn("Active"),
                        "Predicted_Exit": st.column_config.TextColumn("Prediction"),
                        "Risk_Tier": st.column_config.TextColumn("Risk tier"),
                    },
                    alt="Batch scored customer table sorted by predicted churn probability",
                )
    else:
        st.info(
            "Upload a CSV file above or enable the 500-row sample toggle to generate batch churn scores.",
            icon=":material/info:",
        )

# ===========================================================================
# VIEW 3: ANALYTICS (Interactive EDA dashboard on Churn_Modeling.csv)
# ===========================================================================
elif view == "Analytics":
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(":material/filter_list: **Portfolio filters**")
            st.button(
                "Reset filters",
                icon=":material/restart_alt:",
                type="tertiary",
                on_click=reset_eda_filters,
            )

        f1, f2, f3, f4 = st.columns([1.2, 1, 1, 1.3], vertical_alignment="bottom")
        with f1:
            sel_geo = st.pills(
                "Geography",
                GEO_OPTIONS,
                selection_mode="multi",
                key="eda_geo",
                bind="query-params",
            )
        with f2:
            sel_gender = st.segmented_control(
                "Gender",
                ["All", "Female", "Male"],
                default="All",
                required=True,
                key="eda_gender",
                bind="query-params",
            )
        with f3:
            sel_active = st.segmented_control(
                "Activity",
                ["All", "Active", "Inactive"],
                default="All",
                required=True,
                key="eda_active",
                bind="query-params",
            )
        with f4:
            age_range = st.slider(
                "Age range",
                min_value=int(churn_df["Age"].min()),
                max_value=int(churn_df["Age"].max()),
                value=(int(churn_df["Age"].min()), int(churn_df["Age"].max())),
                key="eda_age",
            )

    filtered = churn_df.copy()
    if sel_geo:
        filtered = filtered[filtered["Geography"].isin(sel_geo)]
    if sel_gender != "All":
        filtered = filtered[filtered["Gender"] == sel_gender]
    if sel_active != "All":
        filtered = filtered[filtered["Activity"] == sel_active]
    filtered = filtered[
        (filtered["Age"] >= age_range[0]) & (filtered["Age"] <= age_range[1])
    ]

    if filtered.empty:
        st.warning(
            "No customers match the current filter combination. Reset or widen filters to view charts.",
            icon=":material/filter_alt_off:",
        )
        st.stop()

    churn_rate_val = filtered["Exited"].mean() * 100
    full_churn_rate = churn_df["Exited"].mean() * 100

    with st.container(horizontal=True):
        st.metric(
            "Customers",
            f"{len(filtered):,}",
            f"{len(filtered) / len(churn_df) * 100:.1f}% of portfolio",
            delta_color="off",
            border=True,
        )
        st.metric(
            "Churn rate",
            f"{churn_rate_val:.1f}%",
            f"{churn_rate_val - full_churn_rate:+.1f} pp vs full dataset",
            delta_color="inverse",
            border=True,
        )
        st.metric(
            "Average balance",
            f"€{filtered['Balance'].mean():,.0f}",
            f"€{filtered['Balance'].median():,.0f} median",
            delta_color="off",
            border=True,
        )
        st.metric(
            "Active members",
            f"{filtered['IsActiveMember'].mean() * 100:.1f}%",
            f"{filtered['HasCrCard'].mean() * 100:.1f}% credit card",
            delta_color="off",
            border=True,
        )

    r1c1, r1c2 = st.columns(2, gap="medium")
    with r1c1.card(
        "Churn rate by geography & gender",
        icon=":material/public:",
        caption="Percentage of customers who exited in each segment",
    ):
        geo_gender = (
            filtered.groupby(["Geography", "Gender"])["Exited"]
            .mean()
            .unstack(fill_value=0)
            .reset_index()
        )
        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "grid": {"left": 50, "right": 16, "top": 36, "bottom": 32},
                "dataset": {"source": geo_gender},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "axisLabel": {"formatter": "percent"}},
                "series": [
                    {
                        "type": "bar",
                        "name": col,
                        "encode": {"x": "Geography", "y": col},
                    }
                    for col in geo_gender.columns[1:]
                ],
            },
            height=270,
            alt="Grouped bar chart comparing customer churn rates by geography and gender",
        )

    with r1c2.card(
        "Churn rate by age band & activity",
        icon=":material/timeline:",
        caption="Inactive customers aged 50–59 experience the sharpest exit spike",
    ):
        band_order = ["18–29", "30–39", "40–49", "50–59", "60+"]
        age_act = (
            filtered.groupby(["AgeBand", "Activity"])["Exited"]
            .mean()
            .unstack(fill_value=0)
            .reindex([b for b in band_order if b in filtered["AgeBand"].unique()])
            .reset_index()
        )
        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "grid": {"left": 50, "right": 16, "top": 36, "bottom": 32},
                "dataset": {"source": age_act},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "axisLabel": {"formatter": "percent"}},
                "series": [
                    {
                        "type": "line",
                        "name": col,
                        "smooth": True,
                        "encode": {"x": "AgeBand", "y": col},
                    }
                    for col in age_act.columns[1:]
                ],
            },
            height=270,
            alt="Line chart of churn rate across age bands split by active and inactive member status",
        )

    r2c1, r2c2 = st.columns(2, gap="medium")
    with r2c1.card(
        "Churn rate by number of products",
        icon=":material/inventory_2:",
        caption="Customers with 3–4 products exhibit disproportionately high churn",
    ):
        prod_df = (
            filtered.groupby("NumOfProducts")
            .agg(ChurnRate=("Exited", "mean"), Customers=("Exited", "count"))
            .reset_index()
        )
        prod_df["Products"] = prod_df["NumOfProducts"].astype(str) + " product(s)"
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "grid": {"left": 52, "right": 16, "top": 20, "bottom": 32},
                "dataset": {"source": prod_df[["Products", "ChurnRate", "Customers"]]},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "axisLabel": {"formatter": "percent"}},
                "series": [
                    {
                        "type": "bar",
                        "name": "Churn rate",
                        "encode": {
                            "x": "Products",
                            "y": "ChurnRate",
                            "tooltip": ["ChurnRate", "Customers"],
                        },
                        "label": {"show": True, "position": "top", "formatter": "percent"},
                    }
                ],
            },
            height=270,
            alt="Bar chart showing customer churn rate by number of bank products held",
        )

    with r2c2.card(
        "Balance distribution by outcome",
        icon=":material/account_balance_wallet:",
        caption="Zero-balance customers retain better than mid-to-high balance tiers",
    ):
        bal_bins = [-1, 1, 50000, 100000, 150000, 300000]
        bal_labels = ["€0", "€1–50k", "€50–100k", "€100–150k", "€150k+"]
        tmp = filtered.copy()
        tmp["BalanceBand"] = pd.cut(tmp["Balance"], bins=bal_bins, labels=bal_labels).astype(str)
        bal_piv = (
            tmp.groupby(["BalanceBand", "Status"])["Exited"]
            .count()
            .unstack(fill_value=0)
            .reindex(bal_labels, fill_value=0)
            .reset_index()
        )
        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "grid": {"left": 52, "right": 16, "top": 36, "bottom": 32},
                "dataset": {"source": bal_piv},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value"},
                "series": [
                    {
                        "type": "bar",
                        "name": col,
                        "encode": {"x": "BalanceBand", "y": col},
                    }
                    for col in bal_piv.columns[1:]
                ],
            },
            height=270,
            alt="Grouped bar chart of retained and churned customer counts across account balance brackets",
        )

    with st.card(
        "Numeric feature correlation matrix",
        icon=":material/grid_on:",
        caption="Pearson correlations with churn outcome across filtered records",
    ):
        corr_cols = [
            "CreditScore",
            "Age",
            "Tenure",
            "Balance",
            "NumOfProducts",
            "HasCrCard",
            "IsActiveMember",
            "EstimatedSalary",
            "Exited",
        ]
        corr_labels = [
            "Credit",
            "Age",
            "Tenure",
            "Balance",
            "Products",
            "Card",
            "Active",
            "Salary",
            "Exited",
        ]
        corr_mat = filtered[corr_cols].corr().fillna(0.0).to_numpy()
        heat_data = [
            [j, i, round(float(corr_mat[i, j]), 2)]
            for i in range(len(corr_cols))
            for j in range(len(corr_cols))
        ]
        st.echarts_chart(
            {
                "tooltip": {"position": "top"},
                "grid": {"left": 70, "right": 30, "top": 12, "bottom": 62},
                "xAxis": {"type": "category", "data": corr_labels, "axisLabel": {"rotate": 30}},
                "yAxis": {"type": "category", "data": corr_labels},
                "visualMap": {
                    "min": -1,
                    "max": 1,
                    "calculable": False,
                    "orient": "horizontal",
                    "left": "center",
                    "bottom": 0,
                    "itemHeight": 180,
                    "inRange": {"color": ["#3B9BFF", "#E4E4EC", "#E5484D"]},
                },
                "series": [
                    {
                        "type": "heatmap",
                        "data": heat_data,
                        "label": {"show": True, "fontSize": 11},
                    }
                ],
            },
            height=340,
            alt="Correlation heatmap across nine numeric features showing Age as the strongest positive correlate with Exited",
        )

    with st.card(
        "Filtered customer records",
        icon=":material/table_view:",
        caption=f"Showing up to 250 of {len(filtered):,} matching customers",
    ):
        st.dataframe(
            filtered[
                [
                    "CustomerId",
                    "Surname",
                    "Geography",
                    "Gender",
                    "Age",
                    "CreditScore",
                    "Tenure",
                    "Balance",
                    "NumOfProducts",
                    "IsActiveMember",
                    "EstimatedSalary",
                    "Status",
                ]
            ].head(250),
            hide_index=True,
            height=320,
            column_config={
                "Balance": st.column_config.NumberColumn("Balance", format="€%.2f"),
                "EstimatedSalary": st.column_config.NumberColumn("Est. salary", format="€%.2f"),
                "IsActiveMember": st.column_config.CheckboxColumn("Active"),
            },
            alt="Preview of filtered customer records from Churn_Modeling.csv",
        )

# ===========================================================================
# VIEW 4: MODEL LAB (Benchmarks, live evaluation, architecture transparency)
# ===========================================================================
elif view == "Model lab":
    eval_probs = score_full_dataset(churn_df, artifacts, len(churn_df))
    y_true = churn_df["Exited"].to_numpy()

    eval_test_acc = artifacts["test_accuracy"]
    acc_note = (
        f" · notebook held-out balanced test accuracy: {eval_test_acc * 100:.2f}%"
        if eval_test_acc is not None
        else ""
    )
    with st.card(
        "Live evaluation threshold",
        icon=":material/tune:",
        caption=f"Scored across all 10,000 rows in Churn_Modeling.csv (includes training records){acc_note}",
        height="content",
    ):
        eval_threshold = st.slider(
            "Classification threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            key="eval_threshold",
        )

    y_pred = (eval_probs >= eval_threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, eval_probs)

    with st.container(horizontal=True):
        st.metric("Accuracy", f"{acc * 100:.2f}%", border=True)
        st.metric("Precision", f"{prec * 100:.2f}%", border=True)
        st.metric("Recall", f"{rec * 100:.2f}%", border=True)
        st.metric("F1 score", f"{f1 * 100:.2f}%", border=True)
        st.metric("ROC-AUC", f"{auc:.4f}", border=True)

    m1, m2 = st.columns(2, gap="medium")
    with m1.card(
        "Confusion matrix",
        icon=":material/grid_view:",
        caption=f"Counts at cutoff {eval_threshold:.2f} (n = {len(y_true):,})",
    ):
        cm = confusion_matrix(y_true, y_pred)
        cm_data = [
            [0, 1, int(cm[0, 0])],
            [1, 1, int(cm[0, 1])],
            [0, 0, int(cm[1, 0])],
            [1, 0, int(cm[1, 1])],
        ]
        st.echarts_chart(
            {
                "tooltip": {"position": "top"},
                "grid": {"left": 100, "right": 30, "top": 20, "bottom": 50},
                "xAxis": {
                    "type": "category",
                    "data": ["Predicted stay", "Predicted churn"],
                },
                "yAxis": {
                    "type": "category",
                    "data": ["Actual churn", "Actual stay"],
                },
                "visualMap": {
                    "show": False,
                    "min": 0,
                    "max": int(cm.max()),
                    "inRange": {"color": ["#EEF0FF", "#5B5BD6"]},
                },
                "series": [
                    {
                        "type": "heatmap",
                        "data": cm_data,
                        "label": {"show": True, "fontSize": 15, "fontWeight": 600},
                    }
                ],
            },
            height=275,
            alt=f"Confusion matrix showing {cm[0, 0]} true negatives, {cm[0, 1]} false positives, {cm[1, 0]} false negatives, and {cm[1, 1]} true positives",
        )

    with m2.card(
        "ROC curve",
        icon=":material/show_chart:",
        caption=f"Area under curve (AUC) = {auc:.4f}",
    ):
        fpr, tpr, _ = roc_curve(y_true, eval_probs)
        # Downsample cleanly for fast rendering while preserving curve shape
        idx = np.linspace(0, len(fpr) - 1, min(200, len(fpr))).astype(int)
        roc_df = pd.DataFrame(
            {
                "FPR": np.round(fpr[idx], 4),
                "TPR": np.round(tpr[idx], 4),
                "Baseline": np.round(fpr[idx], 4),
            }
        )
        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis"},
                "grid": {"left": 52, "right": 20, "top": 36, "bottom": 42},
                "dataset": {"source": roc_df},
                "xAxis": {
                    "type": "value",
                    "min": 0,
                    "max": 1,
                    "name": "False positive rate",
                    "nameLocation": "middle",
                    "nameGap": 26,
                },
                "yAxis": {
                    "type": "value",
                    "min": 0,
                    "max": 1,
                    "name": "True positive rate",
                },
                "series": [
                    {
                        "type": "line",
                        "name": artifacts["model_name"],
                        "showSymbol": False,
                        "encode": {"x": "FPR", "y": "TPR"},
                    },
                    {
                        "type": "line",
                        "name": "Random baseline",
                        "showSymbol": False,
                        "lineStyle": {"type": "dashed", "width": 1.5},
                        "encode": {"x": "FPR", "y": "Baseline"},
                    },
                ],
            },
            height=275,
            alt=f"ROC curve for the deployed {artifacts['model_name']} model with an AUC of {auc:.4f}",
        )

    b1, b2 = st.columns([1.25, 1], gap="medium")
    with b1.card(
        "Notebook model benchmark",
        icon=":material/leaderboard:",
        caption="Held-out balanced test accuracy reported in bank_churn.ipynb (Cell 129)",
    ):
        bench_sorted = NOTEBOOK_BENCHMARKS.sort_values("Test Accuracy", ascending=True)
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "grid": {"left": 185, "right": 48, "top": 12, "bottom": 32},
                "dataset": {"source": bench_sorted},
                "xAxis": {
                    "type": "value",
                    "min": 0.70,
                    "max": 0.95,
                    "axisLabel": {"formatter": "percent"},
                },
                "yAxis": {"type": "category"},
                "series": [
                    {
                        "type": "bar",
                        "name": "Test Accuracy",
                        "encode": {"x": "Test Accuracy", "y": "Model"},
                        "label": {"show": True, "position": "right", "formatter": "percent"},
                    }
                ],
            },
            height=340,
            alt="Horizontal bar chart comparing held-out test accuracy across ten ML and deep learning models from bank_churn.ipynb",
        )

    with b2.card(
        "Feature importance & model info",
        icon=":material/account_tree:",
        caption=f"Inspected directly from {MODEL_PATH.name}",
    ):
        model = artifacts["model"]
        feat_cols = artifacts["feature_columns"]
        if hasattr(model, "feature_importances_"):
            imp_df = (
                pd.DataFrame(
                    {
                        "Feature": [FEATURE_LABELS.get(c, c) for c in feat_cols],
                        "Importance": model.feature_importances_,
                    }
                )
                .sort_values("Importance", ascending=True)
                .reset_index(drop=True)
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                    "grid": {"left": 115, "right": 48, "top": 8, "bottom": 28},
                    "dataset": {"source": imp_df},
                    "xAxis": {
                        "type": "value",
                        "axisLabel": {"formatter": "percent"},
                    },
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Importance",
                            "encode": {"x": "Importance", "y": "Feature"},
                            "label": {
                                "show": True,
                                "position": "right",
                                "formatter": "percent",
                            },
                        }
                    ],
                },
                height=240,
                alt=f"Horizontal bar chart of Gini feature importances in the deployed {artifacts['model_name']} model",
            )

        summary_items: dict[str, str] = {
            ":material/verified: Deployed model": artifacts["model_name"],
            ":material/input: Input features": f"{len(feat_cols)} scaled features",
            ":material/tune: Scaler source": (
                "Fitted scaler inside `best_model.pkl`"
                if artifacts["scaler_source"] == "bundled"
                else artifacts["scaler_source"]
            ),
        }
        if eval_test_acc is not None:
            summary_items[":material/analytics: Test accuracy"] = f"{eval_test_acc * 100:.2f}%"
        if hasattr(model, "get_params"):
            params = model.get_params()
            if "n_estimators" in params:
                summary_items[":material/forest: Estimators"] = f"{params['n_estimators']} trees"
            if "criterion" in params:
                summary_items[":material/functions: Criterion"] = str(params["criterion"])
            if "max_depth" in params:
                summary_items[":material/layers: Max depth"] = (
                    "None (expanded)" if params["max_depth"] is None else str(params["max_depth"])
                )

        st.table(
            summary_items,
            border="horizontal",
            width="stretch",
            alt=f"Key hyperparameters and artifact metadata for the loaded {artifacts['model_name']} model",
        )

    with st.expander(
        "Preprocessing & artifact notes",
        icon=":material/description:",
        on_change="rerun",
    ) as notes_exp:
        if notes_exp.open:
            st.markdown(
                """
- **Model artifact (`best_model.pkl`):** Losslessly compressed (`joblib` zlib level 3) dictionary bundle exported from `bank_churn.ipynb` containing:
  - `model`: Fitted `RandomForestClassifier(random_state=1)` (`100` trees, `gini` criterion).
  - `scaler`: Fitted `StandardScaler` trained on the `15,926`-row `SMOTEN`-balanced dataset.
  - `feature_columns`: Exact 10-column input order expected by both scaler and model.
  - `model_name`: `"Random Forest"` and `test_accuracy`: `0.904583` (`90.46%` on the held-out balanced test split).
- **Feature order (10 inputs):** `Credit_Score`, `Geography`, `Gender`, `Tenure`, `Balance`, `Num_Of_Products`, `Has_Cred_Card`, `Is_Active_Member`, `Estimated_Salary`, `Age_log`.
- **Transformations applied before scaling:**
  1. `Age_log = np.log(Age)` (addresses right-skew of `Age`, skewness `1.01`).
  2. IQR capping (`Q1 − 1.5·IQR` to `Q3 + 1.5·IQR`) on `Credit_Score`, `Age`, `Tenure`, `Balance`, `Num_Of_Products`, and `Estimated_Salary`.
  3. Alphabetical label encoding for `Geography` (`France=0`, `Germany=1`, `Spain=2`) and `Gender` (`Female=0`, `Male=1`).
- **Standalone `scaler.pkl` note:** `bank_churn.ipynb` Cell 132 still calls `joblib.dump(StandardScaler, "scaler.pkl")` (saving the uninstantiated class), so this app uses the **fitted** `scaler` bundled inside `best_model.pkl`.
"""
            )

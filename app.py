import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


st.set_page_config(page_title="House Price Predictor", layout="wide")
sns.set_theme(style="whitegrid")

NUMERIC_FEATURES = [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "stories",
    "parking",
    "age_years",
]
CATEGORICAL_FEATURES = [
    "furnishing_status",
    "location_tier",
    "main_road",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "price_lakhs"


@st.cache_data
def load_data() -> pd.DataFrame:
    """Load the housing dataset and perform a basic safety check."""
    csv_path = Path(__file__).resolve().parent / "housing.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            "housing.csv was not found. Run 'python generate_data.py' first."
        )
    data = pd.read_csv(csv_path)
    required_columns = set(ALL_FEATURES + [TARGET])
    missing = required_columns.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if data.isna().sum().sum():
        raise ValueError("housing.csv contains missing values.")
    return data


@st.cache_resource
def train_models(data: pd.DataFrame):
    """Split the data and train baseline and primary machine-learning models."""
    X = data[ALL_FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    linear_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LinearRegression()),
        ]
    )
    random_forest_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=16,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    linear_model.fit(X_train, y_train)
    random_forest_model.fit(X_train, y_train)

    predictions = {
        "LinearRegression": linear_model.predict(X_test),
        "RandomForestRegressor": random_forest_model.predict(X_test),
    }

    metrics = {}
    for model_name, y_pred in predictions.items():
        metrics[model_name] = {
            "R2 Score": r2_score(y_test, y_pred),
            "MAE (Lakhs)": mean_absolute_error(y_test, y_pred),
            "RMSE (Lakhs)": math.sqrt(mean_squared_error(y_test, y_pred)),
        }

    return (
        data,
        X_test,
        y_test,
        predictions,
        metrics,
        random_forest_model,
    )


def format_indian_number(value: float) -> str:
    """Format lakhs as a readable Indian currency-style value."""
    return f"{value:,.2f}"


def format_feature_names(pipeline: Pipeline) -> list[str]:
    """Convert preprocessor output names into readable feature labels."""
    preprocessor = pipeline.named_steps["preprocessor"]
    return preprocessor.get_feature_names_out().tolist()


def format_feature_label(feature_name: str) -> str:
    """Make one-hot and numeric feature names easier to read in charts."""
    label = feature_name.replace("numeric__", "").replace("categorical__", "")
    label = label.replace("_", " ")
    return label.title()


try:
    data = load_data()
    (
        data,
        X_test,
        y_test,
        predictions,
        metrics,
        random_forest_model,
    ) = train_models(data)
except (FileNotFoundError, ValueError) as exc:
    st.error(str(exc))
    st.stop()

primary_metrics = metrics["RandomForestRegressor"]

st.title("House Price Prediction System")
st.caption(
    "Estimate Indian residential property prices using a trained machine-learning pipeline."
)

metric_col1, metric_col2, metric_col3 = st.columns(3)
metric_col1.metric("Model R² Score", f"{primary_metrics['R2 Score']:.3f}")
metric_col2.metric("Mean Absolute Error", f"{primary_metrics['MAE (Lakhs)']:.2f} Lakhs")
metric_col3.metric("Training Records", f"{len(data):,}")

tab_predict, tab_performance, tab_explore = st.tabs(
    ["Predict Price", "Model Performance & Charts", "Dataset Explorer"]
)

with tab_predict:
    st.subheader("Enter Property Details")
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            area_sqft = st.slider("Area (sq. ft.)", 500, 4500, 1500, 50)
            bedrooms = st.number_input("Bedrooms", min_value=1, max_value=5, value=3, step=1)
            bathrooms = st.number_input("Bathrooms", min_value=1, max_value=5, value=3, step=1)
            stories = st.slider("Stories", 1, 4, 2)
            parking = st.slider("Parking Spaces", 0, 3, 1)
        with col2:
            age_years = st.slider("Property Age (years)", 0, 25, 5)
            furnishing_status = st.selectbox(
                "Furnishing Status",
                ["Unfurnished", "Semi-Furnished", "Furnished"],
                index=1,
            )
            location_tier = st.selectbox(
                "Location Tier",
                ["Tier 1", "Tier 2", "Tier 3"],
                index=1,
            )
            main_road = st.selectbox("Main Road Access", ["Yes", "No"], index=0)

        submitted = st.form_submit_button("Predict House Price", type="primary")

    if submitted:
        property_data = pd.DataFrame(
            [
                {
                    "area_sqft": area_sqft,
                    "bedrooms": bedrooms,
                    "bathrooms": bathrooms,
                    "stories": stories,
                    "parking": parking,
                    "age_years": age_years,
                    "furnishing_status": furnishing_status,
                    "location_tier": location_tier,
                    "main_road": main_road,
                }
            ]
        )
        predicted_price = float(random_forest_model.predict(property_data)[0])
        predicted_price = max(predicted_price, 0.0)
        mae = primary_metrics["MAE (Lakhs)"]
        low_price = max(predicted_price - mae, 0.0)
        high_price = predicted_price + mae
        price_per_sqft = (predicted_price * 100000) / area_sqft

        price_header, crore_header = st.columns([2, 1])
        with price_header:
            st.success(f"Estimated Price: ₹ {format_indian_number(predicted_price)} Lakhs")
            if predicted_price >= 100:
                crores = predicted_price / 100
                st.caption(f"Approximate value: ₹ {crores:.2f} Crores")
        with crore_header:
            st.info(f"Price per sq. ft.: ₹ {price_per_sqft:,.0f} / sq.ft")

        st.write(
            f"**Estimated Price Range (± MAE):** "
            f"₹ {format_indian_number(low_price)} – ₹ {format_indian_number(high_price)} Lakhs"
        )

        summary = property_data.T.reset_index()
        summary.columns = ["Property Detail", "Entered Value"]
        st.dataframe(summary, hide_index=True)

with tab_performance:
    st.subheader("Model Comparison")
    comparison = pd.DataFrame(metrics).T
    comparison.index.name = "Model"
    comparison = comparison.reset_index()
    st.dataframe(comparison, hide_index=True)

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        fig1, ax1 = plt.subplots(figsize=(7, 5))
        rf_predictions = predictions["RandomForestRegressor"]
        ax1.scatter(y_test, rf_predictions, alpha=0.65, color="#2563eb", edgecolor="none")
        limits = [
            min(float(y_test.min()), float(rf_predictions.min())),
            max(float(y_test.max()), float(rf_predictions.max())),
        ]
        ax1.plot(limits, limits, linestyle="--", color="#ef4444", linewidth=2, label="Ideal")
        ax1.set_title("Actual vs Predicted Prices")
        ax1.set_xlabel("Actual Price (Lakhs)")
        ax1.set_ylabel("Predicted Price (Lakhs)")
        ax1.legend()
        fig1.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    with chart_col2:
        rf_model = random_forest_model.named_steps["model"]
        raw_feature_names = format_feature_names(random_forest_model)
        importances = rf_model.feature_importances_
        importance_table = pd.DataFrame(
            {
                "feature": [format_feature_label(name) for name in raw_feature_names],
                "importance": importances,
            }
        ).sort_values("importance", ascending=False).head(10)

        fig2, ax2 = plt.subplots(figsize=(7, 5))
        sns.barplot(
            data=importance_table.sort_values("importance", ascending=True),
            x="importance",
            y="feature",
            hue="feature",
            legend=False,
            palette="viridis",
            ax=ax2,
        )
        ax2.set_title("Top 10 Feature Importances")
        ax2.set_xlabel("Importance")
        ax2.set_ylabel("")
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    fig3, ax3 = plt.subplots(figsize=(9, 5))
    sns.boxplot(
        data=data,
        x="location_tier",
        y="price_lakhs",
        hue="location_tier",
        legend=False,
        palette="Set2",
        ax=ax3,
    )
    ax3.set_title("Price Distribution by Location Tier")
    ax3.set_xlabel("Location Tier")
    ax3.set_ylabel("Price (Lakhs)")
    fig3.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)

with tab_explore:
    st.subheader("Dataset Explorer")
    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        selected_location = st.selectbox(
            "Filter by Location Tier",
            ["All"] + sorted(data["location_tier"].unique().tolist()),
        )
    with filter_col2:
        selected_furnishing = st.selectbox(
            "Filter by Furnishing Status",
            ["All"] + sorted(data["furnishing_status"].unique().tolist()),
        )

    filtered_data = data.copy()
    if selected_location != "All":
        filtered_data = filtered_data[
            filtered_data["location_tier"] == selected_location
        ]
    if selected_furnishing != "All":
        filtered_data = filtered_data[
            filtered_data["furnishing_status"] == selected_furnishing
        ]

    st.caption(f"Showing {len(filtered_data):,} of {len(data):,} records")
    st.dataframe(filtered_data, hide_index=True)

    st.subheader("Summary Statistics")
    st.dataframe(filtered_data.describe(include="all"))

    csv_bytes = filtered_data.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download CSV",
        data=csv_bytes,
        file_name="filtered_house_prices.csv",
        mime="text/csv",
    )

# House Price Prediction System

A complete Streamlit machine-learning application that predicts Indian residential house prices in lakhs. The project includes synthetic housing data, a reproducible preprocessing and training pipeline, model comparison, visual analytics, and an interactive property explorer.

## Features

- Predict house prices from area, rooms, parking, age, furnishing, location tier, and road access.
- Compare Linear Regression with Random Forest Regression.
- View R², MAE, RMSE, actual-versus-predicted results, feature importance, and location price distributions.
- Filter and download dataset records.
- Show estimated price, price range, and price per square foot.

## Tech Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit

The primary model is `RandomForestRegressor` with 200 trees and a maximum depth of 16. `LinearRegression` is included as a transparent baseline. Numeric features are standardized and categorical features are converted with one-hot encoding inside a Scikit-learn pipeline.

## Local Setup

From the project folder, run:

```bash
pip install -r requirements.txt
python generate_data.py
streamlit run app.py
```

## Project Structure

```text
house-price-prediction/
├── generate_data.py
├── housing.csv
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Dataset Columns

- `area_sqft`: Total property area in square feet
- `bedrooms`: Number of bedrooms
- `bathrooms`: Number of bathrooms
- `stories`: Number of building stories
- `parking`: Number of parking spaces
- `age_years`: Property age in years
- `furnishing_status`: Unfurnished, Semi-Furnished, or Furnished
- `location_tier`: Tier 1, Tier 2, or Tier 3
- `main_road`: Whether the property has main-road access
- `price_lakhs`: Target property price in Indian lakhs

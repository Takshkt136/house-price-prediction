import numpy as np
import pandas as pd
from pathlib import Path


RANDOM_SEED = 42
ROW_COUNT = 800


def generate_housing_data() -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)

    area_sqft = rng.integers(500, 4501, size=ROW_COUNT)

    # Area and bedroom count are linked so that larger homes normally have
    # more bedrooms, while a small random variation keeps the data realistic.
    bedrooms = np.where(area_sqft < 900, rng.integers(1, 3, size=ROW_COUNT),
                 np.where(area_sqft < 1800, rng.integers(2, 4, size=ROW_COUNT),
                 np.where(area_sqft < 3000, rng.integers(3, 5, size=ROW_COUNT),
                                          rng.integers(4, 6, size=ROW_COUNT))))
    bedrooms = np.clip(bedrooms, 1, 5)

    bathroom_offsets = rng.choice([-1, 0, 0, 1], size=ROW_COUNT)
    bathrooms = np.clip(bedrooms + bathroom_offsets, 1, 5)
    stories = rng.integers(1, 5, size=ROW_COUNT)
    parking = rng.integers(0, 4, size=ROW_COUNT)
    age_years = rng.integers(0, 26, size=ROW_COUNT)

    furnishing_status = rng.choice(
        ["Unfurnished", "Semi-Furnished", "Furnished"],
        size=ROW_COUNT,
        p=[0.34, 0.38, 0.28],
    )
    location_tier = rng.choice(
        ["Tier 1", "Tier 2", "Tier 3"],
        size=ROW_COUNT,
        p=[0.35, 0.40, 0.25],
    )
    main_road = rng.choice(["Yes", "No"], size=ROW_COUNT, p=[0.65, 0.35])

    location_multipliers = {"Tier 1": 1.45, "Tier 2": 1.10, "Tier 3": 0.78}
    furnishing_premiums = {"Unfurnished": 0.0, "Semi-Furnished": 12.0, "Furnished": 24.0}
    road_premiums = {"Yes": 9.0, "No": 0.0}

    location_values = np.array([location_multipliers[value] for value in location_tier])
    furnishing_values = np.array([furnishing_premiums[value] for value in furnishing_status])
    road_values = np.array([road_premiums[value] for value in main_road])

    price_lakhs = (
        area_sqft * 0.040 * location_values
        + furnishing_values
        + road_values
        + bedrooms * 2.5
        + bathrooms * 3.0
        + parking * 2.2
        + stories * 1.2
        - age_years * 0.55
        + rng.normal(0.0, 12.0, size=ROW_COUNT)
    )
    price_lakhs = np.clip(price_lakhs, 8.0, None)

    data = pd.DataFrame({
        "area_sqft": area_sqft.astype(int),
        "bedrooms": bedrooms.astype(int),
        "bathrooms": bathrooms.astype(int),
        "stories": stories.astype(int),
        "parking": parking.astype(int),
        "age_years": age_years.astype(int),
        "furnishing_status": furnishing_status,
        "location_tier": location_tier,
        "main_road": main_road,
        "price_lakhs": np.round(price_lakhs, 2),
    })

    return data


def main() -> None:
    project_root = Path(__file__).resolve().parent
    output_path = project_root / "housing.csv"
    data = generate_housing_data()
    data.to_csv(output_path, index=False)

    print(f"Generated: {output_path}")
    print(f"Shape: {data.shape}")
    print("\nSummary statistics:")
    print(data.describe(include="all").to_string())


if __name__ == "__main__":
    main()

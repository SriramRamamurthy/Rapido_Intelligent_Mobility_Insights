import pandas as pd
import numpy as np
from pathlib import Path


def validate_merge(before_rows, after_df, merge_name):
    """
    Validate that a merge has not unexpectedly changed the number of rows.
    """
    after_rows = len(after_df)

    print(f"\n{merge_name}")
    print(f"Rows Before Merge : {before_rows:,}")
    print(f"Rows After Merge  : {after_rows:,}")

    if before_rows == after_rows:
        print("✅ Merge Successful - Row count unchanged")
    else:
        print("❌ WARNING: Row count changed!")

BASE_DIR = Path(__file__).resolve().parent.parent

CLEANED_PATH = BASE_DIR / "data" / "cleaned"
PROCESSED_PATH = BASE_DIR / "data" / "processed"

PROCESSED_PATH.mkdir(parents=True, exist_ok=True)

bookings = pd.read_csv(CLEANED_PATH / "bookings_cleaned.csv")

customers = pd.read_csv(CLEANED_PATH / "customers_cleaned.csv")

drivers = pd.read_csv(CLEANED_PATH / "drivers_cleaned.csv")

location = pd.read_csv(CLEANED_PATH / "location_demand_cleaned.csv")

time_features = pd.read_csv(CLEANED_PATH / "time_features_cleaned.csv")

bookings["Fare_per_KM"] = np.where(
    bookings["ride_distance_km"] > 0,
    bookings["booking_value"] / bookings["ride_distance_km"],
    0
)

bookings["Fare_per_Min"] = np.where(
    bookings["estimated_ride_time_min"] > 0,
    bookings["booking_value"] / bookings["estimated_ride_time_min"],
    0
)


bookings["Rush_Hour_Flag"] = np.where(
    bookings["hour_of_day"].isin([7,8,9,10,17,18,19,20]),
    1,
    0
)

bookings["Long_Distance_Flag"] = np.where(
    bookings["ride_distance_km"] > 15,
    1,
    0
)


bookings["City_Pair"] = (
    bookings["pickup_location"]
    + "_"
    + bookings["drop_location"]
)

customers["Customer_Loyalty_Score"] = np.where(
    customers["total_bookings"] > 0,
    customers["completed_rides"] /
    customers["total_bookings"],
    0
)

drivers["Driver_Reliability_Score"] = (
    drivers["acceptance_rate"]
    *
    drivers["avg_driver_rating"]
) / (
    1 + drivers["delay_rate"]
)

before_rows = len(bookings)

bookings = bookings.merge(
    customers[
        [
            "customer_id",
            "cancellation_rate",
            "avg_customer_rating",
            "Customer_Loyalty_Score",
            "customer_cancel_flag"
        ]
    ],
    on="customer_id",
    how="left",
    validate="many_to_one"
)

validate_merge(before_rows, bookings, "Customer Merge")


before_rows = len(bookings)

bookings = bookings.merge(
    drivers[
        [
            "driver_id",
            "acceptance_rate",
            "delay_rate",
            "avg_driver_rating",
            "Driver_Reliability_Score",
            "driver_delay_flag"
        ]
    ],
    on="driver_id",
    how="left",
    validate="many_to_one"
)

validate_merge(before_rows, bookings, "Driver Merge")

duplicates = location.duplicated(
    subset=[
        "city",
        "pickup_location",
        "hour_of_day",
        "vehicle_type"
    ]
).sum()

print("Duplicate Location Keys:", duplicates)

location = location.drop_duplicates(
    subset=[
        "city",
        "pickup_location",
        "hour_of_day",
        "vehicle_type"
    ]
)


before_rows = len(bookings)

bookings = bookings.merge(
    location[
        [
            "city",
            "pickup_location",
            "hour_of_day",
            "vehicle_type",
            "avg_wait_time_min",
            "avg_surge_multiplier",
            "demand_level"
        ]
    ],
    on=[
        "city",
        "pickup_location",
        "hour_of_day",
        "vehicle_type"
    ],
    how="left",
    validate="many_to_one"
)

validate_merge(before_rows, bookings, "Location Merge")

time_features_unique = (
    time_features[
        [
            "hour_of_day",
            "day_of_week",
            "is_weekend",
            "peak_time_flag",
            "is_holiday",
            "season"
        ]
    ]
    .drop_duplicates(
        subset=[
            "hour_of_day",
            "day_of_week",
            "is_weekend"
        ]
    )
)


print(
    "Duplicate Time Keys:",
    time_features_unique.duplicated(
        subset=[
            "hour_of_day",
            "day_of_week",
            "is_weekend"
        ]
    ).sum()
)

before_rows = len(bookings)

bookings = bookings.merge(
    time_features_unique,
    on=[
        "hour_of_day",
        "day_of_week",
        "is_weekend"
    ],
    how="left",
    validate="many_to_one"
)

validate_merge(before_rows, bookings, "Time Feature Merge")

output_file = PROCESSED_PATH / "bookings_processed.csv"

bookings.to_csv(output_file, index=False)

print("\n" + "=" * 60)
print("FEATURE ENGINEERING COMPLETED")
print("=" * 60)
print(f"Processed dataset saved successfully to:\n{output_file}")
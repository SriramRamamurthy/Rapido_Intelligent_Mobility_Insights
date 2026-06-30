import pandas as pd
from pathlib import Path


# ============================================================
# Project Paths
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA = BASE_DIR / "data" / "raw"
CLEANED_DATA = BASE_DIR / "data" / "cleaned"

CLEANED_DATA.mkdir(exist_ok=True)


# ============================================================
# Load Dataset Function
# ============================================================

def load_data():
    """Load all datasets."""

    bookings = pd.read_csv(RAW_DATA / "bookings.csv")
    customers = pd.read_csv(RAW_DATA / "customers.csv")
    drivers = pd.read_csv(RAW_DATA / "drivers.csv")
    location_demand = pd.read_csv(RAW_DATA / "location_demand.csv")
    time_features = pd.read_csv(RAW_DATA / "time_features.csv")

    return (
        bookings,
        customers,
        drivers,
        location_demand,
        time_features
    )


# ============================================================
# Dataset Summary
# ============================================================

def dataset_summary(df, name):

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print(f"Rows    : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}")

    print("\nData Types")
    print(df.dtypes)

    print("\nMissing Values")
    print(df.isnull().sum())

    print("\nDuplicate Rows")
    print(df.duplicated().sum())


# ============================================================
# Remove Duplicates
# ============================================================

def remove_duplicates(df):

    before = len(df)

    df = df.drop_duplicates()

    after = len(df)

    print(f"Duplicates Removed : {before - after}")

    return df


# ============================================================
# Datetime Conversion
# ============================================================

def convert_datetime(bookings, time_features):

    bookings["booking_date"] = pd.to_datetime(
        bookings["booking_date"]
    )

    bookings["booking_time"] = pd.to_datetime(
        bookings["booking_time"],
        format="%H:%M:%S"
    )

    time_features["datetime"] = pd.to_datetime(
        time_features["datetime"]
    )

    return bookings, time_features


# ============================================================
# Missing Value Handling
# ============================================================

def handle_missing_values(bookings):

    bookings["incomplete_ride_reason"] = bookings[
        "incomplete_ride_reason"
    ].fillna("Not Applicable")

    return bookings


# ============================================================
# Negative Value Check
# ============================================================

def check_negative_values(df, columns):

    print("\nNegative Value Check")

    for column in columns:

        count = (df[column] < 0).sum()

        print(f"{column:<30} {count}")


# ============================================================
# Unique Category Check
# ============================================================

def category_check(bookings):

    print("\nBooking Status")
    print(bookings["booking_status"].unique())

    print("\nVehicle Types")
    print(bookings["vehicle_type"].unique())

    print("\nTraffic Levels")
    print(bookings["traffic_level"].unique())

    print("\nWeather Conditions")
    print(bookings["weather_condition"].unique())


# ============================================================
# Save Cleaned Files
# ============================================================

def save_data(
    bookings,
    customers,
    drivers,
    location_demand,
    time_features
):

    bookings.to_csv(
        CLEANED_DATA / "bookings_cleaned.csv",
        index=False
    )

    customers.to_csv(
        CLEANED_DATA / "customers_cleaned.csv",
        index=False
    )

    drivers.to_csv(
        CLEANED_DATA / "drivers_cleaned.csv",
        index=False
    )

    location_demand.to_csv(
        CLEANED_DATA / "location_demand_cleaned.csv",
        index=False
    )

    time_features.to_csv(
        CLEANED_DATA / "time_features_cleaned.csv",
        index=False
    )


# ============================================================
# Main Function
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 3 : DATA CLEANING & PREPROCESSING")
    print("=" * 70)

    (
        bookings,
        customers,
        drivers,
        location_demand,
        time_features
    ) = load_data()

    # Dataset Summary
    dataset_summary(bookings, "Bookings")
    dataset_summary(customers, "Customers")
    dataset_summary(drivers, "Drivers")
    dataset_summary(location_demand, "Location Demand")
    dataset_summary(time_features, "Time Features")

    # Remove Duplicates
    print("\nRemoving Duplicate Rows...")

    bookings = remove_duplicates(bookings)
    customers = remove_duplicates(customers)
    drivers = remove_duplicates(drivers)
    location_demand = remove_duplicates(location_demand)
    time_features = remove_duplicates(time_features)

    # Datetime Conversion
    bookings, time_features = convert_datetime(
        bookings,
        time_features
    )

    # Missing Values
    bookings = handle_missing_values(bookings)

    print("\nMissing Values After Cleaning")
    print(bookings.isnull().sum())

    # Data Type Verification
    print("\nBookings Data Types")
    print(bookings.dtypes)
    print("\nCustomers Data Types")
    print(customers.dtypes)

    print("\nDrivers Data Types")
    print(drivers.dtypes)

    print("\nLocation Demand Data Types")
    print(location_demand.dtypes)

    print("\nTime Features Data Types")
    print(time_features.dtypes)

    # Negative Value Check
    check_negative_values(
        bookings,
        [
            "ride_distance_km",
            "estimated_ride_time_min",
            "actual_ride_time_min",
            "base_fare",
            "booking_value"
        ]
    )

    check_negative_values(
        customers,
        [
            "customer_age",
            "total_bookings",
            "completed_rides",
            "cancelled_rides"
        ]
    )

    check_negative_values(
        drivers,
        [
            "driver_age",
            "driver_experience_years",
            "accepted_rides"
        ]
    )

    # Category Validation
    category_check(bookings)
    
    print("\n" + "=" * 60)
    print("NUMERICAL SUMMARY")
    print("=" * 60)

    print(bookings[
    [
        "ride_distance_km",
        "booking_value",
        "base_fare"
    ]
    ].describe())

    # Save Cleaned Data
    
    print("\nDataset Shapes After Cleaning")

    print("Bookings :", bookings.shape)
    print("Customers :", customers.shape)
    print("Drivers :", drivers.shape)
    print("Location :", location_demand.shape)
    print("Time :", time_features.shape)
    save_data(
        bookings,
        customers,
        drivers,
        location_demand,
        time_features
    )

    print("\n" + "=" * 70)
    print("DATA CLEANING COMPLETED SUCCESSFULLY")
    print("Cleaned datasets saved in data/cleaned/")
    print("=" * 70)


# ============================================================
# Execute
# ============================================================

if __name__ == "__main__":
    main()
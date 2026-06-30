import pandas as pd

files = [
    "bookings.csv",
    "customers.csv",
    "drivers.csv",
    "location_demand.csv",
    "time_features.csv"
]

for file in files:
    df = pd.read_csv(f"data/raw/{file}")

    print("=" * 60)
    print(file)
    print("=" * 60)
    print(df.columns.tolist())
    print(df.dtypes)
    print()
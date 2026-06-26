import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

files = [
    "bookings.csv",
    "customers.csv",
    "drivers.csv",
    "location_demand.csv",
    "time_features.csv",
]

for file in files:
    df = pd.read_csv(DATA_DIR / file)

    print(f"\n{'=' * 50}")
    print(f"{file}")
    print(f"{'=' * 50}")
    print(df.head())
    print("\nShape:", df.shape)
    print(df.info())
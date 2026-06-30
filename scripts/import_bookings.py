import pandas as pd
from sqlalchemy import create_engine

# Update these values
USERNAME = "root"
PASSWORD = "root123"
HOST = "localhost"
DATABASE = "rapido_db"

engine = create_engine(
    f"mysql+pymysql://{USERNAME}:{PASSWORD}@{HOST}/{DATABASE}"
)

# Read CSV
bookings = pd.read_csv("../data/raw/bookings.csv")

# Convert date
bookings["booking_date"] = pd.to_datetime(bookings["booking_date"]).dt.date

# Convert time
bookings["booking_time"] = pd.to_datetime(
    bookings["booking_time"],
    format="%H:%M:%S"
).dt.time

# Convert NaN to None so MySQL inserts NULL
bookings = bookings.where(pd.notnull(bookings), None)

# Insert into existing table
bookings.to_sql(
    "bookings",
    con=engine,
    if_exists="append",
    index=False,
    chunksize=5000
)

print("Bookings imported successfully!")
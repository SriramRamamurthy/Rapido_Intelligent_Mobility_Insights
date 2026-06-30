import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split

from sklearn.compose import ColumnTransformer

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import OneHotEncoder

from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)

import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV

import joblib

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed"

MODEL_PATH = BASE_DIR / "models" / "ride_outcome"

MODEL_PATH.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = BASE_DIR / "outputs" / "models"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH / "bookings_processed.csv")

print(df.shape)

features = [

    "city",

    "pickup_location",

    "drop_location",

    "vehicle_type",

    "ride_distance_km",

    "estimated_ride_time_min",

    "traffic_level",

    "weather_condition",

    "base_fare",

    "surge_multiplier",

    "Fare_per_KM",

    "Fare_per_Min",

    "Rush_Hour_Flag",

    "Long_Distance_Flag",

    "cancellation_rate",

    "avg_customer_rating",

    "Customer_Loyalty_Score",

    "acceptance_rate",

    "delay_rate",

    "avg_driver_rating",

    "Driver_Reliability_Score",

    "avg_wait_time_min",

    "avg_surge_multiplier",

    "peak_time_flag",

    "season"

]

target = "booking_status"

X = df[features]

y = df[target]

numeric_features = X.select_dtypes(
    include=["int64","float64"]
).columns

categorical_features = X.select_dtypes(
    include=["object"]
).columns

numeric_transformer = Pipeline(

    steps=[

        ("imputer",SimpleImputer(strategy="median"))

    ]

)

categorical_transformer = Pipeline(

    steps=[

        ("imputer",SimpleImputer(strategy="most_frequent")),

        ("encoder",OneHotEncoder(handle_unknown="ignore"))

    ]

)

preprocessor = ColumnTransformer(

    transformers=[

        ("num",numeric_transformer,numeric_features),

        ("cat",categorical_transformer,categorical_features)

    ]

)

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

model = RandomForestClassifier(

    n_estimators=200,

    max_depth=15,

    random_state=42,

    n_jobs=-1

)

clf = Pipeline(

    steps=[

        ("preprocessor",preprocessor),

        ("model",model)

    ]

)

print("Training...")

clf.fit(X_train,y_train)

print("Training Complete!")

y_pred = clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted"
)

print("=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"Accuracy : {accuracy:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\nClassification Report")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

disp = ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    cmap="Blues"
)

plt.title("Ride Outcome Confusion Matrix")

plt.savefig(
    OUTPUT_PATH / "ride_outcome_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

feature_names = clf.named_steps[
    "preprocessor"
].get_feature_names_out()

importance = clf.named_steps[
    "model"
].feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 20 Important Features")
print(importance_df.head(20))

importance_df.to_csv(
    OUTPUT_PATH / "ride_outcome_feature_importance.csv",
    index=False
)

top20 = importance_df.head(20)

plt.figure(figsize=(10,8))

plt.barh(
    top20["Feature"],
    top20["Importance"]
)

plt.gca().invert_yaxis()

plt.title("Top 20 Feature Importance")

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "ride_outcome_feature_importance.png",
    dpi=300
)

plt.show()

predictions = X_test.copy()

predictions["Actual"] = y_test.values

predictions["Predicted"] = y_pred

predictions.to_csv(
    OUTPUT_PATH / "ride_outcome_predictions.csv",
    index=False
)

print("\nPredictions saved successfully!")

joblib.dump(
    clf,
    MODEL_PATH / "ride_outcome_model.pkl"
)

print("\nModel saved successfully!")

import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import os

# 1. Load training data
train = pd.read_csv("data/train-test.csv")

# 2. Load validation data
validation = pd.read_csv("data/validation.csv")

# 3. Prepare features
def prepare_data(df):
    df = df.copy()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["dayofweek"] = df["date"].dt.dayofweek
    df["dayofyear"] = df["date"].dt.dayofyear

    df["route"] = df["pickup"].astype(str) + "_" + df["delivery"].astype(str)

    df["weight"] = df["weight"].fillna(df["weight"].median())

    if "market_index" in df.columns:
     df["market_index"] = df["market_index"].fillna(
        df["market_index"].median()
    )
    return df

train = prepare_data(train)
validation = prepare_data(validation)

# 4. Select features
features = [
    "pickup", "delivery", "equipment", "route",
    "distance", "weight",
    "month", "day", "dayofweek", "dayofyear"
]

categorical_features = ["pickup", "delivery", "equipment", "route"]

X = train[features]
y = train["posted_rate"]

X_validation = validation[features]

# 5. Split training data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Train model
model = CatBoostRegressor(
    iterations=1000,
    depth=8,
    learning_rate=0.05,
    loss_function="RMSE",
    verbose=100,
    random_seed=42
)

model.fit(
    X_train,
    y_train,
    cat_features=categorical_features,
    eval_set=(X_test, y_test),
    early_stopping_rounds=100
)

# 7. Evaluate model
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("Model Evaluation")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

# 8. Save trained model
os.makedirs("models", exist_ok=True)
model.save_model("models/freight_rate_model.cbm")

# 9. Predict validation rates
validation_predictions = model.predict(X_validation)
validation_predictions = np.maximum(validation_predictions, 0)

# 10. Create submission file
output = pd.DataFrame({
    "load_id": validation["load_id"],
    "predicted_rate": validation_predictions
})

output.to_csv("validation_predictions.csv", index=False)

print("Validation predictions saved successfully!")
print(output.head())
# 11. Generate December predictions

december = pd.read_csv("data/december-chart-inputs.csv")
december = prepare_data(december)

december_predictions = model.predict(december[features])
december_predictions = np.maximum(december_predictions, 0)

december["predicted_rate"] = december_predictions

december = december[
    ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
]

december.to_csv("december_predictions.csv", index=False)

print("December predictions saved successfully!")
print(december.head())
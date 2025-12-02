# train_model.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
import pickle

# 1. Load dataset
df = pd.read_csv(
    r"C:\Users\nihar\OneDrive\Documents\mlintership\students-performance.csv"
)

print("Columns in dataset:")
print(df.columns)

# 2. Select features
# We use: studytime, absences, G2 → predict G3
df_model = df[["studytime", "absences", "G2", "G3"]].copy()

# Convert absences to attendance %
max_abs = df_model["absences"].max() or 1
df_model["Attendance"] = 100 * (1 - df_model["absences"] / max_abs)

df_model.rename(
    columns={
        "studytime": "Hours_Studied",
        "G2": "Previous_Score",
        "G3": "Final_Score",
    },
    inplace=True,
)

df_model = df_model[["Hours_Studied", "Attendance", "Previous_Score", "Final_Score"]]

print("\nSample processed rows:")
print(df_model.head())

# 3. Features & target
X = df_model[["Hours_Studied", "Attendance", "Previous_Score"]]
y = df_model["Final_Score"]

# 4. Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42
)

# 6. Define models
models = {
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(
        n_estimators=200, random_state=42
    ),
    "GradientBoosting": GradientBoostingRegressor(
        random_state=42
    ),
}

results = []

best_name = None
best_model = None
best_r2 = -999

# 7. Train & evaluate each model
for name, m in models.items():
    m.fit(X_train, y_train)
    y_pred = m.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    results.append((name, r2, mae))
    print(f"\nModel: {name}")
    print(f"  R²  : {r2:.4f}")
    print(f"  MAE : {mae:.4f}")

    if r2 > best_r2:
        best_r2 = r2
        best_model = m
        best_name = name

# 8. Show comparison summary
print("\n==== Model Comparison ====")
for name, r2, mae in results:
    print(f"{name:17s}  R² = {r2:.4f}   MAE = {mae:.4f}")

print(f"\nBest model selected: {best_name} (R² = {best_r2:.4f})")

# 9. Save best model + scaler
with open("model.pkl", "wb") as f:
    pickle.dump(best_model, f)
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("\nBest model & scaler saved successfully!")

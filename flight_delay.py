import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# 1. Load dataset
df = pd.read_csv("B:/Project/AIML/flight_delay_realistic.csv")

# 2. Define features and target
X = df.drop(['Flight_No', 'Delay'], axis=1)  # drop Flight_No as ID
y = df['Delay']

# 3. Identify categorical and numerical columns
categorical_cols = ['Airline', 'Departure_Airport', 'Arrival_Airport',
                    'Weather_Condition', 'Departure_Traffic', 'Arrival_Traffic']
numerical_cols = [col for col in X.columns if col not in categorical_cols]

# 4. Preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ])

# 5. Create full pipeline with Random Forest
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))
])

# 6. Split train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 7. Train model
model_pipeline.fit(X_train, y_train)

# 8. Predict
y_pred = model_pipeline.predict(X_test)

# 9. Evaluate
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("Model Performance on Realistic Dataset:")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R² Score: {r2:.2f}")

# 10. Save model
os.makedirs("models", exist_ok=True)
joblib.dump(model_pipeline, "models/delay_model_realistic.pkl")
print("Model saved to models/delay_model_realistic.pkl")

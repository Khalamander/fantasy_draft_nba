import pandas as pd
import os
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# --- 1. Load Training Data ---
processed_data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')
training_data_path = os.path.join(processed_data_path, 'training_dataset.csv')

df = pd.read_csv(training_data_path)

print(f"Loaded training_dataset.csv with shape: {df.shape}")

# --- 2. Feature Engineering & Selection ---

# Define target and features
target = 'target_fppg'

# Use all lagged columns as features, plus age and experience
features = [col for col in df.columns if '_lag_1' in col] + ['age', 'experience']

# --- THIS IS THE FIX: Remove the proxy feature ---
proxy_feature = 'fantasy_points_per_game_lag_1'
if proxy_feature in features:
    print(f"Removing proxy feature: {proxy_feature}")
    features.remove(proxy_feature)

# One-hot encode the 'pos' column
df = pd.get_dummies(df, columns=['pos'], prefix='pos')

# Add the one-hot encoded position columns to the features list
pos_features = [col for col in df.columns if 'pos_' in col]
features.extend(pos_features)

X = df[features]
y = df[target]

# --- 3. Temporal Train-Test Split ---

# Perform a 70/30 temporal split for more robust backtesting
training_cutoff_season = 2020

print(f"Training on seasons up to {training_cutoff_season}.")
print(f"Testing on seasons after {training_cutoff_season} and before 2025.")

# Split data based on the season
train_indices = df[df['season'] <= training_cutoff_season].index
test_indices = df[(df['season'] > training_cutoff_season) & (df['season'] < 2025)].index

X_train, X_test = X.loc[train_indices], X.loc[test_indices]
y_train, y_test = y.loc[train_indices], y.loc[test_indices]

print(f"Training set shape: {X_train.shape}")
print(f"Test set shape: {X_test.shape}")

# --- 4. Model Training ---

print("\nTraining XGBoost model...")

# Initialize and train the XGBoost Regressor
xgb_model = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=200, # Fixed number of estimators
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)

xgb_model.fit(X_train, y_train, verbose=False)

print("Model training complete.")

# --- 5. Model Evaluation ---

print("\nEvaluating model performance...")

# Make predictions on the test set
predictions = xgb_model.predict(X_test)

# Calculate metrics
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"R-squared (R2): {r2:.4f}")

# --- 6. Feature Importance ---

print("\nTop 20 Most Important Features:")

feature_importances = pd.DataFrame({
    'feature': features,
    'importance': xgb_model.feature_importances_
}).sort_values('importance', ascending=False)

print(feature_importances.head(20))

# --- 7. Save Model ---

models_path = os.path.join(os.path.dirname(__file__), '..', 'models')
if not os.path.exists(models_path):
    os.makedirs(models_path)

model_output_path = os.path.join(models_path, 'xgb_model_v1.joblib')
joblib.dump(xgb_model, model_output_path)

print(f"\nModel saved to: {model_output_path}")

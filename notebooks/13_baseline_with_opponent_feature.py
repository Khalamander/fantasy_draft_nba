
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

# Load the NEW dataset with the opponent feature
print("Loading the dataset with opponent-specific features...")
data_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/processed/model_training_data_vs_opponent.csv'
try:
    df = pd.read_csv(data_path)
except Exception as e:
    print(f"Error loading data: {e}")
    exit()

print("Dataset loaded successfully.")

# --- 1. Data Preparation & Time-Based Splitting ---
print("Preparing data and splitting by season...")

# Define the target variable and columns to drop
TARGET = 'fantasy_points_target'
features_to_drop = [
    # Identifiers and date/target
    'game_id', 'player_id', 'game_date', 'season', 'opponent_id', TARGET,
    # Leaky features from the game being predicted
    'MIN', 'PTS', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'FG3M', 'DD', 'TD',
    'fieldGoalsMade', 'fieldGoalsAttempted', 'threePointersMade', 'threePointersAttempted',
    'freeThrowsMade', 'freeThrowsAttempted', 'reboundsOffensive', 'reboundsDefensive',
    'fg_efficiency', 'fg3_efficiency', 'ft_efficiency', 'reb_interaction'
]

# Create training and testing sets based on the season
train_df = df[df['season'] < 2023].copy()
test_df = df[df['season'] >= 2023].copy()

print(f"Training data: {train_df.shape[0]} rows (seasons before 2023)")
print(f"Testing data: {test_df.shape[0]} rows (seasons 2023 and after)")

# Create feature and target sets
y_train = train_df[TARGET]
X_train = train_df.drop(columns=features_to_drop)

y_test = test_df[TARGET]
X_test = test_df.drop(columns=features_to_drop)

# Ensure all feature columns are numeric and handle NaNs
X_train = X_train.apply(pd.to_numeric, errors='coerce')
X_test = X_test.apply(pd.to_numeric, errors='coerce')

if X_train.isnull().sum().sum() > 0:
    train_median = X_train.median()
    X_train.fillna(train_median, inplace=True)
    X_test.fillna(train_median, inplace=True)

print(f"Data split complete.")

# --- 2. Train XGBoost Model ---
print("\nTraining the XGBoost model on the new dataset...")

# Initialize the XGBoost Regressor
xgb_model = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    eval_metric='rmse'
)

# Train the model (removing early stopping due to version issues)
xgb_model.fit(X_train, y_train)

print("XGBoost model training complete.")

# --- 3. Evaluate the Model ---
print("\nEvaluating the model with the new feature...")

preds = xgb_model.predict(X_test)

mse = mean_squared_error(y_test, preds)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)

print("\n--- XGBoost Performance with Opponent Feature ---")
print(f"  - Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"  - Mean Absolute Error (MAE): {mae:.4f}")
print(f"  - R-squared (R²): {r2:.4f}")

print("\n--- For Comparison: Previous Best Baseline ---")
print("  - RMSE: 7.2948")
print("  - R²:   0.5512")



import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import numpy as np

# Load the cleaned data
print("Loading the cleaned dataset...")
data_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/processed/model_training_data_cleaned.csv'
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
    'game_id', 'player_id', 'game_date', 'season', TARGET,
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
# This should be done after splitting to avoid data leakage from the test set's median
X_train = X_train.apply(pd.to_numeric, errors='coerce')
X_test = X_test.apply(pd.to_numeric, errors='coerce')

if X_train.isnull().sum().sum() > 0:
    print("Filling NaN values in training features with column median...")
    train_median = X_train.median()
    X_train.fillna(train_median, inplace=True)
    # Use training median to fill test set NaNs to prevent data leakage
    X_test.fillna(train_median, inplace=True)

print(f"Data split complete.")

# --- 3. Train XGBoost Base Model ---
print("\nTraining the XGBoost base model...")

# Initialize the XGBoost Regressor
# Using some common baseline parameters
xgb_base = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=1000,  # A higher number of trees
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1, # Use all available CPU cores
    eval_metric='rmse' # Moved eval_metric here
)

# Train the model for the full number of estimators
# NOTE: Early stopping is disabled due to library version incompatibility.
xgb_base.fit(X_train, y_train)


print("XGBoost model training complete.")

# --- 4. Evaluate the Model ---
print("\nEvaluating the model...")

# Make predictions on the test set
preds = xgb_base.predict(X_test)

# Import additional regression metrics
from sklearn.metrics import mean_absolute_error, r2_score

# Calculate evaluation metrics
mse = mean_squared_error(y_test, preds)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)

print(f"Baseline XGBoost Model Performance:")
print(f"  - Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"  - Mean Absolute Error (MAE): {mae:.4f}")
print(f"  - R-squared (R²): {r2:.4f}")

print("\nStep 1 (Baseline Model) is complete.")


import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

# Load the cleaned data
print("Loading the cleaned dataset...")
data_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/processed/model_training_data_cleaned.csv'
df = pd.read_csv(data_path)

# --- 1. Data Preparation & Time-Based Splitting ---
print("Preparing data and splitting by season...")
TARGET = 'fantasy_points_target'
features_to_drop = [
    'game_id', 'player_id', 'game_date', 'season', 'opponent_id', TARGET,
    'MIN', 'PTS', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'FG3M', 'DD', 'TD',
    'fieldGoalsMade', 'fieldGoalsAttempted', 'threePointersMade', 'threePointersAttempted',
    'freeThrowsMade', 'freeThrowsAttempted', 'reboundsOffensive', 'reboundsDefensive',
    'fg_efficiency', 'fg3_efficiency', 'ft_efficiency', 'reb_interaction'
]

train_df = df[df['season'] < 2023].copy()
test_df = df[df['season'] >= 2023].copy()

print(f"Training data: {train_df.shape[0]} rows (seasons before 2023)")
print(f"Testing data: {test_df.shape[0]} rows (seasons 2023 and after)")

y_train = train_df[TARGET]
X_train = train_df.drop(columns=features_to_drop)

y_test = test_df[TARGET]
X_test = test_df.drop(columns=features_to_drop)

X_train = X_train.apply(pd.to_numeric, errors='coerce')
X_test = X_test.apply(pd.to_numeric, errors='coerce')

train_median = X_train.median()
X_train.fillna(train_median, inplace=True)
X_test.fillna(train_median, inplace=True)

print("Data preparation complete.")

# --- 2. Train LightGBM Model ---
print("\nTraining the LightGBM model...")

# Initialize the LightGBM Regressor
lgbm_base = lgb.LGBMRegressor(
    objective='regression_l1', # MAE
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=31,
    max_depth=-1,
    random_state=42,
    n_jobs=-1,
    colsample_bytree=0.8,
    subsample=0.8
)

# Train the model with early stopping
lgbm_base.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    eval_metric='rmse',
    callbacks=[lgb.early_stopping(50, verbose=False)]
)

print("LightGBM model training complete.")

# --- 3. Evaluate the Model ---
print("\nEvaluating the model...")
preds = lgbm_base.predict(X_test)

mse = mean_squared_error(y_test, preds)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)

print(f"Baseline LightGBM Model Performance:")
print(f"  - Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"  - Mean Absolute Error (MAE): {mae:.4f}")
print(f"  - R-squared (R²): {r2:.4f}")

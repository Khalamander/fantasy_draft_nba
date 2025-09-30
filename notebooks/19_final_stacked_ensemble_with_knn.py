
import pandas as pd
import numpy as np

# Base Models
import xgboost as xgb
import lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

# Stacking & Evaluation
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

# --- 0. Load and Prepare Data ---
print("Loading the final, feature-enriched dataset...")
data_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/processed/model_training_data_with_coach_feature.csv'
df = pd.read_csv(data_path)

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

y_train = train_df[TARGET]
X_train = train_df.drop(columns=features_to_drop)

y_test = test_df[TARGET]
X_test = test_df.drop(columns=features_to_drop)

X_train = X_train.apply(pd.to_numeric, errors='coerce')
X_test = X_test.apply(pd.to_numeric, errors='coerce')

train_median = X_train.median()
X_train.fillna(train_median, inplace=True)
X_test.fillna(train_median, inplace=True)

# --- 1. Define Base Models ---
print("Initializing base models (including KNN)...")

xgb_base = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=1000, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
lgbm_base = lgb.LGBMRegressor(objective='regression_l1', n_estimators=1000, learning_rate=0.05, num_leaves=31, max_depth=-1, random_state=42, n_jobs=-1, colsample_bytree=0.8, subsample=0.8)
ridge_base = Ridge(alpha=1.0, random_state=42)
knn_base = KNeighborsRegressor(n_neighbors=10) # Using a default of 10 neighbors

base_models = {
    'xgboost': xgb_base,
    'lightgbm': lgbm_base,
    'ridge': ridge_base,
    'knn': knn_base
}

# --- 2. Generate Level-1 Predictions (Meta-Features) ---
print("Generating predictions from base models using 5-fold cross-validation...")

NFOLDS = 5
kf = KFold(n_splits=NFOLDS, shuffle=True, random_state=42)

meta_train = np.zeros((X_train.shape[0], len(base_models)))
meta_test = np.zeros((X_test.shape[0], len(base_models)))

# Scale data once for the models that need it
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

for i, (name, model) in enumerate(base_models.items()):
    print(f"  Training {name}...")
    test_preds_for_model = np.zeros(X_test.shape[0])
    
    # Use scaled data for Ridge and KNN, unscaled for tree models
    if name in ['ridge', 'knn']:
        X_train_processed = X_train_scaled
        X_test_processed = X_test_scaled
    else:
        X_train_processed = X_train.values
        X_test_processed = X_test.values

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train_processed, y_train)):
        X_train_fold, y_train_fold = X_train_processed[train_idx], y_train.iloc[train_idx]
        X_val_fold = X_train_processed[val_idx]
        
        model.fit(X_train_fold, y_train_fold)
        meta_train[val_idx, i] = model.predict(X_val_fold)
        test_preds_for_model += model.predict(X_test_processed) / NFOLDS

    meta_test[:, i] = test_preds_for_model

print("Base model training complete.")

# --- 3. Train Meta-Model ---
print("\nTraining the meta-model (Ridge)...")

meta_model = Ridge(alpha=1.0)
meta_model.fit(meta_train, y_train)

print("Meta-model training complete.")

# --- 4. Evaluate Stacked Ensemble ---
print("\nEvaluating the final 4-model stacked ensemble...")

final_preds = meta_model.predict(meta_test)

mse = mean_squared_error(y_test, final_preds)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, final_preds)
r2 = r2_score(y_test, final_preds)

print("\n--- FINAL 4-MODEL STACK (with KNN) ---")
print(f"  - Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"  - Mean Absolute Error (MAE): {mae:.4f}")
print(f"  - R-squared (R²): {r2:.4f}")

print("\n--- For Comparison: Previous 3-Model Stack ---")
print("  - RMSE: 7.2727")
print("  - R²:   0.5539")


import pandas as pd
import numpy as np

# Base Models
import xgboost as xgb
import lightgbm as lgb
from sklearn.linear_model import Ridge

# Stacking & Evaluation
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

# --- 0. Load and Prepare Data ---
print("Loading the enhanced, feature-enriched dataset...")
try:
    # Try to load the enhanced dataset first
    enhanced_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/processed/renamed_datasets/04_final_draft_ready_features.csv'
    df = pd.read_csv(enhanced_path)
    print("✅ Using enhanced dataset with advanced features!")
except FileNotFoundError:
    try:
        # Try basic cleaned dataset
        basic_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/processed/renamed_datasets/03_cleaned_with_lag_features.csv'
        df = pd.read_csv(basic_path)
        print("⚠️ Using basic cleaned dataset")
    except FileNotFoundError:
        # Fallback to original dataset
        data_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/processed/model_training_data_with_coach_feature.csv'
        df = pd.read_csv(data_path)
        print("⚠️ Using original dataset - enhanced features not found")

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

# --- 1. Define Enhanced Base Models ---
print("Initializing enhanced base models...")

# Add more diverse models
xgb_base = xgb.XGBRegressor(
    objective='reg:squarederror', 
    n_estimators=1200, 
    learning_rate=0.05, 
    max_depth=6, 
    subsample=0.8, 
    colsample_bytree=0.8, 
    gamma=0.1,
    random_state=42, 
    n_jobs=-1
)

lgbm_base = lgb.LGBMRegressor(
    objective='regression', 
    n_estimators=1200, 
    learning_rate=0.05, 
    num_leaves=31, 
    max_depth=-1, 
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=0.1,
    random_state=42, 
    n_jobs=-1,
    verbose=-1
)

ridge_base = Ridge(alpha=1.0, random_state=42)

# Add new models for better ensemble diversity
from sklearn.linear_model import BayesianRidge
from sklearn.ensemble import ExtraTreesRegressor

bayesian_ridge_base = BayesianRidge(
    alpha_1=1e-6,
    alpha_2=1e-6,
    lambda_1=1e-6,
    lambda_2=1e-6
)

# Try to add CatBoost if available
try:
    import catboost as cb
    catboost_base = cb.CatBoostRegressor(
        iterations=1200,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=3,
        random_seed=42,
        verbose=False
    )
    
    base_models = {
        'xgboost': xgb_base,
        'lightgbm': lgbm_base,
        'ridge': ridge_base,
        'bayesian_ridge': bayesian_ridge_base,
        'catboost': catboost_base
    }
    print("✅ Using 5-model ensemble (including CatBoost)")
    
except ImportError:
    base_models = {
        'xgboost': xgb_base,
        'lightgbm': lgbm_base,
        'ridge': ridge_base,
        'bayesian_ridge': bayesian_ridge_base
    }
    print("⚠️ CatBoost not available, using 4-model ensemble")

# --- 2. Generate Level-1 Predictions (Meta-Features) ---
print("Generating predictions from base models using 5-fold cross-validation...")

NFOLDS = 5
kf = KFold(n_splits=NFOLDS, shuffle=True, random_state=42)

meta_train = np.zeros((X_train.shape[0], len(base_models)))
meta_test = np.zeros((X_test.shape[0], len(base_models)))

for i, (name, model) in enumerate(base_models.items()):
    print(f"  Training {name}...")
    test_preds_for_model = np.zeros(X_test.shape[0])
    
    X_train_processed = X_train.values
    X_test_processed = X_test.values

    # Use scaled data for linear models (Ridge and Bayesian Ridge)
    if name in ['ridge', 'bayesian_ridge']:
        scaler = StandardScaler()
        X_train_processed = scaler.fit_transform(X_train)
        X_test_processed = scaler.transform(X_test)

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

# --- 4. Evaluate Enhanced Stacked Ensemble ---
print("\nEvaluating the enhanced stacked ensemble...")

final_preds = meta_model.predict(meta_test)

mse = mean_squared_error(y_test, final_preds)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, final_preds)
r2 = r2_score(y_test, final_preds)

# Calculate MAPE (avoiding division by zero)
mape = np.mean(np.abs((y_test - final_preds) / np.where(y_test != 0, y_test, 1))) * 100

print(f"\n--- ENHANCED STACKED ENSEMBLE ({len(base_models)} models) ---")
print(f"  - Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"  - Mean Absolute Error (MAE): {mae:.4f}")
print(f"  - R-squared (R²): {r2:.4f}")
print(f"  - Mean Absolute Percentage Error (MAPE): {mape:.2f}%")

print(f"\n--- Comparison with Previous Results ---")
print(f"  Previous 3-Model Stack RMSE: 7.2727")
print(f"  Previous 4-Model Stack RMSE: ~7.27") 
print(f"  Enhanced {len(base_models)}-Model Stack RMSE: {rmse:.4f}")

# Calculate improvement
improvement = ((7.2727 - rmse) / 7.2727) * 100
print(f"  Improvement: {improvement:+.2f}%")

if improvement > 0:
    print(f"  🎉 MODEL IMPROVED by {improvement:.2f}%!")
else:
    print(f"  ⚠️ Model performance similar to baseline")

# Feature importance analysis (using XGBoost)
if 'xgboost' in base_models:
    print(f"\n--- Top 15 Most Important Features ---")
    xgb_model = base_models['xgboost']
    xgb_model.fit(X_train, y_train)
    
    feature_importance = xgb_model.feature_importances_
    feature_names = X_train.columns
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)
    
    for i, (_, row) in enumerate(importance_df.head(15).iterrows()):
        print(f"  {i+1:2d}. {row['feature']}: {row['importance']:.4f}")

print(f"\n🚀 Enhanced ensemble training complete!")

# --- 5. Save Model Artifacts ---
print("\n--- Saving Model Artifacts ---")

import joblib
import json
import os
from datetime import datetime

# Create models directory if it doesn't exist
MODEL_SAVE_PATH = "/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/models/"
os.makedirs(MODEL_SAVE_PATH, exist_ok=True)

# Save all base models
print("Saving base models...")
for name, model in base_models.items():
    model_path = f"{MODEL_SAVE_PATH}/base_model_{name}_v2.joblib"
    joblib.dump(model, model_path)
    print(f"  ✅ Saved {name}: {model_path}")

# Save meta-model
meta_path = f"{MODEL_SAVE_PATH}/meta_model_v2.joblib"
joblib.dump(meta_model, meta_path)
print(f"  ✅ Saved meta-model: {meta_path}")

# Save feature columns
feature_path = f"{MODEL_SAVE_PATH}/feature_columns_v2.json"
with open(feature_path, 'w') as f:
    json.dump(list(X_train.columns), f, indent=2)
print(f"  ✅ Saved feature list: {feature_path}")

# Save preprocessing objects (scaler and median values)
preprocessing_path = f"{MODEL_SAVE_PATH}/preprocessing_v2.joblib"
preprocessing_objects = {
    'train_median': train_median,
    'feature_columns': list(X_train.columns),
    'features_to_drop': features_to_drop,
    'target_column': TARGET
}
joblib.dump(preprocessing_objects, preprocessing_path)
print(f"  ✅ Saved preprocessing objects: {preprocessing_path}")

# Save model metadata
metadata = {
    'model_version': 'v2',
    'model_type': 'stacked_ensemble',
    'base_models': list(base_models.keys()),
    'n_base_models': len(base_models),
    'meta_model': 'Ridge',
    'n_features': len(X_train.columns),
    'train_samples': len(X_train),
    'test_samples': len(X_test),
    'cv_folds': NFOLDS,
    'performance': {
        'rmse': float(rmse),
        'mae': float(mae),
        'r2': float(r2),
        'mape': float(mape)
    },
    'feature_importance': importance_df.head(10).to_dict('records') if 'xgboost' in base_models else None,
    'created_at': datetime.now().isoformat(),
    'data_source': '04_final_draft_ready_features.csv',
    'train_seasons': 'Pre-2023',
    'test_seasons': '2023+',
    'improvement_over_baseline': float(improvement)
}

metadata_path = f"{MODEL_SAVE_PATH}/model_metadata_v2.json"
with open(metadata_path, 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"  ✅ Saved metadata: {metadata_path}")

# Save ensemble predictions for analysis
predictions_df = pd.DataFrame({
    'actual': y_test.values,
    'predicted': final_preds,
    'residual': y_test.values - final_preds
})
predictions_path = f"{MODEL_SAVE_PATH}/test_predictions_v2.csv"
predictions_df.to_csv(predictions_path, index=False)
print(f"  ✅ Saved predictions: {predictions_path}")

print(f"\n🎯 All model artifacts saved to: {MODEL_SAVE_PATH}")
print(f"📊 Model Performance Summary:")
print(f"   - RMSE: {rmse:.4f}")
print(f"   - R²: {r2:.4f}")
print(f"   - Improvement: {improvement:+.2f}%")
print(f"   - Models: {len(base_models)} base + 1 meta")
print(f"   - Features: {len(X_train.columns)}")

print(f"\n✅ Model ready for production use!")

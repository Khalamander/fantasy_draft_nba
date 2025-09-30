
import pandas as pd
import os
import xgboost as xgb
import joblib
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# --- Configuration ---
BASE_DIR = "/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model"
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data/processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# --- Main Functions ---

def load_training_data(file_path):
    """Loads the prepared model training data."""
    print(f"Loading training data from {file_path}...")
    df = pd.read_csv(file_path)
    
    # Clean out rows with player_id 0
    initial_rows = len(df)
    df = df[df['player_id'] != 0].copy()
    print(f"Removed {initial_rows - len(df)} non-player rows.")
    
    return df

def train_model(df):
    """Trains an XGBoost model on the granular game-by-game data."""
    print("\n--- Model Training ---" )
    
    # Define features (X) and target (y)
    features = [col for col in df.columns if '_lag' in col or '_roll_avg' in col or col == 'days_rest']
    target = 'fantasy_points_target'
    
    print(f"Using {len(features)} features.")

    # Temporal Split: Use the last season for testing
    test_season = df['season'].max()
    train_df = df[df['season'] < test_season]
    test_df = df[df['season'] == test_season]
    
    X_train = train_df[features]
    y_train = train_df[target]
    X_test = test_df[features]
    y_test = test_df[target]
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")
    print(f"Training on seasons before {int(test_season)}, testing on {int(test_season)}.")

    # Initialize and train the XGBoost Regressor
    print("\nTraining XGBoost model...")
    model = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=1000,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.7,
        colsample_bytree=0.7,
        random_state=42,
        n_jobs=-1,
        early_stopping_rounds=50
    )
    
    model.fit(X_train, y_train, 
              eval_set=[(X_test, y_test)], 
              verbose=False)
    
    print("Model training complete.")
    
    # Evaluate the model
    print("\n--- Model Evaluation ---")
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    
    print(f"Mean Absolute Error (MAE) on test set: {mae:.4f}")
    print(f"R-squared (RÂ²) on test set: {r2:.4f}")
    
    # Feature Importance
    print("\n--- Feature Importance ---")
    feature_importances = pd.DataFrame({
        'feature': features,
        'importance': model.feature_importances_
    }).sort_values(by='importance', ascending=False)
    
    print(feature_importances.head(20))

    # Save the model
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, "xgb_model_granular_v1.joblib")
    print(f"\nSaving model to {model_path}...")
    joblib.dump(model, model_path)
    print("Model saved successfully.")

def main():
    """Main function to run the model training pipeline."""
    print("Starting model training process...")
    
    training_data_path = os.path.join(PROCESSED_DATA_DIR, "model_training_data_granular.csv")
    df = load_training_data(training_data_path)
    
    if df is not None and not df.empty:
        train_model(df)

    print("\nModel training process complete!")

if __name__ == "__main__":
    main()

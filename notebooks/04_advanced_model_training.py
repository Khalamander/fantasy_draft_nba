
import pandas as pd
import os
import xgboost as xgb
import joblib
from sklearn.metrics import mean_absolute_error, r2_score

# --- Configuration ---
BASE_DIR = "/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model"
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data/processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# --- Main Functions ---

def load_training_data(file_path):
    """Loads the prepared model training data."""
    print(f"Loading advanced training data from {file_path}...")
    return pd.read_csv(file_path)

def train_advanced_model(df):
    """Trains an XGBoost model on the dataset with advanced features."""
    print("\n--- Advanced Model Training ---" )
    
    # One-Hot Encode Categorical Features
    print("One-hot encoding categorical features (position, opponent_id)...")
    df = pd.get_dummies(df, columns=['position', 'opponent_id'], dummy_na=True)

    # Define features (X) and target (y)
    features = [col for col in df.columns if '_lag' in col or '_roll_avg' in col or col == 'days_rest' or col == 'is_back_to_back' or col.startswith('position_') or col.startswith('opponent_id_')]
    target = 'fantasy_points_target'
    
    print(f"Using {len(features)} features.")

    # Temporal Split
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

    # Train the XGBoost model
    print("\nTraining XGBoost model with advanced features...")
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
    
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    print("Model training complete.")
    
    # Evaluate the model
    print("\n--- Model Evaluation ---")
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    
    print(f"Mean Absolute Error (MAE) on test set: {mae:.4f}")
    print(f"R-squared (RÂ²) on test set: {r2:.4f}")
    
    # Save the model
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, "xgb_model_advanced_v1.joblib")
    print(f"\nSaving model to {model_path}...")
    joblib.dump(model, model_path)
    print("Model saved successfully.")

def main():
    """Main function to run the model training pipeline."""
    print("Starting advanced model training process...")
    
    training_data_path = os.path.join(PROCESSED_DATA_DIR, "model_training_data_advanced.csv")
    df = load_training_data(training_data_path)
    
    if df is not None and not df.empty:
        train_advanced_model(df)

    print("\nAdvanced model training process complete!")

if __name__ == "__main__":
    main()

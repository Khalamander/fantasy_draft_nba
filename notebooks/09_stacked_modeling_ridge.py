
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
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

# --- 2. Zero-Variance Feature Removal ---
# Identify and remove columns with zero variance, as they provide no information
# and can cause issues with scalers (division by zero).
print("Checking for zero-variance columns...")
variance = X_train.var()
zero_var_cols = variance[variance == 0].index
if not zero_var_cols.empty:
    print(f"Found {len(zero_var_cols)} zero-variance columns to remove.")
    X_train = X_train.drop(columns=zero_var_cols)
    X_test = X_test.drop(columns=zero_var_cols)
    print("Removed zero-variance columns.")
else:
    print("No zero-variance columns found.")


# --- 2. Feature Scaling ---
# Linear models like Ridge are sensitive to feature scaling
print("Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)



# --- 3. Train Ridge Regression Model ---
print("\nTraining the Ridge Regression model...")
ridge_base = Ridge(alpha=1.0, random_state=42)
ridge_base.fit(X_train_scaled, y_train)
print("Ridge model training complete.")

# --- 4. Evaluate the Model ---
print("\nEvaluating the model...")
preds = ridge_base.predict(X_test_scaled)

mse = mean_squared_error(y_test, preds)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)

print(f"Baseline Ridge Model Performance:")
print(f"  - Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"  - Mean Absolute Error (MAE): {mae:.4f}")
print(f"  - R-squared (R²): {r2:.4f}")


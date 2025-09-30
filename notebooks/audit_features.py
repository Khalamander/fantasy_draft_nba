import pandas as pd
import os

# --- 1. Load Training Data ---
processed_data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')
training_data_path = os.path.join(processed_data_path, 'training_dataset.csv')

df = pd.read_csv(training_data_path)

print(f"Loaded training_dataset.csv with shape: {df.shape}")

# --- 2. Define Features and Target for the Training Set ---

# Use the same split as our last successful run for a fair audit
training_cutoff_season = 2020
df_train = df[df['season'] <= training_cutoff_season].copy()

# Define target and features
target = 'target_fppg'

# Use all lagged columns as features, plus age and experience
features = [col for col in df.columns if '_lag_1' in col] + ['age', 'experience']

# One-hot encode the 'pos' column
df_train = pd.get_dummies(df_train, columns=['pos'], prefix='pos')

# Add the one-hot encoded position columns to the features list
pos_features = [col for col in df_train.columns if 'pos_' in col]
features.extend(pos_features)

# Ensure all defined features exist in the dataframe
features = [f for f in features if f in df_train.columns]

X_train = df_train[features]
y_train = df_train[target]

# --- 3. Calculate Feature Correlation ---

print("\nCalculating correlation of each feature with the target (target_fppg)...")

# Combine features and target to calculate correlation
audit_df = pd.concat([X_train, y_train], axis=1)

# Calculate the correlation matrix
corr_matrix = audit_df.corr()

# Get correlations with the target variable
corr_with_target = corr_matrix[target].abs().sort_values(ascending=False)

print("\nTop 20 Features Most Correlated with the Target:")
print(corr_with_target.head(20))

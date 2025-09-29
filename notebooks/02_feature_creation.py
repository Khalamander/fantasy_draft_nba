import pandas as pd
import os
import numpy as np
import gc

# --- 1. Load Consolidated Data ---
processed_data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')
player_master_path = os.path.join(processed_data_path, 'player_master.csv')

df = pd.read_csv(player_master_path)

print(f"Loaded player_master.csv with shape: {df.shape}")

# --- 2. Create Lagged Features ---

# Sort by player and season to ensure correct lagging
df.sort_values(by=['player_id', 'season'], inplace=True)

# Define the columns we want to lag
# These are the features from the previous season we will use to predict the next season
stats_to_lag = [
    'age', 'g', 'gs', 'mp_per_game', 'fg_per_game', 'fga_per_game', 'fg_percent',
    'x3p_per_game', 'x3pa_per_game', 'x3p_percent', 'x2p_per_game', 'x2pa_per_game',
    'x2p_percent', 'e_fg_percent', 'ft_per_game', 'fta_per_game', 'ft_percent',
    'orb_per_game', 'drb_per_game', 'trb_per_game', 'ast_per_game', 'stl_per_game',
    'blk_per_game', 'tov_per_game', 'pf_per_game', 'pts_per_game', 'experience',
    'mp', 'per', 'ts_percent', 'x3p_ar', 'f_tr', 'orb_percent', 'drb_percent',
    'trb_percent', 'ast_percent', 'stl_percent', 'blk_percent', 'tov_percent',
    'usg_percent', 'ows', 'dws', 'ws', 'ws_48', 'obpm', 'dbpm', 'bpm', 'vorp',
    'fantasy_points_per_game' # Also lag this to see how they did last year
]

print("Creating lagged features for 1 season...")
# Group by player and shift the data to get the previous season's stats
lagged_stats = df.groupby('player_id')[stats_to_lag].shift(1)

# Rename the lagged columns
lagged_stats.columns = [f'{col}_lag_1' for col in stats_to_lag]

# --- 3. Combine Features and Target ---

# Concatenate the original dataframe with the lagged stats
df = pd.concat([df, lagged_stats], axis=1)

# The target variable (y) is the fantasy points of the current season
df.rename(columns={'fantasy_points_per_game': 'target_fppg'}, inplace=True)

# --- 4. Clean and Finalize Dataset ---

# Drop rows with NaN in lagged columns 
# (these are the first season of each player, which can't be used for training)
df.dropna(subset=[f'{stats_to_lag[0]}_lag_1'], inplace=True)

print(f"Shape of dataframe after dropping rows with no prior season data: {df.shape}")

# Select the final columns for our training dataset
# Identifiers, the target, and the features (which are all lagged)
identifier_cols = ['player_id', 'player', 'season', 'pos', 'team']

# Non-lagged features for the season we are predicting (age, experience)
forward_looking_features = ['age', 'experience']

# The target variable
target_col = ['target_fppg']

# The lagged features
feature_cols = [f'{col}_lag_1' for col in stats_to_lag]

final_cols = identifier_cols + forward_looking_features + target_col + feature_cols
df_training = df[final_cols].copy()

print(f"Shape of final training dataset: {df_training.shape}")

# --- 5. Save Training Data ---
output_path = os.path.join(processed_data_path, 'training_dataset.csv')
df_training.to_csv(output_path, index=False)

print(f"\nTraining dataset saved to: {output_path}")

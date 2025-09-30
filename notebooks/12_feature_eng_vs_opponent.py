
import pandas as pd

# --- 0. Load and Prepare Data ---
print("Loading the cleaned dataset...")
data_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/processed/model_training_data_cleaned.csv'
output_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/processed/model_training_data_vs_opponent.csv'
df = pd.read_csv(data_path)

print("Dataset loaded.")

# --- 1. Engineer Player vs. Opponent Rolling Average ---
print("Engineering player vs. opponent features...")

# Ensure data is sorted correctly for time-series calculations
# We need to sort by date to make sure the rolling window looks at past games
df['game_date'] = pd.to_datetime(df['game_date'])
df.sort_values(['player_id', 'game_date'], inplace=True)

# We need the fantasy points from past games to create this feature.
# Our current target is for the game itself, so we need to create a lagged version to calculate with.
df['fantasy_points_prior'] = df.groupby('player_id')['fantasy_points_target'].shift(1)

# Now, calculate the rolling average of past fantasy points against a specific opponent
# We group by player and opponent, then take a 3-game rolling average of their prior fantasy points.
# .shift(1) is crucial here to ensure we only use data from games *before* the current game against that opponent.
rolling_window_size = 3
feature_name = f'fantasy_points_vs_opponent_roll_{rolling_window_size}'

df[feature_name] = df.groupby(['player_id', 'opponent_id'])['fantasy_points_prior'].transform(
    lambda x: x.rolling(window=rolling_window_size, min_periods=1).mean().shift(1)
)

# Clean up the intermediate column
df.drop(columns=['fantasy_points_prior'], inplace=True)

# Fill NaNs created by the rolling window. A NaN here means the player has no history
# against this opponent, so 0 is a reasonable fill value.
df[feature_name].fillna(0, inplace=True)

print(f"New feature '{feature_name}' created.")

# --- 2. Save the Enriched Dataset ---
print(f"Saving enriched data to {output_path}...")
try:
    df.to_csv(output_path, index=False)
    print("Successfully saved the new dataset.")
except Exception as e:
    print(f"Error saving data: {e}")

print("\nAdvanced feature engineering (vs. Opponent) complete.")

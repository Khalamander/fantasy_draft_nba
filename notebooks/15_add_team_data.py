import pandas as pd

# --- 0. File Paths ---
main_data_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/processed/model_training_data_vs_opponent.csv'
player_stats_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/raw/csv/PlayerStatistics.csv'
output_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/processed/model_training_data_with_teams.csv'

# --- 1. Load Data ---
print("Loading datasets...")
df_main = pd.read_csv(main_data_path)

# Use the correct column names found in the header
player_stats_cols = ['personId', 'gameId', 'playerteamName']
df_player_stats = pd.read_csv(player_stats_path, usecols=player_stats_cols)

# --- 2. Prepare for Merge ---
print("Preparing data for merge...")

# Rename columns to match for the merge
df_player_stats.rename(columns={
    'personId': 'player_id',
    'gameId': 'game_id',
    'playerteamName': 'team_name'
}, inplace=True)

# Remove duplicate entries if any, keeping the first
df_player_stats.drop_duplicates(subset=['player_id', 'game_id'], inplace=True)

# --- 3. Merge to Add Team Information ---
print("Merging to add player's team name to each game...")

df_final = pd.merge(
    df_main,
    df_player_stats,
    on=['player_id', 'game_id'],
    how='left'
)

# --- 4. Save the New Dataset ---
print(f"Saving new dataset to {output_path}...")

# Check if the merge was successful
if 'team_name' in df_final.columns:
    print("Merge successful. 'team_name' column added.")
    null_count = df_final['team_name'].isnull().sum()
    print(f"Null values in 'team_name': {null_count} (out of {len(df_final)} rows)")
    if null_count > 0:
        print("Note: Null values may exist for games not present in PlayerStatistics.csv")
    df_final.to_csv(output_path, index=False)
    print("Successfully saved the new dataset.")
else:
    print("Error: Merge failed. 'team_name' column not found.")

print("\nStep 1 (Adding Team Data) is complete.")
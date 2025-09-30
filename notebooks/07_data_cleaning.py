
import pandas as pd

# Define file paths
main_data_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/processed/model_training_data_final.csv'
player_info_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/raw/csv/common_player_info.csv'
output_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/processed/model_training_data_cleaned.csv'

print("Starting data cleaning and preprocessing...")

# 1. Load datasets
print("Loading datasets...")
try:
    df = pd.read_csv(main_data_path)
    player_info = pd.read_csv(player_info_path)
except Exception as e:
    print(f"Error loading data: {e}")
    exit()

# 2. Prepare and merge for position
print("Merging to update player positions...")
# Select only the necessary columns from player_info
positions_df = player_info[['person_id', 'position']].copy()

# Rename for clarity before merge
positions_df.rename(columns={'position': 'clean_position'}, inplace=True)

# Merge the dataframes
# Using a left merge to ensure we keep all rows from the main training data
df_merged = pd.merge(df, positions_df, left_on='player_id', right_on='person_id', how='left')

# 3. Clean the new 'position' column
print("Cleaning the new position column...")
# Drop the old position column and the extra person_id
df_merged.drop(columns=['position', 'person_id'], inplace=True)

# Rename the new clean_position column
df_merged.rename(columns={'clean_position': 'position'}, inplace=True)

# Fill the few nulls with 'Unknown'
df_merged['position'].fillna('Unknown', inplace=True)

# 4. Encode categorical columns
print("One-hot encoding categorical features...")
# Get dummies for 'position' and 'opponentteamName'
# Using dummy_na=False to not create a column for NaN values
# Using drop_first=True to avoid multicollinearity, which is good practice
df_encoded = pd.get_dummies(df_merged, columns=['position', 'opponentteamName'], dummy_na=False, drop_first=True)

# 5. Save the final dataset
print(f"Saving cleaned data to {output_path}...")
try:
    df_encoded.to_csv(output_path, index=False)
    print("Successfully saved the cleaned dataset.")
except Exception as e:
    print(f"Error saving data: {e}")

print("\nData cleaning and preprocessing complete.")

# Optional: Display info about the new dataset
print("\n--- Cleaned Dataset Info ---")
print(f"Original number of columns: {len(df.columns)}")
print(f"New number of columns after encoding: {len(df_encoded.columns)}")
print("Columns added by one-hot encoding:")
new_cols = set(df_encoded.columns) - set(df_merged.columns)
print(sorted(list(new_cols)))
print("---------------------------")

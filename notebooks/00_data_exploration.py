import pandas as pd
import os

# Define the path to the raw data directory
raw_data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')

# --- Load and Inspect Player Per Game Data ---
player_per_game_path = os.path.join(raw_data_path, 'Player Per Game.csv')
player_per_game_df = pd.read_csv(player_per_game_path)

print("--- Player Per Game ---")
print("\n[First 5 Rows]")
print(player_per_game_df.head())

print("\n[Dataframe Info]")
# Create a buffer to capture the info() output
import io
buffer = io.StringIO()
player_per_game_df.info(buf=buffer)
print(buffer.getvalue())


print("\n[Summary Statistics]")
print(player_per_game_df.describe())

# --- Load and Inspect Player Season Info Data ---
player_season_info_path = os.path.join(raw_data_path, 'Player Season Info.csv')
player_season_info_df = pd.read_csv(player_season_info_path)

print("\n\n--- Player Season Info ---")
print("\n[First 5 Rows]")
print(player_season_info_df.head())

print("\n[Dataframe Info]")
buffer = io.StringIO()
player_season_info_df.info(buf=buffer)
print(buffer.getvalue())

print("\n[Summary Statistics]")
print(player_season_info_df.describe())

# --- Load and Inspect Advanced Data ---
advanced_path = os.path.join(raw_data_path, 'Advanced.csv')
advanced_df = pd.read_csv(advanced_path)

print("\n\n--- Advanced ---")
print("\n[First 5 Rows]")
print(advanced_df.head())

print("\n[Dataframe Info]")
buffer = io.StringIO()
advanced_df.info(buf=buffer)
print(buffer.getvalue())

print("\n[Summary Statistics]")
print(advanced_df.describe())

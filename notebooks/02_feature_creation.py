import pandas as pd
import os
import json

# --- Configuration ---
BASE_DIR = "/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model"
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data/processed")
SCORING_RULES_PATH = os.path.join(BASE_DIR, "scoring_rules.json")

# --- Main Processing Functions ---

def load_data(file_path):
    """Loads data from a CSV file."""
    print(f"Loading data from {file_path}...")
    return pd.read_csv(file_path)

def clean_data(df):
    """Removes non-player entries from the dataframe."""
    print("Cleaning data...")
    initial_rows = len(df)
    # Player IDs are integers. Team IDs are large strings. This filters for players.
    df_cleaned = df[df['player_id'] < 1000000].copy()
    removed_rows = initial_rows - len(df_cleaned)
    print(f"Removed {removed_rows} non-player rows.")
    return df_cleaned

def aggregate_to_season_level(df):
    """Aggregates game-level stats to season-level averages."""
    print("Aggregating stats to season level...")
    
    agg_rules = {
        'game_id': 'count', # Games Played (GP)
        'PTS': 'mean',
        'REB': 'mean',
        'AST': 'mean',
        'STL': 'mean',
        'BLK': 'mean',
        'TOV': 'mean',
        'FG3M': 'mean'
    }
    
    season_stats = df.groupby(['player_id', 'season']).agg(agg_rules).reset_index()
    
    season_stats.rename(columns={
        'game_id': 'GP',
        'PTS': 'PTS_per_game',
        'REB': 'REB_per_game',
        'AST': 'AST_per_game',
        'STL': 'STL_per_game',
        'BLK': 'BLK_per_game',
        'TOV': 'TOV_per_game',
        'FG3M': 'FG3M_per_game'
    }, inplace=True)
    
    return season_stats

def calculate_fantasy_points(df, rules):
    """Calculates fantasy points per game based on scoring rules."""
    print("Calculating fantasy points...")
    df['FPPG'] = (
        df['PTS_per_game'] * rules.get('PTS', 0) +
        df['REB_per_game'] * rules.get('REB', 0) +
        df['AST_per_game'] * rules.get('AST', 0) +
        df['STL_per_game'] * rules.get('STL', 0) +
        df['BLK_per_game'] * rules.get('BLK', 0) +
        df['TOV_per_game'] * rules.get('TOV', 0) +
        df['FG3M_per_game'] * rules.get('FG3M', 0)
    )
    # Note: This simplified FPPG calculation does not include bonuses for DD, TD, etc.
    # which would require game-level analysis. This can be a future enhancement.
    return df

def create_lagged_features(df):
    """Creates lagged features for model training."""
    print("Creating lagged features...")
    df.sort_values(by=['player_id', 'season'], inplace=True)
    
    # Define columns to lag (all except the player and season identifiers)
    cols_to_lag = [col for col in df.columns if col not in ['player_id', 'season']]
    
    # Create a new DataFrame for lagged features
    lagged_data = df.groupby('player_id')[cols_to_lag].shift(1)
    
    # Rename the lagged columns
    lagged_data.columns = [f'{col}_lag1' for col in cols_to_lag]
    
    # Combine original df with the lagged data
    combined_df = pd.concat([df, lagged_data], axis=1)
    
    # Rename the target column for clarity
    combined_df.rename(columns={'FPPG': 'FPPG_target'}, inplace=True)
    
    # Drop rows with NaN in lagged columns (these are the first season for each player)
    combined_df.dropna(subset=[col for col in combined_df.columns if '_lag1' in col], inplace=True)
    
    return combined_df

def main():
    """Main function to orchestrate the feature engineering pipeline."""
    print("Starting feature engineering process...")
    
    game_stats_path = os.path.join(PROCESSED_DATA_DIR, "player_game_stats.csv")
    game_stats_df = load_data(game_stats_path)
    
    game_stats_df = clean_data(game_stats_df)
    
    season_stats_df = aggregate_to_season_level(game_stats_df)
    
    with open(SCORING_RULES_PATH, 'r') as f:
        scoring_rules = json.load(f)
    season_stats_df = calculate_fantasy_points(season_stats_df, scoring_rules)
    
    training_df = create_lagged_features(season_stats_df)
    
    output_path = os.path.join(PROCESSED_DATA_DIR, "model_training_data.csv")
    print(f"Saving final training data to {output_path}...")
    training_df.to_csv(output_path, index=False)

    print("\nFeature engineering complete!")
    print(f"Training data saved at: {output_path}")

if __name__ == "__main__":
    main()

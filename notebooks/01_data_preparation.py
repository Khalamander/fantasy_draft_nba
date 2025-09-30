
import pandas as pd
import os
import json

# --- Configuration ---
BASE_DIR = "/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model"
RAW_DATA_DIR = os.path.join(BASE_DIR, "data/raw/csv")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data/processed")
SCORING_RULES_PATH = os.path.join(BASE_DIR, "scoring_rules.json")
START_SEASON = 2000

# --- Main Processing Functions ---

def load_data(file_path):
    """Loads the raw player statistics data."""
    print(f"Loading new dataset from {file_path}...")
    df = pd.read_csv(file_path)
    df['gameDate'] = pd.to_datetime(df['gameDate'])
    return df

def create_season_column(df):
    """Creates a 'season' column based on the game date."""
    # A season (e.g., 2022) runs from ~October 2022 to June 2023.
    # Games in the first half of the year (Jan-Aug) belong to the previous year's season.
    df['season'] = df['gameDate'].apply(lambda x: x.year - 1 if x.month < 8 else x.year)
    return df

def calculate_fantasy_points(df, rules):
    """Calculates fantasy points for each game."""
    print("Calculating fantasy points per game...")
    
    # Calculate Double-Doubles (DD) and Triple-Doubles (TD)
    stat_cols = ['points', 'reboundsTotal', 'assists', 'steals', 'blocks']
    dd_td_df = df[stat_cols].apply(lambda x: (x >= 10).sum(), axis=1)
    df['DD'] = (dd_td_df >= 2).astype(int)
    df['TD'] = (dd_td_df >= 3).astype(int)

    # Calculate fantasy points
    df['fantasy_points'] = (
        df['points'] * rules.get('PTS', 0) +
        df['reboundsTotal'] * rules.get('REB', 0) +
        df['assists'] * rules.get('AST', 0) +
        df['steals'] * rules.get('STL', 0) +
        df['blocks'] * rules.get('BLK', 0) +
        df['turnovers'] * rules.get('TOV', 0) +
        df['threePointersMade'] * rules.get('FG3M', 0) +
        df['DD'] * rules.get('DD', 0) +
        df['TD'] * rules.get('TD', 0)
    )
    return df

def main():
    """Main function to prepare the new dataset."""
    print("Starting data preparation from new dataset...")
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    # Load new data
    raw_path = os.path.join(RAW_DATA_DIR, "PlayerStatistics.csv")
    df = load_data(raw_path)

    # Filter for regular season games
    df = df[df['gameType'] == 'Regular Season'].copy()

    # Create and filter by season
    df = create_season_column(df)
    df = df[df['season'] >= START_SEASON].copy()
    print(f"Filtered down to {len(df)} regular season games from {START_SEASON} onwards.")

    # Calculate fantasy points
    with open(SCORING_RULES_PATH, 'r') as f:
        scoring_rules = json.load(f)
    df = calculate_fantasy_points(df, scoring_rules)

    # Select and rename columns to match our desired master format
    column_rename_map = {
        'personId': 'player_id',
        'gameId': 'game_id',
        'gameDate': 'game_date',
        'numMinutes': 'MIN',
        'points': 'PTS',
        'reboundsTotal': 'REB',
        'assists': 'AST',
        'steals': 'STL',
        'blocks': 'BLK',
        'turnovers': 'TOV',
        'threePointersMade': 'FG3M'
    }
    final_df = df.rename(columns=column_rename_map)

    # Define the final column order
    final_columns = [
        'game_id', 'player_id', 'game_date', 'season', 'MIN', 'PTS', 'REB',
        'AST', 'STL', 'BLK', 'TOV', 'FG3M', 'DD', 'TD', 'fantasy_points'
    ]
    final_df = final_df[final_columns]

    # Save the new master dataset
    output_path = os.path.join(PROCESSED_DATA_DIR, "player_games_master.csv")
    print(f"Saving new master dataset to {output_path}...")
    final_df.to_csv(output_path, index=False)

    print("\nNew master dataset created successfully!")

if __name__ == "__main__":
    main()

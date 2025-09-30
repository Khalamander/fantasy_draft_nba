
import pandas as pd
import os

# --- Configuration ---
BASE_DIR = "/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model"
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data/processed")

# --- Main Processing Functions ---

def load_data(file_path):
    """Loads the master player-game data."""
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    df['game_date'] = pd.to_datetime(df['game_date'])
    return df

def clean_data(df):
    """Removes non-player entries and unneeded columns."""
    print("Cleaning data...")
    initial_rows = len(df)
    df_cleaned = df[df['player_id'] < 1000000].copy()
    removed_rows = initial_rows - len(df_cleaned)
    print(f"Removed {removed_rows} non-player rows.")
    return df_cleaned

def create_features(df):
    """Creates lagged and rolling average features."""
    print("Sorting data by player and game date...")
    df.sort_values(by=['player_id', 'game_date'], inplace=True)
    
    print("Creating lagged and rolling features...")
    
    grouped = df.groupby('player_id')
    
    stats_to_process = ['MIN', 'PTS', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'FG3M', 'fantasy_points']
    
    for col in stats_to_process:
        df[f'{col}_lag1'] = grouped[col].shift(1)
        
    rolling_windows = [3, 5, 10]
    for window in rolling_windows:
        for col in stats_to_process:
            df[f'{col}_roll_avg_{window}'] = grouped[col].shift(1).rolling(window=window, min_periods=1).mean()
            
    df['days_rest'] = grouped['game_date'].diff().dt.days - 1
    
    df.dropna(subset=['MIN_lag1'], inplace=True)
    
    return df

def main():
    """Main function to orchestrate the feature engineering pipeline."""
    print("Starting granular feature engineering process...")
    
    master_path = os.path.join(PROCESSED_DATA_DIR, "player_games_master.csv")
    df = load_data(master_path)
    
    df = clean_data(df)
    
    df_features = create_features(df)
    
    df_features.rename(columns={'fantasy_points': 'fantasy_points_target'}, inplace=True)
    
    output_path = os.path.join(PROCESSED_DATA_DIR, "model_training_data_granular.csv")
    print(f"Saving final training data to {output_path}...")
    df_features.to_csv(output_path, index=False)

    print("\nGranular feature engineering complete!")
    print(f"Training data saved at: {output_path}")

if __name__ == "__main__":
    main()

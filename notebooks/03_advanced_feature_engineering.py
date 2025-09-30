
import pandas as pd
import os

# --- Configuration ---
BASE_DIR = "/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model"
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data/processed")
RAW_DATA_DIR = os.path.join(BASE_DIR, "data/raw/csv")

# --- Main Processing Functions ---

def load_data(file_path, date_col=None):
    """Loads data from a CSV file."""
    print(f"Loading data from {file_path}...")
    return pd.read_csv(file_path, parse_dates=date_col, low_memory=False)

def create_back_to_back_feature(df):
    """Creates a binary feature for back-to-back games."""
    print("Creating back-to-back feature...")
    df['is_back_to_back'] = (df['days_rest'] == 0).astype(int)
    return df

def create_dvp_features(df, player_info_df, raw_stats_df, team_df):
    """Creates Defense vs. Position (DvP) features."""
    print("Creating Defense vs. Position (DvP) features...")

    # 1. Create a map from team name to team ID
    team_name_to_id = dict(zip(team_df['full_name'], team_df['id']))

    # 2. Get player positions
    player_positions = player_info_df[['person_id', 'position']].copy()
    player_positions.rename(columns={'person_id': 'player_id'}, inplace=True)
    player_positions.dropna(subset=['position'], inplace=True)
    player_positions = player_positions[player_positions['position'] != '']
    player_positions['position'] = player_positions['position'].str.split('-').str[0]
    player_positions.drop_duplicates(subset=['player_id'], keep='first', inplace=True)

    # 3. Merge positions into the main dataframe
    df_with_pos = pd.merge(df, player_positions, on='player_id', how='left')
    df_with_pos['position'].fillna('Unknown', inplace=True)

    # 4. Get opponent ID for each game
    game_opponent_map = raw_stats_df[['gameId', 'personId', 'opponentteamName']].copy()
    game_opponent_map.rename(columns={'gameId': 'game_id', 'personId': 'player_id'}, inplace=True)
    game_opponent_map['opponent_id'] = game_opponent_map['opponentteamName'].map(team_name_to_id)
    
    df_with_opp = pd.merge(df_with_pos, game_opponent_map, on=['game_id', 'player_id'], how='left')

    # 5. Calculate average fantasy points allowed by each team to each position
    print("Calculating average fantasy points allowed per position...")
    dvp = df_with_opp.groupby(['opponent_id', 'season', 'position'])['fantasy_points_target'].mean().reset_index()
    dvp.rename(columns={'fantasy_points_target': 'dvp_fantasy_points_allowed'}, inplace=True)

    # 6. Lag the DvP stats to prevent data leakage
    dvp.sort_values(by=['opponent_id', 'position', 'season'], inplace=True)
    dvp['dvp_lag1'] = dvp.groupby(['opponent_id', 'position'])['dvp_fantasy_points_allowed'].shift(1)
    dvp.dropna(subset=['dvp_lag1'], inplace=True)

    # 7. Merge the lagged DvP stats back into the main training dataframe
    print("Merging DvP features into training data...")
    final_df = pd.merge(df_with_opp, dvp[['opponent_id', 'season', 'position', 'dvp_lag1']], on=['opponent_id', 'season', 'position'], how='left')
    
    position_season_avg = final_df.groupby(['season', 'position'])['dvp_lag1'].transform('mean')
    final_df['dvp_lag1'].fillna(position_season_avg, inplace=True)
    final_df['dvp_lag1'].fillna(0, inplace=True)

    return final_df

def main():
    """Main function to orchestrate the advanced feature engineering pipeline."""
    print("Starting advanced feature engineering process...")
    
    # Load all necessary dataframes
    training_data_path = os.path.join(PROCESSED_DATA_DIR, "model_training_data_granular.csv")
    player_info_path = os.path.join(RAW_DATA_DIR, "common_player_info.csv")
    raw_stats_path = os.path.join(RAW_DATA_DIR, "PlayerStatistics.csv")
    team_path = os.path.join(RAW_DATA_DIR, "team.csv")

    df = load_data(training_data_path, date_col=['game_date'])
    player_info_df = load_data(player_info_path)
    raw_stats_df = load_data(raw_stats_path)
    team_df = load_data(team_path)

    # Create features
    df = create_back_to_back_feature(df)
    df_advanced = create_dvp_features(df, player_info_df, raw_stats_df, team_df)

    # Save the final training data
    output_path = os.path.join(PROCESSED_DATA_DIR, "model_training_data_advanced.csv")
    print(f"\nSaving advanced training data to {output_path}...")
    df_advanced.to_csv(output_path, index=False)

    print("\nAdvanced feature engineering complete!")

if __name__ == "__main__":
    main()

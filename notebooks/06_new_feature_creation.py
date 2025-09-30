
import pandas as pd

def create_new_features(advanced_data_path, player_stats_path, output_path):
    """
    Loads the advanced training data, merges it with player statistics,
    and creates new efficiency and interaction features.

    Args:
        advanced_data_path (str): Path to the advanced model training data.
        player_stats_path (str): Path to the player statistics data.
        output_path (str): Path to save the final dataframe with new features.
    """
    print("Loading data...")
    df_advanced = pd.read_csv(advanced_data_path)
    df_player_stats = pd.read_csv(player_stats_path)

    # --- Data Merging ---
    print("Merging dataframes...")
    # Rename columns for consistency
    df_player_stats.rename(columns={'personId': 'player_id', 'gameId': 'game_id'}, inplace=True)

    # Merge the dataframes
    df_merged = pd.merge(df_advanced, df_player_stats[['player_id', 'game_id', 'fieldGoalsMade', 'fieldGoalsAttempted', 
                                                     'threePointersMade', 'threePointersAttempted', 'freeThrowsMade', 
                                                     'freeThrowsAttempted', 'reboundsOffensive', 'reboundsDefensive']],
                         on=['player_id', 'game_id'], how='left')

    # --- Feature Engineering ---
    print("Engineering new features...")
    # Field Goal Efficiency
    df_merged['fg_efficiency'] = df_merged['fieldGoalsMade'] / df_merged['fieldGoalsAttempted']
    # Three-Point Efficiency
    df_merged['fg3_efficiency'] = df_merged['threePointersMade'] / df_merged['threePointersAttempted']
    # Free Throw Efficiency
    df_merged['ft_efficiency'] = df_merged['freeThrowsMade'] / df_merged['freeThrowsAttempted']
    # Rebound Interaction
    df_merged['reb_interaction'] = df_merged['reboundsOffensive'] * df_merged['reboundsDefensive']

    # Handle potential division by zero (fill NaN with 0)
    df_merged.fillna({'fg_efficiency': 0, 'fg3_efficiency': 0, 'ft_efficiency': 0}, inplace=True)

    # --- Save Final Dataframe ---
    print(f"Saving final dataframe to {output_path}...")
    df_merged.to_csv(output_path, index=False)

if __name__ == "__main__":
    ADVANCED_DATA_PATH = "/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/processed/model_training_data_advanced.csv"
    PLAYER_STATS_PATH = "/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/raw/csv/PlayerStatistics.csv"
    OUTPUT_PATH = "/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/processed/model_training_data_final.csv"

    create_new_features(ADVANCED_DATA_PATH, PLAYER_STATS_PATH, OUTPUT_PATH)

    print("New feature creation complete.")

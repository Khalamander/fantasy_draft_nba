
import pandas as pd
import os
import sqlite3

# --- Configuration ---
BASE_DIR = "/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model"
DB_PATH = os.path.join(BASE_DIR, "data/raw/nba.sqlite")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data/processed")
START_SEASON = 2000

# --- Main Processing Functions ---

def get_seasons_to_process(conn):
    """Gets a list of unique season_id strings from the Game table."""
    print(f"Fetching seasons to process from {START_SEASON} onwards...")
    query = f"SELECT DISTINCT season_id FROM Game WHERE CAST(SUBSTR(season_id, 2) AS INTEGER) >= {START_SEASON} ORDER BY season_id ASC"
    seasons_df = pd.read_sql_query(query, conn)
    seasons = seasons_df['season_id'].tolist()
    print(f"Found {len(seasons)} seasons to process.")
    return seasons

def process_events_for_season(conn, season_id_str):
    """
    Fetches and processes all play-by-play data for a single season.
    """
    print(f"\n--- Processing Season: {season_id_str} ---")
    
    game_query = f"SELECT game_id FROM Game WHERE season_id = '{season_id_str}'"
    games_df = pd.read_sql_query(game_query, conn)
    game_ids = games_df['game_id'].tolist()
    
    if not game_ids:
        print(f"No games found for season {season_id_str}.")
        return None

    placeholders = ', '.join(['?' for _ in game_ids])
    pbp_query = f"SELECT * FROM play_by_play WHERE game_id IN ({placeholders})"
    print(f"Fetching {len(game_ids)} games' play-by-play data...")
    pbp_df = pd.read_sql_query(pbp_query, conn, params=game_ids)
    print(f"Fetched {len(pbp_df)} events.")

    player_stats = {}

    for _, row in pbp_df.iterrows():
        game_id = row['game_id']
        player1_id = row['player1_id']
        player2_id = row['player2_id']
        player3_id = row['player3_id']
        event_type = row['eventmsgtype']
        description = str(row['homedescription']) + str(row['visitordescription'])

        def init_player(player_id):
            if player_id == 0 or pd.isna(player_id):
                return
            player_game_key = (player_id, game_id)
            if player_game_key not in player_stats:
                player_stats[player_game_key] = {'PTS': 0, 'REB': 0, 'AST': 0, 'STL': 0, 'BLK': 0, 'TOV': 0, 'FG3M': 0}

        if event_type == 1: # Made Shot
            init_player(player1_id)
            if (player1_id, game_id) in player_stats:
                points = 3 if '3PT' in description else 2
                player_stats[(player1_id, game_id)]['PTS'] += points
                if points == 3:
                    player_stats[(player1_id, game_id)]['FG3M'] += 1
                if player2_id != 0:
                    init_player(player2_id)
                    if (player2_id, game_id) in player_stats:
                        player_stats[(player2_id, game_id)]['AST'] += 1
        elif event_type == 2 and player3_id != 0: # Block
            init_player(player3_id)
            if (player3_id, game_id) in player_stats:
                player_stats[(player3_id, game_id)]['BLK'] += 1
        elif event_type == 3 and 'MISS' not in description: # Made Free Throw
            init_player(player1_id)
            if (player1_id, game_id) in player_stats:
                player_stats[(player1_id, game_id)]['PTS'] += 1
        elif event_type == 4: # Rebound
            init_player(player1_id)
            if (player1_id, game_id) in player_stats:
                player_stats[(player1_id, game_id)]['REB'] += 1
        elif event_type == 5: # Turnover
            init_player(player1_id)
            if (player1_id, game_id) in player_stats:
                player_stats[(player1_id, game_id)]['TOV'] += 1
            if player2_id != 0: # Steal
                init_player(player2_id)
                if (player2_id, game_id) in player_stats:
                    player_stats[(player2_id, game_id)]['STL'] += 1

    records = [
        {'game_id': game_id, 'player_id': player_id, **stats}
        for (player_id, game_id), stats in player_stats.items()
    ]
    
    if not records:
        return pd.DataFrame()

    return pd.DataFrame(records)

def main():
    """Main function to orchestrate the data processing pipeline."""
    print("Starting memory-safe data consolidation process.")
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    all_seasons_stats = []

    try:
        conn = sqlite3.connect(DB_PATH)
        seasons = get_seasons_to_process(conn)
        
        game_season_map = pd.read_sql_query("SELECT game_id, season_id FROM Game", conn)
        game_season_map['season'] = game_season_map['season_id'].str[1:].astype(int)
        game_season_map = game_season_map.set_index('game_id')['season'].to_dict()

        for season_id_str in seasons:
            season_stats_df = process_events_for_season(conn, season_id_str)
            if season_stats_df is not None and not season_stats_df.empty:
                all_seasons_stats.append(season_stats_df)

        if not all_seasons_stats:
            print("No data was processed for any season. Exiting.")
            return

        print("\nConcatenating stats from all seasons...")
        final_df = pd.concat(all_seasons_stats, ignore_index=True)
        
        final_df['player_id'] = final_df['player_id'].astype(int)
        final_df['season'] = final_df['game_id'].map(game_season_map)

        output_path = os.path.join(PROCESSED_DATA_DIR, "player_game_stats.csv")
        print(f"Saving consolidated game-by-game stats to {output_path}...")
        final_df.to_csv(output_path, index=False)

        print("\nData consolidation complete!")
        print(f"Processed data saved at: {output_path}")

    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        if 'conn' in locals() and conn:
            conn.close()
            print("Database connection closed.")

if __name__ == "__main__":
    main()

import pandas as pd
import os
import sqlite3
from collections import defaultdict
import json

# --- Configuration ---
BASE_DIR = "/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model"
DB_PATH = os.path.join(BASE_DIR, "data/raw/nba.sqlite")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data/processed")
SCORING_RULES_PATH = os.path.join(BASE_DIR, "scoring_rules.json")
START_SEASON = 2000

# --- Helper Functions ---

def time_to_seconds(time_str):
    """Converts MM:SS string to seconds."""
    if pd.isna(time_str) or time_str is None:
        return 0
    try:
        parts = time_str.split(':')
        return int(parts[0]) * 60 + int(parts[1])
    except:
        return 0

def get_player_team_map(game_plays_df):
    """Creates a mapping of player_id to their team_id for a single game."""
    player_team_map = {}
    for i in range(1, 4):
        player_id_col = f'player{i}_id'
        team_id_col = f'player{i}_team_id'
        subset = game_plays_df[[player_id_col, team_id_col]].dropna()
        subset = subset[subset[player_id_col] != 0]
        for _, row in subset.iterrows():
            player_id = row[player_id_col]
            if player_id not in player_team_map:
                player_team_map[player_id] = row[team_id_col]
    return player_team_map

def get_starters(game_plays_df, home_team_id, visitor_team_id, player_team_map):
    """Infers starters from the first few events of the game."""
    period1_plays = game_plays_df[game_plays_df['period'] == 1].head(20)
    player_ids = pd.concat([
        period1_plays['player1_id'],
        period1_plays['player2_id'],
        period1_plays['player3_id']
    ]).dropna().unique()

    home_starters = {p for p in player_ids if player_team_map.get(p) == home_team_id}
    visitor_starters = {p for p in player_ids if player_team_map.get(p) == visitor_team_id}

    return list(home_starters)[:5], list(visitor_starters)[:5]

def process_game(game_id, plays_df, scoring_rules):
    """Processes a single game's play-by-play data to extract full box scores."""
    player_stats = defaultdict(lambda: defaultdict(int))
    player_minutes = defaultdict(float)
    on_court = set()

    jump_ball = plays_df[plays_df['eventmsgtype'] == 10]
    if jump_ball.empty:
        return []
    home_team_id = jump_ball.iloc[0]['player1_team_id']
    visitor_team_id = jump_ball.iloc[0]['player2_team_id']

    player_team_map = get_player_team_map(plays_df)
    home_starters, visitor_starters = get_starters(plays_df, home_team_id, visitor_team_id, player_team_map)
    on_court.update(home_starters)
    on_court.update(visitor_starters)

    for period in sorted(plays_df['period'].unique()):
        period_plays = plays_df[plays_df['period'] == period].sort_values(by='eventnum')
        if period_plays.empty: continue

        # Correctly set the clock for the start of the period
        last_time_seconds = 300 if period > 4 else 720

        for _, play in period_plays.iterrows():
            current_time_seconds = time_to_seconds(play['pctimestring'])
            time_diff = last_time_seconds - current_time_seconds

            if time_diff > 0:
                for player_id in list(on_court):
                    player_minutes[player_id] += time_diff / 60.0

            last_time_seconds = current_time_seconds

            event_type = play['eventmsgtype']
            p1_id, p2_id, p3_id = play['player1_id'], play['player2_id'], play['player3_id']
            desc = str(play['homedescription']) + str(play['visitordescription'])

            def init_player(pid):
                if pid != 0 and not pd.isna(pid):
                    player_stats[pid]

            init_player(p1_id); init_player(p2_id); init_player(p3_id)

            if event_type == 1: # Made Shot
                points = 3 if '3PT' in desc else 2
                player_stats[p1_id]['PTS'] += points
                if points == 3: player_stats[p1_id]['FG3M'] += 1
                if p2_id != 0: player_stats[p2_id]['AST'] += 1
            elif event_type == 2 and p3_id != 0: player_stats[p3_id]['BLK'] += 1
            elif event_type == 3 and 'MISS' not in desc: player_stats[p1_id]['PTS'] += 1
            elif event_type == 4: player_stats[p1_id]['REB'] += 1
            elif event_type == 5:
                player_stats[p1_id]['TOV'] += 1
                if p2_id != 0: player_stats[p2_id]['STL'] += 1
            elif event_type == 8: # Substitution
                on_court.discard(p1_id)
                on_court.add(p2_id)

    game_results = []
    for player_id, stats in player_stats.items():
        if player_id == 0 or pd.isna(player_id): continue
        
        double_digit_stats = sum(1 for stat in ['PTS', 'REB', 'AST', 'STL', 'BLK'] if stats.get(stat, 0) >= 10)
        is_dd = 1 if double_digit_stats >= 2 else 0
        is_td = 1 if double_digit_stats >= 3 else 0

        fp = sum([
            stats.get('PTS', 0) * scoring_rules.get('PTS', 0), stats.get('REB', 0) * scoring_rules.get('REB', 0),
            stats.get('AST', 0) * scoring_rules.get('AST', 0), stats.get('STL', 0) * scoring_rules.get('STL', 0),
            stats.get('BLK', 0) * scoring_rules.get('BLK', 0), stats.get('TOV', 0) * scoring_rules.get('TOV', 0),
            stats.get('FG3M', 0) * scoring_rules.get('FG3M', 0), is_dd * scoring_rules.get('DD', 0),
            is_td * scoring_rules.get('TD', 0)
        ])

        game_results.append({
            'game_id': game_id, 'player_id': int(player_id), 'MIN': player_minutes.get(player_id, 0),
            **stats, 'DD': is_dd, 'TD': is_td, 'fantasy_points': fp
        })
        
    return game_results

def main():
    print("Starting corrected, memory-safe master dataset creation.")
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    try:
        conn = sqlite3.connect(DB_PATH)
        with open(SCORING_RULES_PATH, 'r') as f:
            scoring_rules = json.load(f)

        game_query = f"SELECT game_id, season_id, game_date FROM Game WHERE CAST(SUBSTR(season_id, 2) AS INTEGER) >= {START_SEASON} AND season_type = 'Regular Season'"
        all_games_df = pd.read_sql_query(game_query, conn)
        all_games_df['season'] = all_games_df['season_id'].str[1:].astype(int)
        seasons = sorted(all_games_df['season'].unique())
        print(f"Found {len(seasons)} seasons to process: {seasons}")

        all_game_stats = []
        for season in seasons:
            print(f"\n--- Processing Season: {season} ---")
            season_game_ids = all_games_df[all_games_df['season'] == season]['game_id'].tolist()
            if not season_game_ids: continue

            placeholders = ', '.join(['?' for _ in season_game_ids])
            pbp_query = f"SELECT * FROM play_by_play WHERE game_id IN ({placeholders})"
            print(f"Fetching data for {len(season_game_ids)} games...")
            pbp_df = pd.read_sql_query(pbp_query, conn, params=season_game_ids)
            print(f"Fetched {len(pbp_df)} events.")

            grouped_plays = pbp_df.groupby('game_id')
            for i, (game_id, game_plays) in enumerate(grouped_plays):
                if (i + 1) % 200 == 0:
                    print(f"  Processing game {i+1}/{len(season_game_ids)}...")
                game_stats = process_game(game_id, game_plays, scoring_rules)
                all_game_stats.extend(game_stats)

        print("\nCreating final master DataFrame...")
        master_df = pd.DataFrame(all_game_stats)
        master_df = pd.merge(master_df, all_games_df[['game_id', 'game_date', 'season']], on='game_id', how='left')

        output_path = os.path.join(PROCESSED_DATA_DIR, "player_games_master.csv")
        print(f"Saving master dataset to {output_path}...")
        master_df.to_csv(output_path, index=False)
        print("\nMaster dataset creation complete!")

    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        if 'conn' in locals() and conn:
            conn.close()
            print("Database connection closed.")

if __name__ == "__main__":
    main()
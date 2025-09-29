import pandas as pd
import os
import numpy as np
import gc

def reduce_mem_usage(df, name):
    """
    Iterate through all the columns of a dataframe and modify the data type
    to reduce memory usage.
    """
    start_mem = df.memory_usage().sum() / 1024**2
    print(f'Memory usage of {name} is {start_mem:.2f} MB')

    for col in df.columns:
        col_type = df[col].dtype

        if col_type != object and col_type.name != 'category':
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)
            else:
                if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float16)
                elif c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
        elif col_type == 'object':
            # Check if the number of unique values is small enough for category type
            if len(df[col].unique()) / len(df[col]) < 0.5:
                df[col] = df[col].astype('category')

    end_mem = df.memory_usage().sum() / 1024**2
    print(f'Memory usage of {name} after optimization is: {end_mem:.2f} MB')
    print(f'Decreased by {100 * (start_mem - end_mem) / start_mem:.1f}%')

    return df

# --- 1. Load Data Incrementally and Merge Safely ---
raw_data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')

# Load the base dataframe
master_df = pd.read_csv(os.path.join(raw_data_path, 'Player Per Game.csv'))
master_df = reduce_mem_usage(master_df, 'Player Per Game')

# Load, select specific columns, and merge season info
season_info_df = pd.read_csv(os.path.join(raw_data_path, 'Player Season Info.csv'))
season_info_df = reduce_mem_usage(season_info_df, 'Player Season Info')
season_info_to_merge = season_info_df[['season', 'player_id', 'experience']]
master_df = pd.merge(master_df, season_info_to_merge, on=['season', 'player_id'], how='left')
del season_info_df, season_info_to_merge
gc.collect()

# Load, select specific columns, and merge advanced stats
advanced_df = pd.read_csv(os.path.join(raw_data_path, 'Advanced.csv'))
advanced_df = reduce_mem_usage(advanced_df, 'Advanced')
# Get a list of columns that are in advanced_df but not in master_df, besides the keys
advanced_new_cols = ['season', 'player_id'] + list(set(advanced_df.columns) - set(master_df.columns))
advanced_to_merge = advanced_df[advanced_new_cols]
master_df = pd.merge(master_df, advanced_to_merge, on=['season', 'player_id'], how='left')
del advanced_df, advanced_to_merge
gc.collect()

print("\nSuccessfully merged all dataframes.")
print(f"Shape of final merged dataframe: {master_df.shape}")
master_df = reduce_mem_usage(master_df, 'Master DF')

# --- 2. Filter for Modern Era ---
modern_era_df = master_df[master_df['season'] >= 2000].copy()
del master_df
gc.collect()

print(f"\nDataset shape after filtering for modern era (2000+): {modern_era_df.shape}")

# --- 3. Investigate Missing Values ---
print("\n--- Missing Value Investigation (Modern Era) ---")

missing_values = modern_era_df.isnull().sum()
missing_percent = (missing_values / len(modern_era_df)) * 100

missing_info = pd.DataFrame({'missing_count': missing_values, 'missing_percent': missing_percent})
missing_info = missing_info[missing_info['missing_count'] > 0].sort_values(by='missing_percent', ascending=False)

if missing_info.empty:
    print("No missing values found in the modern era dataset.")
else:
    print(missing_info)

    print("\n--- Sampling Rows with Missing Values ---")
    for column in missing_info.index:
        print(f"\n--- Column: '{column}' (Missing: {missing_info.loc[column, 'missing_percent']:.2f}%) ---")
        sample_rows = modern_era_df[modern_era_df[column].isnull()].head(min(3, len(modern_era_df[modern_era_df[column].isnull()]))) 
        
        display_cols = ['player', 'season', 'team', 'g', 'mp_per_game', column]
        
        if column == 'x3p_percent' and 'x3pa_per_game' in modern_era_df.columns:
            display_cols.append('x3pa_per_game')
        if column == 'ft_percent' and 'fta_per_game' in modern_era_df.columns:
            display_cols.append('fta_per_game')
        if column in ['usg_percent', 'per', 'ws'] and 'mp' in modern_era_df.columns:
             display_cols.append('mp')

        existing_display_cols = [c for c in display_cols if c in modern_era_df.columns]
        print(sample_rows[existing_display_cols])

# --- 4. Apply Imputation Strategy ---
print("\nApplying fillna(0) strategy to all columns...")
for col in modern_era_df.columns:
    if modern_era_df[col].dtype.name in ['float16', 'float32', 'float64']:
        modern_era_df[col] = modern_era_df[col].fillna(0)

print("Missing values after imputation:")
print(modern_era_df.isnull().sum().sum())

# --- 5. Calculate Fantasy Points ---
print("\nCalculating fantasy points...")

import json

with open('scoring_rules.json', 'r') as f:
    scoring_rules = json.load(f)

# Calculate fantasy points
modern_era_df['fantasy_points_per_game'] = (
    modern_era_df['pts_per_game'] * scoring_rules.get('PTS', 0) +
    modern_era_df['trb_per_game'] * scoring_rules.get('REB', 0) +
    modern_era_df['ast_per_game'] * scoring_rules.get('AST', 0) +
    modern_era_df['stl_per_game'] * scoring_rules.get('STL', 0) +
    modern_era_df['blk_per_game'] * scoring_rules.get('BLK', 0) +
    modern_era_df['tov_per_game'] * scoring_rules.get('TOV', 0) +
    modern_era_df['x3p_per_game'] * scoring_rules.get('FG3M', 0)
    # Note: Double-doubles, triple-doubles, and bonuses would require more complex logic
    # based on game-level data, not season averages. We will ignore these for now.
)

print("Fantasy points calculated. Sample:")
print(modern_era_df[['player', 'season', 'pts_per_game', 'trb_per_game', 'ast_per_game', 'fantasy_points_per_game']].head())

# --- 6. Save Processed Data ---
processed_data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')
if not os.path.exists(processed_data_path):
    os.makedirs(processed_data_path)

output_path = os.path.join(processed_data_path, 'player_master.csv')
modern_era_df.to_csv(output_path, index=False)

print(f"\nProcessed data saved to: {output_path}")

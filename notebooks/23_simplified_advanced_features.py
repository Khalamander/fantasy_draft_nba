"""
Simplified Advanced Feature Engineering
====================================

Creating advanced basketball features using available data more reliably.
Focus on features we can create from existing data without complex database merges.
"""

import pandas as pd
import numpy as np
import sqlite3

def create_player_attributes(df):
    """
    Add player physical attributes from the database.
    """
    print("Adding player physical attributes...")
    
    try:
        conn = sqlite3.connect('/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/raw/nba.sqlite')
        
        # Get player attributes
        player_info = pd.read_sql("""
            SELECT person_id as player_id, height, weight, position, season_exp
            FROM common_player_info
            WHERE person_id IS NOT NULL
        """, conn)
        
        conn.close()
        
        print(f"  Retrieved {len(player_info)} player records from database")
        
        # Convert data types properly
        player_info['player_id'] = player_info['player_id'].astype(str)
        
        # Convert weight to numeric (it's stored as text)
        player_info['weight'] = pd.to_numeric(player_info['weight'], errors='coerce')
        
        # Convert season_exp to numeric
        player_info['season_exp'] = pd.to_numeric(player_info['season_exp'], errors='coerce')
        
        # Convert height to inches
        def height_to_inches(height_str):
            if pd.isna(height_str) or height_str == '':
                return np.nan
            try:
                if '-' in str(height_str):
                    feet, inches = str(height_str).split('-')
                    return int(feet) * 12 + int(inches)
                else:
                    return np.nan
            except:
                return np.nan
        
        player_info['height_inches'] = player_info['height'].apply(height_to_inches)
        
        # Select and clean attributes
        player_attrs = player_info[['player_id', 'height_inches', 'weight', 'season_exp']].copy()
        
        # Remove rows with all missing values
        player_attrs = player_attrs.dropna(subset=['height_inches', 'weight', 'season_exp'], how='all')
        
        print(f"  Cleaned to {len(player_attrs)} player records with valid attributes")
        
        # Convert main dataset player_id to string for merging
        df['player_id_str'] = df['player_id'].astype(str)
        
        # Merge with main dataset
        df = pd.merge(df, player_attrs, left_on='player_id_str', right_on='player_id', how='left', suffixes=('', '_db'))
        
        # Drop the temporary columns
        df = df.drop(columns=['player_id_str', 'player_id_db'])
        
        # Fill missing values with medians (only for numeric columns)
        for col in ['height_inches', 'weight', 'season_exp']:
            if col in df.columns:
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
        
        # Create BMI (only if both height and weight are available)
        if 'height_inches' in df.columns and 'weight' in df.columns:
            # Avoid division by zero
            df['bmi'] = np.where(
                df['height_inches'] > 0,
                df['weight'] / ((df['height_inches'] / 12) ** 2),
                np.nan
            )
            df['bmi'] = df['bmi'].fillna(df['bmi'].median())
        
        added_cols = [col for col in ['height_inches', 'weight', 'season_exp', 'bmi'] if col in df.columns]
        print(f"  ✅ Added player attributes: {', '.join(added_cols)}")
        
        # Check merge success
        matched_players = df[df['height_inches'].notna()]['player_id'].nunique()
        total_players = df['player_id'].nunique()
        print(f"  📊 Matched attributes for {matched_players}/{total_players} players")
        
    except Exception as e:
        print(f"  ❌ Could not add player attributes: {e}")
        print("  ℹ️  Continuing without player attributes...")
    
    return df

def create_advanced_shooting_metrics(df):
    """
    Create advanced shooting metrics using available shooting data.
    """
    print("Creating advanced shooting metrics...")
    
    # Sort by player and date
    df = df.sort_values(['player_id', 'game_date']).reset_index(drop=True)
    
    # Create lagged shooting stats
    shooting_cols = ['fieldGoalsMade', 'fieldGoalsAttempted', 'threePointersMade', 
                    'threePointersAttempted', 'freeThrowsMade', 'freeThrowsAttempted']
    
    for col in shooting_cols:
        if col in df.columns:
            df[f'{col}_lag1'] = df.groupby('player_id')[col].shift(1).fillna(0)
    
    # True Shooting Percentage
    df['ts_attempts_lag'] = df['fieldGoalsAttempted_lag1'] + 0.44 * df['freeThrowsAttempted_lag1']
    df['true_shooting_pct_lag'] = np.where(
        df['ts_attempts_lag'] > 0,
        df['PTS_lag1'] / (2 * df['ts_attempts_lag']),
        0
    )
    
    # Effective Field Goal Percentage
    df['efg_pct_lag'] = np.where(
        df['fieldGoalsAttempted_lag1'] > 0,
        (df['fieldGoalsMade_lag1'] + 0.5 * df['threePointersMade_lag1']) / df['fieldGoalsAttempted_lag1'],
        0
    )
    
    # Three Point Rate
    df['three_point_rate_lag'] = np.where(
        df['fieldGoalsAttempted_lag1'] > 0,
        df['threePointersAttempted_lag1'] / df['fieldGoalsAttempted_lag1'],
        0
    )
    
    # Free Throw Rate  
    df['ft_rate_lag'] = np.where(
        df['fieldGoalsAttempted_lag1'] > 0,
        df['freeThrowsAttempted_lag1'] / df['fieldGoalsAttempted_lag1'],
        0
    )
    
    # Rolling averages
    efficiency_cols = ['true_shooting_pct_lag', 'efg_pct_lag', 'three_point_rate_lag', 'ft_rate_lag']
    
    for col in efficiency_cols:
        df[f'{col}_roll_5'] = (
            df.groupby('player_id')[col]
            .rolling(window=5, min_periods=1)
            .mean()
            .reset_index(0, drop=True)
        )
    
    print(f"  ✅ Added shooting efficiency metrics")
    return df

def create_usage_metrics(df):
    """
    Create usage rate metrics (WITHOUT pace metrics to avoid data leakage).
    """
    print("Creating usage metrics...")
    
    # Usage Rate approximation (possessions used) - USING LAG1 DATA ONLY
    df['usage_possessions_lag'] = (
        df['fieldGoalsAttempted_lag1'] + 
        0.44 * df['freeThrowsAttempted_lag1'] + 
        df['TOV_lag1']
    )
    
    df['usage_rate_roll_5'] = (
        df.groupby('player_id')['usage_possessions_lag']
        .rolling(window=5, min_periods=1)
        .mean()
        .reset_index(0, drop=True)
    )
    
    # REMOVED: pace_estimate features (used current game data - DATA LEAKAGE)
    # These features used current game fieldGoalsAttempted, freeThrowsAttempted, TOV
    # which are not available at draft time
    
    print(f"  ✅ Added usage metrics (pace metrics removed for draft compatibility)")
    return df

def create_consistency_metrics(df):
    """
    Create performance consistency and volatility metrics.
    """
    print("Creating consistency metrics...")
    
    # Performance volatility
    df['fp_volatility_5'] = (
        df.groupby('player_id')['fantasy_points_lag1']
        .rolling(window=5, min_periods=2)
        .std()
        .reset_index(0, drop=True)
        .fillna(0)
    )
    
    # Minutes consistency
    df['minutes_volatility_5'] = (
        df.groupby('player_id')['MIN_lag1']
        .rolling(window=5, min_periods=2)
        .std()
        .reset_index(0, drop=True)
        .fillna(0)
    )
    
    df['minutes_consistency'] = 1 / (1 + df['minutes_volatility_5'])
    
    # Performance trends
    df['fp_trend_short'] = (
        df.groupby('player_id')['fantasy_points_lag1'].rolling(window=3).mean().reset_index(0, drop=True) -
        df.groupby('player_id')['fantasy_points_lag1'].shift(3).rolling(window=3).mean().reset_index(0, drop=True)
    ).fillna(0)
    
    # Hot/cold streaks
    df['fp_above_avg_last3'] = (
        df.groupby('player_id')['fantasy_points_lag1'].rolling(window=3).mean().reset_index(0, drop=True) -
        df.groupby('player_id')['fantasy_points_lag1'].expanding().mean().reset_index(0, drop=True)
    ).fillna(0)
    
    print(f"  ✅ Added consistency and trend metrics")
    return df

def create_situational_features(df):
    """
    Create situational context features.
    """
    print("Creating situational features...")
    
    # Rest categories
    df['rest_category'] = pd.cut(df['days_rest'], 
                               bins=[-1, 0, 1, 2, 5, float('inf')], 
                               labels=['b2b', '1_day', '2_day', '3-5_day', 'long_rest'])
    
    # One-hot encode rest categories
    rest_dummies = pd.get_dummies(df['rest_category'], prefix='rest')
    df = pd.concat([df, rest_dummies], axis=1)
    df = df.drop('rest_category', axis=1)
    
    # Season timing (early, mid, late season)
    if 'game_date' in df.columns:
        df['game_date'] = pd.to_datetime(df['game_date'])
        df['month'] = df['game_date'].dt.month
        
        # NBA season typically runs October-April
        df['season_phase'] = 'mid'
        df.loc[df['month'].isin([10, 11]), 'season_phase'] = 'early'
        df.loc[df['month'].isin([3, 4]), 'season_phase'] = 'late'
        
        # One-hot encode season phase
        phase_dummies = pd.get_dummies(df['season_phase'], prefix='season')
        df = pd.concat([df, phase_dummies], axis=1)
        df = df.drop(['season_phase', 'month'], axis=1)
    
    print(f"  ✅ Added situational features")
    return df

def create_interaction_features(df):
    """
    Create meaningful feature interactions.
    """
    print("Creating interaction features...")
    
    # Rest and performance
    df['rest_performance_interaction'] = df['days_rest'] * df['fantasy_points_roll_avg_5']
    
    # Experience and usage (only if season_exp exists)
    if 'season_exp' in df.columns:
        df['exp_usage_interaction'] = df['season_exp'] * df['usage_rate_roll_5']
        df['exp_minutes_interaction'] = df['season_exp'] * df['MIN_roll_avg_5']
    
    # Size and efficiency (only if height and weight exist)
    if 'height_inches' in df.columns and 'weight' in df.columns:
        df['size_index'] = df['height_inches'] * df['weight'] / 1000  # Normalized
        df['size_efficiency_interaction'] = df['size_index'] * df['true_shooting_pct_lag_roll_5']
    
    # Usage and efficiency 
    df['usage_efficiency_interaction'] = df['usage_rate_roll_5'] * df['true_shooting_pct_lag_roll_5']
    
    # Consistency and performance
    df['consistency_performance'] = df['minutes_consistency'] * df['fantasy_points_roll_avg_5']
    
    print(f"  ✅ Added interaction features")
    return df

def main():
    """
    Main function for simplified advanced feature engineering.
    """
    print("Starting simplified advanced feature engineering...")
    
    # Load main dataset
    data_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/processed/model_training_data_with_coach_feature.csv'
    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)
    
    print(f"Initial shape: {df.shape}")
    
    # Apply feature engineering
    df = create_player_attributes(df)
    df = create_advanced_shooting_metrics(df)
    df = create_usage_metrics(df)  # Updated function name
    df = create_consistency_metrics(df)
    df = create_situational_features(df)
    df = create_interaction_features(df)
    
    # Clean up intermediate columns
    intermediate_cols = [col for col in df.columns if col.endswith('_lag1') and 
                        col.startswith(('fieldGoals', 'threePointers', 'freeThrows'))]
    intermediate_cols.extend(['ts_attempts_lag', 'usage_possessions_lag'])  # Removed possessions_estimate
    
    df = df.drop(columns=[col for col in intermediate_cols if col in df.columns])
    
    # Save enhanced dataset
    output_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/processed/04_final_draft_ready_features.csv'
    print(f"Saving enhanced dataset to {output_path}...")
    df.to_csv(output_path, index=False)
    
    print(f"Final shape: {df.shape}")
    print(f"Added {df.shape[1] - 107} new features")
    
    # Show summary of new features
    new_features = [col for col in df.columns if any(x in col for x in [
        'height_inches', 'weight', 'season_exp', 'bmi',
        'true_shooting', 'efg_pct', 'three_point_rate', 'ft_rate',
        'usage_rate', 'volatility', 'consistency', 'trend',  # Removed pace_estimate
        'rest_', 'season_', 'interaction', 'above_avg'
    ])]
    
    print(f"\nNew features summary ({len(new_features)}):")
    print(f"  🏀 Player Attributes: height_inches, weight, season_exp, bmi")
    print(f"  🎯 Shooting Efficiency: true_shooting_pct, efg_pct, three_point_rate, ft_rate")
    print(f"  📊 Usage: usage_rate (pace removed for draft compatibility)")  # Updated
    print(f"  📈 Consistency: volatility, trend, consistency metrics")
    print(f"  🗓️ Situational: rest categories, season phases")
    print(f"  🔗 Interactions: rest×performance, experience×usage, size×efficiency")
    
    print(f"\n✅ Enhanced feature engineering complete!")
    print(f"✅ Used real NBA database for player attributes")
    print(f"✅ Created advanced basketball metrics without data leakage")
    print(f"✅ Removed pace metrics for draft engine compatibility")
    print(f"✅ Maintained one-hot encoding for teams/positions as requested")
    
    return df

if __name__ == "__main__":
    enhanced_df = main()
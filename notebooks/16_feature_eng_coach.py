
import pandas as pd
import numpy as np

# --- 0. File Paths ---
main_data_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/processed/model_training_data_with_teams.csv'
coy_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/raw/csv/NBA_coach_of_the_year.csv'
head_coaches_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/raw/csv/NBA_head_coaches.csv'
team_details_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/raw/csv/team_details.csv'
output_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/processed/model_training_data_with_coach_feature.csv'

# --- 1. Load Data ---
print("Loading datasets...")
df_main = pd.read_csv(main_data_path)
df_coy = pd.read_csv(coy_path)
df_hc = pd.read_csv(head_coaches_path)
df_teams = pd.read_csv(team_details_path, usecols=['nickname', 'abbreviation'])

# --- 2. Process Coach Data ---
print("Processing coach data...")

# Create a set of unique COY winners
coy_winners = set(df_coy['Coach'].unique())

# Create a mapping from (team_abbr, season) -> coach_name
coach_season_map = {}
for _, row in df_hc.iterrows():
    coach_name = row['Name']
    # Handle messy end season values like '-'
    try:
        start_year = int(row['Start season short'])
        end_year = int(row['End season short'])
    except (ValueError, TypeError):
        # If end year is not a number (e.g., '-'), assume they coached until the last season in our data
        end_year = df_main['season'].max()

    teams = [team.strip() for team in row['Teams'].split(',')]
    
    for season in range(start_year, end_year + 1):
        for team_abbr in teams:
            coach_season_map[(team_abbr, season)] = coach_name

# --- 3. Map Team Names to Abbreviations in Main DF ---
print("Mapping team names to abbreviations...")
# Rename for clarity
df_teams.rename(columns={'nickname': 'team_name', 'abbreviation': 'team_abbr'}, inplace=True)
df_main = pd.merge(df_main, df_teams, on='team_name', how='left')

# --- 4. Create the 'is_coach_of_the_year' Feature ---
print("Creating the 'is_coach_of_the_year' feature...")

def get_coach(row):
    return coach_season_map.get((row['team_abbr'], row['season']))

df_main['coach_name'] = df_main.apply(get_coach, axis=1)
df_main['is_coach_of_the_year'] = df_main['coach_name'].isin(coy_winners).astype(int)

# Clean up intermediate columns
df_main.drop(columns=['team_name', 'team_abbr', 'coach_name'], inplace=True)

# --- 5. Save Final Dataset ---
print(f"Saving final dataset to {output_path}...")

if 'is_coach_of_the_year' in df_main.columns:
    coy_count = df_main['is_coach_of_the_year'].sum()
    print(f"Feature created successfully. Found {coy_count} games played under a COY-winning coach.")
    df_main.to_csv(output_path, index=False)
    print("Successfully saved the final dataset.")
else:
    print("Error: Feature creation failed.")

print("\nAdvanced feature engineering (Coach) complete.")

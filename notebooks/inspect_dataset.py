
import pandas as pd
import numpy as np

# Load the dataset
try:
    df = pd.read_csv('/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/processed/model_training_data_final.csv')
except Exception as e:
    print(f"Error loading CSV: {e}")
    exit()

print("Analyzing dataset for 'unknown' values and potential team name columns...")
print("="*50)

# Find columns with 'unknown' values
unknown_cols = []
for col in df.columns:
    if df[col].dtype == 'object':
        # Check for the literal string 'unknown' (case-insensitive) in any cell of the column
        if df[col].str.contains('unknown', case=False, na=False).any():
            unknown_cols.append(col)

if unknown_cols:
    print("\nFound columns containing 'unknown':")
    for col in unknown_cols:
        print(f"- {col}")
else:
    print("\nNo columns containing 'unknown' were found.")

# Heuristic to find columns that might contain team names
# Looking for object columns with a relatively low number of unique values.
team_name_candidates = []
for col in df.select_dtypes(include=['object']).columns:
    unique_count = df[col].nunique()
    if 1 < unique_count < 40: # NBA has 30 teams, so this is a reasonable range
        team_name_candidates.append(col)

if team_name_candidates:
    print("\nFound potential team name columns (low number of unique string values):")
    for col in team_name_candidates:
        print(f"- {col}")
        # print(f"  Unique values: {df[col].unique().tolist()}")
else:
    print("\nNo potential team name columns were found based on heuristics.")

print("\n" + "="*50)
print("Detailed view of problematic columns:")
print("="*50)

# Print unique values for the identified columns
if unknown_cols:
    print("\nUnique values in 'unknown' columns:")
    for col in unknown_cols:
        print(f"--- Column: {col} ---")
        try:
            print(df[col].value_counts())
        except Exception as e:
            print(f"Could not display value counts for {col}: {e}")
        print("-"*20)

if team_name_candidates:
    print("\nUnique values in potential team name columns:")
    for col in team_name_candidates:
        print(f"--- Column: {col} ---")
        try:
            print(df[col].value_counts())
        except Exception as e:
            print(f"Could not display value counts for {col}: {e}")
        print("-"*20)

print("\nAnalysis complete.")


import pandas as pd

# Path to the file
file_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/raw/csv/common_player_info.csv'

# Load the CSV
try:
    df = pd.read_csv(file_path)
except Exception as e:
    print(f"Error loading {file_path}: {e}")
    exit()

# --- Analyze the 'position' column ---
position_col = 'position'

if position_col in df.columns:
    print(f"Analyzing the '{position_col}' column in {file_path}:")
    
    # Check for null or NA values
    null_count = df[position_col].isnull().sum()
    print(f"\nNumber of null/missing values: {null_count}")
    
    # Check for 'Unknown' values (case-insensitive)
    unknown_count = df[position_col].str.contains('unknown', case=False, na=False).sum()
    print(f"Number of 'Unknown' values: {unknown_count}")
    
    # Display unique values and their counts
    print("\nUnique values distribution:")
    print(df[position_col].value_counts())
    
else:
    print(f"Error: Column '{position_col}' not found in the file.")


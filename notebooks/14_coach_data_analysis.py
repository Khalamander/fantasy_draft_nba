
import pandas as pd

# Define file paths
coy_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/raw/csv/NBA_coach_of_the_year.csv'
head_coaches_path = '/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/raw/csv/NBA_head_coaches.csv'

print("--- Analyzing NBA_coach_of_the_year.csv ---")
try:
    df_coy = pd.read_csv(coy_path)
    print("File loaded successfully.")
    print("\nInfo:")
    df_coy.info()
    print("\nFirst 5 rows:")
    print(df_coy.head())
except Exception as e:
    print(f"Error loading or analyzing file: {e}")

print("\n" + "="*50 + "\n")

print("--- Analyzing NBA_head_coaches.csv ---")
try:
    df_hc = pd.read_csv(head_coaches_path)
    print("File loaded successfully.")
    print("\nInfo:")
    df_hc.info()
    print("\nFirst 5 rows:")
    print(df_hc.head())
except Exception as e:
    print(f"Error loading or analyzing file: {e}")


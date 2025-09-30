import pandas as pd
import os

# --- 1. Load a Sample of the Play By Play Data ---
raw_data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')
pbp_path = os.path.join(raw_data_path, 'Player Play By Play.csv')

print(f"Loading a sample chunk from {pbp_path}...")

# Read the file in chunks to avoid memory issues
# We only need the first chunk to inspect the structure
try:
    chunk_iter = pd.read_csv(pbp_path, chunksize=100000)
    first_chunk = next(chunk_iter)

    print("\nSuccessfully loaded a sample chunk.")
    print(f"Shape of the chunk: {first_chunk.shape}")

    # --- 2. Inspect the Chunk ---
    print("\n[Dataframe Info]")
    # Create a buffer to capture the info() output
    import io
    buffer = io.StringIO()
    first_chunk.info(buf=buffer)
    print(buffer.getvalue())

    print("\n[First 5 Rows]")
    print(first_chunk.head())

    # --- 3. Preliminary Analysis ---
    print("\n[Preliminary Analysis]")
    required_cols = ['game_id', 'player_id', 'event_type']
    if all(col in first_chunk.columns for col in required_cols):
        print("The file appears to contain the necessary columns for game-by-game analysis ('game_id', 'player_id', 'event_type').")
        print("\nSample of event types:")
        print(first_chunk['event_type'].value_counts().head(10))
    else:
        print("The file does NOT seem to contain the expected columns for game-by-game analysis.")

except StopIteration:
    print("The file is empty.")
except FileNotFoundError:
    print(f"Error: The file was not found at {pbp_path}")
except Exception as e:
    print(f"An error occurred: {e}")

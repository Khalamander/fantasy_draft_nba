
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

def analyze_model_with_shap(model_path, data_path, output_path):
    """
    Analyzes an XGBoost model using SHAP to understand feature importance.

    Args:
        model_path (str): Path to the trained XGBoost model (.joblib).
        data_path (str): Path to the training data (.csv).
        output_path (str): Path to save the SHAP summary plot.
    """
    print("Loading model and data...")
    model = joblib.load(model_path)
    df = pd.read_csv(data_path)

    # Separate target variable
    X = df.drop("fantasy_points_target", axis=1)
    y = df["fantasy_points_target"]

    # Handle non-numeric columns (e.g., one-hot encoding)
    X_encoded = pd.get_dummies(X, drop_first=True)
    
    # Align columns - crucial for models trained on different feature sets
    # This step is simplified; a more robust solution might be needed if feature sets differ significantly
    model_features = model.get_booster().feature_names
    X_aligned = X_encoded.reindex(columns=model_features, fill_value=0)


    print("Calculating SHAP values...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_aligned)

    print(f"Saving SHAP summary plot to {output_path}...")
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_aligned, plot_type="bar", show=False)
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    
    print(f"Saving SHAP beeswarm plot...")
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_aligned, show=False)
    plt.savefig(output_path.replace(".png", "_beeswarm.png"), bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    MODEL_PATH = "/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/models/xgb_model_advanced_v1.joblib"
    DATA_PATH = "/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/data/processed/model_training_data_advanced.csv"
    OUTPUT_PATH = "/Users/khaledalikhan/Desktop/Projects/fantasy_draft_model/notebooks/shap_summary.png"
    
    analyze_model_with_shap(MODEL_PATH, DATA_PATH, OUTPUT_PATH)

    print("SHAP analysis complete.")

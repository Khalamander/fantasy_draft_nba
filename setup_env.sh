#!/bin/bash
# Setup script for NBA Fantasy Draft Model

echo "🏀 NBA Fantasy Draft Model - Environment Setup"
echo "=============================================="

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found. Please run the setup commands first."
    exit 1
fi

# Activate virtual environment
echo "✅ Activating virtual environment..."
source venv/bin/activate

echo "✅ Environment activated successfully!"
echo ""
echo "📦 Available commands:"
echo "  jupyter notebook    - Start Jupyter Notebook"
echo "  jupyter lab         - Start JupyterLab"
echo "  python              - Run Python with all packages"
echo ""
echo "📁 Important files:"
echo "  notebooks/99_final_model_evaluation.ipynb - Final model evaluation"
echo "  data/processed/04_final_draft_ready_features.csv - Final dataset"
echo "  models/ - Saved model artifacts"
echo ""
echo "🎯 To run the final notebook:"
echo "  jupyter notebook notebooks/99_final_model_evaluation.ipynb"
echo ""
echo "Type 'deactivate' when finished to exit the virtual environment."
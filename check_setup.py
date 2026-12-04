#!/usr/bin/env python3
"""
Setup Verification Script
=========================
Checks that all dependencies and components are properly installed.
"""

import sys
import os

sys.path.insert(0, 'src')

def check_import(module_name, package_name=None):
    """Check if a module can be imported."""
    try:
        __import__(module_name)
        return True, None
    except ImportError as e:
        return False, str(e)

def main():
    print("=" * 60)
    print("ACME LABS FORECASTING PLATFORM - SETUP CHECK")
    print("=" * 60)
    print()
    
    # Core dependencies
    print("1. Core Dependencies:")
    core_deps = [
        ('pandas', 'pandas'),
        ('numpy', 'numpy'),
        ('sklearn', 'scikit-learn'),
        ('torch', 'torch'),
        ('prophet', 'prophet'),
        ('streamlit', 'streamlit'),
        ('ollama', 'ollama'),
    ]
    
    all_ok = True
    for module, package in core_deps:
        ok, err = check_import(module)
        status = "✓" if ok else "✗"
        print(f"   {status} {module}")
        if not ok:
            print(f"      Install with: pip install {package}")
            all_ok = False
    
    print()
    
    # Project modules
    print("2. Project Modules:")
    project_modules = [
        'preprocessing.weekly_adapter',
        'forecasting.weekly_forecaster',
        'forecasting.types',
        'forecasting.metrics',
        'agents.forecasting_agents',
        'agents.master_orchestrator',
        'utils.llm_client',
    ]
    
    for module in project_modules:
        ok, err = check_import(module)
        status = "✓" if ok else "✗"
        print(f"   {status} {module}")
        if not ok:
            print(f"      Error: {err}")
            all_ok = False
    
    print()
    
    # Data files
    print("3. Data Files:")
    data_files = [
        'datasets/Test_forecasting - Hoja 1.csv',
        'datasets/retail_store_inventory.csv',
    ]
    
    for path in data_files:
        exists = os.path.exists(path)
        status = "✓" if exists else "✗"
        print(f"   {status} {path}")
    
    print()
    
    # Ollama check
    print("4. Ollama LLM:")
    try:
        import ollama
        models = ollama.list()
        model_names = [m['name'] for m in models.get('models', [])]
        if model_names:
            print(f"   ✓ Ollama running with models: {', '.join(model_names[:5])}")
        else:
            print("   ⚠ Ollama running but no models installed")
            print("      Run: ollama pull qwen2.5:7b")
    except Exception as e:
        print(f"   ✗ Ollama not available: {e}")
        print("      Install from: https://ollama.ai")
    
    print()
    
    # Quick functionality test
    print("5. Quick Functionality Test:")
    try:
        from preprocessing.weekly_adapter import load_weekly_stock_data
        df = load_weekly_stock_data('datasets/Test_forecasting - Hoja 1.csv')
        print(f"   ✓ Data loading: {len(df)} rows, {df['product_id'].nunique()} products")
    except Exception as e:
        print(f"   ✗ Data loading failed: {e}")
    
    try:
        from forecasting.weekly_forecaster import WeeklyForecaster
        forecaster = WeeklyForecaster()
        print("   ✓ Forecaster initialization")
    except Exception as e:
        print(f"   ✗ Forecaster failed: {e}")
    
    print()
    print("=" * 60)
    if all_ok:
        print("✓ All checks passed! Ready to run.")
        print()
        print("To start the Streamlit app:")
        print("   cd frontend && streamlit run app.py")
        print()
        print("To run CLI forecast:")
        print("   python src/run_weekly_forecast.py --data 'datasets/Test_forecasting - Hoja 1.csv'")
    else:
        print("✗ Some checks failed. Please install missing dependencies.")
    print("=" * 60)


if __name__ == '__main__':
    main()

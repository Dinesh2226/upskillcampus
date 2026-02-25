"""
Main Execution Script
Complete pipeline for bearing RUL prediction
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

# Import custom modules
from src.data_loader import BearingDataLoader
from src.preprocessing import SignalPreprocessor
from src.feature_extraction import FeatureExtractor
from src.health_indicator import HealthIndicatorBuilder
from src.model_training import RULPredictor
from src.visualization import Visualizer

def main():
    print("="*80)
    print("BEARING RUL PREDICTION - PREDICTIVE MAINTENANCE SYSTEM")
    print("="*80)
    
    # ========================================================================
    # STEP 1: CONFIGURATION
    # ========================================================================
    print("\nStep 1: Configuration")
    print("-"*80)
    
    # Paths
    DATA_PATH = 'data/raw'  # Update this path to your data location
    PROCESSED_PATH = 'data/processed'
    MODELS_PATH = 'data/models'
    
    # Create directories if they don't exist
    os.makedirs(PROCESSED_PATH, exist_ok=True)
    os.makedirs(MODELS_PATH, exist_ok=True)
    
    # Dataset configuration
    DATASET_NAME = '1st_test'  # Change to '2nd_test' or '3rd_test' as needed
    BEARING_CHANNEL = 4  # Channel 5 (index 4) for Bearing 3 in dataset 1
    
    # Sampling parameters
    SAMPLING_RATE = 20000  # 20 kHz
    
    # Feature selection for modeling
    FEATURE_COLUMNS = ['rms', 'std', 'kurtosis', 'skewness', 'crest_factor',
                      'peak_frequency', 'spectral_entropy', 'frequency_center']
    
    print(f"Dataset: {DATASET_NAME}")
    print(f"Bearing Channel: {BEARING_CHANNEL + 1}")
    print(f"Sampling Rate: {SAMPLING_RATE} Hz")
    
    # ========================================================================
    # STEP 2: DATA LOADING
    # ========================================================================
    print("\nStep 2: Data Loading")
    print("-"*80)
    
    loader = BearingDataLoader(DATA_PATH)
    
    try:
        file_df = loader.load_dataset(DATASET_NAME)
        print(f"Loaded {len(file_df)} files")
        print(f"Time range: {file_df['timestamp'].min()} to {file_df['timestamp'].max()}")
        
        # Load signals (limit for faster testing, remove limit for full run)
        signals = loader.load_all_signals(file_df, channel=BEARING_CHANNEL, limit=None)
        print(f"Loaded {len(signals)} signals")
        
    except FileNotFoundError:
        print(f"\nERROR: Data not found at {DATA_PATH}/{DATASET_NAME}")
        print("Please download the IMS bearing dataset and update DATA_PATH")
        print("\nCreating DEMO mode with synthetic data...")
        
        # Create synthetic data for demonstration
        num_samples = 500
        signals = []
        for i in range(num_samples):
            t = np.linspace(0, 1, 20480)
            degradation = i / num_samples
            noise = np.random.normal(0, 0.1 + degradation * 0.5, len(t))
            signal_data = np.sin(2 * np.pi * 60 * t) + noise
            signals.append(signal_data)
        
        file_df = pd.DataFrame({
            'time_index': range(num_samples),
            'filename': [f'synthetic_{i}.txt' for i in range(num_samples)]
        })
        
        print(f"Generated {len(signals)} synthetic signals for demonstration")
    
    # ========================================================================
    # STEP 3: PREPROCESSING
    # ========================================================================
    print("\nStep 3: Preprocessing Signals")
    print("-"*80)
    
    preprocessor = SignalPreprocessor(sampling_rate=SAMPLING_RATE)
    
    processed_signals = []
    print("Preprocessing signals...")
    for signal_data in tqdm(signals):
        processed = preprocessor.preprocess_signal(signal_data, 
                                                   remove_dc=True,
                                                   filter_signal=True,
                                                   normalize=True)
        processed_signals.append(processed)
    
    print(f"Preprocessed {len(processed_signals)} signals")
    
    # ========================================================================
    # STEP 4: FEATURE EXTRACTION
    # ========================================================================
    print("\nStep 4: Feature Extraction")
    print("-"*80)
    
    extractor = FeatureExtractor(sampling_rate=SAMPLING_RATE)
    
    features_list = []
    print("Extracting features...")
    for i, signal_data in enumerate(tqdm(processed_signals)):
        features = extractor.extract_all_features(signal_data)
        features['time_index'] = i
        features_list.append(features)
    
    # Create features DataFrame
    features_df = pd.DataFrame(features_list)
    print(f"\nExtracted {len(features_df.columns)} features")
    print(f"Feature names: {list(features_df.columns[:10])}...")
    
    # Save features
    features_path = os.path.join(PROCESSED_PATH, f'{DATASET_NAME}_features.csv')
    features_df.to_csv(features_path, index=False)
    print(f"Features saved to {features_path}")
    
    # ========================================================================
    # STEP 5: HEALTH INDICATOR CONSTRUCTION
    # ========================================================================
    print("\nStep 5: Health Indicator Construction")
    print("-"*80)
    
    hi_builder = HealthIndicatorBuilder()
    
    # Select key features for health indicator
    hi_features = ['rms', 'kurtosis', 'peak_frequency', 'spectral_entropy', 'crest_factor']
    health_indicator = hi_builder.create_weighted_health_indicator(features_df, hi_features)
    
    features_df['health_indicator'] = health_indicator
    print(f"Health indicator created (range: {health_indicator.min():.3f} to {health_indicator.max():.3f})")
    
    # ========================================================================
    # STEP 6: RUL LABELING
    # ========================================================================
    print("\nStep 6: RUL Labeling")
    print("-"*80)
    
    # Failure occurs at the last sample
    failure_index = len(features_df) - 1
    rul = hi_builder.calculate_rul(features_df, failure_index)
    
    features_df['rul'] = rul
    print(f"RUL calculated: max={rul.max()}, min={rul.min()}")
    
    # ========================================================================
    # STEP 7: MODEL TRAINING
    # ========================================================================
    print("\nStep 7: Model Training and Evaluation")
    print("-"*80)
    
    # Train multiple models
    model_types = ['linear', 'random_forest', 'svr']
    results = {}
    
    for model_type in model_types:
        print(f"\n--- {model_type.upper()} MODEL ---")
        
        # Initialize predictor
        predictor = RULPredictor(model_type=model_type)
        
        # Prepare data
        X_train, X_test, y_train, y_test = predictor.prepare_data(
            features_df, 
            rul, 
            feature_columns=FEATURE_COLUMNS,
            test_size=0.3
        )
        
        # Train model
        predictor.train(X_train, y_train)
        
        # Evaluate
        metrics, y_pred = predictor.evaluate(X_test, y_test)
        
        print(f"MAE:  {metrics['mae']:.2f}")
        print(f"RMSE: {metrics['rmse']:.2f}")
        print(f"R²:   {metrics['r2']:.4f}")
        
        # Save results
        results[model_type] = {
            'metrics': metrics,
            'y_test': y_test,
            'y_pred': y_pred,
            'predictor': predictor
        }
        
        # Save model
        model_path = os.path.join(MODELS_PATH, f'{model_type}_model.pkl')
        predictor.save_model(model_path)
    
    # ========================================================================
    # STEP 8: VISUALIZATION
    # ========================================================================
    print("\nStep 8: Visualization and Results")
    print("-"*80)
    
    visualizer = Visualizer()
    
    # Plot 1: Sample vibration signal
    print("Creating visualizations...")
    fig1 = visualizer.plot_signal(signals[0], title="Sample Vibration Signal")
    plt.savefig(os.path.join(PROCESSED_PATH, 'signal_sample.png'), dpi=150)
    
    # Plot 2: Feature evolution
    key_features = ['rms', 'kurtosis', 'peak_frequency']
    fig2 = visualizer.plot_features_over_time(features_df, key_features, 
                                             title="Key Features Over Time")
    plt.savefig(os.path.join(PROCESSED_PATH, 'features_evolution.png'), dpi=150)
    
    # Plot 3: Health indicator
    fig3 = visualizer.plot_health_indicator(health_indicator, 
                                           title="Bearing Health Degradation")
    plt.savefig(os.path.join(PROCESSED_PATH, 'health_indicator.png'), dpi=150)
    
    # Plot 4: RUL predictions for best model
    best_model = max(results.keys(), key=lambda k: results[k]['metrics']['r2'])
    print(f"\nBest model: {best_model} (R² = {results[best_model]['metrics']['r2']:.4f})")
    
    fig4 = visualizer.plot_rul_prediction(
        results[best_model]['y_test'],
        results[best_model]['y_pred'],
        title=f"RUL Prediction - {best_model.upper()}"
    )
    plt.savefig(os.path.join(PROCESSED_PATH, 'rul_prediction.png'), dpi=150)
    
    # Plot 5: Model comparison
    metrics_dict = {k: v['metrics'] for k, v in results.items()}
    fig5 = visualizer.plot_model_comparison(metrics_dict)
    plt.savefig(os.path.join(PROCESSED_PATH, 'model_comparison.png'), dpi=150)
    
    print(f"\nVisualizations saved to {PROCESSED_PATH}")
    
    # ========================================================================
    # STEP 9: SUMMARY REPORT
    # ========================================================================
    print("\n" + "="*80)
    print("SUMMARY REPORT")
    print("="*80)
    
    print(f"\nDataset: {DATASET_NAME}")
    print(f"Total samples: {len(features_df)}")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"\nFeatures used: {len(FEATURE_COLUMNS)}")
    print(f"{FEATURE_COLUMNS}")
    
    print("\n" + "-"*80)
    print("MODEL PERFORMANCE COMPARISON")
    print("-"*80)
    print(f"{'Model':<20} {'MAE':<12} {'RMSE':<12} {'R²':<12}")
    print("-"*80)
    
    for model_name, result in results.items():
        metrics = result['metrics']
        print(f"{model_name:<20} {metrics['mae']:<12.2f} {metrics['rmse']:<12.2f} {metrics['r2']:<12.4f}")
    
    print("-"*80)
    print(f"\nBest Model: {best_model.upper()}")
    print(f"R² Score: {results[best_model]['metrics']['r2']:.4f}")
    
    print("\n" + "="*80)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"\nOutputs saved to:")
    print(f"  - Features: {PROCESSED_PATH}")
    print(f"  - Models: {MODELS_PATH}")
    print(f"  - Visualizations: {PROCESSED_PATH}")
    
    # Show plots
    plt.show()

if __name__ == "__main__":
    main()
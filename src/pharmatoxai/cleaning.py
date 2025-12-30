import pandas as pd
import numpy as np
from typing import Tuple, Dict, List
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import IsolationForest

class DataCleaner:
    """
    Simple modular cleaning for QSAR train/test datasets.
    Handles df_features with 'source' column (train/test).
    Each cleaning step is optional. Fully customizable ignore columns.
    """
    
    def __init__(self, 
                 smiles_col: str = 'smiles', 
                 target_col: str = 'target', 
                 ignore_cols: List[str] = None):
        self.smiles_col = smiles_col
        self.target_col = target_col
        # Flexible ignore columns
        default_ignore = [smiles_col, target_col, 'Scaffold', 'source']
        self.ignore_cols = ignore_cols or default_ignore
        if ignore_cols:
            self.ignore_cols = list(set(default_ignore + ignore_cols))  # unique
        self.results = {}
    
    def load_features(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
        """Load train+test into df_features with source column."""
        # Only numeric common features
        num_cols_train = train_df.select_dtypes(include=[np.number]).columns
        common_features = [col for col in num_cols_train if col in test_df.columns]
        feature_cols = [col for col in common_features if col not in self.ignore_cols]
        
        print(f"Common numeric features: {len(feature_cols)} (ignored {len(self.ignore_cols)} columns)")
        
        df_features = pd.concat([
            train_df[feature_cols].assign(source='train'),
            test_df[feature_cols].assign(source='test')
        ], ignore_index=True)
        
        self.results['feature_cols'] = feature_cols
        self.results['ignore_cols'] = self.ignore_cols
        return df_features
    
    def impute_median(self, df_features: pd.DataFrame) -> pd.DataFrame:
        """Impute with TRAIN median only (no data leakage)."""
        train_data = df_features[df_features['source']=='train']
        X_cols = train_data.columns.drop('source')
        
        for col in X_cols:
            median_val = train_data[col].median()
            df_features[col] = df_features[col].fillna(median_val)
        
        print("Median imputation from train completed")
        return df_features
    
    def variance_filter(self, df_features: pd.DataFrame, threshold: float = 0.01, apply: bool = True) -> pd.DataFrame:
        """Remove low variance features (optional)."""
        if not apply:
            return df_features
        
        X = df_features.drop('source', axis=1)
        selector = VarianceThreshold(threshold=threshold)
        X_filtered = selector.fit_transform(X)
        
        selected_cols = X.columns[selector.get_support()].tolist()
        df_filtered = pd.DataFrame(X_filtered, columns=selected_cols, index=df_features.index)
        df_filtered['source'] = df_features['source']
        
        print(f"Variance filter: {len(selected_cols)} from {len(X.columns)-1}")
        self.results['variance_kept'] = selected_cols
        return df_filtered
    
    def correlation_filter(self, df_features: pd.DataFrame, threshold: float = 0.95, apply: bool = True) -> pd.DataFrame:
        """Remove highly correlated features (optional)."""
        if not apply:
            return df_features
        
        X = df_features.drop('source', axis=1)
        corr_matrix = X.corr().abs()
        upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = [col for col in upper_tri.columns if any(upper_tri[col] > threshold)]
        
        df_filtered = X.drop(columns=to_drop)
        df_filtered['source'] = df_features['source']
        
        print(f"Corr filter: removed {len(to_drop)} correlated features")
        self.results['corr_dropped'] = to_drop
        return df_filtered
    
    def outlier_removal(self, df_features: pd.DataFrame, contamination: float = 0.05, apply: bool = True) -> pd.DataFrame:
        """Remove outliers from TRAIN only (optional, no test contamination)."""
        if not apply:
            return df_features
        
        train_data = df_features[df_features['source']=='train'].drop('source', axis=1)
        iso = IsolationForest(contamination=contamination, random_state=42)
        outlier_labels = iso.fit_predict(train_data)
        inlier_mask = outlier_labels == 1
        
        # Keep test intact, filter only train
        df_clean = df_features[df_features['source'] != 'train'].copy()
        train_clean = df_features[df_features['source']=='train'].iloc[inlier_mask]
        df_clean = pd.concat([df_clean, train_clean], ignore_index=True)
        
        print(f"Outliers: removed {contamination*100:.0f}% from train only")
        return df_clean
    
    def run_pipeline(self, 
                    df_features: pd.DataFrame,
                    impute: bool = True,
                    variance: bool = True,
                    correlation: bool = True,
                    outliers: bool = True,
                    var_thresh: float = 0.01,
                    corr_thresh: float = 0.95) -> Tuple[pd.DataFrame, Dict]:
        """
        Complete but modular pipeline. Every step optional.
        """
        df = df_features.copy()
        
        # Logical order: outliers → impute → filters
        if outliers:
            df = self.outlier_removal(df)
        
        if impute:
            df = self.impute_median(df)
        
        if variance:
            df = self.variance_filter(df, var_thresh)
        
        if correlation:
            df = self.correlation_filter(df, corr_thresh)
        
        # Return clean train/test splits
        train_clean = df[df['source']=='train'].drop('source', axis=1)
        test_clean = df[df['source']=='test'].drop('source', axis=1)
        
        results = {
            'train_clean': train_clean,
            'test_clean': test_clean,
            'final_features': train_clean.columns.tolist(),
            **self.results
        }
        
        print("Pipeline completed")
        print(f"Final train: {train_clean.shape}")
        print(f"Final test: {test_clean.shape}")
        
        return df, results

# Example usage:

"""
from pharmatoxai.cleaning import DataCleaner

cleaner = QSARDataCleaner(smiles_col='SMILES', target_col='Activity')
df_features = cleaner.load_features(train_df, test_df)
df_clean, results = cleaner.run_pipeline(df_features, impute=True, variance=True, correlation=True, outliers=True)




"""
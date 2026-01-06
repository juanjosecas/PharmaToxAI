"""
PharmaToxAI - A modular QSAR/ADMET framework for drug discovery.

Licensed under the MIT License.

This package provides tools for data loading, preprocessing, descriptor calculation,
exploratory data analysis, model training, evaluation, and applicability domain assessment.

PharmaToxAI is designed to be flexible and extensible, allowing users to build
custom QSAR/ADMET modeling pipelines with ease.
"""

from importlib import import_module
from typing import Dict


_EXPORTS: Dict[str, str] = {
    "detect_separator": "pharmatoxai.data_io",
    "load_csv_tsv": "pharmatoxai.data_io",
    "load_data": "pharmatoxai.data_io",
    "validate_dataframe": "pharmatoxai.data_io",
    "PharmaToxCurator": "pharmatoxai.curation",
    "stdsmi": "pharmatoxai.curation",
    "deduplicate_smiles": "pharmatoxai.curation",
    "remove_outliers": "pharmatoxai.curation",
    "calculate_custom_descriptors": "pharmatoxai.featurization",
    "calculate_2d_descriptors": "pharmatoxai.featurization",
    "calculate_all_rdkit_2d_descriptors": "pharmatoxai.featurization",
    "calculate_descriptors_dataframe": "pharmatoxai.featurization",
    "get_lipinski_violations": "pharmatoxai.featurization",
    "generate_morgan_fingerprints": "pharmatoxai.featurization",
    "generate_maccs_fingerprints": "pharmatoxai.featurization",
    "generate_fmorgan_fingerprints_list": "pharmatoxai.featurization",
    "generate_fmaccs_fingerprints_list": "pharmatoxai.featurization",
    "generate_fingerprints_dataframe": "pharmatoxai.featurization",
    "calculate_jaccard_distance": "pharmatoxai.featurization",
    "remove_columns": "pharmatoxai.feature_cleaning",
    "remove_nan_inf": "pharmatoxai.feature_cleaning",
    "remove_low_variance": "pharmatoxai.feature_cleaning",
    "remove_correlated": "pharmatoxai.feature_cleaning",
    "clean_vif": "pharmatoxai.feature_cleaning",
    "clean_descriptors": "pharmatoxai.feature_cleaning",
    "DataCleaner": "pharmatoxai.feature_cleaning",
    "random_split": "pharmatoxai.splitting",
    "stratified_split": "pharmatoxai.splitting",
    "scaffold_split": "pharmatoxai.splitting",
    "split_dataset": "pharmatoxai.splitting",
    "scaffold_overlap": "pharmatoxai.splitting",
    "tanimoto_distance": "pharmatoxai.splitting",
    "get_default_params": "pharmatoxai.training",
    "train_model": "pharmatoxai.training",  # Legacy name, kept for backward compatibility
    "train_regression_model": "pharmatoxai.training",
    "train_qsar_model": "pharmatoxai.training",
    "train_multiple_models": "pharmatoxai.training",
    "create_ensemble": "pharmatoxai.training",
    "ensemble_predict_with_interval": "pharmatoxai.training",
    "train_classification_model": "pharmatoxai.training_classification",
    "train_model_classification": "pharmatoxai.training_classification",
    "get_default_params_classification": "pharmatoxai.training_classification",
    "grid_search_cv_classification": "pharmatoxai.training_classification",
    "cross_validate_classification": "pharmatoxai.training_classification",
    "save_classification_experiment": "pharmatoxai.training_classification",
    "load_classification_experiment": "pharmatoxai.training_classification",
    "concordance_correlation_coefficient": "pharmatoxai.evaluation",
    "calculate_metrics": "pharmatoxai.evaluation",
    "evaluate_model": "pharmatoxai.evaluation",
    "calculate_classification_metrics": "pharmatoxai.evaluation_classification",
    "evaluate_classification_model": "pharmatoxai.evaluation_classification",
    "get_confusion_matrix": "pharmatoxai.evaluation_classification",
    "classification_report_extended": "pharmatoxai.evaluation_classification",
    "print_classification_report": "pharmatoxai.evaluation_classification",
    "calculate_roc_curve": "pharmatoxai.evaluation_classification",
    "calculate_precision_recall_curve": "pharmatoxai.evaluation_classification",
    "optimal_threshold_roc": "pharmatoxai.evaluation_classification",
    "optimal_threshold_f1": "pharmatoxai.evaluation_classification",
    "sensitivity_specificity": "pharmatoxai.evaluation_classification",
    "classification_calibration_curve": "pharmatoxai.evaluation_classification",
    "brier_score": "pharmatoxai.evaluation_classification",
    "multiclass_metrics": "pharmatoxai.evaluation_classification",
    "classification_threshold_analysis": "pharmatoxai.evaluation_classification",
    "expected_calibration_error": "pharmatoxai.evaluation_classification",
    "scale_train_test": "pharmatoxai.evaluation",
    "hotelling_T2": "pharmatoxai.evaluation",
    "mahalanobis2_robust": "pharmatoxai.evaluation",
    "knn_mean_distance": "pharmatoxai.evaluation",
    "calibrate_ad_thresholds": "pharmatoxai.evaluation",
    "applicability_domain_flags": "pharmatoxai.evaluation",
    "applicability_domain": "pharmatoxai.evaluation",
    "prediction_interval_from_ensemble": "pharmatoxai.evaluation",
    "classification_metrics": "pharmatoxai.evaluation",
    "configure_columns": "pharmatoxai.eda",
    "basic_counts": "pharmatoxai.eda",
    "target_summary": "pharmatoxai.eda",
    "detect_variable_type": "pharmatoxai.eda",
    "summarize_continuous": "pharmatoxai.eda",
    "summarize_categorical": "pharmatoxai.eda",
    "correlation_matrix": "pharmatoxai.eda",
    "plot_correlation_matrix": "pharmatoxai.eda",
    "run_pca": "pharmatoxai.eda",
    "run_kmeans": "pharmatoxai.eda",
    "run_tsne": "pharmatoxai.eda",
    "run_umap": "pharmatoxai.eda",
    "chemical_space_embedding": "pharmatoxai.eda",
    "plot_histogram": "pharmatoxai.eda",
    "plot_scatter": "pharmatoxai.eda",
    "plot_3d": "pharmatoxai.eda",
    "smiles_to_mols": "pharmatoxai.eda",
    "plot_molecules": "pharmatoxai.eda",
    "get_scaffold": "pharmatoxai.eda",
    "compute_scaffolds": "pharmatoxai.eda",
    "plot_scaffold_frequencies": "pharmatoxai.eda",
    "plot_top_scaffolds": "pharmatoxai.eda",
    "scaffold_diversity": "pharmatoxai.eda",
    "intra_scaffold_similarity": "pharmatoxai.eda",
    "analyze_target_transformations": "pharmatoxai.eda",
    "plot_target_transformations": "pharmatoxai.eda",
    "recommend_and_transform_target": "pharmatoxai.eda",
    "discretize_endpoint": "pharmatoxai.discretization",
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str):
    module_path = _EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module 'pharmatoxai' has no attribute '{name}'")
    module = import_module(module_path)
    return getattr(module, name)


def __dir__():
    return sorted(list(globals().keys()) + list(_EXPORTS.keys()))

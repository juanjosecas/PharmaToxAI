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
    "train_classification_model": "pharmatoxai.training",
    "train_model_classification": "pharmatoxai.training",
    "get_default_params_classification": "pharmatoxai.training",
    "grid_search_cv_classification": "pharmatoxai.training",
    "cross_validate_classification": "pharmatoxai.training",
    "save_classification_experiment": "pharmatoxai.training",
    "load_classification_experiment": "pharmatoxai.training",
    "ClassifierWithLabelEncoder": "pharmatoxai.training",
    "concordance_correlation_coefficient": "pharmatoxai.evaluation",
    "calculate_metrics": "pharmatoxai.evaluation",
    "evaluate_model": "pharmatoxai.evaluation",
    "calculate_classification_metrics": "pharmatoxai.evaluation",
    "evaluate_classification_model": "pharmatoxai.evaluation",
    "get_confusion_matrix": "pharmatoxai.evaluation",
    "classification_report_extended": "pharmatoxai.evaluation",
    "print_classification_report": "pharmatoxai.evaluation",
    "calculate_roc_curve": "pharmatoxai.evaluation",
    "calculate_precision_recall_curve": "pharmatoxai.evaluation",
    "optimal_threshold_roc": "pharmatoxai.evaluation",
    "optimal_threshold_f1": "pharmatoxai.evaluation",
    "sensitivity_specificity": "pharmatoxai.evaluation",
    "classification_calibration_curve": "pharmatoxai.evaluation",
    "brier_score": "pharmatoxai.evaluation",
    "multiclass_metrics": "pharmatoxai.evaluation",
    "classification_threshold_analysis": "pharmatoxai.evaluation",
    "expected_calibration_error": "pharmatoxai.evaluation",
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
    "quick_qsar_workflow": "pharmatoxai.workflows",
    "compare_models_visual": "pharmatoxai.workflows",
    "create_mlp_regressor": "pharmatoxai.nn_models",
    "create_mlp_classifier": "pharmatoxai.nn_models",
    "prepare_data_loaders": "pharmatoxai.nn_training",
    "train_nn_regressor": "pharmatoxai.nn_training",
    "train_nn_classifier": "pharmatoxai.nn_training",
    "predict_nn": "pharmatoxai.nn_training",
    "predict_proba_nn": "pharmatoxai.nn_training",
    "save_model": "pharmatoxai.model_persistence",
    "load_model": "pharmatoxai.model_persistence",
    "save_pipeline": "pharmatoxai.model_persistence",
    "load_pipeline": "pharmatoxai.model_persistence",
    "list_saved_models": "pharmatoxai.model_persistence",
    "delete_model": "pharmatoxai.model_persistence",
    "export_model_summary": "pharmatoxai.model_persistence",
    "predict": "pharmatoxai.inference",
    "batch_predict": "pharmatoxai.inference",
    "load_and_predict": "pharmatoxai.inference",
    "predict_with_uncertainty": "pharmatoxai.inference",
    "get_model_info": "pharmatoxai.inference",
    "validate_features": "pharmatoxai.inference",
    "load_ensemble_models": "pharmatoxai.inference",
    "predict_ensemble": "pharmatoxai.inference",
    "predict_ensemble_classification": "pharmatoxai.inference",
    "evaluate_ensemble": "pharmatoxai.inference",
    "load_and_predict_ensemble": "pharmatoxai.inference",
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

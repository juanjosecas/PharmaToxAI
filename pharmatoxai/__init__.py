"""
PharmaToxAI - A modular QSAR/ADMET framework for drug discovery.

Licensed under the MIT License.

This package provides tools for data loading, preprocessing, descriptor calculation,
exploratory data analysis, model training, evaluation, and applicability domain assessment.

PharmaToxAI is designed to be flexible and extensible, allowing users to build
custom QSAR/ADMET modeling pipelines with ease.

Example usage:

Checking if PharmaToxAI is installed:
    import pharmatoxai
    print(pharmatoxai.__version__)

Loading a dataset:
    from pharmatoxai.load_data import load_csv_tsv
    df = load_csv_tsv("data.csv")

Calculating descriptors:
    from pharmatoxai.descriptors import calculate_descriptors_dataframe
    desc_df = calculate_descriptors_dataframe(df, smiles_column="SMILES")

Performing train-test split:
    from pharmatoxai.splitting import stratified_split
    train_idx, test_idx = stratified_split(df, target_col="Activity")




"""

# Alerts
from .alerts import (
    has_quaternary_ammonium,
    total_formal_charge,
    lipinski_violations,
    veber_violation,
    charge_alerts,
    size_alerts,
    smarts_alerts,
    covalent_warhead_alerts,
    structural_core_alerts,
    calculate_alerts,
)

# Cleaning
from .cleaning import (
    variance_filter,
    outlier_detection,
    remove_missing_values,
)

# Dataset info
from .dataset_info import (
    configure_columns,
    basic_counts as dataset_basic_counts,
    plots,
    target_summary,
)

# Descriptors
from .descriptors import (
    calculate_custom_descriptors,
    calculate_2d_descriptors,
    calculate_all_rdkit_2d_descriptors,
    calculate_descriptors_dataframe,
    get_lipinski_violations,
)

# EDA
from .eda import (
    detect_variable_type,
    basic_counts,
    summarize_continuous,
    summarize_categorical,
    correlation_matrix,
    plot_correlation_matrix,
    run_pca,
    run_kmeans,
    run_tsne,
    run_umap,
    chemical_space_embedding,
    plot_histogram,
    plot_scatter,
    plot_3d,
)

# Evaluation
from .evaluation import (
    concordance_correlation_coefficient,
    calculate_metrics,
    evaluate_model,
    scale_train_test,
    hotelling_T2,
    mahalanobis2_robust,
    knn_mean_distance,
    calibrate_ad_thresholds,
    applicability_domain_flags,
    prediction_interval_from_ensemble,
    classification_metrics,
)

# Fingerprints
from .fingerprints import (
    generate_morgan_fingerprints,
    generate_fmorgan_fingerprints_list,
    generate_maccs_fingerprints,
    generate_fingerprints_dataframe,
    calculate_jaccard_distance,
)

# Load data
from .load_data import (
    detect_separator,
    load_csv_tsv,
    load_data,
    validate_dataframe,
)

# Preprocessing
from .preprocessing import (
    remove_columns,
    remove_nan_inf,
    remove_low_variance,
    remove_correlated,
    clean_vif,
    clean_descriptors,
)

# Splitting
from .splitting import (
    stratified_split,
    scaffold_split,
    combined_split,
    mixed_split,
    random_split,
    split_dataset,
)

# Standardize
from .standardize import (
    curator,
)

# Training
from .training import (
    get_default_params,
    train_model,
    grid_search_cv,
    cross_validate_model,
)

__all__ = [
    # Alerts
    "has_quaternary_ammonium",
    "total_formal_charge",
    "lipinski_violations",
    "veber_violation",
    "charge_alerts",
    "size_alerts",
    "smarts_alerts",
    "covalent_warhead_alerts",
    "structural_core_alerts",
    "calculate_alerts",
    # Cleaning
    "variance_filter",
    "outlier_detection",
    "remove_missing_values",
    # Dataset info
    "configure_columns",
    "dataset_basic_counts",
    "plots",
    "target_summary",
    # Descriptors
    "calculate_custom_descriptors",
    "calculate_2d_descriptors",
    "calculate_all_rdkit_2d_descriptors",
    "calculate_descriptors_dataframe",
    "get_lipinski_violations",
    # EDA
    "detect_variable_type",
    "basic_counts",
    "summarize_continuous",
    "summarize_categorical",
    "correlation_matrix",
    "plot_correlation_matrix",
    "run_pca",
    "run_kmeans",
    "run_tsne",
    "run_umap",
    "chemical_space_embedding",
    "plot_histogram",
    "plot_scatter",
    "plot_3d",
    "full_eda_report",
    # Evaluation
    "concordance_correlation_coefficient",
    "calculate_metrics",
    "evaluate_model",
    "scale_train_test",
    "hotelling_T2",
    "mahalanobis2_robust",
    "knn_mean_distance",
    "calibrate_ad_thresholds",
    "applicability_domain_flags",
    "prediction_interval_from_ensemble",
    "classification_metrics",
    # Fingerprints
    "generate_morgan_fingerprints",
    "generate_fmorgan_fingerprints_list",
    "generate_maccs_fingerprints",
    "generate_fingerprints_dataframe",
    "calculate_jaccard_distance",
    # Load data
    "detect_separator",
    "load_csv_tsv",
    "load_data",
    "validate_dataframe",
    # Preprocessing
    "remove_columns",
    "remove_nan_inf",
    "remove_low_variance",
    "remove_correlated",
    "clean_vif",
    "clean_descriptors",
    # Splitting
    "stratified_split",
    "scaffold_split",
    "combined_split",
    "mixed_split",
    "random_split",
    "split_dataset",
    # Standardize
    "curator",
    # Training
    "get_default_params",
    "train_model",
    "grid_search_cv",
    "cross_validate_model",
]

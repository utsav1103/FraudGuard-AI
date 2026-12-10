"""
Model factory for FraudGuard AI.

Creates reproducible baseline classification models
with configurable class weighting.
"""

from sklearn.dummy import DummyClassifier

from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import RandomForestClassifier

from configs.settings import (
    RANDOM_STATE,
    BASELINE_MODEL_TYPES,
    SUPPORTED_WEIGHTING_STRATEGIES,
    LOGISTIC_MAX_ITER,
    LOGISTIC_SOLVER,
    RF_N_ESTIMATORS,
    RF_MAX_DEPTH,
    RF_MIN_SAMPLES_LEAF,
    RF_N_JOBS
)


def create_model(
    model_type: str,
    weighting: str = "unweighted"
):
    """
    Create a baseline classification model.

    Parameters
    ----------
    model_type:
        dummy, logistic or random_forest.

    weighting:
        unweighted or balanced.

    Returns
    -------
    Unfitted Scikit-learn classifier.
    """

    # 1. Validate model type

    if model_type not in BASELINE_MODEL_TYPES:

        raise ValueError(
            f"Unsupported model type: {model_type}"
        )

    # 2. Validate weighting strategy

    if weighting not in SUPPORTED_WEIGHTING_STRATEGIES:

        raise ValueError(
            f"Unsupported weighting: {weighting}"
        )

    # 3. Determine class weighting

    class_weight = (
        "balanced"
        if weighting == "balanced"
        else None
    )

    # 4. Create Dummy Classifier

    if model_type == "dummy":

        if weighting != "unweighted":

            raise ValueError(
                "Dummy Classifier supports "
                "unweighted experiments only."
            )

        return DummyClassifier(
            strategy="most_frequent",
            random_state=RANDOM_STATE
        )

    # 5. Create Logistic Regression

    if model_type == "logistic":

        return LogisticRegression(
            solver=LOGISTIC_SOLVER,
            max_iter=LOGISTIC_MAX_ITER,
            class_weight=class_weight,
            random_state=RANDOM_STATE
        )

    # 6. Create Random Forest

    if model_type == "random_forest":

        return RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS,
            max_depth=RF_MAX_DEPTH,
            min_samples_leaf=RF_MIN_SAMPLES_LEAF,
            class_weight=class_weight,
            n_jobs=RF_N_JOBS,
            random_state=RANDOM_STATE
        )
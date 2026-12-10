import pytest

from sklearn.dummy import DummyClassifier

from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import RandomForestClassifier

from src.model_factory import create_model

from configs.settings import (
    RANDOM_STATE,
    LOGISTIC_MAX_ITER,
    LOGISTIC_SOLVER,
    RF_N_ESTIMATORS,
    RF_MAX_DEPTH,
    RF_MIN_SAMPLES_LEAF,
    RF_N_JOBS
)


def test_create_dummy():

    model = create_model("dummy")

    assert isinstance(
        model,
        DummyClassifier
    )


def test_dummy_strategy():

    model = create_model("dummy")

    assert model.strategy == "most_frequent"


def test_create_logistic():

    model = create_model("logistic")

    assert isinstance(
        model,
        LogisticRegression
    )


def test_create_random_forest():

    model = create_model("random_forest")

    assert isinstance(
        model,
        RandomForestClassifier
    )


def test_unweighted_logistic():

    model = create_model(
        "logistic",
        "unweighted"
    )

    assert model.class_weight is None


def test_weighted_logistic():

    model = create_model(
        "logistic",
        "balanced"
    )

    assert model.class_weight == "balanced"


def test_unweighted_random_forest():

    model = create_model(
        "random_forest",
        "unweighted"
    )

    assert model.class_weight is None


def test_weighted_random_forest():

    model = create_model(
        "random_forest",
        "balanced"
    )

    assert model.class_weight == "balanced"


@pytest.mark.parametrize(
    "model_type",
    [
        "dummy",
        "logistic",
        "random_forest"
    ]
)
def test_random_state(model_type):

    model = create_model(model_type)

    assert model.random_state == RANDOM_STATE


def test_invalid_model():

    with pytest.raises(ValueError):

        create_model("invalid_model")


def test_invalid_weighting():

    with pytest.raises(ValueError):

        create_model(
            "logistic",
            "invalid_weighting"
        )


def test_weighted_dummy_rejected():

    with pytest.raises(ValueError):

        create_model(
            "dummy",
            "balanced"
        )


def test_logistic_parameters():

    model = create_model("logistic")

    assert model.max_iter == LOGISTIC_MAX_ITER

    assert model.solver == LOGISTIC_SOLVER


def test_random_forest_parameters():

    model = create_model("random_forest")

    assert model.n_estimators == RF_N_ESTIMATORS

    assert model.max_depth == RF_MAX_DEPTH

    assert (
        model.min_samples_leaf
        == RF_MIN_SAMPLES_LEAF
    )

    assert model.n_jobs == RF_N_JOBS


def test_factory_creates_independent_models():

    model1 = create_model("logistic")

    model2 = create_model("logistic")

    assert model1 is not model2


def test_logistic_initially_unfitted():

    model = create_model("logistic")

    assert not hasattr(model, "coef_")


def test_random_forest_initially_unfitted():

    model = create_model("random_forest")

    assert not hasattr(model, "estimators_")


def test_default_weighting():

    model = create_model("logistic")

    assert model.class_weight is None
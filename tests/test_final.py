"""Тесты финала. Проверяем, что пары test и проверки вне домена не пересекаются с train
по компонентам и что при перестановке ответов метки A и B меняются местами. Еще сверяем
log loss по строкам со sklearn и смотрим, какой интервал bootstrap дает на синтетических разницах."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.final import bonferroni, bootstrap, permutation_p, row_loss
from experiments.metrics import quality

FINAL = Path("experiments/reports/final")
AUDIT = Path("artifacts/hw2-input/split_audit.csv")


def test_swap_label_mapping():
    # Метки 0, 1, 2 это победа A, победа B и ничья. В копии с ответами наоборот 0 и 1 меняются, 2 остается.
    y = np.array([0, 1, 2, 0])
    assert np.array_equal(np.array([1, 0, 2])[y], [1, 0, 2, 1])


def test_swap_back_restores_columns():
    p = np.array([[.7, .2, .1]])
    assert np.allclose(p[:, [1, 0, 2]][:, [1, 0, 2]], p)


def test_row_loss_matches_sklearn():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(3), size=50)
    y = rng.integers(3, size=50)
    assert row_loss(y, p).mean() == pytest.approx(quality(y, p)["log_loss"])


def test_bootstrap_zero_difference():
    d, lo, hi = bootstrap(np.zeros(100), np.arange(100))
    assert d == lo == hi == 0


def test_bootstrap_contains_mean():
    rng = np.random.default_rng(1)
    delta = rng.normal(.05, .2, size=400)
    d, lo, hi = bootstrap(delta, np.arange(400))
    assert lo < d < hi and lo > 0


def test_permutation_p_separates_shift_from_noise():
    # Сдвиг на 0,05 при шуме 0,2 на 400 парах заметен, чистый шум с нулевым средним нет.
    rng = np.random.default_rng(2)
    groups = np.arange(400)
    assert permutation_p(rng.normal(.05, .2, size=400), groups) < .01
    assert permutation_p(rng.normal(0, .2, size=400), groups) > .05


def test_bonferroni_scales_and_caps():
    assert np.allclose(bonferroni([.01, .02, .5]), [.03, .06, 1])


GROUPS = Path("experiments/reports/hw2/encoder_pairjudge_tuning/train_groups.csv")


@pytest.mark.skipif(not (FINAL / "ood.csv").exists() or not AUDIT.exists(), reason="нет файлов разбиения")
def test_out_of_domain_pairs_are_new():
    ood = pd.read_csv(FINAL / "ood.csv", dtype={"id": str}).set_index("id")
    study = pd.read_csv(FINAL / "study.csv", dtype={"id": str}).set_index("id")
    audit = pd.read_csv(AUDIT, dtype={"id": str}).set_index("id")
    assert len(ood) == 2000 and ood.component.is_unique
    assert not set(ood.component) & set(audit.loc[audit.text, "component"])
    assert not set(ood.index) & set(study.index)
    assert not audit.loc[ood.index, ["text", "connected_to_train", "published_component"]].any().any()


@pytest.mark.skipif(not (FINAL / "test.csv").exists(), reason="нет файлов разбиения")
def test_in_domain_test_skips_training_components():
    test = pd.read_csv(FINAL / "test.csv", dtype={"id": str}).set_index("id")
    groups = pd.read_csv(GROUPS, dtype={"id": str}).set_index("id")
    trained_on = groups.loc[~groups.pair_known]
    assert len(test) == 1025 and test.component.is_unique
    assert groups.loc[test.index, "pair_known"].all()
    assert not set(test.component) & set(trained_on.component)

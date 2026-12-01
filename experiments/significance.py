"""Значимость сравнений ДЗ1, ДЗ2 и ДЗ3 по сохраненным прогнозам, хватит CPU.

Для каждой пары моделей считаем разницу log loss на одних и тех же строках, 95% bootstrap-интервал
по компонентам и p-value парного перестановочного теста, затем поправку Бонферрони внутри группы сравнений,
как в протоколах ДЗ2.

    python -m experiments.significance
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from experiments.final import bonferroni, bootstrap, permutation_p, row_loss

OUT = Path("experiments/reports/significance.csv")
HW2 = Path("experiments/reports/hw2")
PROBS = ["A", "B", "tie"]


def probs(frame, prefix):
    return frame[[f"{prefix}_{c}" for c in PROBS]].to_numpy()


def from_csv(path, index):
    p = pd.read_csv(path, dtype={"id": str}).set_index("id")
    return p.loc[index, PROBS].to_numpy()


def compare(stage, family, name, y, groups, first, second):
    delta = row_loss(y, first) - row_loss(y, second)
    d, lo, hi = bootstrap(delta, groups)
    return dict(stage=stage, family=family, comparison=name, rows=len(y), groups=len(set(groups)),
                delta=d, low=lo, high=hi, p=permutation_p(delta, groups))


def hw1(pred):
    # Доли классов в train ДЗ1: все голоса минус голоса validation.
    counts = json.loads(Path("experiments/reports/hw1/eda.json").read_text())["class_counts"]
    total = np.array([counts["A"], counts["B"], counts["tie"]], dtype=float)
    y = pred.target.to_numpy()
    shares = (total - np.bincount(y, minlength=3)) / (total.sum() - len(y))
    prior = np.tile(shares, (len(y), 1))
    assert abs(row_loss(y, prior).mean() - 1.09726) < 1e-4
    return [compare("ДЗ1", "бейзлайн", "TF-IDF минус доли классов", y, pred.group.to_numpy(), probs(pred, "hw1"), prior)]


def hw2_encoders(pred):
    rows = []
    part = pred[pred.tfidf_A.notna()]
    rows.append(compare("ДЗ2", "энкодеры", "mBERT минус TF-IDF", part.target.to_numpy(), part.component.to_numpy(),
                        probs(part, "bert"), probs(part, "tfidf")))
    clean = part[~part.connected_to_train]
    y, g = clean.target.to_numpy(), clean.component.to_numpy()
    for name, file in [("RoBERTa", "roberta_best"), ("ModernBERT", "modern_best")]:
        rows.append(compare("ДЗ2", "энкодеры", f"{name} минус TF-IDF", y, g,
                            from_csv(HW2 / "encoder_pairjudge_tuning" / f"{file}.csv", clean.id), probs(clean, "tfidf")))
    return rows


def hw2_judges(pred):
    part = pred[pred.pair_A.notna()]
    y, g = part.target.to_numpy(), part.component.to_numpy()
    lora = from_csv(HW2 / "encoder_pairjudge_tuning" / "pair_native_best.csv", part.id)
    return [
        compare("ДЗ2", "судьи", "PairJudge минус TF-IDF", y, g, probs(part, "pair"), probs(part, "tfidf")),
        compare("ДЗ2", "судьи", "PairJudge с LoRA минус TF-IDF", y, g, lora, probs(part, "tfidf")),
        compare("ДЗ2", "судьи", "Без PairJudge минус смесь", y, g, probs(part, "bert"), probs(part, "mixture")),
        compare("ДЗ2", "судьи", "Без BERT минус смесь", y, g, probs(part, "pair"), probs(part, "mixture")),
    ]


def hw2_qwen(study):
    y, g = study.target.to_numpy(), study.component.to_numpy()
    models = ["tfidf_matched", "tfidf_incumbent", "small_lora", "large_lora", "small_full"]
    p = {m: from_csv(HW2 / "qwen" / f"{m}.csv", study.index) for m in models}
    names = {"small_lora": "1.7B LoRA", "large_lora": "4B LoRA", "small_full": "1.7B full"}
    controls = {"tfidf_matched": "TF-IDF на 5352 парах", "tfidf_incumbent": "TF-IDF на 6795 парах"}
    # Шесть сравнений с TF-IDF, как в протоколе ДЗ2
    rows = [compare("ДЗ2", "Qwen3 против TF-IDF", f"{names[m]} минус {controls[c]}", y, g, p[m], p[c])
            for m in names for c in controls]
    rows += [compare("ДЗ2", "размер и способ обучения", "4B LoRA минус 1.7B LoRA", y, g, p["large_lora"], p["small_lora"]),
             compare("ДЗ2", "размер и способ обучения", "1.7B full минус 1.7B LoRA", y, g, p["small_full"], p["small_lora"]),
             compare("ДЗ2", "выбор модели", "4B LoRA минус 1.7B full", y, g, p["large_lora"], p["small_full"])]
    return rows


def hw3_seeds(study):
    y, g = study.target.to_numpy(), study.component.to_numpy()
    seed = {s: from_csv(f"experiments/reports/hw3/robustness/seed{s}.csv", study.index) for s in [42, 43, 44]}
    return [compare("ДЗ3", "seed одной модели", f"4B LoRA seed {s} минус seed 42", y, g, seed[s], seed[42]) for s in [43, 44]]


def mcnemar(stage, family, name, human, model):
    """Точный тест Макнемара: люди и модель на одних и тех же парах, считаем только расхождения."""
    only_model, only_human = int((model & ~human).sum()), int((human & ~model).sum())
    p = binomtest(only_model, only_model + only_human).pvalue if only_model + only_human else 1.
    return dict(stage=stage, family=family, comparison=name, rows=len(human), groups=len(human),
                delta=model.mean() - human.mean(), low=np.nan, high=np.nan, p=p)


def two_sample(stage, family, name, first, second, n=10_000, seed=42):
    """Перестановочный тест разницы средних двух независимых частей выборки."""
    values, k = np.concatenate([first, second]), len(first)
    observed = abs(first.mean() - second.mean())
    rng = np.random.default_rng(seed)
    hits = sum(abs(v[:k].mean() - v[k:].mean()) >= observed - 1e-12 for v in (rng.permutation(values) for _ in range(n)))
    return dict(stage=stage, family=family, comparison=name, rows=len(values), groups=len(values),
                delta=first.mean() - second.mean(), low=np.nan, high=np.nan, p=(hits + 1) / (n + 1))


def hw3_errors(study):
    """Срезы ошибок модели ДЗ2 на 717 парах: те же определения, что в hw3_analysis.ipynb."""
    m = study.join(pd.read_csv("experiments/reports/hw3/features.csv", dtype={"id": str}).set_index("id"))
    p = from_csv(HW2 / "qwen" / "large_lora.csv", m.index)
    y, pred, loss = m.target.to_numpy(), p.argmax(1), row_loss(m.target.to_numpy(), p)
    decided = y < 2
    longer = np.where(m.response_a_tokens >= m.response_b_tokens, 0, 1)
    rows = [two_sample("ДЗ3", "ошибки", "log loss на ничьих минус на победах", loss[~decided], loss[decided]),
            mcnemar("ДЗ3", "ошибки", "выбран длинный ответ, модель минус люди",
                    (y == longer)[decided], (p[:, :2].argmax(1) == longer)[decided])]
    for flag, name, what in [("refusal", "отказ против ответа", "ничья"), ("unknown", "не знаю против выдумки", "честный ответ")]:
        one = (m[flag + "_a"] ^ m[flag + "_b"]).to_numpy()
        side = np.where(m[flag + "_a"].to_numpy(), 0, 1)[one]
        target = 2 if what == "ничья" else side
        rows.append(mcnemar("ДЗ3", "ошибки", f"{name}, {what}, модель минус люди", y[one] == target, pred[one] == target))
    correct = (pred == y).astype(float)
    cut = m.cut.to_numpy()
    rows.append(two_sample("ДЗ3", "ошибки", "accuracy, оба ответа обрезаны минус без обрезки", correct[cut == 2], correct[cut == 0]))
    return rows


def full_train():
    """Выбранная модель на всем train против той же модели на 5352 парах, seed 42, с усреднением по порядку."""
    pred = Path("experiments/reports/final/predictions")
    name = "full_large_lora_swap_seed42"
    if not (pred / f"test_{name}.csv.gz").exists():
        return []
    rows = []
    for split in ["test", "ood"]:
        frame = pd.read_csv(f"experiments/reports/final/{split}.csv", dtype={"id": str}).set_index("id")
        avg = lambda n: (from_csv(pred / f"{split}_{n}.csv.gz", frame.index) + from_csv(pred / f"{split}_{n}_swap.csv.gz", frame.index)) / 2
        rows.append(compare("Финал", "весь train", f"{split}: весь train минус 5352 пары", frame.target.to_numpy(),
                            frame.component.to_numpy(), avg(name), avg("large_lora_swap_seed42")))
    return rows


def main():
    pred = pd.read_csv(HW2 / "bert_judges" / "predictions.csv.gz", dtype={"id": str})
    study = pd.read_csv("experiments/reports/final/study.csv", dtype={"id": str}).set_index("id")
    study = study.loc[~study.judge_panel]
    table = pd.DataFrame(hw1(pred) + hw2_encoders(pred) + hw2_judges(pred) + hw2_qwen(study) + hw3_seeds(study)
                         + hw3_errors(study) + full_train())
    table["p_bonferroni"] = table.groupby("family").p.transform(bonferroni)
    table.to_csv(OUT, index=False, float_format="%.5f")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

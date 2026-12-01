"""Таблицы и графики финала из сохраненных прогнозов, хватит CPU.

    python -m experiments.final
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.metrics import quality

OUT = Path("experiments/reports/final")
PRED = OUT / "predictions"
MODES = ["large_lora", "small_full", "large_lora_swap"]
SEEDS = [42, 43, 44]
LABELS = {"prior": "Доли классов", "tfidf": "TF-IDF", "large_lora": "4B LoRA", "small_full": "1.7B full",
          "large_lora_swap": "4B LoRA\n+ перестановка"}
# При разнице меньше этой берем более простой вариант: без перестановки в train,
# затем без усреднения по порядку, затем меньшую модель (см. protocol.md).
TIE_MARGIN = .002
SPLITS = [(-.27, "study", "#9aa9b8"), (0., "test", "#2b6cb0"), (.27, "ood", "#c05621")]
SPLIT_NAMES = {"study": "717 пар выбора", "test": "1025 пар test", "ood": "2000 пар вне домена"}


def load(name, index):
    p = pd.read_csv(PRED / f"{name}.csv.gz", dtype={"id": str}).set_index("id")
    assert p.index.is_unique and set(index) <= set(p.index)
    return p.loc[index, ["A", "B", "tie"]].to_numpy()


def row_loss(y, p):
    p = p / p.sum(1, keepdims=True)
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1))


def panels():
    study = pd.read_csv(OUT / "study.csv", dtype={"id": str}).set_index("id")
    test = pd.read_csv(OUT / "test.csv", dtype={"id": str}).set_index("id")
    ood = pd.read_csv(OUT / "ood.csv", dtype={"id": str}).set_index("id")
    return {"study": study.loc[~study.judge_panel], "test": test, "ood": ood}


def candidates(split, frame):
    """Прогнозы шести кандидатов: {(вариант, режим): [прогноз seed 42, 43, 44]}."""
    out = {}
    for mode in MODES:
        plain = [load(f"{split}_{mode}_seed{s}", frame.index) for s in SEEDS]
        swap = [load(f"{split}_{mode}_seed{s}_swap", frame.index) for s in SEEDS]
        out[(mode, "как есть")] = plain
        out[(mode, "усреднение по порядку")] = [(a + b) / 2 for a, b in zip(plain, swap)]
    return out


def bootstrap(delta, groups, level=.95, n=10_000):
    g = pd.DataFrame({"g": groups, "d": delta}).groupby("g").d
    totals, counts = g.sum().to_numpy(), g.size().to_numpy()
    rng = np.random.default_rng(42)
    means = []
    for _ in range(n // 1000):
        take = rng.integers(len(counts), size=(1000, len(counts)))
        means.append(totals[take].sum(1) / counts[take].sum(1))
    lo, hi = np.quantile(np.concatenate(means), [(1 - level) / 2, (1 + level) / 2])
    return delta.mean(), lo, hi


def permutation_p(delta, groups, n=10_000, seed=42):
    """Двусторонний p-value парного перестановочного теста: при нулевой гипотезе знак разницы
    log loss случаен, поэтому меняем его целиком для каждой компоненты и смотрим, как часто
    средняя разница по модулю не меньше наблюдаемой."""
    sums = pd.DataFrame({"g": groups, "d": delta}).groupby("g").d.sum().to_numpy()
    observed = abs(sums.sum()) / len(delta)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n // 1000):
        signs = rng.choice([-1., 1.], size=(1000, len(sums)))
        hits += int((np.abs((signs * sums).sum(axis=1)) / len(delta) >= observed - 1e-12).sum())
    return (hits + 1) / (n + 1)


def bonferroni(p):
    """Поправка Бонферрони на число сравнений внутри одной гипотезы."""
    p = np.asarray(p, dtype=float)
    return np.minimum(1, p * len(p))


def prior():
    """Доли классов в 5352 обучающих парах, тот же прогноз для каждой пары."""
    groups = pd.read_csv("experiments/reports/hw2/encoder_pairjudge_tuning/train_groups.csv", dtype={"id": str})
    target = pd.read_json("artifacts/hw2-input/train.jsonl", lines=True, dtype={"id": str}).set_index("id").target
    y = target.loc[groups.loc[~groups.pair_known, "id"]].to_numpy()
    assert len(y) == 5352
    return np.bincount(y, minlength=3) / len(y)


def summary(split, frame, cands, tfidf):
    y = frame.target.to_numpy()
    shares = np.tile(prior(), (len(y), 1))
    rows = [dict(split=split, model="prior", mode="как есть", **quality(y, shares), log_loss_std=0.),
            dict(split=split, model="tfidf", mode="как есть", **quality(y, tfidf), log_loss_std=0.)]
    for (mode, how), probs in cands.items():
        per_seed = pd.DataFrame([quality(y, p) for p in probs])
        ens = quality(y, np.mean(probs, axis=0))
        rows.append(dict(split=split, model=mode, mode=how, **per_seed.mean().to_dict(),
                         log_loss_std=per_seed.log_loss.std(ddof=0), **{f"seed{s}": v for s, v in zip(SEEDS, per_seed.log_loss)},
                         ensemble_log_loss=ens["log_loss"], ensemble_accuracy=ens["accuracy"]))
    return pd.DataFrame(rows)


def choose(table):
    study = table[(table.split == "study") & table.model.isin(MODES)].copy()
    best = study.log_loss.min()
    close = study[study.log_loss <= best + TIE_MARGIN].copy()
    close["simple"] = [(m == "large_lora_swap", h != "как есть", m != "small_full")
                       for m, h in zip(close.model, close["mode"])]
    pick = close.sort_values(["simple", "log_loss"]).iloc[0]
    return pick.model, pick["mode"]


def comparisons(split, frame, cands, tfidf, chosen):
    y, groups = frame.target.to_numpy(), frame.component.to_numpy()
    mean_loss = {k: np.mean([row_loss(y, p) for p in v], axis=0) for k, v in cands.items()}
    # Гипотеза каждого сравнения: поправку на множественность считаем внутри гипотезы.
    pairs = [(chosen, ("tfidf", "как есть"), "итог"), (chosen, ("large_lora", "как есть"), "итог"),
             (("large_lora_swap", "усреднение по порядку"), ("large_lora", "усреднение по порядку"), "Г2 перестановка")]
    pairs += [((m, "усреднение по порядку"), (m, "как есть"), "Г1 усреднение") for m in MODES]
    pairs += [(("large_lora_swap", "как есть"), ("large_lora", "как есть"), "Г2 перестановка"),
              (("small_full", "как есть"), ("large_lora", "как есть"), "Г3 размер")]
    rows = []
    for a, b, family in pairs:
        right = row_loss(y, tfidf) if b[0] == "tfidf" else mean_loss[b]
        d, lo, hi = bootstrap(mean_loss[a] - right, groups)
        rows.append(dict(split=split, first=f"{a[0]} / {a[1]}", second=f"{b[0]} / {b[1]}",
                         delta=d, low=lo, high=hi, rows=len(y), groups=len(set(groups)),
                         family=family, p=permutation_p(mean_loss[a] - right, groups)))
    table = pd.DataFrame(rows)
    table["p_bonferroni"] = table.groupby("family").p.transform(bonferroni)
    return table


def order_bias(split, frame):
    rows = []
    for mode in MODES:
        for s in SEEDS:
            a = load(f"{split}_{mode}_seed{s}", frame.index)
            b = load(f"{split}_{mode}_seed{s}_swap", frame.index)
            rows.append(dict(split=split, model=mode, seed=s, flipped=(a.argmax(1) != b.argmax(1)).mean(),
                             shift=((a[:, 0] - a[:, 1]) - (b[:, 0] - b[:, 1])).mean()))
    return pd.DataFrame(rows)


def plot(table, bias, chosen):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [3, 2]})
    ax = axes[0]
    models = table[table.model.isin(MODES)]
    names = [f"{LABELS[m]}\n{'как есть' if h == 'как есть' else 'с усреднением'}"
             for m, h in zip(models[models.split == "study"].model, models[models.split == "study"]["mode"])]
    x = np.arange(len(names))
    for shift, split, color in SPLITS:
        part = models[models.split == split]
        ax.bar(x + shift, part.log_loss, .25, color=color, label=SPLIT_NAMES[split])
        for i, (_, r) in enumerate(part.iterrows()):
            ax.scatter([x[i] + shift] * 3, [r[f"seed{s}"] for s in SEEDS], s=9, color="black", zorder=3)
        tf = table[(table.model == "tfidf") & (table.split == split)].log_loss.iloc[0]
        ax.axhline(tf, color=color, ls="--", lw=1)
    ax.set_xticks(x, names, fontsize=7.5)
    ax.set_ylim(.88, 1.13)
    ax.set_ylabel("log loss, меньше лучше")
    ax.set_title("Среднее по трем seed, точки отдельные seed. Пунктир TF-IDF", fontsize=9)
    ax.legend(fontsize=8, loc="upper right")
    ax = axes[1]
    agg = bias.groupby(["split", "model"]).flipped.agg(["mean", "min", "max"]).reset_index()
    for shift, split, color in SPLITS:
        part = agg[agg.split == split].set_index("model").loc[MODES]
        xs = np.arange(len(MODES)) + shift
        ax.bar(xs, part["mean"] * 100, .25, color=color)
        ax.errorbar(xs, part["mean"] * 100, yerr=[(part["mean"] - part["min"]) * 100, (part["max"] - part["mean"]) * 100],
                    fmt="none", color="black", capsize=3, lw=1)
    ax.set_xticks(range(len(MODES)), [LABELS[m] for m in MODES], fontsize=7.5)
    ax.set_ylabel("% пар, где меняется ответ модели")
    ax.set_title("Перестановка ответов A и B, разброс по seed", fontsize=9)
    fig.tight_layout()
    (OUT / "figures").mkdir(exist_ok=True)
    fig.savefig(OUT / "figures" / "final.png", dpi=150)
    plt.close(fig)


def main():
    frames = panels()
    tables, diffs, biases, chosen = [], [], [], None
    cands = {}
    for split, frame in frames.items():
        cands[split] = candidates(split, frame)
        tables.append(summary(split, frame, cands[split], load(f"{split}_tfidf", frame.index)))
        biases.append(order_bias(split, frame))
    table = pd.concat(tables, ignore_index=True)
    chosen = choose(table)
    for split, frame in frames.items():
        diffs.append(comparisons(split, frame, cands[split], load(f"{split}_tfidf", frame.index), chosen))
    table["chosen"] = [(m, h) == chosen for m, h in zip(table.model, table["mode"])]
    bias = pd.concat(biases, ignore_index=True)
    table.to_csv(OUT / "summary.csv", index=False, float_format="%.5f")
    pd.concat(diffs).to_csv(OUT / "differences.csv", index=False, float_format="%.5f")
    bias.to_csv(OUT / "order_bias.csv", index=False, float_format="%.4f")
    plot(table, bias, chosen)
    cols = ["split", "model", "mode", "log_loss", "log_loss_std", "ensemble_log_loss", "accuracy", "macro_f1"]
    print(table[cols].round(4).to_string(index=False))
    print("\nВыбрано:", *chosen)
    print(pd.concat(diffs).round(4).to_string(index=False))
    print(bias.groupby(["split", "model"])[["flipped", "shift"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()

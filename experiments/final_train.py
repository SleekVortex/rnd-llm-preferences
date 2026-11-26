"""Прогоны финала: три варианта Qwen на трех seed, прогнозы на 1229 парах ДЗ2, test и проверке вне домена.

Варианты: Qwen3-4B с LoRA (как в ДЗ2), полный fine-tuning Qwen3-1.7B (как в ДЗ2) и Qwen3-4B с LoRA,
обученная на парах в обоих порядках ответов. Для каждой модели сохраняет прогнозы в исходном порядке
и после перестановки A и B. Веса 4B с LoRA из ДЗ3 подгружаются, если лежат в artifacts/hw3-checkpoints.
Test: 1025 текстовых пар train, которые в ДЗ2 исключили из обучения. Вне домена: 2000 пар
validation с кодом, техническими темами и разметкой. Там же обучается TF-IDF на тех же 5352 парах.
Нужна GPU с CUDA.

    python -m experiments.final_train --raw data/train.csv
"""
import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

from experiments.robustness import BUNDLE, CLASSES, encode, load_data, one_epoch, predict

RAW_SHA = "0692154aaf20fc6649090c3f49b6b5dd1e693a765ecb5f0856ae0da5946f5be2"
SOURCES = {"small": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
           "large": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c")}
# lr и число эпох выбраны в ДЗ2 на внутреннем разбиении train, здесь их не подбираем.
MODES = {"large_lora": dict(size="large", lora=True, lr=1.5e-4, epochs=2, swap_train=False),
         "small_full": dict(size="small", lora=False, lr=5e-6, epochs=2, swap_train=False),
         "large_lora_swap": dict(size="large", lora=True, lr=1.5e-4, epochs=2, swap_train=True)}
FRESH_ROWS = 2000
OUT = Path("experiments/reports/final")
PRED = OUT / "predictions"


def read_turns(value):
    turns = json.loads(value)
    assert isinstance(turns, list) and turns and all(t is None or isinstance(t, str) for t in turns)
    return [t or "" for t in turns]


def read_raw(path):
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    assert digest == RAW_SHA, "другой файл train.csv"
    raw = pd.read_csv(path, dtype={"id": str}).set_index("id")
    frame = raw[["prompt", "response_a", "response_b"]].map(read_turns)
    frame["target"] = raw[["winner_model_a", "winner_model_b", "winner_tie"]].to_numpy().argmax(1)
    return frame


def in_domain_test():
    """По одной паре из 1025 компонент текстовых пар train, исключенных в ДЗ2 из-за PairJudge."""
    rows = pd.read_json(BUNDLE / "train.jsonl", lines=True, dtype={"id": str}).set_index("id")
    groups = pd.read_csv("experiments/reports/hw2/encoder_pairjudge_tuning/train_groups.csv",
                         dtype={"id": str}).set_index("id").loc[rows.index]
    rows = rows.join(groups)
    used, rest = rows.loc[~rows.pair_known], rows.loc[rows.pair_known]
    rest = rest.loc[~rest.component.isin(set(used.component)) & ~rest.group.isin(set(used.group))].copy()
    rest["order"] = [hashlib.sha256(("final-text|" + i).encode()).hexdigest() for i in rest.index]
    rest = rest.sort_values("order").drop_duplicates("component").drop(columns="order")
    assert len(rest) == 1025
    return rest


def out_of_domain(raw, study):
    """По одной паре из 2000 групп validation ДЗ1, не прошедших текстовый фильтр ДЗ2."""
    audit = pd.read_csv(BUNDLE / "split_audit.csv", dtype={"id": str}).set_index("id")
    used = set(audit.loc[audit.text, "component"])
    pool = audit.loc[~audit.text & ~audit.connected_to_train & ~audit.published_component
                     & ~audit.component.isin(used), ["component"]].copy()
    pool["order"] = [hashlib.sha256(("final|" + i).encode()).hexdigest() for i in pool.index]
    pool = pool.sort_values("order").drop_duplicates("component").head(FRESH_ROWS).drop(columns="order")
    assert len(pool) == FRESH_ROWS and not pool.index.isin(study.index).any()
    return raw.loc[pool.index].join(pool)


def new_classifier(mode, pad_id, seed, wrap=True):
    cfg = MODES[mode]
    repo, revision = SOURCES[cfg["size"]]
    set_seed(seed)
    net = AutoModelForSequenceClassification.from_pretrained(
        repo, revision=revision, num_labels=3, dtype=torch.bfloat16 if cfg["lora"] else torch.float32,
        attn_implementation="sdpa", id2label=dict(enumerate(CLASSES)),
        label2id={v: i for i, v in enumerate(CLASSES)}, use_safetensors=True, pad_token_id=pad_id)
    net.config.use_cache = False
    initial = torch.empty(net.score.weight.shape, dtype=torch.float32)
    initial.normal_(std=net.config.initializer_range, generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        net.score.weight.copy_(initial.to(torch.bfloat16))
    if cfg["lora"] and wrap:
        settings = LoraConfig(task_type="SEQ_CLS", r=16, lora_alpha=32, lora_dropout=0.,
                              target_modules=["q_proj", "v_proj"], modules_to_save=["score"])
        net = get_peft_model(net, settings)
        for param in net.parameters():
            if param.requires_grad:
                param.data = param.data.float()
    return net.cuda()


def trained(mode, seed, train, tok):
    """Возвращает обученную модель и число секунд на обучение (0, если веса взяты из ДЗ3)."""
    cfg = MODES[mode]
    saved = Path("artifacts/hw3-checkpoints") / f"seed{seed}"
    if mode == "large_lora" and saved.exists():
        base = new_classifier(mode, tok.pad_token_id, seed, wrap=False)
        net = PeftModel.from_pretrained(base, saved).cuda()
        return net, 0
    t = time.perf_counter()
    rows = encode(train, tok)
    y = train.target.to_numpy(dtype=np.int64)
    if cfg["swap_train"]:
        # Копия каждой пары с переставленными ответами и меткой A и B наоборот.
        rows += encode(train, tok, swap=True)
        y = np.concatenate([y, np.array([1, 0, 2])[y]])
    net = new_classifier(mode, tok.pad_token_id, seed)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=cfg["lr"],
                            weight_decay=.01, fused=True)
    for epoch in range(1, cfg["epochs"] + 1):
        one_epoch(net, opt, rows, y, tok.pad_token_id, epoch, seed)
    return net, round(time.perf_counter() - t)


def save(probs, index, name):
    pd.DataFrame(probs, index=index, columns=CLASSES).to_csv(PRED / f"{name}.csv.gz", float_format="%.6g")


def run(mode, seed, train, panels):
    repo, revision = SOURCES[MODES[mode]["size"]]
    tok = AutoTokenizer.from_pretrained(repo, revision=revision)
    net, seconds = trained(mode, seed, train, tok)
    if MODES[mode]["lora"] and seconds:
        net.save_pretrained(Path("artifacts/final-checkpoints") / f"{mode}_seed{seed}", safe_serialization=True)
    for split, frame in panels.items():
        save(predict(net, encode(frame, tok), tok.pad_token_id), frame.index, f"{split}_{mode}_seed{seed}")
        # Модель видела ответы в обратном порядке: ее p(A) относится к исходному ответу B.
        back = predict(net, encode(frame, tok, swap=True), tok.pad_token_id)[:, [1, 0, 2]]
        save(back, frame.index, f"{split}_{mode}_seed{seed}_swap")
    info = dict(model=repo, revision=revision, mode=mode, seed=seed, **MODES[mode], train_rows=len(train),
                seconds=seconds, torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
    (PRED / f"{mode}_seed{seed}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(mode, "seed", seed, "готово, обучение", seconds, "с", flush=True)
    del net
    gc.collect()
    torch.cuda.empty_cache()


def tfidf(train, panels):
    """TF-IDF и логистическая регрессия с настройками ДЗ2 на тех же 5352 парах."""
    from scipy import sparse
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    columns = ["prompt", "response_a", "response_b"]
    texts = train[columns].map("\n".join)
    vocab = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, min_df=3, sublinear_tf=True, dtype=np.float32)
    vocab.fit(pd.concat([texts[c] for c in columns]))

    def features(frame):
        return sparse.hstack([vocab.transform(frame[c]) for c in columns], format="csr")

    model = LogisticRegression(C=1., solver="lbfgs", max_iter=500, tol=.0001).fit(features(texts), train.target)
    for split, frame in panels.items():
        save(model.predict_proba(features(frame[columns].map("\n".join))), frame.index, f"{split}_tfidf")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", default="data/train.csv", help="train.csv из lmarena-ai/arena-human-preference-55k")
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    PRED.mkdir(parents=True, exist_ok=True)
    train, study, _ = load_data()
    raw = read_raw(args.raw)
    for column in ["prompt", "response_a", "response_b"]:
        assert raw.loc[study.index, column].tolist() == study[column].tolist(), "тексты не совпали с ДЗ2"
    ood = out_of_domain(raw, study)
    test = in_domain_test()
    audit = pd.read_csv(BUNDLE / "split_audit.csv", dtype={"id": str}).set_index("id")
    panel = study[["target"]].join(audit[["component", "judge_panel"]])
    panel.to_csv(OUT / "study.csv")
    test[["component", "target"]].to_csv(OUT / "test.csv")
    ood[["component", "target"]].to_csv(OUT / "ood.csv")
    panels = {"study": study, "test": test, "ood": ood}
    tfidf(train, panels)
    for mode in args.modes:
        for seed in args.seeds:
            run(mode, seed, train, panels)


if __name__ == "__main__":
    main()

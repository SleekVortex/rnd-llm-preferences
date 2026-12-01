"""Выбранная модель финала, обученная на всем train ДЗ1, с прогнозами на парах выбора, test и вне домена.

Qwen3-4B с LoRA и перестановкой ответов в train, гиперпараметры из ДЗ2. Из train убираем пары,
на которых учился PairJudge (из них взят test), и все пары, связанные с оценочными выборками
одинаковым первым запросом или одинаковой парой ответов после нормализации. Нужна GPU с CUDA.

    python -m experiments.full_train --raw data/train.csv --epochs 1
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from experiments.final_train import MODES, PRED, SOURCES, new_classifier, read_raw, save
from experiments.robustness import BUNDLE, encode, one_epoch, predict

OUT = Path("experiments/reports/final")
MODE = "large_lora_swap"


def norm(turns):
    return re.sub(r"\s+", " ", "\n".join(turns)).strip().lower()


def keys(frame):
    first = frame.prompt.map(lambda t: norm(t[:1]))
    pair = [tuple(sorted((norm(a), norm(b)))) for a, b in zip(frame.response_a, frame.response_b)]
    return first, pd.Series(pair, index=frame.index)


def full_train(raw):
    """Все пары train ДЗ1 без пар PairJudge и без связей с оценочными выборками."""
    audit = pd.read_csv(BUNDLE / "split_audit.csv", dtype={"id": str}).set_index("id")
    groups = pd.read_csv("experiments/reports/hw2/encoder_pairjudge_tuning/train_groups.csv", dtype={"id": str})
    evaluated = pd.Index([])
    for split in ["study", "test", "ood"]:
        evaluated = evaluated.union(pd.read_csv(OUT / f"{split}.csv", dtype={"id": str}).id)
    train = raw.drop(index=audit.index).drop(index=groups.loc[groups.pair_known, "id"])
    first, pair = keys(train)
    eval_first, eval_pair = keys(raw.loc[evaluated])
    linked = first.isin(set(eval_first)) | pair.isin(set(eval_pair))
    report = dict(hw1_train=len(raw) - len(audit), pairjudge_rows=int(groups.pair_known.sum()),
                  linked_to_evaluation=int(linked.sum()), train_rows=int((~linked).sum()))
    assert not train.index.intersection(evaluated).size
    return train.loc[~linked], report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", default="data/train.csv")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    raw = read_raw(args.raw)
    train, report = full_train(raw)
    print(report, flush=True)
    cfg = MODES[MODE]
    repo, revision = SOURCES[cfg["size"]]
    tok = AutoTokenizer.from_pretrained(repo, revision=revision)
    t = time.perf_counter()
    rows = encode(train, tok) + encode(train, tok, swap=True)
    y = train.target.to_numpy(dtype=np.int64)
    y = np.concatenate([y, np.array([1, 0, 2])[y]])
    net = new_classifier(MODE, tok.pad_token_id, args.seed)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=.01, fused=True)
    for epoch in range(1, args.epochs + 1):
        one_epoch(net, opt, rows, y, tok.pad_token_id, epoch, args.seed)
        print("эпоха", epoch, "готова за", round(time.perf_counter() - t), "с", flush=True)
    seconds = round(time.perf_counter() - t)
    name = f"full_{MODE}_seed{args.seed}"
    for split in ["study", "test", "ood"]:
        ids = pd.read_csv(OUT / f"{split}.csv", dtype={"id": str}).id
        frame = raw.loc[ids]
        save(predict(net, encode(frame, tok), tok.pad_token_id), frame.index, f"{split}_{name}")
        back = predict(net, encode(frame, tok, swap=True), tok.pad_token_id)[:, [1, 0, 2]]
        save(back, frame.index, f"{split}_{name}_swap")
    info = dict(model=repo, revision=revision, mode=MODE, seed=args.seed, lr=cfg["lr"], epochs=args.epochs,
                seconds=seconds, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), **report)
    (PRED / f"{name}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
    print(name, "готово", flush=True)


if __name__ == "__main__":
    main()

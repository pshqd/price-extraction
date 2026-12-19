"""Контекстный классификатор упоминаний цены с RuBERT-tiny2."""

import time

import numpy as np
import torch
from torch import nn
from transformers import BertModel, BertTokenizerFast

from features import clean
from prices import spans

NAMES = {"Realty": "недвижимость", "Services": "услуги", "Transport": "транспорт", "Goods": "товары"}


def contexts(row):
    messages = row["messages"]
    texts = [clean(m["text"]) for m in messages]
    roles = ["продавец" if m["side"] else "покупатель" for m in messages]
    turns = [f"{role}: {t}" for role, t in zip(roles, texts)]
    for i, msg in enumerate(messages):
        if msg["side"]:
            continue
        s = msg["text"]
        before = " ".join(turns[max(0, i - 3) : i])[-135:]
        after = " ".join(turns[i + 1 : i + 4])[:135]
        for a, b in spans(s):
            price = s[a:b]
            left = before + " покупатель: " + clean(s[:a])[-145:]
            right = price.lower() + " # " + clean(s[b:])[:145] + " " + after
            yield NAMES[row["vertical"]], left, right, price


def tokenize(rows, path):
    tok = BertTokenizerFast.from_pretrained(path, local_files_only=True)
    records = [(i, *c) for i, r in enumerate(rows) for c in contexts(r)]
    categories = {t: tok.encode(t, add_special_tokens=False) for t in NAMES.values()}
    data = []
    for offset in range(0, len(records), 1024):
        part = records[offset : offset + 1024]
        lefts = tok([x[2] for x in part], add_special_tokens=False)["input_ids"]
        rights = tok([x[3] for x in part], add_special_tokens=False)["input_ids"]
        for (i, cat, _, _, p), l, r in zip(part, lefts, rights, strict=True):
            prefix = [tok.cls_token_id] + categories[cat] + [tok.sep_token_id]
            budget = 64 - len(prefix) - 2
            n = min(len(l), max(budget // 2, budget - len(r)))
            ids = prefix + l[len(l) - n :]
            pos = len(ids)
            ids += [tok.mask_token_id] + r[: budget - n] + [tok.sep_token_id]
            data.append((i, ids, pos, p))
    return data


class ContextModel(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.bert = BertModel.from_pretrained(path, local_files_only=True, add_pooling_layer=False)
        self.bert.embeddings.word_embeddings.requires_grad_(False)
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(self.bert.config.hidden_size, 1))

    def forward(self, ids, positions):
        hidden = self.bert(input_ids=ids, attention_mask=ids.ne(0)).last_hidden_state
        return self.head(hidden[torch.arange(ids.shape[0], device=ids.device), positions]).flatten()


def fit(data, rows, fit_rows, valid_rows, path, device="cpu", seed=183, epochs=3):
    torch.set_num_threads(5)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ContextModel(path).to(device)
    train = np.array([j for j, (i, *_) in enumerate(data) if i in fit_rows])
    valid = np.array([j for j, (i, *_) in enumerate(data) if i in valid_rows])
    y = torch.tensor([float(p == rows[i].get("target")) if i in fit_rows else 0 for i, _, _, p in data])
    lengths = np.array([len(ids) for i, ids, k, p in data])
    x = torch.tensor([ids + [0] * (64 - len(ids)) for i, ids, k, p in data])
    pos = torch.tensor([k for i, ids, k, p in data])
    opt = torch.optim.AdamW(
        [
            {"params": model.bert.parameters(), "lr": 0.0001},
            {"params": model.head.parameters(), "lr": 0.001},
        ],
        weight_decay=0.01,
    )
    bs = 64
    total = epochs * ((len(train) + bs - 1) // bs)
    lr = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: min((t + 1) / 40, 1, (total - t) / (0.75 * total))
    )
    criterion = nn.BCEWithLogitsLoss()

    def batches(order):
        order = order[np.argsort(lengths[order], kind="stable")]
        return [order[i : i + bs] for i in range(0, len(order), bs)]

    def forward(idx):
        width = ((max(lengths[idx]) + 15) // 16) * 16
        return model(x[idx, :width].to(device), pos[idx].to(device))

    start = time.monotonic()
    for epoch in range(epochs):
        model.train()
        order = batches(rng.permutation(train))
        rng.shuffle(order)
        for j, idx in enumerate(order):
            opt.zero_grad(set_to_none=True)
            loss = criterion(forward(idx), y[idx].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            lr.step()
            if j % 100 == 0:
                print(
                    epoch,
                    j,
                    len(order),
                    round(loss.item(), 3),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        model.eval()
        scores = np.zeros(len(data))
        with torch.no_grad():
            for idx in batches(valid):
                scores[idx] = forward(idx).sigmoid().cpu().numpy()
        yield scores[valid]


def neural_scores(rows, boundary, keys, device, model_dir=None):
    """Никакая разметка за границей train не используется при обучении."""
    if model_dir is None:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            "cointegrated/rubert-tiny2",
            revision="e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae",
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
            ],
        )
    data = tokenize(rows, model_dir)
    if [(i, p) for i, _, _, p in data] != keys:
        raise ValueError("Порядок фрагментов RuBERT и CatBoost не совпал")
    fit_rows = set(range(boundary))
    valid_rows = set(range(boundary, len(rows)))
    checkpoints = list(fit(data, rows, fit_rows, valid_rows, model_dir, device))
    return np.mean(checkpoints[-2:], axis=0)

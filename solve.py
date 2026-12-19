"""Обучение, проверка на val и формирование answer.csv."""

import argparse
import csv
import json
from pathlib import Path

from sklearn.model_selection import train_test_split

from features import VERTICALS, matrix
from model import ensemble
from selection import THRESHOLD, choose


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["messages"] = json.loads(row.pop("payload"))
        if not row["chat_id"] or row["vertical"] not in VERTICALS:
            raise ValueError(f"Некорректный идентификатор или вертикаль в {path}")
    if path.name == "train.csv":
        # У повторяющихся диалогов могут расходиться метки.
        unique, conflicts = {}, set()
        for row in rows:
            key = row["chat_id"]
            if key in unique and row != unique[key]:
                conflicts.add(key)
            unique[key] = row
        rows = [row for key, row in unique.items() if key not in conflicts]
    if len({row["chat_id"] for row in rows}) != len(rows):
        raise ValueError(f"Повтор chat_id в {path}")
    return rows


def evaluate(rows, predictions):
    f1 = []
    print("vertical      P    T    C     F1")
    for v in VERTICALS:
        group = [(r["target"], p) for r, p in zip(rows, predictions, strict=True) if r["vertical"] == v]
        predicted = sum(p != "NONE" for t, p in group)
        truth = sum(t != "NONE" for t, p in group)
        correct = sum(t == p and t != "NONE" for t, p in group)
        f1.append(2 * correct / (predicted + truth) if predicted + truth else 0.0)
        print(f"{v:10} {predicted:4} {truth:4} {correct:4} {f1[-1]:.5f}")
    print(f"Macro-F1 = {sum(f1) / len(f1):.5f}")
    return sum(f1) / len(f1)


def decode(rows, probabilities, adjust_scores):
    scores = iter(probabilities)
    result = []
    for row in rows:
        prob, price = choose(row, scores, adjust_scores)
        result.append(price if prob >= THRESHOLD[row["vertical"]] else "NONE")
    if next(scores, None) is not None:
        raise ValueError("Не все фрагменты сопоставлены с сообщениями")
    return result


def write_answer(path, rows, predictions):
    header = ["chat_id", "target_price"]
    expected = []
    for row, price in zip(rows, predictions, strict=True):
        if not price or price != price.strip():
            raise ValueError("Пустой ответ или пробел по краям")
        if price != "NONE" and not any(not m["side"] and price in m["text"] for m in row["messages"]):
            raise ValueError("Суммы нет в тексте покупателя")
        expected.append([row["chat_id"], price])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(expected)
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader) != header or list(reader) != expected:
            raise ValueError("Данные изменились при записи CSV")
    print(f"{path}: {len(rows)} строк, NONE: {predictions.count('NONE')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Каталог с тремя CSV")
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument(
        "--holdout",
        type=int,
        metavar="SEED",
        help="Проверить на 25%% train без использования val и test и без записи CSV",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "mps", "cuda", "off"],
        default="cpu",
        help="Устройство RuBERT. off пропускает нейросеть",
    )
    parser.add_argument(
        "--model-dir", type=Path, help="Локальный каталог RuBERT-tiny2 для запуска без сети"
    )
    args = parser.parse_args()
    paths = [args.data / f"{part}.csv" for part in ("train", "val", "test")]
    if args.output.resolve() in {p.resolve() for p in paths}:
        parser.error("Нельзя перезаписывать входные файлы")
    if args.holdout is None:
        train, val, test = map(read_rows, paths)
    else:
        pool = read_rows(paths[0])
        fit, held = train_test_split(
            range(len(pool)),
            test_size=0.25,
            random_state=args.holdout,
            stratify=[(r["vertical"], r["target"] != "NONE") for r in pool],
        )
        train = [pool[i] for i in sorted(fit)]
        val = [pool[i] for i in sorted(held)]
        test = []
        print("Внутреннее разбиение train, seed =", args.holdout)
    print("train, val, test:", len(train), len(val), len(test), flush=True)
    rows = train + val + test
    data = matrix(rows)
    covered = {
        i
        for (i, _), label in zip(data[0], data[-1])
        if len(train) <= i < len(train) + len(val) and label
    }
    print(
        "Точный фрагмент найден в",
        len(covered),
        "диалогах val из",
        sum(r["target"] != "NONE" for r in val if r["target"]),
        flush=True,
    )
    probabilities = ensemble(data, len(train), rows, args.device, args.model_dir)
    raw = decode(val + test, probabilities, False)
    final = decode(val + test, probabilities, True)
    print("Самый уверенный кандидат:")
    evaluate(val, raw[: len(val)])
    print("С контекстными правилами и сравнением сумм:")
    evaluate(val, final[: len(val)])
    if args.holdout is None:
        write_answer(args.output, test, final[len(val) :])


if __name__ == "__main__":
    main()

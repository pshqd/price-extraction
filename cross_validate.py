"""Проверка по четырём частям train с повторным обучением всего ансамбля."""

import argparse
from pathlib import Path

from sklearn.model_selection import StratifiedKFold

from model import ensemble
from solve import decode, evaluate, matrix, read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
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
    rows = read_rows(args.data / "train.csv")
    strata = [r["vertical"] + str(r["target"] != "NONE") for r in rows]
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=7241)
    out = [None] * len(rows)
    for fold, (train, held) in enumerate(cv.split(rows, strata), start=1):
        print(f"Разбиение {fold}/4", flush=True)
        fit = [rows[i] for i in train]
        check = [rows[i] for i in held]
        combined = fit + check
        probs = ensemble(matrix(combined), len(fit), combined, args.device, args.model_dir)
        guesses = decode(check, probs, True)
        evaluate(check, guesses)
        for i, value in zip(held, guesses, strict=True):
            out[i] = value
    if None in out:
        raise ValueError("Пропущены диалоги")
    print("По всем отложенным прогнозам")
    evaluate(rows, out)


if __name__ == "__main__":
    main()

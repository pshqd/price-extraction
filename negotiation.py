"""Сопоставление предложений с репликами второй стороны."""

import re
from math import log10

from features import clean
from prices import amount, spans


def relative(value, other):
    """Отношение в логарифмической шкале с поправкой на пропущенные тысячи."""
    if value <= 0 or other <= 0:
        return 5.0
    delta = log10(value / other)
    return delta - 3 * round(delta / 3)


def comparisons(value, others):
    ratios = [relative(value, x) for x in others if x > 0]
    nearest = min(ratios, key=abs, default=5.0)
    return [
        len(ratios),
        nearest,
        abs(nearest),
        abs(nearest) < 1e-6,
        -0.30 < nearest < -0.001,
        0.001 < nearest < 0.30,
        value in others,
    ]


QUESTIONS = [
    r"за сколько|почем|сколько (?:да|предл|готов|хот)|ваш[аеуи] (?:цен|предл|вариант)|предла|предло|цену|даете|какая цена",
    r"бюдж|сумм|расс?чит|сколько|диапазон|готов|почем|продать|цен[аеы]",
    r"размер|количеств|сколько (?:метр|штук|человек|час|лет)|какой год|дата|сколько нужно|какого|когда|время|адрес",
    r"отка|нет\b|мало|всего (?:добр|хор)|не (?:отдам|могу|продам|интерес|устро)|дешев|смешн|отличн|не готов|увы",
    r"торг|уступ|сниж|мин[и.]|последн|кра[йя]|забира|отдам|цен[аеу]|возможн|меньше|ниже",
]
SIGNALS = [
    r"\b(?:за|до|по|за все|за него|за нее|готов\w*|хочу|дам|даю|давай\w*|предлаг\w*|предлож\w*|только|налич\w*|от силы|если|примерно|около|максимум|край|на руках|порядка|сумму|хотел\w*|ближе к)\s*[+~:–-]*$",
    r"^(?:за (?:все|него|нее|оба)|дам|могу|можно|подойдет|предложу|хотя бы|макс|возьм|нал|договор|выйдет|устро|реал|интерес|заб|беру|соглас|отд|прод|уступ|дава|сда|даю|край|улож|смож|готов)",
    r"бюдж|потолок|сумм|предлаг|предлож|расс?чит|цен[ауые]|дорог|дешев|максим|скидк|уступ|торг|хоч|улож|денег|тыс|руб|₽",
    r"\bза\b|заб[еи]|возьм|куп[ли]|отда|готов|беру|можно|договор|продад|скин|согла|приед|хотел|если|смож|удобно",
    r"размер|высот|ширин|штук|метр|человек|час|минут|дня|соток|жил|площадь|этаж|срок|лет|числа|адрес|врем|месяц",
]
QUESTIONS = list(map(re.compile, QUESTIONS))
SIGNALS = list(map(re.compile, SIGNALS))


def extra(row):
    messages = row["messages"]
    texts = [clean(m["text"]) for m in messages]
    ranges = [list(spans(m["text"])) for m in messages]
    amounts = [[amount(m["text"][a:b]) for a, b in rr] for m, rr in zip(messages, ranges)]
    # Одну мысль нередко отправляют несколькими короткими сообщениями подряд.
    for i, msg in enumerate(messages):
        if msg["side"] or not ranges[i]:
            continue
        previous = [j for j in range(i) if messages[j]["side"]]
        following = [j for j in range(i + 1, len(messages)) if messages[j]["side"]]
        start = previous[-1] + 1 if previous else 0
        end = following[0] if following else len(messages)
        prev = " ".join(texts[j] for j in previous[-2:])
        reply = " ".join(texts[j] for j in following[:2])
        earlier = " ".join(texts[start:i])
        later = " ".join(texts[i + 1 : end])
        for k, (a, b) in enumerate(ranges[i]):
            val = amounts[i][k]
            left, right = clean(msg["text"][:a]), clean(msg["text"][b:])
            x = [i - start, end - i - 1, len(earlier), len(later), len(prev), len(reply)]
            for inds in (previous[-2:], following[:2]):
                x.extend(comparisons(val, [v for j in inds for v in amounts[j]]))
            buyers = [j for j in range(len(messages)) if not messages[j]["side"]]
            x.extend(
                comparisons(
                    val, [v for j in buyers for n, v in enumerate(amounts[j]) if (j, n) != (i, k)]
                )
            )
            for text in (prev, reply):
                x.extend(bool(p.search(text)) for p in QUESTIONS)
            for text in (earlier[-100:], later[:100], left[-32:], right[:32]):
                x.extend(bool(p.search(text)) for p in SIGNALS)
            x.extend([bool(re.search(r"\d", t)) for t in (earlier, later)])
            x.extend(
                [
                    bool(re.search(r"\bза\s*$", left)),
                    bool(re.search(r"\bдо\s*$", left)),
                    bool(re.search(r"^\s*[,!?.)]*$", right)),
                    bool(re.search(r"^\s*[,!?.)]*$", left)),
                    bool(re.search(r"^[а-яa-z]", right))
                    and b < len(msg["text"])
                    and msg["text"][b].isalpha(),
                    bool(
                        re.search(
                            r"^(?:не )?(?:готов|могу|можно|устро|смож|хоч|сдела|отда|куп|за)", right
                        )
                    ),
                ]
            )
            yield x

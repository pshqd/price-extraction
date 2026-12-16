"""Признаки отдельных упоминаний, включая контекст переговоров."""

import re

import numpy as np

from prices import MASK, MILLION, THOUSAND, amount, spans

VERTICALS = ("Goods", "Transport", "Realty", "Services")
CUES = [
    r"\bза\b",
    r"\bдо\b",
    r"бюдж|бюжд|рассчит|расчит|расчет|планир|улож|вложит|не более|позволить",
    r"макс|предел|кра[йя]|потол|больш[еа] нет|всего есть|располага|на руках|в наличии",
    r"отда|отдо|прода[дш]|уступ|отпуст|подвине|сда[дтш]|сдад",
    r"заб[ие]|возьм|куп[илю]|бер[уеё]|взя[лт]|сня[лт]|сним",
    r"предл[ао]|дам\b|даю\b|дадим|давай|даете",
    r"готов|могу|можем|смогу|смогли|получится|возможно|смож|можно|может",
    r"рассм|расмат|интересн|догов|устро|соглас|реально|вариант|пойд[её]т|норм|по рукам",
    r"приед|приеха|сегодня|завтра|выез|подъе|налич|нал\b|самовывоз|сразу|сейчас",
    r"цен[уаые]|стоим|сумм|день[гж]|дорог|дешев|ценник|руб|торг|оплат|плат|хочу",
    r"скид|скин|сброс|сниз|сбав|уступ|минус|торг|сделае|подвин",
    r"доплат|обмен|меняю|поменя|взнос|плат[её]ж|месяц|рассроч|кредит",
    r"достав|отправ|комисс|авито|пересыл|транспортир",
    r"скольк|сто[ия]т|стои[лм]|обойд[её]т|выйдет|поч[её]м|рассчита|посчит|указа|объявлен",
    r"был[аои]? |бра[лт]|купил|продал|наш[её]л|други|магазин|нов[ыа]|продают|видел",
    r"год|пробег|км\b|куб|размер|метр|кв\b|соток|комнат|этаж|человек|чел\b|час|дн[яе]|минут",
    r"январ|феврал|март|апрел|ма[яй]\b|ию[нл]|август|сентяб|октябр|ноябр|декабр|числа|врем",
    r"заплачу|готов\w* (?:дать|отдать|заплатить)|даю\b|могу дать|смож[еь]|смогли|сдела[еий]|получит|проучит|пойдет",
    r"покупал|купил|брал|продал|продаю|продана|продавал|продам|отдам|выставл|нашел|предложили|просят",
    r"в район|около|рассматривал|хотел|желал|думал|ожидал|надеял|желательн|примерно|устрои|сойтись|пределах|на сумму",
    r"заказ|услуг|работ|ремонт|аренд|дорого|нужно|нужен|хотел|ищ[уе]|сдела",
]
REPLIES = [
    r"\bнет\b|не[ат]т|не[а ]|не\b|отказ|не интересно|дороже|мал[оа]|дешев|смешно|мимо|увы|низк",
    r"мин[и.]|кра[йя]|торг|цен|отдам|уступ|готов|могу|отда|скин|продам|послед|предло|меньше",
    r"да\b|соглас|давай|забира|приез|хорошо|ок\b|конечно|можно|ладно",
    r"сколько|ваш[аиуе]|предл|бюдж|рассч|условия|сумму|за сколько|какую|рассмат",
    r"\d",
    r"\?",
    r"руб|₽|тыс|млн",
    r"здрав|добры|привет",
]
CUES = list(map(re.compile, CUES))
REPLIES = list(map(re.compile, REPLIES))


def clean(s):
    return " ".join(MASK.sub(" ", s).lower().replace("ё", "е").split())


def fragments(row):
    messages = row["messages"]
    texts = [clean(m["text"]) for m in messages]
    buyers = [i for i, m in enumerate(messages) if not m["side"]]
    candidates = [
        (i, a, b, messages[i]["text"][a:b]) for i in buyers for a, b in spans(messages[i]["text"])
    ]
    values = [amount(c[-1]) for c in candidates]
    counts = [sum(u == i for u, *_ in candidates) for i in range(len(messages))]
    for k, (i, a, b, original) in enumerate(candidates):
        msg = messages[i]["text"]
        left, right = clean(msg[:a]), clean(msg[b:])
        price = original.lower()
        digits = re.sub(r"\D", "", price)
        val = values[k]
        before = [t for j, t in enumerate(texts[:i]) if messages[j]["side"]]
        after = [t for j, t in enumerate(texts[i + 1 :], i + 1) if messages[j]["side"]]
        prev, reply = before[-1] if before else "", after[0] if after else ""
        nearby = " ".join(texts[j] for j in buyers if 0 < abs(j - i) <= 2)
        features = [row["vertical"] == v for v in VERTICALS]
        features.extend(
            [
                len(price),
                len(digits),
                not digits,
                digits.startswith("0"),
                digits.endswith("0"),
                digits.endswith("00"),
                digits.endswith("000"),
                digits.endswith("5"),
                val,
                int(digits[:9] or 0),
                1950 <= val <= 2035,
                val <= 31,
                val <= 12,
                val <= 24,
                bool(re.search(MILLION, price)),
                bool(re.search(THOUSAND + "|т", price)),
                bool(re.search("[р₽$]", price)),
                "м" in price,
                " " in price,
                "." in price,
                "," in price,
                len(price) != len(digits),
                bool(re.search(r"\d[.,]\d{1,2}\b", price)),
                len(candidates),
                counts[i],
                k,
                len(values) - k - 1,
                k / max(len(values) - 1, 1),
                val == max(values),
                val == min(values),
                values.count(val),
                max(values[:k], default=0) > val,
                max(values[k + 1 :], default=0) > val,
                i,
                len(messages),
                len(messages) - i - 1,
                len(buyers),
                len(before),
                len(after),
                i == buyers[-1],
                i == buyers[0],
                len(prev),
                len(reply),
                len(texts[i]),
                len(left),
                len(right),
                bool(re.search(r"\d+ *[-–—] *$", left)),
                bool(re.search(r"\bза *\d+ *[-–—] *$", left)),
                bool(re.search(r"^[-–—] *\d", right)),
                bool(
                    re.search(
                        r"^(?:м|км|шт|сут|час|литр|лет|см|кил|дн|чел|сот|эт|куб|сек|тон|г\b|кг|мин|кв)",
                        right,
                    )
                ),
                bool(re.search(r"^не готов\b|^дорого|^много|^не могу|^это дорого", right)),
                bool(
                    re.search(
                        r"\b(?:готов\w*|могу|хочу|хотел\w*|давай\w*|предлож\w*|бюджет\w*|есть)\b.{0,15}$",
                        left,
                    )
                ),
                bool(
                    re.search(
                        r"\b(?:бюджет\w*|расс?чит\w*|предел\w*|максим\w*|улож\w*|около|не более|по цене|сумм\w*)\b.{0,25}$",
                        left,
                    )
                ),
                bool(
                    re.search(
                        r"^(?:дам|даю|могу|готов|заб|отда|купи|возьм|сдела|предл|давай|макс|устрои|смож|договор|улож|хотя бы|край)",
                        right,
                    )
                ),
                bool(re.search(r"\b(обмен|скидк|доплат|скин|торг|рассроч)\w*.{0,12}$", left)),
                len(left.split()),
                len(right.split()),
                not left,
                not right,
                "?" in right,
                right.startswith("?"),
                "?" in left,
                price in prev,
                price in reply,
                any(price in t for t in before),
                bool(re.search(r"\d", left)),
                bool(re.search(r"\d", right)),
                a > 0 and msg[a - 1].isalpha(),
                b < len(msg) and msg[b].isalpha(),
            ]
        )
        for pattern in [
            r"за$",
            r"\bдо$",
            r"\bна$",
            r"\bпо$",
            r"\bв$",
            r"\bот$",
            r"\bс$",
            r"[-–—]$",
            r"[:+]$",
            r"\d *[-–—]$",
            r"(\bза|\bдо) *\S{0,2}$",
            r"(макс\w*|бюджет\w*|предлаг\w*|предлож\w*|дам|даю|давайте|есть|около|только)$",
            r"(скин|сбав|доплат|скид|уступ|достав|сброс|торг)\w*.{0,10}$",
        ]:
            features.append(bool(re.search(pattern, left)))
        for pattern in [
            r"^[-–—]",
            r"^[:%+/]",
            r"^[-–—:]\s*\d",
            r"^([xх*]|\d)",
            r"^за\b",
            r"^(кг|шт|штук|км|мм|см|г[. ]|год|лет|м2|метр|кв|сот|этаж|чел|час|мин|дн|сут|раз|куб|литр|л\b|комн|пар|спал|тон|дек|янв|фев|ноя)",
            r"^(отда|уступ|сда|прода|заб|возь|куп|бер|готов|согл|мож|рассм|интерес|устро|предл|дам|дорог|сдел|макс)",
            r"^(и |бы |не |с |на |если )",
            r"^[а-яa-z]",
            r"^\W*$",
        ]:
            features.append(bool(re.search(pattern, right)))
        for text in [left[-48:], right[:48], texts[i], nearby]:
            features.extend(bool(p.search(text)) for p in CUES)
        for text in [prev, reply]:
            features.extend(bool(p.search(text)) for p in REPLIES)
        context = re.sub(r"\d+", "0", f"^{left[-75:]} # {right[:75]}$")
        response = re.sub(r"\d+", "0", f"<{prev[-60:]} | {reply[:65]}>")
        yield original, features, context, response


def matrix(rows):
    keys, numeric, context, response, labels = [], [], [], [], []
    for index, row in enumerate(rows):
        for price, f, c, r in fragments(row):
            keys.append((index, price))
            numeric.append(f)
            context.append(c)
            response.append(r)
            labels.append(price == row.get("target"))
    return keys, np.asarray(numeric, dtype=np.float32), context, response, np.array(labels)

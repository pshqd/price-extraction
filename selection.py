"""Решение на уровне диалога."""

import re
from math import log10

from features import clean
from intent import refine
from negotiation import relative
from prices import comparable, display_price, spans
from service_context import service_score

THRESHOLD = {"Goods": 0.40, "Transport": 0.40, "Realty": 0.35, "Services": 0.30}


def adjust(score, left, right, price, previous=""):
    # Размеры и время записывают теми же цифрами, что и цены.
    if re.search(r"\d\s*[*xх×:]\s*$", left) or re.match(r"^[*xх×:]\s*\d", right):
        return score * 0.05
    if re.search(r"\b(?:перепродаж\w*|продавал\w*|уехал\w*|ушл\w*|продан\w*)\b.{0,16}$", left):
        return score * 0.20
    if re.match(r"^но (?:могу|готов\w*)\b.*\d", right):
        return score * 0.5
    # Отделяем отказ от вопроса «не готовы продать?».
    if re.match(r"^(?:не готов[а]?\b(?!.*\?)|не могу\b|мне дорого|для меня дорого|это дорого)", right):
        return 0.0
    if re.search(
        r"(?:\bскидк\w*|доплат\w*|скинете|скиньте|скинуть|сбросите|сбросить) *(?:в |на )?$", left
    ):
        return score * 0.15
    if re.search(r"(?:\bуступите|\bскинете) *$", left) and right.startswith("на "):
        return score * 0.15
    if re.search(
        r"\b(?:покупал[аи]?|купил[аи]?|брал[аи]?|продал[аи]?|продана|продавал[аи]?|продаю|отдам|продам) +за$",
        left,
    ):
        return score * 0.25
    if re.match(r"^(?:см|мм|км|кг|час\w*|соток|человек|лет|год\w*|шт\w*|тонн\w*|метр\w*)\b|^%", right):
        return score * 0.12
    if re.search(r"\b(?:взял[аи]?|продал[аи]?|купил[аи]?|нашел|нашла) уже\b", right[:22]):
        return score * 0.20
    if re.search(r"\b(?:доплата|платеж|кредит|взнос|пробег)\b.{0,8}$", left):
        return score * 0.35
    if re.match(r"^[-–—] *\d", right):
        return score * 0.35
    if re.search(r"\d", price):
        if re.match(
            r"^(?:кв\.?\s*м|дн[яе]|суток|года?|лет|числа|месяц\w*|январ\w*|феврал\w*|марта|апреля|мая|ию[нл]я|августа|сентября|октября|ноября|декабря)\b",
            right,
        ):
            return score * 0.15
        # Реплика из одного числа в ответ на запрос конкретной цены.
        if (
            not left
            and not right
            and score > 0.15
            and re.search(
                r"\b(?:бюджет\w*|крайн\w*|по цене|какая цена|ваша цена|сколько край|какую сумму|сколько готовы)\b",
                previous[-100:],
            )
        ):
            return max(0.55, score)
        if re.match(r"^(?:потолок|бюджет|больше нет|это предел)\b", right) or re.search(
            r"\b(?:хочу по|цен[уа] (?:вижу|устроит)|готов заплатить|мой предел|максимум за|по бюджету|хотелось бы до|расс?читывал на|край(?:няя)? (?:это|цена)|цена вопроса до)\b.{0,5}$",
            left,
        ):
            return max(0.65, score)
        if score > 0.15 and re.search(r"\b(?:ближе к|ориентируюсь на|в районе|около)$", left):
            return max(0.50, score)
        if (
            re.search(
                r"\b(?:сделать|сможете|готовы|можно|выполнить|предложить|договориться)\b.{0,20}\bза$",
                left,
            )
            and score > 0.14
        ):
            return max(0.55, score)
        explicit = (
            re.search(
                r"\b(?:бюджет(?:а|у|ом|е)?|расс?читыва\w*|готов[аы]? (?:отдать|заплатить|дать)|предлагаю|могу предложить|хотел[аи]? (?:бы )?за|в пределах|не более|не больше|готов[аы]? на|готов[аы]? за|потолок|планирую|желаемая цена|по цене|крайняя|могу отдать за)\b.{0,12}$",
                left,
            )
            or re.search(
                r"\b(?:предлагают за|предложили за|давай\w*|начнем от|за|бюджет\w*) +\d+(?:[.,]\d+)? *[-–—]$",
                left,
            )
            or re.match(
                r"^(?:улож\w*|потолок|предлагаю|даю|могу дать|если решите|получится|предложили|договоримся|могу предложить|готов[аы]? (?:забрать|купить|дать))\b",
                right,
            )
            or (
                re.search(r"\bза$", left)
                and re.match(
                    r"^(?:не )?(?:отдадите|отдашь|заберу|куплю|возьму|возьмете|сделаете|договоримся|готовы взять|готов[аы]? (?:купить|забрать))\b",
                    right,
                )
            )
        )
        if explicit and score > 0.025:
            return max(0.65, score)
    return score


def choose(row, scores, adjust_scores=True):
    offers = []
    previous = ""
    for msg in row["messages"]:
        if msg["side"]:
            previous = clean(msg["text"])
            continue
        s = msg["text"]
        for a, b in spans(s):
            price = s[a:b]
            score = next(scores)
            if adjust_scores:
                raw = score
                left, right = clean(s[:a]), clean(s[b:])
                score = adjust(raw, left, right, price, previous)
                if row["vertical"] == "Services":
                    score = service_score(raw, score, left, right, price, previous)
                score = refine(row["vertical"], raw, score, left, right, price, previous)
            offers.append((score, display_price(s, a, b) if adjust_scores else price))
    best = max(offers, default=(0.0, "NONE"))[0]
    if not best:
        return 0.0, "NONE"
    # Сопоставляем суммы, только когда уверенность в предложениях близка.
    cutoff = min(best, max(THRESHOLD[row["vertical"]], 0.8 * best))
    pool = [(p, t) for p, t in offers if p >= cutoff]
    if not adjust_scores:
        return max(offers)
    leader = max(offers)[1]
    value = comparable(leader)
    # «12 тыс» и «13» могут относиться к одной шкале. Возвращаем исходный срез.
    candidates = [(relative(comparable(t), value), p, t) for p, t in pool if comparable(t) > 0]
    if value <= 0:
        return best, leader
    return best, max(item for item in candidates if 0 <= item[0] <= log10(4))[2]

"""Уточняем роль числа по вопросу продавца и словам рядом с суммой."""

import re

from negotiation import relative
from prices import comparable, spans

PARAMETER = re.compile(
    r"\b(?:пробег|метраж|площадь|какой вес|вес|сколько (?:лет|человек|штук|метров|квадратов|км|тонн)|"
    r"какой (?:размер|объем|рост)|габариты|сколько весит|сколько проехал|какая длина|"
    r"высота|ширина|штрафы|мощность|количество|какого года|какой год)\b"
)
SCHEDULE = re.compile(
    r"\b(?:во сколько|по времени|врем[яе]|записать|записаться|когда|часов|в какое|после обеда|вечером|утром)\b"
)
PRICE_QUESTION = re.compile(
    r"\b(?:цен\w*|стоим\w*|почем|деньг\w*|бюджет\w*|за сколько|сколько хотите|торг\w*|предлож\w*|готовы отдать|крайн\w*)\b"
)
SHORT = re.compile(
    r"^(?:(?:ну|да|примерно|около|где то|где-то|в районе|на|в|будет|это|до|после|к)\s*){0,3}$"
)
MEASURE = re.compile(
    r"^(?:числ(?:о|а|ах|ам)|квадрат\w*|кв\b|штук\w*|недел\w*|дней|суток|раза?|этаж\w*|"
    r"минут\w*|месяц\w*|сотк\w*|тонн\w*|года?|лет|гб|грамм\w*|литр\w*|чел\w*|кг|км|шт|см|мм|час\w*|метр\w*)\b"
)
DECLINE = re.compile(
    r"^(?:(?:это|мне|нам|для меня|для нас|уже|я|мы|мне это|это мне|слишком) +){0,3}"
    r"(?:не ?интересн\w*|дороговато|дорого|не потян\w*|не по карману|не осил\w*|не устраивает|не подходит|не возьму|не буду брать)\b"
)
DIRECT = re.compile(
    r"\b(?:готов\w* (?:бы )?(?:предложить|купить|отдать|взять|заплатить)|"
    r"предлага(?:ю|ем)(?: вам)?|мой бюджет|макс(?:имум)?|хочу купить|могу собрать|"
    r"рассматриваю покупку|давайте договоримся|договориться на|планиру\w* (?:снять|купить)|"
    r"за сколько согласны)\b[^\d.!?]{0,20}$"
)


def refine(vertical, raw, score, left, right, price, previous):
    l, r = left[-66:].rstrip(" ,:.-"), right.lstrip(" ,.!:-")
    prev = previous[-105:]
    val = comparable(price)
    if not val or not score:
        return score
    money = re.search(r"руб|₽|[ркk]$|тыс|млн", price.lower())
    # Уточнение комплектации или наличия, пересказ оценки, сумма обмена.
    if re.match(r"^(?:в наличии|есть в наличии|есть в продаже|имеется)\s*\?", r):
        return min(score, 0.12)
    if re.match(r"^за (?:об[ае]|все|один|штуку|кажд\w*) или\b", r) and "?" in r:
        return min(score, 0.12)
    if re.search(r"\b(?:то есть|получается|правильно поним\w*)\b", l) and re.match(
        r"^(?:правильно|верно|так|все верно)\b", r
    ):
        return min(score, 0.12)
    if re.search(
        r"\b(?:авито оценка|автооценка|оценка|средняя цена|по рынку|рыночная цена)\b\D{0,21}$", l
    ):
        return min(score, 0.12)
    if re.match(
        r"^(?:выставл\w* буду|буду продавать|буду выставлять|без \w+ это много)\b", r
    ) or re.search(r"\b(?:выставлю|выставил[аи]?|продать потом|продам потом) за$", l):
        return min(score, 0.12)
    if re.search(r"\b(?:плюс|добавлю)$|\+$", l) and re.match(
        r"^(?:с меня|с моей стороны|добавлю|сверху)\b", r
    ):
        return min(score, 0.12)
    if (
        re.search(
            r"\b(?:наскреб|насобирал|накопил|на руках есть|готов заплатить чуть больше)\b\D{0,8}$", l
        )
        and raw > 0.1
        and score >= raw
    ):
        return max(score, 0.6)
    # Отдельная плата, размер скидки и первоначальный взнос.
    if re.match(
        r"^(?:отдам|внесу|заплачу|дам)\b.{0,10}\bостальн\w* .{0,10}(?:потом|частями|рассроч|месяц)", r
    ):
        return min(score, 0.12)
    if re.search(
        r"\b(?:доплат\w*|скидк\w*|скин\w*|уступ\w*|выше рынка|дороже рынка|выше рыночн\w*) (?:почти |ровно |хотя бы )?на$",
        l,
    ):
        return min(score, 0.12)
    if re.match(r"^(?:готов\w* |могу |я )?(?:допла[тч]\w*|скидк\w*)\b", r) and not l.endswith("до"):
        return min(score, 0.1)
    if (
        re.search(
            r"\b(?:доставка|доставку|пересылка|доставки|пересылку|доплат[ауы])\b[^.?!\d,]{0,20}$", l
        )
        and not re.search(r"(?:с доставк|вместе|итого|все за|всё за|включая)", l)
        and vertical != "Services"
    ):
        return min(score, 0.15)
    if (
        re.search(r"\b(?:сколько|какая|размер|какую)\b.{0,14}\bдоплат\w*", prev)
        and SHORT.fullmatch(l)
        and not r
        and not PRICE_QUESTION.search(prev)
    ):
        return min(score, 0.12)
    if re.search(r"\b(?:кредит\w*|ипотек\w*)\b", l) and re.search(
        r"\b(?:за эту сумму|за эти деньги|за столько)\b", r[:55]
    ):
        return max(raw, score)
    if not money and re.match(
        r"^(?:%|м²|(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря|досок|отзывов|секций|экземпляров)\b)",
        r,
    ):
        return min(score, 0.07)
    if (
        re.search(
            r"\b(?:за|до|в пределах|бюджет|макс(?:имум)?|цена|продавать|предложить|рассчитывал на) +\d+(?:[.,]\d+)? *[-–—]$",
            left,
        )
        and money
        and not re.search(r"плат[её]ж|взнос|скидк|доплат", l)
        and re.search(r"напиш|позвон|рассмотр|если|улож|соглас|устро", r[:45] + " " + l)
    ):
        return max(score, 0.54)
    if not money and (
        MEASURE.match(r) or re.search(r"\b(?:лет|месяц\w*|часов|дней|минут|недель) (?:на|до|в|к)$", l)
    ):
        return min(score, 0.07)
    if SHORT.fullmatch(l) and not PRICE_QUESTION.search(prev) and not money:
        if PARAMETER.search(prev) and re.fullmatch(r"[!?., ]*|примерно[.! ]*", r):
            return min(score, 0.08)
        if (
            SCHEDULE.search(prev)
            and val < 25
            and re.match(r"^(?:$|получится|могу быть|можно|удобно|подойдет|[?!])", r)
        ):
            return min(score, 0.08)
    if (
        vertical == "Services"
        and not money
        and re.search(r"\bпотол(?:ок|ки)\b", l)
        and re.search(r"м²|кв\.? м|метраж|площадь|квадрат", prev)
    ):
        return min(score, 0.08)
    if DECLINE.match(r) and "?" not in r[:28] and not re.search(r"меньше|ниже|дешевле|менее", l):
        return score * 0.2
    if re.match(r"^(?:за что|за сколько|правильно|верно)\b", r) and "?" in r:
        return score * 0.25
    if re.search(
        r"\b(?:у вас|в объявлении|раньше|до этого|вчера|просто она|сначала|там)\b.{0,24}\b(?:был[аи]?|стоял[аи]?|указан[ао]?|писали|стоит|написано|написали)(?: цена)?$",
        l,
    ):
        return score * 0.25
    if re.search(
        r"\b(?:я так понял\w*|правильно понимаю|не ?понятно по цене|что входит|в объявлении указано)\b.{0,18}$",
        l,
    ):
        return score * 0.25
    if re.search(
        r"\b(?:выставил[аи]?|предлагают|продают|просят|платим|снимаю|снимаем|брали|отдал[аи]?|заплатил[аи]?) (?:за|по)$",
        l,
    ) or re.match(r"^(?:продают|сдают|продавал[аи]?|отдал[аи]?|заплатил[аи]?)\b", r):
        if not re.search(r"\b(?:бы|если)\b", l + " " + r[:12]):
            return score * 0.3
    if SHORT.fullmatch(l) and re.fullmatch(r"\?+[!.) ]*", r) and not PRICE_QUESTION.search(prev):
        if any(
            comparable(prev[a:b]) >= 10 and abs(relative(val, comparable(prev[a:b]))) < 1e-6
            for a, b in spans(prev)
        ):
            return score * 0.2
    if vertical == "Services":
        if re.search(r"\b(?:берут|брали)(?: (?:уже|за|по)){0,2}$", l) or re.match(
            r"^(?:за \w+ )?(?:нашли|берут)\b", r
        ):
            return score * 0.3
        if (
            re.fullmatch(r"(?:бюджет|предел|потолок)\W*", r)
            and raw > 0.045
            and not left.rsplit("?", 1)[-1].strip()
        ):
            return max(score, 0.55)
        if (
            not l
            and raw > 0.055
            and re.search(r"бюджет\w*|крайняя цена|ваша цена|сколько готовы|какую сумму", prev)
            and re.fullmatch(r"(?:[/\\] *(?:кг|час|м|шт|км|день|сутки|м2))?[!? .]*", r)
        ):
            return max(score, 0.52)
        if (
            re.search(r"\b(?:бюджет|рассчитыва\w*)\b", prev)
            and money
            and not l
            and len(r) < 9
            and raw > 0.10
        ):
            return max(score, 0.5)
    if score < raw or re.match(r"^[-–—]\s*\d", right):
        return score
    if (
        raw > 0.07
        and (val < 1000 or val % 10 == 0 or money)
        and (
            DIRECT.search(l)
            or re.match(
                r"^(?:если надумаете|если заинтересует|если интересно|предел для|готов предложить|забрал бы|по рукам|сойдемся|купил бы|бы дал|бы взял|будет интересно)\b",
                r,
            )
        )
    ):
        if not re.search(
            r"\b(?:скину|отзывов|обмен|пробег|доплат\w*|добавлю|фото|кузов|в аренду)\b|²",
            l + " " + r[:24],
        ):
            return max(score, 0.42)
    if vertical == "Realty" and raw > 0.075:
        if (
            re.search(r"\bдо$", l)
            and money
            and not re.search(r"(?:\d|залог|комисси|квартплат|взнос|снизил|доплат)", l)
        ):
            return max(score, 0.45)
        if re.search(
            r"\b(?:сним\w*|купить|снять|арендовать|рассмотр\w*|сдадите|сдали бы|продадите|можно|куплю)\b[^0-9?!.]{0,32}\bза$",
            l,
        ) or re.match(r"^(?:сдадите|сниму|арендую|снимем|арендовать)\b", r):
            return max(score, 0.45)
    return score

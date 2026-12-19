"""Поиск фрагментов. Позиции относятся к исходной строке сообщения."""

import re

MASK = re.compile(r"<[^<>]{1,80}>|\\u[\da-fA-F]{4}")
MILLION = r"(?:млн|мл|милл?ион(?:а|ов)?|мильон|милл?|лям(?:а|ов|он)?|лимон)"
THOUSAND = r"(?:тыс(?:яч[аиу]?|ч)?|тыщ[иуа]?|[kк]|косар(?:я|ей|ь))"
RUBLE = r"(?:руб(?:л(?:ей|я|ь))?|р|рб|рэ|rub|₽|\$|евро|доллар(?:а|ов)?)"
SCALE = rf"(?:{MILLION}|{THOUSAND}|[тм])"
SPACE = r"[ \t\xa0\u202f]*"
UNIT = rf"(?:(?:{SCALE})(?:\.?{SPACE}{RUBLE})?|{RUBLE})"
WORDS = (
    r"од(?:ин|ну|на)|дв[ае]|три|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"\w{2,7}надцать|двадцать|тридцать|сорок|[а-яё]{3,6}десят|девяносто|сто|"
    r"двести|триста|четыреста|[а-яё]{3,6}сот|полтора|полтинник|сотку|"
    r"пят[её]рку|десятку|полмиллиона|тысяч[аиу]?|тыщ[уаи]?|" + MILLION
)
NUMBER = r"\d+(?:[.,’']\d+|[ \xa0\u202f]\d{3}(?!\d))*"
WRITTEN = rf"(?<!\w)(?:{WORDS})(?: +(?:{WORDS})){{0,4}}(?!\w)"
PRICE = re.compile(
    rf"(?:(?<!\w)(?:тысяч|{MILLION}) +\d+|{NUMBER}(?:{SPACE}(?:{MILLION}|м) +\d{{1,3}}(?!\d))?|{WRITTEN})"
    rf"(?:{SPACE}(?:[₽$]|{UNIT}(?![a-zа-яё])))?",
    re.IGNORECASE,
)
EXTRA_DOT = re.compile(r"(?:т\. *р|млн\. *руб)$", re.IGNORECASE)


def spans(text):
    masked = MASK.sub(lambda m: "#" * len(m[0]), text)
    for match in PRICE.finditer(masked):
        start, end = match.span()
        if EXTRA_DOT.search(match[0]) and masked[end : end + 1] == ".":
            end += 1
        yield start, end


def amount(price):
    """Приближённая величина для сравнения и признаков модели."""
    s = price.lower()
    parts = re.findall(r"\d+", s)
    if not parts:
        return 0
    if len(parts) == 2 and re.search(r"\d *(?:" + MILLION + r"|м) +\d", s):
        return (float(parts[0]) + float("0." + parts[1])) * 1e6
    if len(parts) == 2 and len(parts[1]) < 3:
        value = float(".".join(parts))
    else:
        value = float("".join(parts)[:12])
    if re.search(MILLION, s) or s.endswith("м"):
        return value * 1e6
    if re.search(THOUSAND + "|т", s):
        return value * 1e3
    return value


# Для сравнения предложений прописью, без замены исходного текста.
UNITS = {
    "один": 1,
    "одна": 1,
    "одну": 1,
    "два": 2,
    "две": 2,
    "три": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
    "десять": 10,
    "полтора": 1.5,
    "полтинник": 50,
    "сотку": 100,
    "десятку": 10,
    "пятерку": 5,
    "полмиллиона": 500000,
}
for start, step, words in [
    (
        11,
        1,
        "одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать",
    ),
    (20, 10, "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто"),
    (100, 100, "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот"),
]:
    UNITS.update({word: start + i * step for i, word in enumerate(words.split())})


def comparable(price):
    """Числовая оценка для выбора между близкими по уверенности предложениями."""
    if re.search(r"\d", price):
        return amount(price)
    total = subtotal = 0
    for word in price.lower().replace("ё", "е").split():
        if re.fullmatch(MILLION, word):
            total += (subtotal or 1) * 1_000_000
            subtotal = 0
        elif re.fullmatch(THOUSAND, word):
            total += (subtotal or 1) * 1_000
            subtotal = 0
        else:
            subtotal += UNITS.get(word, 0)
    return total + subtotal


# Редкие написания, в которых пробел или точка разрывают сумму на два фрагмента.
# Расширяем исходный срез только при выборе ответа, чтобы сохранить порядок признаков.
EXTENDED = re.compile(
    rf"(?:\d{{1,3}}(?:[’'.,] +\d{{3}})+(?:{SPACE}{UNIT})?"
    rf"|\d+\.{SPACE}(?:тыс(?:яч)?|тр|т\.р)(?:\.{SPACE}руб)?"
    rf"|\d+{SPACE}(?:млн|м)\.{SPACE}\d{{1,3}}{SPACE}(?:т|тыс)"
    rf"|\d+ +мил(?:и{{2}}|и)он(?:а|ов)?)"
    rf"(?!\w)",
    re.IGNORECASE,
)


def display_price(text, start, end):
    extended = EXTENDED.match(text, start)
    if extended and extended.end() > end:
        return extended[0]
    return text[start:end]

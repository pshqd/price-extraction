"""Поиск фрагментов. Позиции относятся к исходной строке сообщения."""
import re

MASK = re.compile(r'<[^<>]{1,80}>|\\u[\da-fA-F]{4}')
MILLION = r'(?:млн|мл|милл?ион(?:а|ов)?|мильон|милл?|лям(?:а|ов|он)?|лимон)'
THOUSAND = r'(?:тыс(?:яч[аиу]?|ч)?|тыщ[иуа]?|[kк]|косар(?:я|ей|ь))'
RUBLE = r'(?:руб(?:л(?:ей|я|ь))?|р|рб|рэ|rub|₽|\$|евро|доллар(?:а|ов)?)'
SCALE = rf'(?:{MILLION}|{THOUSAND}|[тм])'
SPACE = r'[ \t\xa0\u202f]*'
UNIT = rf'(?:(?:{SCALE})(?:\.?{SPACE}{RUBLE})?|{RUBLE})'
WORDS = (r'од(?:ин|ну|на)|дв[ае]|три|четыре|пять|шесть|семь|восемь|девять|десять|'
         r'\w{2,7}надцать|двадцать|тридцать|сорок|[а-яё]{3,6}десят|девяносто|сто|'
         r'двести|триста|четыреста|[а-яё]{3,6}сот|полтора|полтинник|сотку|'
         r'пят[её]рку|десятку|полмиллиона|тысяч[аиу]?|тыщ[уаи]?|' + MILLION)
NUMBER = rf"\d+(?:[.,’']\d+|[ \xa0\u202f]\d{{3}}(?!\d))*"
WRITTEN = rf'(?<!\w)(?:{WORDS})(?: +(?:{WORDS})){{0,4}}(?!\w)'
PRICE = re.compile(
    rf'(?:(?<!\w)(?:тысяч|{MILLION}) +\d+|{NUMBER}(?:{SPACE}(?:{MILLION}|м) +\d{{1,3}}(?!\d))?|{WRITTEN})'
    rf'(?:{SPACE}(?:[₽$]|{UNIT}(?![a-zа-яё])))?', re.I)
EXTRA_DOT = re.compile(r'(?:т\. *р|млн\. *руб)$', re.I)


def spans(text):
    masked = MASK.sub(lambda m: '#' * len(m[0]), text)
    for match in PRICE.finditer(masked):
        start, end = match.span()
        if EXTRA_DOT.search(match[0]) and masked[end:end+1] == '.':
            end += 1
        yield start, end


def amount(price):
    """Приближённая величина для сравнения и признаков модели."""
    s = price.lower()
    parts = re.findall(r'\d+', s)
    if not parts:
        return 0
    if len(parts) == 2 and re.search(r'\d *(?:' + MILLION + r'|м) +\d', s):
        return (float(parts[0]) + float('0.' + parts[1])) * 1e6
    if len(parts) == 2 and len(parts[1]) < 3:
        value = float('.'.join(parts))
    else:
        value = float(''.join(parts)[:12])
    if re.search(MILLION, s) or s.endswith("м"):
        return value * 1e6
    if re.search(THOUSAND + '|т', s):
        return value * 1e3
    return value

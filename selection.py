"""Решение на уровне диалога."""
import re
from features import clean
from prices import amount, spans

THRESHOLD = dict(Goods=.40, Transport=.30, Realty=.35, Services=.45)


def adjust(score, left, right, price):
    # Отделяем отказ от вопроса «не готовы продать?».
    if re.match(r'^(?:не готов[а]?\b(?!.*\?)|не могу\b|мне дорого|для меня дорого|это дорого)', right):
        return 0.
    if re.search(r'(?:\bскидк\w*|доплат\w*|скинете|скиньте|скинуть|сбросите|сбросить) *(?:в |на )?$', left):
        return score * .15
    if re.search(r'(?:\bуступите|\bскинете) *$', left) and right.startswith('на '):
        return score * .15
    if re.search(r'\b(?:покупал[аи]?|купил[аи]?|брал[аи]?|продал[аи]?|продана|продавал[аи]?|продаю|отдам|продам) +за$', left):
        return score * .25
    if re.match(r'^(?:см|мм|км|кг|час\w*|соток|человек|лет|год\w*|шт\w*|тонн\w*|метр\w*)\b|^%', right):
        return score * .12
    if re.search(r'\b(?:взял[аи]?|продал[аи]?|купил[аи]?|нашел|нашла) уже\b', right[:22]):
        return score * .20
    if re.search(r'\b(?:доплата|платеж|кредит|взнос|пробег)\b.{0,8}$', left):
        return score * .35
    if re.match(r'^[-–—] *\d', right):
        return score * .35
    if re.search(r'\d', price):
        explicit = (
            re.search(r'\b(?:бюджет(?:а|у|ом|е)?|расс?читыва\w*|готов[аы]? (?:отдать|заплатить|дать)|предлагаю|могу предложить|хотел[аи]? (?:бы )?за|в пределах|не более|не больше|готов[аы]? на|готов[аы]? за|потолок|планирую|желаемая цена|по цене|крайняя|могу отдать за)\b.{0,12}$', left)
            or re.search(r'\b(?:предлагают за|предложили за|давай\w*|начнем от|за|бюджет\w*) +\d+(?:[.,]\d+)? *[-–—]$', left)
            or re.match(r'^(?:улож\w*|потолок|предлагаю|даю|могу дать|если решите|получится|предложили|договоримся|могу предложить|готов[аы]? (?:забрать|купить|дать))\b', right)
            or (re.search(r'\bза$', left) and re.match(r'^(?:не )?(?:отдадите|отдашь|заберу|куплю|возьму|сделаете|договоримся|готовы взять|готов[аы]? (?:купить|забрать))\b', right))
        )
        if explicit and score > .025:
            return max(.65, score)
    return score


def choose(row, scores, adjust_scores=True):
    offers = []
    for msg in row['messages']:
        if msg['side']:
            continue
        s = msg['text']
        for a, b in spans(s):
            price = s[a:b]
            score = next(scores)
            if adjust_scores:
                score = adjust(score, clean(s[:a]), clean(s[b:]), price)
            offers.append((score, price))
    best = max(offers, default=(0., 'NONE'))[0]
    if not best:
        return 0., 'NONE'
    # Сопоставляем суммы, только когда уверенность в предложениях близка.
    cutoff = min(best, max(THRESHOLD[row['vertical']], .8 * best))
    pool = [(p, t) for p, t in offers if p >= cutoff]
    if not adjust_scores:
        return max(offers)
    leader = max(offers)[1]
    value = amount(leader)
    similar = [(p, t) for p, t in pool if value <= amount(t) <= 4 * value]
    return best, max(similar, key=lambda pair: (amount(pair[1]), pair[0]))[1]

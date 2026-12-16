"""Искусственные примеры для проверки формата и выбора цены."""
import tempfile
import unittest
from pathlib import Path

from prices import spans
from solve import decode, evaluate, write_answer


def dialog(*messages, vertical='Goods', chat_id='007'):
    return dict(chat_id=chat_id, vertical=vertical,
                messages=[dict(text=text, side=bool(i % 2)) for i, text in enumerate(messages)])


class ExtractionTests(unittest.TestCase):
    def test_preserve_spelling(self):
        for price in ['12,5к', '13 тысяч', '6 500 ₽', '1 млн', '2.5 млн', '50\u00a0000\u00a0₽',
                      '5т.р.', 'двести тысяч рублей', '20 ТЫС', '1’200’000']:
            s = f'<PERSON_NAME-#3> За {price}?'
            self.assertEqual([s[a:b] for a, b in spans(s)], [price])

    def test_seller(self):
        self.assertEqual(decode([dialog('Торг?', 'За 450 отдам', 'Дорого')], [], True), ['NONE'])

    def test_maximum(self):
        row = dialog('Могу за 13 тысяч', 'За 15 тысяч', 'Или 12 тысяч')
        self.assertEqual(decode([row], [.88, .91], True), ['13 тысяч'])

    def test_range(self):
        self.assertEqual(decode([dialog('Бюджет 15–18 тыс')], [.9, .7], True), ['18 тыс'])

    def test_rejection(self):
        row = dialog('За 6000 не готов купить.', 'Тогда сколько?', 'За 5000 заберу')
        self.assertEqual(decode([row], [.92, .6], True), ['5000'])

    def test_discount(self):
        self.assertEqual(decode([dialog('Скинете 500р?')], [.9], True), ['NONE'])

    def test_csv(self):
        rows = [dialog('За 12,5к?', chat_id='007'), dialog('Торг?', chat_id='008')]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'answer.csv'
            write_answer(path, rows, ['12,5к', 'NONE'])
            self.assertEqual(path.read_bytes(), 'chat_id,target_price\n007,"12,5к"\n008,NONE\n'.encode())

    def test_macro(self):
        rows = [dict(vertical=v, target='5к') for v in ['Goods', 'Transport', 'Services', 'Realty']]
        rows += [dict(vertical='Goods', target='NONE')]
        self.assertAlmostEqual(evaluate(rows, ['5к', '5000', 'NONE', '5к', 'NONE']), .5)


if __name__ == '__main__':
    unittest.main()

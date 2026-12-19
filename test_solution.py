"""Искусственные примеры для проверки формата и выбора цены."""

import tempfile
import unittest
from pathlib import Path

from prices import spans
from solve import decode, evaluate, write_answer


def dialog(*messages, vertical="Goods", chat_id="007"):
    return {
        "chat_id": chat_id,
        "vertical": vertical,
        "messages": [{"text": text, "side": bool(i % 2)} for i, text in enumerate(messages)],
    }


class ExtractionTests(unittest.TestCase):
    def test_preserve_spelling(self):
        for price in [
            "12,5к",
            "13 тысяч",
            "6 500 ₽",
            "1 млн",
            "2.5 млн",
            "50\u00a0000\u00a0₽",
            "5т.р.",
            "двести тысяч рублей",
            "20 ТЫС",
            "1’200’000",
        ]:
            s = f"<PERSON_NAME-#3> За {price}?"
            self.assertEqual([s[a:b] for a, b in spans(s)], [price])

    def test_seller(self):
        self.assertEqual(decode([dialog("Торг?", "За 450 отдам", "Дорого")], [], True), ["NONE"])

    def test_maximum(self):
        row = dialog("Могу за 13 тысяч", "За 15 тысяч", "Или 12 тысяч")
        self.assertEqual(decode([row], [0.88, 0.91], True), ["13 тысяч"])

    def test_range(self):
        self.assertEqual(decode([dialog("Бюджет 15–18 тыс")], [0.9, 0.7], True), ["18 тыс"])

    def test_rejection(self):
        row = dialog("За 6000 не готов купить.", "Тогда сколько?", "За 5000 заберу")
        self.assertEqual(decode([row], [0.92, 0.6], True), ["5000"])

    def test_discount(self):
        self.assertEqual(decode([dialog("Скинете 500р?")], [0.9], True), ["NONE"])

    def test_shortened_counteroffer(self):
        row = dialog("За 12 тысяч?", "Минимум 14.", "Тогда 13")
        self.assertEqual(decode([row], [0.9, 0.84], True), ["13"])

    def test_written_counteroffer(self):
        row = dialog("Одиннадцать тысяч", "Мало", "Двенадцать тысяч")
        self.assertEqual(decode([row], [0.91, 0.83], True), ["Двенадцать тысяч"])

    def test_size_and_time(self):
        rows = [dialog("Размер 30×40"), dialog("Завтра в 16:45")]
        self.assertEqual(decode(rows, [0.92] * 4, True), ["NONE", "NONE"])

    def test_short_answer_to_budget_question(self):
        row = dialog("Ищу вариант", "Какой бюджет?", "6500", vertical="Services")
        self.assertEqual(decode([row], [0.23], True), ["6500"])

    def test_service_quantity_and_budget(self):
        row = dialog("Нужно 70 страниц. Я рассчитывал на 3500р", vertical="Services")
        self.assertEqual(decode([row], [0.8, 0.16], True), ["3500р"])

    def test_service_quote_and_own_offer(self):
        row = dialog("В другом месте предлагают 8000. Могу заплатить 6500", vertical="Services")
        self.assertEqual(decode([row], [0.64, 0.18], True), ["6500"])

    def test_service_scheduled_time(self):
        row = dialog("Завтра около 16.30", vertical="Services")
        self.assertEqual(decode([row], [0.89], True), ["NONE"])

    def test_service_budget_limits(self):
        row = dialog("Бюджет на услугу от: 4000 Бюджет на услугу до: 5500", vertical="Services")
        self.assertEqual(decode([row], [0.96, 0.72], True), ["5500"])
        single = dialog("Бюджет на услугу от: 4000", vertical="Services")
        self.assertEqual(decode([single], [0.96], True), ["4000"])

    def test_service_question_about_inclusions(self):
        row = dialog("Что входит в 1200 рублей?", vertical="Services")
        self.assertEqual(decode([row], [0.64], True), ["NONE"])

    def test_quantity_question(self):
        for question, reply in [
            ("Какой пробег?", "87000"),
            ("Метраж какой?", "Около 60"),
            ("Какое время удобно?", "16 получится?"),
        ]:
            row = dialog("Здравствуйте", question, reply, vertical="Services")
            self.assertEqual(decode([row], [0.82], True), ["NONE"])

    def test_service_rate(self):
        row = dialog(
            "Ищу перевозчика", "В какой бюджет хотите уложиться?", "250₽/кг", vertical="Services"
        )
        self.assertEqual(decode([row], [0.21], True), ["250₽"])

    def test_budget_after_question(self):
        row = dialog("Сделаете в понедельник? 3т. Бюджет.", vertical="Services")
        self.assertEqual(decode([row], [0.18], True), ["3т"])

    def test_duration(self):
        row = dialog("Лет на 5 хватит?", vertical="Services")
        self.assertEqual(decode([row], [0.62], True), ["NONE"])

    def test_hypothetical_offer(self):
        row = dialog("За 180 отдали бы?", vertical="Transport")
        self.assertEqual(decode([row], [0.85], True), ["180"])

    def test_price_repeat(self):
        row = dialog("Здравствуйте", "Будет 22000", "Это 22 тысячи?", vertical="Realty")
        self.assertEqual(decode([row], [0.73], True), ["NONE"])

    def test_shipping_or_exchange(self):
        rows = [
            dialog("Доставка обычно не более 350р"),
            dialog("Обмен?", "Сколько доплата?", "550", vertical="Transport"),
        ]
        self.assertEqual(decode(rows, [0.81, 0.65], True), ["NONE", "NONE"])
        self.assertEqual(decode([dialog("С доставкой за 700 заберу")], [0.8], True), ["700"])

    def test_extended_price(self):
        for price in ["65. 000₽", "12' 000", "120.тыс", "2м.300т"]:
            row = dialog("Могу за " + price + " взять")
            n = len(list(spans(row["messages"][0]["text"])))
            self.assertEqual(decode([row], [0.85] + [0.01] * (n - 1), True), [price])

    def test_blending(self):
        import numpy as np

        from model import blend

        result = blend(np.array([0.3, 0.3]), np.array([0.9, 0.9]), ["Goods", "Services"])
        np.testing.assert_allclose(result, [0.51, 0.3])
        with self.assertRaises(ValueError):
            blend(np.array([0.5]), np.array([0.2, 0.3]), ["Services"])

    def test_context_excludes_seller(self):
        import importlib.util

        if not importlib.util.find_spec("transformers"):
            self.skipTest("Установите extra neural для проверки RuBERT")
        from neural import contexts

        row = dialog("Заберу за 700", "Нет, 900", "Тогда 800")
        samples = list(contexts(row))
        self.assertEqual([x[-1] for x in samples], ["700", "800"])
        self.assertIn("продавец: нет, 900", samples[-1][1])
        self.assertIn("продавец: нет, 900", samples[0][2])

    def test_questions_about_goods(self):
        items = [dialog("46 в наличии?"), dialog("900 за оба или за один?")]
        self.assertEqual(decode(items, [0.65, 0.70, 0.01], True), ["NONE", "NONE"])

    def test_market_estimate(self):
        row = dialog("Рыночная цена 800, на руках есть 720", vertical="Transport")
        self.assertEqual(decode([row], [0.8, 0.22], True), ["720"])

    def test_csv(self):
        rows = [dialog("За 12,5к?", chat_id="007"), dialog("Торг?", chat_id="008")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "answer.csv"
            write_answer(path, rows, ["12,5к", "NONE"])
            self.assertEqual(path.read_bytes(), 'chat_id,target_price\n007,"12,5к"\n008,NONE\n'.encode())

    def test_macro(self):
        rows = [{"vertical": v, "target": "5к"} for v in ["Goods", "Transport", "Services", "Realty"]]
        rows += [{"vertical": "Goods", "target": "NONE"}]
        self.assertAlmostEqual(evaluate(rows, ["5к", "5000", "NONE", "5к", "NONE"]), 0.5)


if __name__ == "__main__":
    unittest.main()

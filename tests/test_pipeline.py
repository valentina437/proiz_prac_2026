"""Простые тесты на функции очистки, извлечения вопросов и RAG. Запуск: python -m pytest tests"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd

from cleaning import parse_cleaned, parse_raw, assign_roles, clean_text, mask_pii
from intents import extract_rules
from rag import RulesRetriever, check_dates


def test_parse_cleaned_roles():
    text = "Сотрудник: Приемная комиссия, слушаю.\nАбитуриент: Здравствуйте, сколько стоит обучение?\nпродолжение строки"
    turns = parse_cleaned(text)
    roled, caller = assign_roles(turns, "cleaned_dialog")
    assert [r for r, _ in roled] == ["operator", "client"]
    assert "продолжение строки" in roled[1][1]
    assert caller == "абитуриент"


def test_parse_raw_word_wrap_and_operator_guess():
    text = ("<v Speaker1> Приемная комиссия ВВГУ, я вас слушаю.\n"
            "<v Speaker0> Хочу узнать про вступ\n<v Speaker0>ительные экзамены.\n<v Speaker?> А когда они?")
    turns = parse_raw(text)
    assert turns[1][1] == "Хочу узнать про вступительные экзамены. А когда они?"
    roled, _ = assign_roles(turns, "dialog")
    assert roled[0][0] == "operator" and roled[1][0] == "client"


def test_clean_removes_greeting_and_fillers():
    assert clean_text("Университет, здравствуйте. Слушаю вас.", "operator", first_turn=True) == ""
    assert clean_text("Угу, да, хорошо.", "client") == ""
    assert clean_text("До свидания, спасибо!", "client") == ""
    assert "общежитие" in clean_text("Алло, здравствуйте. А общежитие дают?", "client", first_turn=True)
    assert clean_text("Субтитры сделал DimaTorzok", "client") == ""


def test_mask_pii():
    t, n = mask_pii("Меня зовут Иванова Анна Сергеевна, телефон 8 914 123-45-67", "client")
    assert "Иванова" not in t and "914" not in t and n >= 2
    # официальный телефон университета, который диктует оператор, не маскируем
    t, _ = mask_pii("Звоните 8-423-240-40-40", "operator")
    assert "240-40-40" in t
    # ответ на вопрос "ваше ФИО" маскируется целиком
    t, _ = mask_pii("Ли Анастасия Владимировна.", "client", prev_operator_text="Скажите ваше ФИО")
    assert t.startswith("[ФИО]") and "Ли" not in t


def test_mask_surnames():
    t, _ = mask_pii("Я поступаю, фамилия моя Старикова, вот", "client")
    assert "Старикова" not in t
    t, _ = mask_pii("Гера Семчук, педагогика", "client")
    assert "Семчук" not in t and "Гера" not in t
    # обычные слова и улицы с номером дома не трогаем
    assert mask_pii("Снова не получается", "client")[0] == "Снова не получается"
    assert "Фокина, 25" in mask_pii("Адрес: Адмирала Фокина, 25", "operator")[0]


def test_extract_rules_questions():
    utt = pd.DataFrame([
        ("c1", 0, "client", "Здравствуйте. Подскажите, до какого числа принимают документы на бюджет?"),
        ("c1", 1, "operator", "До 25 июля, если поступаете по ЕГЭ."),
        ("c1", 2, "client", "То есть до 25-го, да?"),
    ], columns=["uniqueid", "turn_no", "role", "text"])
    res = extract_rules(utt)
    assert len(res) == 1                      # переспрос не считается новым вопросом
    assert res.answer_text.iloc[0].startswith("До 25 июля")


def test_rag_finds_calendar_and_checks_dates():
    r = RulesRetriever()
    hits = r.search("до какого числа подать документы если поступаю только по егэ", k=3)
    assert any("01_kalendar" in ch.chunk_id for ch, _ in hits)
    chk = check_dates("Документы на бюджет принимаем до 20 августа", hits, r.kb_dates)
    assert chk["answer_dates"] == ["20 августа"]
    assert "20 августа" not in chk["confirmed"]

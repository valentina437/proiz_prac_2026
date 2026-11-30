"""
Шаг 2. Очистка диалогов: выгрузка из базы, разбор на роли, удаление приветствий,
прощаний и мусора распознавания речи, маскирование персональных данных.
Результат: таблицы stg.calls и stg.utterances.
"""
import re
from collections import Counter

import pandas as pd

from config import interim_dir, root
from db import DB

operator_prefixes = ("сотрудник", "сотрукдник", "оператор", "преподаватель")
not_operator = ("сотрудник школы",)  # звонят из школы
client_hints = {
    "абитуриент": "абитуриент", "родитель": "родитель", "мама": "родитель", "папа": "родитель",
    "студент": "студент", "дочь": "абитуриент", "сын": "абитуриент",
}
operator_greeting_re = re.compile(r"(университет|при[её]мн\w* комисси|вввгу|ввгу|вгу|слушаю|центр по работе)", re.I)

role_line_re = re.compile(r"^\s*([^:\n]{1,40}):\s*(.*)$")


def parse_cleaned(text):
    # строки вида "Роль: текст"; строка без роли - продолжение предыдущей реплики
    turns = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        m = role_line_re.match(line)
        # "Что я хотела спросить: ..." - не роль, а кусок речи
        if m and len(m.group(1).split()) <= 4 and not m.group(1).lower().startswith(("что ", "вот ", "и ")):
            turns.append([m.group(1).strip(), m.group(2).strip()])
        elif turns:
            turns[-1][1] += " " + line
    return turns


raw_line_re = re.compile(r"^<v\s*Speaker(\S*)>(.*)$")


def parse_raw(text):
    # формат <v Speaker0> текст; если после '>' нет пробела, это перенос слова
    turns = []
    for line in text.split("\n"):
        m = raw_line_re.match(line.strip("\r"))
        if not m:
            continue
        spk, body = m.group(1), m.group(2)
        is_continuation = not body.startswith(" ")
        body = body.strip()
        if not body:
            continue
        if turns and (is_continuation or spk == "?"):
            turns[-1][1] += ("" if is_continuation else " ") + body
        elif turns and turns[-1][0] == spk:
            turns[-1][1] += " " + body
        else:
            turns.append([spk, body])
    return turns


def assign_roles(turns, source):
    labels = [t[0] for t in turns]
    low = [l.lower() for l in labels]
    caller_type = "неизвестно"

    def is_op_label(l):
        return l.startswith(operator_prefixes) and not l.startswith(not_operator)

    if source == "cleaned_dialog" and any(is_op_label(l) for l in low):
        roles = ["operator" if is_op_label(l) else "client" for l in low]
    else:
        # разметки нет: оператор тот, кто представляется в начале разговора,
        # а если таких фраз нет - тот, кто говорит больше
        score = Counter()
        for lab, txt in turns[:6]:
            if operator_greeting_re.search(txt):
                score[lab] += 1
        if score:
            op = score.most_common(1)[0][0]
        else:
            vol = Counter()
            for lab, txt in turns:
                vol[lab] += len(txt)
            op = vol.most_common(1)[0][0]
        roles = ["operator" if lab == op else "client" for lab in labels]

    for l in low:
        for k, v in client_hints.items():
            if k in l:
                caller_type = v
                break
        if caller_type != "неизвестно":
            break
    return [(r, t[1]) for r, t in zip(roles, turns)], caller_type


# фразы, которые распознавание речи дописывает в паузах
asr_junk_re = re.compile(
    r"(продолжение следует\.*|субтитры (сделал|создавал|подогнал)[^.]*\.?|редактор субтитров[^.]*\.?"
    r"|спасибо за просмотр\.*|dimatorzok|корректор [а-яё\. ]+)", re.I)

# приветствие - любая цепочка служебных фраз в начале реплики, в любом порядке
greeting_re = re.compile(
    r"^(?:(?:алло|здравствуйте|добрый день|доброе утро|добрый вечер|привет|да"
    r"|(?:это )?университет|(?:это )?при[её]мная комиссия(?: вв?г?у| вгу)?"
    r"|центр по работе со школьными сообществами|(?:я )?(?:вас )?слушаю(?: вас)?)(?![а-яё])[,.!]?\s*)+", re.I)

farewell_re = re.compile(
    r"(всего (вам )?(доброго|хорошего)|до свидания|хорошего (вам )?дня|спасибо( вам)?( большое| огромное)?"
    r"|пожалуйста|обращайтесь|удачи( вам)?|пока)[,.!]*", re.I)

filler_only_re = re.compile(
    r"^(\W|да|ага|угу|ну|так|хорошо|понятно|поняла?|ясно|ладно|ок|окей|алло|секундочку|секунду|минуточку"
    r"|сейчас|момент|конечно|вот|спасибо|до свидания|здравствуйте|слушаю|извините|ой|м+|э+|а+)*$", re.I)

tech_issue_re = re.compile(r"(вас не слышно|плохо слышно|связь (прерывается|плохая)|не слышу вас|перебои)", re.I)
wrong_call_re = re.compile(r"(ошиблись номером|не туда попал|не туда звон)", re.I)


def clean_text(text, role, first_turn=False):
    t = asr_junk_re.sub("", text)
    t = re.sub(r"\s+", " ", t).strip()
    if first_turn or role == "operator":
        t = greeting_re.sub("", t, count=1).strip(" ,.")
    if filler_only_re.match(t):
        return ""
    if len(farewell_re.sub("", t).strip(" ,.!?")) < 3:
        return ""
    return t


patronymic = r"[А-ЯЁ][а-яё]+(?:ович|евич|ьич|овна|евна|ична|инична)\b"
fio_re = re.compile(rf"\b[А-ЯЁ][а-яё]+\s+[А-ЯЁ][а-яё]+\s+{patronymic}|\b[А-ЯЁ][а-яё]+\s+{patronymic}")
email_re = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
# 6 и больше цифр подряд: телефон, паспорт, СНИЛС, номер заявления
long_num_re = re.compile(r"(?<!\d)(?:\+?\d[\s\-()\u2010-\u2015]*){6,}\d(?!\d)")
dob_re = re.compile(r"(дата рождения|родил[ас]?[ья]?)[^.?!]{0,10}?\d{1,2}[ .\-/]\d{1,2}[ .\-/]\d{2,4}", re.I)
name_intro_re = re.compile(r"(меня зовут|моя фамилия|фамилия|зовут его|зовут её|зовут ее|зовут)\s+([А-ЯЁ][а-яё\-]+(\s+[А-ЯЁ][а-яё\-]+){0,2})")
ask_name_re = re.compile(r"(ваше фио|фамили|как вас зовут|ваше имя|фио абитуриента|фио ребенка|ф\.и\.о)", re.I)
# телефоны университета (240-XX-XX и 8-800) не маскируем
official_phone_re = re.compile(r"^(8?423)?240\d{4}$|^8800\d{7}$")
common_names = set("""Александр Алексей Андрей Антон Артём Артем Борис Вадим Валерий Василий Виктор Виталий Владимир
Владислав Вячеслав Георгий Глеб Григорий Даниил Данил Денис Дмитрий Евгений Егор Иван Игорь Илья Кирилл Константин
Лев Леонид Максим Матвей Михаил Никита Николай Олег Павел Пётр Петр Роман Руслан Семён Сергей Станислав Степан
Тимофей Тимур Фёдор Федор Юрий Ярослав Алина Алиса Алла Анастасия Ангелина Анна Арина Валентина Валерия Вера
Вероника Виктория Галина Дарья Диана Ева Евгения Екатерина Елена Елизавета Жанна Зоя Ирина Карина Кира Кристина
Ксения Лариса Лидия Любовь Людмила Маргарита Марина Мария Милана Надежда Наталья Наталия Нина Оксана Олеся Ольга
Полина Светлана Софья София Таисия Тамара Татьяна Ульяна Юлия Яна""".split())
name_word_re = re.compile(r"\b(" + "|".join(sorted(common_names)) + r")\b")
# фамилия: слово с заглавной буквы в середине предложения с типичным окончанием.
# В начале предложения не ищем ("Снова", "Один"), улицы с номером дома пропускаем.
surname_re = re.compile(
    r"(?<=[а-яё,:;—–-] )([А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?"
    r"(?:ова|ева|ёва|ов|ев|ёв|ина|ын|ына|енко|ук|юк|ян|швили|дзе|ич))\b(?!,? ?\d)")
surname_stop = set("""Сахалина Сахалин Арсеньев Арсеньева Договоров Информационных Владивостоков Добровольцев
Кемерова Ростов Саратов Киев Героев Готова Готов Блогов""".split())
# слово с заглавной рядом с уже замаскированным именем
near_name_re = re.compile(r"\b[А-ЯЁ][а-яё]{2,}(?=(?:,|…)? \[(?:ФИО|ИМЯ)\])|(?<=\[(?:ФИО|ИМЯ)\] )[А-ЯЁ][а-яё]{2,}\b")


def mask_pii(text, role, prev_operator_text=""):
    n = 0

    def sub(rx, repl, t):
        nonlocal n
        t2, k = rx.subn(repl, t)
        n += k
        return t2

    text = sub(email_re, lambda m: m.group(0) if m.group(0).lower().endswith("vvsu.ru") else "[EMAIL]", text)
    text = sub(dob_re, lambda m: m.group(1) + " [ДАТА]", text)

    def num_repl(m):
        digits = re.sub(r"\D", "", m.group(0))
        if role == "operator" and official_phone_re.match(digits):
            return m.group(0)
        return " [НОМЕР] "

    text = sub(long_num_re, num_repl, text)
    text = sub(fio_re, "[ФИО]", text)
    text = sub(name_intro_re, lambda m: m.group(1) + " [ФИО]", text)
    # оператор спросил ФИО - короткий ответ абитуриента целиком считаем ФИО
    if role == "client" and ask_name_re.search(prev_operator_text) and len(text.split()) <= 5:
        words = [w for w in re.findall(r"[А-ЯЁ][а-яё\-]+", text)]
        if words:
            text, n = "[ФИО]", n + 1
    text = sub(name_word_re, "[ИМЯ]", text)
    text = sub(surname_re, lambda m: m.group(0) if m.group(1) in surname_stop else "[ФИО]", text)
    text = sub(near_name_re, "[ФИО]", text)
    return re.sub(r"\s{2,}", " ", text).strip(), n


def process_call(row):
    source = row["source_field"]
    raw_text = row["cleaned_dialog"] if source == "cleaned_dialog" else row["dialog"]
    turns = parse_cleaned(raw_text) if source == "cleaned_dialog" else parse_raw(raw_text)
    if not turns:
        return [], dict(is_relevant=False, drop_reason="empty", caller_type="неизвестно", pii=0)

    roled, caller_type = assign_roles(turns, source)
    full_text = " ".join(t for _, t in roled)

    out, pii_total, prev_op = [], 0, ""
    for i, (role, txt) in enumerate(roled):
        t = clean_text(txt, role, first_turn=(i < 2))
        if not t:
            if role == "operator":
                prev_op = txt
            continue
        t, n = mask_pii(t, role, prev_op)
        pii_total += n
        if out and out[-1][0] == role:
            out[-1][1] += " " + t
        else:
            out.append([role, t])
        if role == "operator":
            prev_op = txt

    client_chars = sum(len(t) for r, t in out if r == "client")
    info = dict(caller_type=caller_type, pii=pii_total, is_relevant=True, drop_reason=None)
    if wrong_call_re.search(full_text) and len(full_text) < 600:
        info.update(is_relevant=False, drop_reason="wrong_number")
    elif client_chars < 25:
        info.update(is_relevant=False, drop_reason="no_client_speech")
    elif tech_issue_re.search(full_text) and len(full_text) < 300:
        info.update(is_relevant=False, drop_reason="tech_issue")
    elif not any(r == "operator" for r, _ in out):
        info.update(is_relevant=False, drop_reason="no_operator")
    return out, info


def main():
    db = DB()
    calls = db.query_df((root / "sql" / "02_extract_dialogs.sql").read_text(encoding="utf-8"))
    print(f"Выгружено звонков: {len(calls)}; из них с битым cleaned_dialog: "
          f"{(calls.source_field == 'dialog').sum()}")

    utt_rows, call_rows = [], []
    for _, row in calls.iterrows():
        turns, info = process_call(row)
        for k, (role, text) in enumerate(turns):
            utt_rows.append((row.uniqueid, k, role, text))
        call_rows.append(dict(
            uniqueid=row.uniqueid, call_ts=row.call_ts, source_field=row.source_field,
            caller_type=info["caller_type"], n_turns=len(turns),
            n_client_chars=sum(len(t) for r, t in turns if r == "client"),
            n_operator_chars=sum(len(t) for r, t in turns if r == "operator"),
            is_relevant=info["is_relevant"], drop_reason=info["drop_reason"], pii_masked=info["pii"],
        ))

    utt = pd.DataFrame(utt_rows, columns=["uniqueid", "turn_no", "role", "text"])
    meta = pd.DataFrame(call_rows)
    print(meta.drop_reason.value_counts(dropna=False).to_string())
    print(f"Релевантных звонков: {meta.is_relevant.sum()}, реплик: {len(utt)}, "
          f"замен ПДн: {meta.pii_masked.sum()}")

    db.truncate("stg.utterances", "stg.calls")
    db.insert_df(meta, "stg.calls")
    db.insert_df(utt, "stg.utterances")
    utt.to_pickle(interim_dir / "utterances.pkl")
    meta.to_pickle(interim_dir / "calls_meta.pkl")
    db.close()


if __name__ == "__main__":
    main()

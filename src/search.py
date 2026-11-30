"""
Семантический поиск по FAQ.
  python src/search.py "до какого числа можно отдать документы на бюджет"
  python src/search.py --eval   - проверка на перефразированных вопросах (Hit@1, Hit@3)
"""
import argparse
import re
import sys

from db import DB
from embeddings import load_embedder

# перефразированный вопрос и кусок правильного вопроса FAQ
eval_set = [
    ("до какого числа можно отдать документы на бюджет если сдаю только егэ", "подать документы на бакалавриат"),
    ("сколько стоит учеба в год", "Сколько стоит обучение"),
    ("можно маткапиталом заплатить за учебу", "материнским капиталом"),
    ("дадут ли место в общаге если я из другого города", "общежитие иногородним"),
    ("где смотреть рейтинг поступающих", "место в рейтинговом списке"),
    ("как подписать договор электронной подписью", "через «Госключ»?"),
    ("нужен ли оригинал аттестата в универ", "оригинал аттестата для поступления в вуз"),
    ("что такое приоритеты при поступлении", "Что такое приоритеты"),
    ("какие льготы детям участников сво", "детей участников СВО"),
    ("во сколько закрывается приемная комиссия", "Как работает приёмная комиссия"),
    ("вернут ли деньги если не прошел по конкурсу", "Вернут ли деньги"),
    ("после колледжа можно без егэ поступить", "после колледжа поступить в вуз без ЕГЭ"),
    ("какие доп баллы дают за значок гто", "индивидуальные достижения"),
    ("когда приказ о зачислении в колледж", "зачислен ли абитуриент?"),
    ("есть ли заочка", "заочное обучение"),
    ("какие документы взять с собой для подачи в вуз", "для поступления в вуз?"),
    ("когда заселение в общежитие", "Когда заселение"),
    ("как поменять заявление на госуслугах", "изменить или отозвать"),
    ("можно платить за обучение помесячно", "по месяцам"),
    ("когда будут вступительные экзамены", "Когда проходят вступительные"),
    ("до какого числа подать согласие", "согласие на зачисление?"),
    ("сколько направлений можно выбрать", "На сколько направлений"),
    ("какие предметы егэ сдавать на направление", "Какие ЕГЭ нужны"),
    ("где находится приемная комиссия адрес", "Где находится приёмная"),
    ("как оплатить по qr коду договор", "Как оплатить договор"),
]


# контрольный набор: на нём ничего не настраивалось
holdout_set = [
    ("какие документы нужны в колледж", "для поступления в колледж?"),
    ("до какого числа подать документы в колледж", "принимают документы в колледжи"),
    ("нужен ли оригинал аттестата в колледж", "оригинал аттестата для поступления в колледж"),
    ("какие экзамены при поступлении в колледж", "экзамены при поступлении в колледж"),
    ("когда приказы на бюджет в универ", "приказы о зачислении на бюджет в вуз"),
    ("какие документы для поступления в институт", "для поступления в вуз?"),
    ("есть ли проходной балл в колледже", "проходной балл в колледж"),
    ("можно поступить в колледж после 11 класса", "колледж после 11 класса"),
    ("сколько стоит общага", "проживание в общежитии"),
    ("можно ли платить материнским капиталом за колледж", "материнским капиталом"),
    ("через сколько дней надо оплатить договор", "оплатить договор после подписания"),
    ("как узнать что меня зачислили", "зачислен ли абитуриент"),
]

# поиск путал вуз и колледж: если уровень назван в вопросе, ответы того же уровня
# поднимаем на 0.1, другого - опускаем
level_re = {
    "college": re.compile(r"колледж|спо\b|техникум|9 класс|девят", re.I),
    "vuz": re.compile(r"\bвуз|универ|институт|бакалавр|специалитет|магистр", re.I),
}
level_boost = 0.1


def level_of(text):
    found = {lvl for lvl, rx in level_re.items() if rx.search(text)}
    return found.pop() if len(found) == 1 else None


def rerank_by_level(res, query, k):
    q_level = level_of(query)
    if q_level is None or res.empty:
        return res.head(k)
    item_level = (res.question + " " + res.answer).map(level_of)
    bonus = item_level.map(lambda l: 0 if l is None else (level_boost if l == q_level else -level_boost))
    return res.assign(score=(res.score + bonus).round(3)).sort_values("score", ascending=False).head(k)


# оценка = 0.7 * близость к паре + 0.3 * близость к лучшей реальной формулировке
search_sql = """
WITH best AS (
    -- при max() SQLite берёт text из той же строки, где максимум
    SELECT faq_id, text, max(cos_sim(embedding, :q)) AS s
    FROM faq.question_variants GROUP BY faq_id
)
SELECT i.faq_id, t.name AS topic, i.question, i.answer,
       round(0.7 * cos_sim(i.embedding, :q) + 0.3 * coalesce(b.s, cos_sim(i.embedding, :q)), 3) AS score,
       b.text AS matched_text
FROM faq.items i
JOIN faq.topics t ON t.topic_code = i.topic_code
LEFT JOIN best b ON b.faq_id = i.faq_id
WHERE i.is_published = 1
ORDER BY score DESC
LIMIT :k
"""


def search(db, emb, query, k=5, use_level=True):
    v = db.vector(emb.transform([query])[0])
    n = k * 4 if use_level else k  # с запасом, потом пересортировка по уровню
    res = db.query_df(search_sql, params={"q": v, "k": n})
    return rerank_by_level(res, query, k) if use_level else res.head(k)


def evaluate(db, emb, dataset=None, use_level=True, verbose=True):
    dataset = dataset or eval_set
    hit1 = hit3 = 0
    for q, expected in dataset:
        res = search(db, emb, q, k=3, use_level=use_level)
        got = [expected.lower() in x.lower() for x in res.question]
        hit1 += got[0]
        hit3 += any(got)
        if verbose:
            mark = "OK " if got[0] else ("ok3" if any(got) else "-- ")
            print(f"{mark} {q[:50]:50s} -> {res.question.iloc[0][:62]} ({res.score.iloc[0]:.2f})")
    n = len(dataset)
    return hit1 / n, hit3 / n


def evaluate_all(db, emb):
    print("Основной набор (на нем подбирались веса):")
    h1, h3 = evaluate(db, emb, eval_set)
    print(f"Hit@1 = {h1:.0%}, Hit@3 = {h3:.0%} на {len(eval_set)} перефразированных вопросах\n")
    print("Контрольный набор (не использовался при настройке):")
    for flag, name in ((False, "без учета уровня"), (True, "с учетом уровня вуз/колледж")):
        h1, h3 = evaluate(db, emb, holdout_set, use_level=flag, verbose=flag)
        print(f"  {name}: Hit@1 = {h1:.0%}, Hit@3 = {h3:.0%} на {len(holdout_set)} вопросах")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="*")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("-k", type=int, default=3)
    args = ap.parse_args()
    db, emb = DB(), load_embedder()
    if args.eval:
        evaluate_all(db, emb)
    elif args.query:
        res = search(db, emb, " ".join(args.query), args.k)
        for r in res.itertuples():
            print(f"[{r.score:.2f}] ({r.topic}) {r.question}\n       {r.answer}\n       ~ совпало с: «{r.matched_text}»\n")
    else:
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()

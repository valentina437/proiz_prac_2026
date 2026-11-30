"""
Шаг 6. Генерация пар "вопрос - ответ" (LLM + RAG).
Для каждого кластера, где не меньше 60 звонков: типичные вопросы + ответы операторов
+ найденные куски правил приёма -> промпт faq_generation.txt -> 1-3 пары FAQ.
Потом проверка id, удаление дублей и расчёт confidence_score.
Результат: data/faq/faq.json, faq.csv, faq_pairs.json
"""
import json
import math

import numpy as np
import pandas as pd

import llm_client
from config import data_dir, interim_dir
from embeddings import load_embedder
from rag import RulesRetriever, check_dates

faq_dir = data_dir / "faq"
faq_dir.mkdir(exist_ok=True)

n_questions = 10
n_answers = 6
min_cluster_calls = 60
dedup_threshold = 0.9

check_score = {"верно": 1.0, "частично": 0.7, "нет в правилах": 0.5, "неверно": 0.3}


def build_packet(cl_df, retriever):
    g = cl_df.sort_values("sim_to_center", ascending=False)
    questions = g.drop_duplicates("intent_text").intent_text.head(n_questions).tolist()
    qa = g[(g.answer_len >= 60) & (g.answer_len <= 700) & (~g.redirected)].drop_duplicates("uniqueid")
    qa = qa.head(n_answers)
    query = cl_df.cluster_name.iloc[0] + ". " + " ".join(questions[:4])
    rules = retriever.search(query, k=4)
    return questions, qa, rules


def render_prompt(tmpl, cl_df, questions, qa, rules):
    return llm_client.render(
        tmpl,
        topic_name=cl_df.topic_name.iloc[0],
        cluster_name=cl_df.cluster_name.iloc[0],
        n_calls=cl_df.uniqueid.nunique(),
        questions="\n".join(f"- {q}" for q in questions),
        operator_answers="\n".join(f"[{r.uniqueid}] Вопрос: {r.intent_text}\n    Ответ оператора: {r.answer_text}"
                                   for r in qa.itertuples()) or "(нет подходящих ответов)",
        rules="\n".join(f"[{ch.chunk_id}] {ch.title} / {ch.heading}: {ch.text}" for ch, _ in rules),
    )


def confidence(item, rag_sim, n_calls):
    grounded = 1.0 if item.get("rule_ids") else 0.0
    rag_norm = min(1.0, rag_sim / 0.35)
    agreement = check_score.get(item.get("operator_check", ""), 0.5)
    popularity = min(1.0, math.log1p(n_calls) / math.log1p(500))
    has_calls = 1.0 if item.get("source_call_ids") else 0.0
    return round(0.4 * grounded * rag_norm + 0.25 * agreement + 0.2 * popularity + 0.15 * has_calls, 3)


def main():
    df = pd.read_pickle(interim_dir / "intents_topics.pkl")
    df = df[df.topic != "Z"]
    retriever = RulesRetriever()
    tmpl = llm_client.load_prompt("faq_generation")
    sizes = df.groupby("cluster").uniqueid.nunique()
    clusters = sizes[sizes >= min_cluster_calls].sort_values(ascending=False).index
    print(f"Кластеров для генерации FAQ: {len(clusters)}")

    faq, date_checks = [], []
    for c in clusters:
        cl_df = df[df.cluster == c]
        questions, qa, rules = build_packet(cl_df, retriever)
        prompt = render_prompt(tmpl, cl_df, questions, qa, rules)

        for r in qa.itertuples():
            chk = check_dates(r.answer_text, rules, retriever.kb_dates)
            if chk["answer_dates"]:
                date_checks.append(dict(cluster=int(c), cluster_name=cl_df.cluster_name.iloc[0],
                                        uniqueid=r.uniqueid, **chk))

        res = llm_client.chat(prompt, task="faq_generation", key=f"c{c}")
        for item in res.get("faq", []):
            best_chunk, best_sim = retriever.search(item["question"] + " " + item["answer"], k=1)[0]
            # нейросеть иногда придумывает id - оставляем только настоящие
            kb_ids = {ch.chunk_id for ch in retriever.chunks}
            item["rule_ids"] = [x for x in item.get("rule_ids", []) if x in kb_ids]
            valid_calls = set(cl_df.uniqueid)
            item["source_call_ids"] = [x for x in item.get("source_call_ids", []) if x in valid_calls]
            faq.append(dict(
                topic=cl_df.topic_name.iloc[0],
                topic_code=cl_df.topic.iloc[0],
                cluster_id=int(c),
                cluster_name=cl_df.cluster_name.iloc[0],
                question=item["question"].strip(),
                answer=item["answer"].strip(),
                source_call_id=item["source_call_ids"][0] if item["source_call_ids"] else None,
                source_call_ids=item["source_call_ids"],
                rule_ids=item["rule_ids"],
                rule_sources=sorted({ch.source for ch in retriever.chunks if ch.chunk_id in item["rule_ids"]}),
                operator_check=item.get("operator_check"),
                comment=item.get("comment", ""),
                n_calls=int(cl_df.uniqueid.nunique()),
                rag_similarity=round(best_sim, 3),
                confidence_score=confidence(item, best_sim, cl_df.uniqueid.nunique()),
            ))

    # дубли ищем по вопросу + ответу: по одному вопросу похожими выглядят и разные пары
    emb = load_embedder()
    V = emb.transform([f["question"] + " " + f["answer"] for f in faq])
    keep, dropped = [], 0
    order = np.argsort([-f["confidence_score"] for f in faq])
    for i in order:
        if keep and float(np.max(V[keep] @ V[i])) > dedup_threshold:
            dropped += 1
            continue
        keep.append(i)
    faq = [faq[i] for i in sorted(keep, key=lambda i: (faq[i]["topic_code"], -faq[i]["n_calls"]))]
    print(f"Сгенерировано пар: {len(faq) + dropped}, удалено дублей: {dropped}, итого: {len(faq)}")

    json.dump(faq, open(faq_dir / "faq_pairs.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    short = [{k: f[k] for k in ("topic", "question", "answer", "source_call_id", "confidence_score")} for f in faq]
    json.dump(short, open(faq_dir / "faq.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    pd.DataFrame(short).to_csv(faq_dir / "faq.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(date_checks).to_csv(faq_dir / "operator_date_checks.csv", index=False)
    s = pd.DataFrame(faq)
    print(s.groupby("topic").size().sort_values(ascending=False).to_string())
    print("operator_check:", s.operator_check.value_counts().to_dict())
    print(f"Средний confidence: {s.confidence_score.mean():.3f}, с опорой на правила: {(s.rule_ids.str.len() > 0).mean():.0%}")


if __name__ == "__main__":
    main()

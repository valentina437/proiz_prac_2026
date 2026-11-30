"""
Шаг 7. Загрузка FAQ в базу (схема faq) вместе с эмбеддингами.
Кроме пар сохраняются реальные формулировки вопроса из звонков - по ним поиск
находит ответ, даже если вопрос задан другими словами.
"""
import json

import numpy as np
import pandas as pd

from config import data_dir, interim_dir, reports_dir, root, embedder_type
from db import DB
from embeddings import load_embedder
from rag import load_chunks
from topics import topic_names

n_variants = 8  # реальных формулировок на один кластер
publish_threshold = 0.6


def main():
    db = DB()
    db.execute_file(root / "sql" / "03_faq_schema.sql")
    emb = load_embedder()

    faq = pd.DataFrame(json.load(open(data_dir / "faq" / "faq_pairs.json", encoding="utf-8")))
    t_stats = pd.read_csv(reports_dir / "topics_stats.csv")
    c_stats = pd.read_csv(reports_dir / "clusters_stats.csv")
    pains = pd.read_csv(reports_dir / "pains_clusters.csv")[["cluster", "pain"]]
    intents = pd.read_pickle(interim_dir / "intents_topics.pkl")

    t = t_stats.rename(columns={"topic": "topic_code", "topic_name": "name"})
    t = t[["topic_code", "name", "n_questions", "n_calls", "share_calls", "avg_answer_len", "redirect_rate",
           "problem_rate", "avg_call_len", "complexity", "pain"]]
    db.insert_df(t, "faq.topics")

    name2code = {v: k for k, v in topic_names.items()}
    c = c_stats.merge(pains, on="cluster", how="left", suffixes=("_all", ""))
    c["topic_code"] = c.topic_name.map(name2code)
    c = c.rename(columns={"cluster": "cluster_id", "cluster_name": "name"})
    c["pain"] = c["pain"].fillna(c["pain_all"])
    db.insert_df(c[["cluster_id", "topic_code", "name", "n_questions", "n_calls", "avg_answer_len",
                  "redirect_rate", "problem_rate", "pain"]], "faq.clusters")

    chunks = pd.DataFrame([dict(chunk_id=ch.chunk_id, source_url=ch.source, title=ch.title,
                                heading=ch.heading, text=ch.text) for ch in load_chunks()])
    db.insert_df(chunks, "faq.rule_chunks")

    faq["faq_id"] = np.arange(1, len(faq) + 1)
    V = emb.transform((faq.question + " " + faq.answer).tolist())
    items = pd.DataFrame(dict(
        faq_id=faq.faq_id, topic_code=faq.topic_code, cluster_id=faq.cluster_id, question=faq.question,
        answer=faq.answer, source_call_id=faq.source_call_id, confidence_score=faq.confidence_score,
        operator_check=faq.operator_check, check_comment=faq.comment, n_calls=faq.n_calls,
        rag_similarity=faq.rag_similarity, campaign_year=2026,
        is_published=faq.confidence_score >= publish_threshold, emb_model=embedder_type,
        embedding=[db.vector(v) for v in V]))
    db.insert_df(items, "faq.items")

    src = faq[["faq_id", "source_call_ids"]].explode("source_call_ids").dropna()
    db.insert_df(src.rename(columns={"source_call_ids": "uniqueid"}).drop_duplicates(), "faq.item_sources")
    rules = faq[["faq_id", "rule_ids"]].explode("rule_ids").dropna()
    db.insert_df(rules.rename(columns={"rule_ids": "chunk_id"}).drop_duplicates(), "faq.item_rules")

    # формулировки: сам вопрос FAQ + типичные вопросы из звонков того же кластера;
    # если пар в кластере несколько, вопрос из звонка идёт к ближайшей по смыслу
    rows = [dict(faq_id=r.faq_id, text=r.question, source="faq", uniqueid=None) for r in faq.itertuples()]
    for cl, g in faq.groupby("cluster_id"):
        qs = (intents[(intents.cluster == cl) & (~intents.reassigned)]
              .sort_values("sim_to_center", ascending=False)
              .drop_duplicates("intent_text").head(n_variants * len(g)))
        if qs.empty:
            continue
        qv = emb.transform(qs.intent_text.tolist())
        fv = emb.transform(g.question.tolist())
        best = (qv @ fv.T).argmax(1)
        for (txt, uid), b in zip(qs[["intent_text", "uniqueid"]].values, best):
            rows.append(dict(faq_id=int(g.faq_id.iloc[b]), text=txt, source="call", uniqueid=uid))
    var = pd.DataFrame(rows)
    var["embedding"] = [db.vector(v) for v in emb.transform(var.text.tolist())]
    db.insert_df(var, "faq.question_variants")

    print(db.query_df("""
        SELECT (SELECT count(*) FROM faq.topics) AS topics, (SELECT count(*) FROM faq.clusters) AS clusters,
               (SELECT count(*) FROM faq.items) AS faq_items,
               (SELECT count(*) FROM faq.items WHERE is_published) AS published,
               (SELECT count(*) FROM faq.question_variants) AS variants,
               (SELECT count(*) FROM faq.rule_chunks) AS rule_chunks
    """).to_string(index=False))
    db.close()


if __name__ == "__main__":
    main()

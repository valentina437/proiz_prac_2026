"""
Сравнение извлечения интентов правилами и нейросетью на одних и тех же 30 звонках.
Разметка нейросети считается эталоном. Интент найден правилами, если цитата вопроса
совпадает с вопросом правил хотя бы на 50% слов. Результат: reports/intents_llm_vs_rules.json
"""
import json
import re

import numpy as np
import pandas as pd

from config import interim_dir, reports_dir
from embeddings import load_embedder
from topics import topic_names

match_threshold = 0.5


def words(t):
    return {w[:6] for w in re.findall(r"[а-яёa-z0-9]+", t.lower().replace("ё", "е")) if len(w) > 2}


def overlap(quote, text):
    q = words(quote)
    return len(q & words(text)) / len(q) if q else 0.0


def main():
    llm = pd.read_pickle(interim_dir / "intents_llm.pkl")
    rules = pd.read_pickle(interim_dir / "intents_topics.pkl")
    rules_all = pd.read_pickle(interim_dir / "intents.pkl")
    calls = set(llm.uniqueid)
    r = rules_all[rules_all.uniqueid.isin(calls)].merge(
        rules[["uniqueid", "intent_text", "topic"]], how="left", on=["uniqueid", "intent_text"])
    r["topic"] = r["topic"].fillna("-")  # вопрос не попал в кластеризацию

    llm["matched"] = False
    llm["rules_topic"] = None
    r["matched"] = False
    for i, row in llm.iterrows():
        cand = r[r.uniqueid == row.uniqueid]
        if cand.empty:
            continue
        scores = cand.intent_text.map(lambda t: overlap(row.question_quote, t))
        j = scores.idxmax()
        if scores[j] >= match_threshold:
            llm.loc[i, ["matched", "rules_topic"]] = [True, r.loc[j, "topic"]]
            r.loc[j, "matched"] = True

    # тема интента нейросети - по ближайшему центру кластера
    emb = load_embedder()
    centers = np.load(interim_dir / "cluster_centers.npy")
    cl2topic = rules.drop_duplicates("cluster").set_index("cluster")["topic"].to_dict()
    nearest = (emb.transform(llm.intent_text.tolist()) @ centers.T).argmax(1)
    llm["llm_topic"] = [cl2topic.get(int(c), "Z") for c in nearest]
    both = llm[llm.matched & (llm.rules_topic != "-")]

    res = dict(
        calls=len(calls),
        llm_intents=len(llm), rules_questions=len(r),
        llm_per_call=round(len(llm) / len(calls), 2), rules_per_call=round(len(r) / len(calls), 2),
        rules_recall=round(llm.matched.mean(), 3),
        rules_precision=round(r.matched.mean(), 3),
        topic_agreement=round((both.llm_topic == both.rules_topic).mean(), 3) if len(both) else None,
        topic_agreement_n=int(len(both)),
        unresolved_llm=round(llm.redirected.mean(), 3),
        redirect_rules=round(r.redirected.mean(), 3),
    )
    missed = llm[~llm.matched][["uniqueid", "intent_text", "question_quote"]]
    noise = r[~r.matched][["uniqueid", "intent_text"]]
    json.dump(dict(summary=res, missed_by_rules=missed.to_dict("records"),
                   rules_not_intents=noise.head(40).to_dict("records")),
              open(reports_dir / "intents_llm_vs_rules.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    llm.assign(llm_topic_name=llm.llm_topic.map(topic_names)).to_csv(
        reports_dir / "intents_llm_vs_rules.csv", index=False, encoding="utf-8-sig")

    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("\nПримеры интентов, которые правила пропустили:")
    print(missed.head(8).to_string(index=False))
    print("\nПримеры вопросов правил, которые не являются интентами:")
    print(noise.head(8).to_string(index=False))


if __name__ == "__main__":
    main()

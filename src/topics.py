"""
Шаг 5. Темы и "боли".
Нейросеть даёт каждому кластеру название и тему из справочника (промпт cluster_naming.txt).
Вопросы шумовых кластеров (тема Z) переносятся к ближайшему нормальному кластеру,
если близость не меньше 0.45. Потом по темам и кластерам считаются частота и метрики трудности.
"""
import json
import re

import numpy as np
import pandas as pd

import llm_client
from config import interim_dir, reports_dir

reassign_threshold = 0.45

topic_names = {
    "A": "Подача документов: способы и сроки",
    "B": "Перечень документов, оригиналы, медсправки",
    "C": "Договор на платное обучение",
    "D": "Стоимость и способы оплаты",
    "E": "Конкурсные списки, шансы и зачисление",
    "F": "Приоритеты, несколько направлений, согласие",
    "G": "Вступительные испытания и ЕГЭ",
    "H": "Проходные баллы и средний балл аттестата",
    "I": "Количество бюджетных и платных мест",
    "J": "Поступление в колледж (СПО)",
    "K": "Направления подготовки и специальности",
    "L": "Общежитие и заселение",
    "M": "Госуслуги, личный кабинет, сайт",
    "N": "Формы обучения",
    "O": "Магистратура, вуз после колледжа",
    "P": "Льготы, квоты, индивидуальные достижения",
    "Q": "Контакты, адрес, режим работы",
    "R": "Начало учебы и после зачисления",
    "S": "Возврат денег, расторжение, перевод",
    "Z": "Прочее",
}

problem_re = re.compile(r"(не могу|не получается|не приходит|не пришл|не вижу|не нашл|не найти|ошибк|сбой|"
                        r"не работает|не открывается|не дозвон|никто не|не отвечает|не прогруж|не грузит|"
                        r"не отображ|пропал|отклон|не принял|не приняли|не загруж)", re.I)


def name_clusters(summary):
    tmpl = llm_client.load_prompt("cluster_naming")
    rows = []
    for c in summary:
        prompt = llm_client.render(
            tmpl, top_terms=", ".join(c["top_terms"]), n_questions=c["n_questions"], n_calls=c["n_calls"],
            examples="\n".join("- " + e for e in c["examples"]),
            random_examples="\n".join("- " + e for e in c["random_examples"]))
        res = llm_client.chat(prompt, task="cluster_naming", key=f"k{len(summary)}_c{c['cluster']}")
        rows.append(dict(cluster=c["cluster"], cluster_name=res["cluster_name"],
                         topic=res["topic"] if res["topic"] in topic_names else "Z"))
    return pd.DataFrame(rows)


def pct_rank(s):
    return s.rank(pct=True)


def stats(df, by, n_calls_total, call_len):
    g = df.groupby(by)
    st = pd.DataFrame({
        "n_questions": g.size(),
        "n_calls": g.uniqueid.nunique(),
        "avg_answer_len": g.answer_len.mean().round(0),
        "redirect_rate": g.redirected.mean().round(3),
        "problem_rate": g.is_problem.mean().round(3),
    })
    st["share_calls"] = (st.n_calls / n_calls_total).round(3)
    st["avg_call_len"] = df.merge(call_len, on="uniqueid").groupby(by).call_len.mean().round(0)
    st["complexity"] = ((pct_rank(st.avg_answer_len) + pct_rank(st.redirect_rate) +
                         pct_rank(st.problem_rate) + pct_rank(st.avg_call_len)) / 4).round(3)
    # проблемность: "не могу / не приходит", перенаправления, длинные ответы
    st["pain"] = (0.4 * pct_rank(st.problem_rate) + 0.3 * pct_rank(st.redirect_rate) +
                  0.3 * pct_rank(st.avg_answer_len)).round(3)
    return st.sort_values("n_calls", ascending=False)


def main():
    df = pd.read_pickle(interim_dir / "intents_clustered.pkl")
    X = np.load(interim_dir / "intent_vectors.npy")
    centers = np.load(interim_dir / "cluster_centers.npy")
    summary = json.load(open(interim_dir / "clusters_summary.json", encoding="utf-8"))
    meta = pd.read_pickle(interim_dir / "calls_meta.pkl")

    names = name_clusters(summary)
    df["cluster"] = df["cluster"].astype(int)
    df = df.merge(names, on="cluster", how="left").reset_index(drop=True)
    print("Кластеров по темам:", names.topic.value_counts().to_dict())

    good = names[names.topic != "Z"].cluster.values.astype(int)
    noise_idx = np.where(df.topic.values == "Z")[0]
    sims = X[noise_idx] @ centers[good].T
    best = sims.argmax(1)
    best_sim = sims.max(1)
    ok = best_sim >= reassign_threshold
    new_clusters = good[best[ok]]
    df.loc[noise_idx[ok], "cluster"] = new_clusters
    df.loc[noise_idx[ok], "topic"] = names.set_index("cluster").loc[new_clusters, "topic"].values
    df.loc[noise_idx[ok], "cluster_name"] = names.set_index("cluster").loc[new_clusters, "cluster_name"].values
    df["reassigned"] = False
    df.loc[noise_idx[ok], "reassigned"] = True
    print(f"Шумовых вопросов: {len(noise_idx)}, переназначено: {ok.sum()}, осталось в 'Прочее': {(~ok).sum()}")

    df["topic_name"] = df.topic.map(topic_names)
    df["is_problem"] = df.intent_text.map(lambda t: bool(problem_re.search(t)))
    call_len = meta[["uniqueid"]].assign(call_len=meta.n_client_chars + meta.n_operator_chars)
    n_total = int(meta.is_relevant.sum())

    t_stats = stats(df, ["topic", "topic_name"], n_total, call_len)
    c_stats = stats(df[df.topic != "Z"], ["cluster", "cluster_name", "topic_name"], n_total, call_len)
    t_stats.to_csv(reports_dir / "topics_stats.csv")
    c_stats.to_csv(reports_dir / "clusters_stats.csv")
    df.to_pickle(interim_dir / "intents_topics.pkl")

    pd.set_option("display.width", 200)
    print("\nТемы по числу звонков:")
    print(t_stats.reset_index().drop(columns="topic").to_string(index=False))
    big = c_stats[c_stats.n_calls >= 100].copy()
    # перцентили считаем заново только среди крупных кластеров
    big["pain"] = (0.4 * pct_rank(big.problem_rate) + 0.3 * pct_rank(big.redirect_rate) +
                   0.3 * pct_rank(big.avg_answer_len)).round(3)
    big.sort_values("pain", ascending=False).to_csv(reports_dir / "pains_clusters.csv")
    print("\nСамые проблемные кластеры (n_calls >= 100):")
    print(big.sort_values("pain", ascending=False).head(12)
          .reset_index()[["cluster_name", "n_calls", "avg_answer_len", "redirect_rate", "problem_rate",
                          "pain"]].to_string(index=False))


if __name__ == "__main__":
    main()

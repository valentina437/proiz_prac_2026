"""
Графики и сводка для отчёта: reports/figures/*.png и reports/analytics.json.
Похожие проблемные кластеры объединены в группы вручную (problem_groups),
метрики по группам считаются заново.
"""
import json
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import data_dir, fig_dir, interim_dir, reports_dir
from topics import problem_re

blue, gray, text_color, text2_color = "#257de0", "#c9c9c9", "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": gray,
                     "axes.labelcolor": text2_color, "xtick.color": text2_color, "ytick.color": text_color,
                     "axes.spines.top": False, "axes.spines.right": False})

problem_groups = {
    "Электронное заявление: Госуслуги, личный кабинет, выбор программы": [108, 90, 119, 103],
    "Электронный договор: заключение на Госуслугах и подпись «Госключом»": [31, 59, 35],
    "Вступительные испытания: даты, запись, результаты": [102, 6, 60],
    "Оплата договора: QR-код, реквизиты, срок, сумма взноса": [53, 69, 54],
    "Поиск себя в списках и статус документов": [13, 17, 38, 99, 72],
    "Отправка документов почтой и электронно": [26],
    "Общежитие: кому дают и когда заселение": [62, 3, 64, 98],
}


def hbar(labels, values, title, xlabel, path, fmt="{:.0f}", highlight=None):
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(labels) + 1.2))
    colors = [blue if (highlight is None or i < highlight) else gray for i in range(len(labels))]
    ax.barh(labels[::-1], values[::-1], color=colors[::-1], height=0.6)
    for y, v in enumerate(values[::-1]):
        ax.text(v, y, " " + fmt.format(v), va="center", color=text_color, fontsize=9)
    ax.set_title(title, loc="left", color=text_color, fontsize=12, pad=12)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(values) * 1.15)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    topics = pd.read_csv(reports_dir / "topics_stats.csv")
    intents = pd.read_pickle(interim_dir / "intents_topics.pkl")
    meta = pd.read_pickle(interim_dir / "calls_meta.pkl")
    faq = pd.DataFrame(json.load(open(data_dir / "faq" / "faq_pairs.json", encoding="utf-8")))
    n_rel = int(meta.is_relevant.sum())

    # 1. топ-10 тем
    top10 = topics[topics.topic != "Z"].sort_values("n_calls", ascending=False).head(10)
    hbar(top10.topic_name.tolist(), (100 * top10.share_calls).tolist(),
         f"Топ-10 тем звонков (доля из {n_rel} звонков)", "% звонков, где встречалась тема",
         fig_dir / "top10_topics.png", fmt="{:.1f}%")

    # 2. топ проблем
    rows = []
    for name, cl in problem_groups.items():
        g = intents[intents.cluster.isin(cl)]
        rows.append(dict(problem=name, clusters=cl, n_calls=g.uniqueid.nunique(), n_questions=len(g),
                         problem_rate=round(g.intent_text.map(lambda t: bool(problem_re.search(t))).mean(), 3),
                         redirect_rate=round(g.redirected.mean(), 3),
                         avg_answer_len=round(g.answer_len.mean(), 0),
                         examples=g[g.intent_text.map(lambda t: bool(problem_re.search(t)))]
                         .intent_text.str.slice(0, 160).head(3).tolist()))
    pr = pd.DataFrame(rows)
    r = lambda s: s.rank(pct=True)
    pr["pain"] = (0.4 * r(pr.problem_rate) + 0.3 * r(pr.redirect_rate) + 0.3 * r(pr.avg_answer_len)).round(3)
    # сложность учитывает и масштаб: проблема, с которой сталкиваются чаще, важнее
    pr["score"] = (0.7 * pr.pain + 0.3 * r(pr.n_calls)).round(3)
    pr = pr.sort_values("score", ascending=False).reset_index(drop=True)
    hbar([textwrap.fill(p, 42) for p in pr.problem], pr.score.tolist(),
         "Индекс сложности проблем (топ-5 выделены)",
         "0.7 × проблемность + 0.3 × масштаб (перцентили)", fig_dir / "top_problems.png", fmt="{:.2f}", highlight=5)

    # 3. звонки по неделям
    wk = meta.assign(week=pd.to_datetime(meta.call_ts).dt.to_period("W").dt.start_time).groupby("week").size()
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(wk.index, wk.values, color=blue, lw=2, marker="o", ms=4)
    for d, lab in [("2026-07-12", "конец приема\nс ВИ (12.07)"), ("2026-07-25", "конец приема\nпо ЕГЭ (25.07)"),
                   ("2026-08-07", "приказы на\nбюджет (07.08)")]:
        ax.axvline(pd.Timestamp(d), color=gray, lw=1, ls="--")
        ax.text(pd.Timestamp(d), wk.max() * 1.02, lab, fontsize=8, color=text2_color, ha="center", va="bottom")
    ax.set_title("Звонки по неделям приемной кампании 2026", loc="left", color=text_color, fontsize=12, pad=28)
    ax.set_ylabel("звонков в неделю")
    ax.set_ylim(0, wk.max() * 1.25)
    ax.grid(axis="y", color="#eeeeee")
    fig.tight_layout()
    fig.savefig(fig_dir / "calls_by_week.png", dpi=150)
    plt.close(fig)

    # 4. проверка ответов операторов
    chk = faq.operator_check.value_counts().reindex(["верно", "частично", "нет в правилах", "неверно"]).fillna(0)
    hbar(["совпадает с правилами", "верно, но неполно", "в правилах нет", "противоречит правилам"],
         chk.tolist(), "RAG-проверка ответов операторов (по 138 парам FAQ)", "пар FAQ",
         fig_dir / "operator_check.png")

    summary = dict(
        calls_total=int(len(meta)), calls_relevant=n_rel,
        period=[str(pd.to_datetime(meta.call_ts).min().date()), str(pd.to_datetime(meta.call_ts).max().date())],
        questions_extracted=int(len(intents)),
        clusters=int(intents.cluster.nunique()),
        faq_pairs=int(len(faq)), faq_published=int((faq.confidence_score >= 0.6).sum()),
        faq_with_rules=int((faq.rule_ids.str.len() > 0).sum()),
        operator_check=chk.astype(int).to_dict(),
        top10_topics=top10[["topic_name", "n_calls", "share_calls", "n_questions"]].to_dict("records"),
        top5_problems=pr.head(5).drop(columns=["clusters"]).to_dict("records"),
        all_problem_groups=pr.drop(columns=["examples"]).to_dict("records"),
    )
    json.dump(summary, open(reports_dir / "analytics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=str)
    print(pr[["problem", "n_calls", "problem_rate", "redirect_rate", "avg_answer_len", "pain", "score"]].to_string())
    print("Графики:", sorted(p.name for p in fig_dir.glob("*.png")))


if __name__ == "__main__":
    main()

"""
Шаг 3. Извлечение вопросов (интентов) абитуриентов.
  --mode rules  - правилами: вопросительные предложения и фразы "подскажите", "можно ли"...,
                  ответ - следующая реплика оператора. Используется для всего массива.
  --mode llm    - нейросетью по промпту prompts/intent_extraction.txt (--sample N звонков).
"""
import argparse
import re

import pandas as pd

from config import interim_dir
import llm_client

request_markers_re = re.compile(
    r"(подскажите|скажите|хотел[аи]? (бы )?(узнать|уточнить|спросить|поинтересоваться)|интересует|"
    r"можно ли|можно\b|нужно ли|надо ли|как (мне|нам|можно)|где (можно|посмотреть|найти)|"
    r"сколько|когда|какие|какой|какая|каким|почему|зачем|что (нужно|надо|делать)|не могу|не получается|"
    r"не приходит|не пришло|не вижу|не нашл|подавал[аи]?|вопрос)", re.I)
trivial_q_re = re.compile(r"^(да|алло|правильно|верно|так|вы меня слышите|слышите|а|что|как|ой|можно|"
                       r"понятно|хорошо|вам|ещё раз|еще раз|извините|я|вот|всё|все|это)\W*$", re.I)
# переспросы "То есть до 25-го, да?" - не новый вопрос
confirmation_re = re.compile(r"(^(то есть|т\.е\.|ну то есть|а то есть|значит|ну вот)\b|"
                          r"(,? (да|правильно|верно|так|же|ведь|получается)\?)$)", re.I)
sent_split_re = re.compile(r"(?<=[.?!…])\s+")
redirect_re = re.compile(r"(позвоните|перезвон|переключ|обратитесь|напишите на|свяжутся|уточните (в|у)|"
                      r"не могу (вам )?сказать|не знаю|не подскажу|это не к нам|звоните)", re.I)


def extract_rules(utt: pd.DataFrame) -> pd.DataFrame:
    utt = utt.sort_values(["uniqueid", "turn_no"]).reset_index(drop=True)
    # ответ оператора = следующая реплика в том же звонке
    nxt_text = utt.groupby("uniqueid")["text"].shift(-1)
    nxt_role = utt.groupby("uniqueid")["role"].shift(-1)
    rows = []
    for i, r in enumerate(utt.itertuples(index=False)):
        if r.role != "client":
            continue
        answer = nxt_text[i] if nxt_role[i] == "operator" else ""
        sents = [s.strip() for s in sent_split_re.split(r.text) if s.strip()]
        picked = []
        for s in sents:
            words = s.split()
            if len(words) < 4 or trivial_q_re.match(s) or confirmation_re.search(s):
                continue
            if s.endswith("?") or request_markers_re.search(s):
                picked.append(s)
        if not picked:
            continue
        # несколько вопросительных предложений одной реплики - обычно один вопрос
        q = " ".join(picked)
        if len(q) > 400:
            q = q[:400].rsplit(" ", 1)[0]
        rows.append(dict(uniqueid=r.uniqueid, turn_no=r.turn_no, intent_text=q,
                         answer_text=answer or "", answer_len=len(answer or ""),
                         redirected=bool(redirect_re.search(answer or ""))))
    return pd.DataFrame(rows)


def dialog_text(g):
    return "\n".join(("Сотрудник: " if r == "operator" else "Абитуриент: ") + t
                     for r, t in zip(g.role, g.text))[:6000]


def sample_calls(utt, n, seed=42):
    ids = pd.Series(sorted(utt.uniqueid.unique()))
    return set(ids.sample(min(n, len(ids)), random_state=seed))


def extract_llm(utt: pd.DataFrame, limit=None, sample=None) -> pd.DataFrame:
    tmpl = llm_client.load_prompt("intent_extraction")
    if sample:
        utt = utt[utt.uniqueid.isin(sample_calls(utt, sample))]
    rows = []
    for k, (uid, g) in enumerate(utt.sort_values("turn_no").groupby("uniqueid")):
        if limit and k >= limit:
            break
        dialog = dialog_text(g)
        res = llm_client.chat(llm_client.render(tmpl, dialog=dialog), task="intent_extraction", key=uid)
        for it in res.get("intents", []):
            rows.append(dict(uniqueid=uid, turn_no=None, intent_text=it["intent"],
                             question_quote=it.get("question_quote", ""),
                             answer_text=it.get("operator_answer", ""),
                             answer_len=len(it.get("operator_answer", "")),
                             redirected=not it.get("resolved", True)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rules", "llm"], default="rules")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sample", type=int, default=None, help="llm-режим на случайной выборке из N звонков")
    args = ap.parse_args()

    utt = pd.read_pickle(interim_dir / "utterances.pkl")
    meta = pd.read_pickle(interim_dir / "calls_meta.pkl")
    utt = utt[utt.uniqueid.isin(meta.loc[meta.is_relevant, "uniqueid"])]

    df = extract_rules(utt) if args.mode == "rules" else extract_llm(utt, args.limit, args.sample)
    print(f"Извлечено интентов: {len(df)} из {df.uniqueid.nunique()} звонков "
          f"(в среднем {len(df) / max(df.uniqueid.nunique(), 1):.1f} на звонок)")
    print(f"Доля ответов-перенаправлений: {df.redirected.mean():.1%}")
    df.to_pickle(interim_dir / ("intents.pkl" if args.mode == "rules" else "intents_llm.pkl"))


if __name__ == "__main__":
    main()

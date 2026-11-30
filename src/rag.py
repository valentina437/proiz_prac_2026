"""
Шаг 6. RAG: поиск по базе правил приёма (data/rules: .md, .txt, .pdf, .docx).
Документы режутся на куски по заголовкам "##", поиск - TF-IDF и косинусная близость.
Ещё здесь сверка дат из ответа оператора с датами в правилах.
"""
import re
from dataclasses import dataclass

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from config import rules_dir
from embeddings import normalize_text, stem_tokens

months = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
date_re = re.compile(r"\b(\d{1,2})(?:[-‑–]?(?:го|е|ое))?\s+(" + "|".join(months) + r")\b", re.I)


# разговорные слова -> слова из официальных текстов
query_synonyms = [
    (r"до какого( числа)?|по какое|когда заканчива|крайний срок|последний день", " срок последний день окончание приёма "),
    (r"маткапитал|материнск", " материнский капитал "),
    (r"общаг", " общежитие "),
    (r"платк|платное|по договору|коммерч", " платное обучение договор "),
    (r"сколько стоит|цена|стоимост|сколько платить", " стоимость оплата "),
    (r"егэ|экзамен", " вступительные испытания ЕГЭ "),
    (r"списк|рейтинг|прохожу ли|на каком месте", " конкурсные списки уникальный код "),
    (r"колледж|спо|9 класс|девят", " колледж СПО "),
    (r"госуслуг|онлайн|электронно", " Госуслуги поступление в вуз онлайн "),
    (r"льгот|сво|квот", " отдельная квота особые права "),
]


@dataclass
class Chunk:
    chunk_id: str
    source: str
    title: str
    heading: str
    text: str


def read_file(path):
    if path.suffix in (".md", ".txt"):
        return path.read_text(encoding="utf-8")
    if path.suffix == ".pdf":
        from pypdf import PdfReader
        return "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
    if path.suffix == ".docx":
        import docx
        return "\n".join(p.text for p in docx.Document(path).paragraphs)
    return ""


def load_chunks(rules_dir=rules_dir, max_len=1200):
    chunks = []
    for path in sorted(rules_dir.iterdir()):
        if path.name.lower() == "readme.md" or path.suffix not in (".md", ".txt", ".pdf", ".docx"):
            continue
        text = read_file(path)
        source = re.search(r"^source:\s*(.+)$", text, re.M)
        title = re.search(r"^title:\s*(.+)$", text, re.M)
        source = source.group(1).strip() if source else path.name
        title = title.group(1).strip() if title else path.stem
        parts = re.split(r"^##\s+", text, flags=re.M)[1:] or [text]
        for i, part in enumerate(parts):
            heading, _, body = part.partition("\n")
            body = body.strip()
            # слишком длинные куски (бывает в PDF) режем по абзацам
            pieces, buf = [], ""
            for para in body.split("\n"):
                if len(buf) + len(para) > max_len and buf:
                    pieces.append(buf)
                    buf = ""
                buf += para + "\n"
            pieces.append(buf)
            for j, p in enumerate(pieces):
                if p.strip():
                    chunks.append(Chunk(f"{path.stem}#{i}.{j}", source, title, heading.strip(), p.strip()))
    return chunks


class RulesRetriever:
    def __init__(self, chunks=None):
        self.chunks = chunks or load_chunks()
        docs = [f"{c.title}. {c.heading}. {c.heading}. {c.text}" for c in self.chunks]
        self.word = TfidfVectorizer(tokenizer=stem_tokens, preprocessor=normalize_text, token_pattern=None,
                                    ngram_range=(1, 2), sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", preprocessor=normalize_text, ngram_range=(3, 5),
                                    sublinear_tf=True)
        self.M = normalize(hstack([self.word.fit_transform(docs), 0.5 * self.char.fit_transform(docs)]).tocsr())
        self.kb_dates = set()
        for c in self.chunks:
            self.kb_dates |= extract_dates(c.text)

    def search(self, query, k=3):
        for pat, add in query_synonyms:
            if re.search(pat, query, re.I):
                query += add
        q = normalize(hstack([self.word.transform([query]), 0.5 * self.char.transform([query])]).tocsr())
        sims = (self.M @ q.T).toarray().ravel()
        idx = np.argsort(-sims)[:k]
        return [(self.chunks[i], float(sims[i])) for i in idx]


def extract_dates(text):
    return {f"{int(d)} {m.lower()}" for d, m in date_re.findall(text)}


def check_dates(answer, retrieved, kb_dates):
    ans_dates = extract_dates(answer)
    ctx_dates = set()
    for ch, _ in retrieved:
        ctx_dates |= extract_dates(ch.text)
    return {
        "answer_dates": sorted(ans_dates),
        "confirmed": sorted(ans_dates & ctx_dates),
        "in_kb_other_section": sorted((ans_dates & kb_dates) - ctx_dates),
        "not_in_kb": sorted(ans_dates - kb_dates),
    }


if __name__ == "__main__":
    r = RulesRetriever()
    print(f"Чанков в базе: {len(r.chunks)}")
    for q in ["до какого числа можно подать документы на бюджет", "можно ли оплатить маткапиталом",
              "есть ли общежитие", "когда будут приказы о зачислении в колледж"]:
        print("\n?", q)
        for ch, s in r.search(q):
            print(f"   {s:.3f}  {ch.chunk_id}  {ch.heading}")

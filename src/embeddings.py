"""
Векторы (эмбеддинги) для вопросов. TF-IDF по словам (первые 6 букв слова) и по кусочкам
из 3-5 букв, потом сжатие TruncatedSVD до 256 чисел. Модель сохраняется в embedder.joblib,
чтобы потом тем же способом превращать в вектор запрос при поиске.
"""
import re

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from config import embedder_type, sbert_model, emb_dim, interim_dir, random_state

model_path = interim_dir / "embedder.joblib"

stop_words = set("""а и в во на не что это как то так да ну вот я мы вы он она они оно мне нам вам у к с со по за из
от до о об же ли бы или но если там тут здесь уже еще ещё вообще просто можно пожалуйста скажите подскажите
хотела хотел хотели узнать спросить уточнить вопрос такой смотрите слушайте значит получается какой-то
его ее её их мой моя наш ваш вас нас меня тебя себя для при про чтобы только тоже также очень может
сколько когда где почему зачем какой какая какие каким какого какое каких куда откуда кто чем чего
есть нет нужно надо можно могу можем может будет будут было был была все всё весь это этот эта эти
там тут вот сейчас уже потом тогда делать сделать мне нам вам вы мы они он она подскажите скажите
понимаю правильно получается допустим например короче типа вообще именно ли нибудь какой-нибудь
девушка извините спасибо здравствуйте алло хорошо ладно понятно ага угу ой""".split())


def normalize_text(t: str) -> str:
    t = t.lower().replace("ё", "е")
    t = re.sub(r"\[(фио|имя|номер|email|дата)\]", " ", t)
    t = re.sub(r"[^а-яa-z0-9 ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def stem_tokens(t: str):
    return [w[:6] for w in t.split() if w not in stop_words and len(w) > 1]


class TfidfLsaEmbedder:
    def __init__(self, dim=emb_dim):
        self.word = TfidfVectorizer(tokenizer=stem_tokens, preprocessor=normalize_text, token_pattern=None,
                                    ngram_range=(1, 2), min_df=3, max_df=0.3, sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", preprocessor=normalize_text, ngram_range=(3, 5),
                                    min_df=5, max_df=0.5, sublinear_tf=True, max_features=60000)
        self.svd = TruncatedSVD(n_components=dim, random_state=random_state)

    def _sparse(self, texts, fit=False):
        if fit:
            return hstack([self.word.fit_transform(texts), 0.5 * self.char.fit_transform(texts)]).tocsr()
        return hstack([self.word.transform(texts), 0.5 * self.char.transform(texts)]).tocsr()

    def fit_transform(self, texts):
        X = self.svd.fit_transform(self._sparse(texts, fit=True))
        print(f"[emb] объясненная дисперсия SVD: {self.svd.explained_variance_ratio_.sum():.2%}")
        return normalize(X).astype(np.float32)

    def transform(self, texts):
        return normalize(self.svd.transform(self._sparse(texts))).astype(np.float32)


class SbertEmbedder:
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(sbert_model)

    def fit_transform(self, texts):
        return self.transform(texts)

    def transform(self, texts):
        return self.model.encode(list(texts), normalize_embeddings=True, batch_size=64,
                                 show_progress_bar=True).astype(np.float32)


def fit_embedder(texts):
    emb = SbertEmbedder() if embedder_type == "sbert" else TfidfLsaEmbedder()
    X = emb.fit_transform(list(texts))
    if embedder_type != "sbert":
        # stop_words_ для transform не нужен, без него файл модели в разы меньше
        for vec in (emb.word, emb.char):
            if hasattr(vec, "stop_words_"):
                del vec.stop_words_
        emb.svd.components_ = emb.svd.components_.astype(np.float32)
        joblib.dump(emb, model_path, compress=3)
    return emb, X


def load_embedder():
    if embedder_type == "sbert":
        return SbertEmbedder()
    return joblib.load(model_path)

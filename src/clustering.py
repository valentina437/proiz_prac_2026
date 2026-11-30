"""
Шаг 4. Кластеризация вопросов: эмбеддинги, подбор k по силуэту, MiniBatchKMeans.
Для каждого кластера сохраняются типичные вопросы - по ним нейросеть даёт название (topics.py).

Модель обучается один раз. При повторном запуске вопросы сохраняют свой кластер, а новые
относятся к ближайшему центру - так номера кластеров не меняются. --retrain - обучить заново.
"""
import argparse
import json
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score

from config import interim_dir, random_state
from embeddings import fit_embedder, load_embedder, stem_tokens, normalize_text, model_path


def choose_k(X, ks=(20, 40, 60, 80, 100, 120, 150), sample=6000):
    rng = np.random.RandomState(random_state)
    idx = rng.choice(len(X), size=min(sample, len(X)), replace=False)
    scores = {}
    for k in ks:
        km = MiniBatchKMeans(n_clusters=k, random_state=random_state, n_init=5, batch_size=2048).fit(X)
        scores[k] = silhouette_score(X[idx], km.labels_[idx], metric="cosine")
        print(f"  k={k:3d}  silhouette={scores[k]:.4f}")
    return scores


def top_terms(texts, n=12):
    c = Counter()
    for t in texts:
        c.update(set(stem_tokens(normalize_text(t))))
    return [w for w, _ in c.most_common(n)]


def choose_k_by_elbow(X):
    print("Подбор k по силуэту:")
    scores = choose_k(X)
    json.dump(scores, open(interim_dir / "silhouette.json", "w"))
    # силуэт растёт почти всегда, поэтому берём "локоть":
    # первое k, после которого прирост меньше 0.005
    ks = sorted(scores)
    for a, b in zip(ks, ks[1:]):
        if scores[b] - scores[a] < 0.005:
            return a
    return ks[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--retrain", action="store_true")
    args = ap.parse_args()

    df = pd.read_pickle(interim_dir / "intents.pkl").reset_index(drop=True)
    # "А где их посмотреть?" без контекста не понять - такие вопросы не берём
    df["n_content"] = df.intent_text.map(lambda t: len(stem_tokens(normalize_text(t))))
    print(f"Вопросов всего: {len(df)}, без содержательных слов (отброшены): {(df.n_content < 2).sum()}")
    df = df[df.n_content >= 2].reset_index(drop=True)
    print(f"Вопросов для кластеризации: {len(df)}")
    # вопрос берём дважды и добавляем начало ответа: по ответу легче понять тему
    emb_text = (df.intent_text + " " + df.intent_text + " " + df.answer_text.str.slice(0, 250)).tolist()

    centers_file = interim_dir / "cluster_centers.npy"
    raw_centers_file = interim_dir / "cluster_centers_raw.npy"
    labels_file = interim_dir / "intents_clustered.pkl"
    trained = all(p.exists() for p in (model_path, centers_file, raw_centers_file, labels_file))

    if trained and not args.retrain:
        emb = load_embedder()
        X = emb.transform(emb_text)
        centers = np.load(centers_file)
        raw = np.load(raw_centers_file)
        print(f"Модель уже обучена, k = {len(centers)}")
        old = pd.read_pickle(labels_file)[["uniqueid", "intent_text", "cluster"]]
        old = old.drop_duplicates(["uniqueid", "intent_text"])
        old_labels = df[["uniqueid", "intent_text"]].merge(old, how="left").cluster.values.astype(float)
        nearest = (-2 * X @ raw.T + (raw ** 2).sum(1)).argmin(1)
        labels = np.where(np.isnan(old_labels), nearest, old_labels).astype(int)
        print(f"Новых вопросов: {np.isnan(old_labels).sum()}")
    else:
        emb, X = fit_embedder(emb_text)
        k = args.k or choose_k_by_elbow(X)
        print(f"Берем k = {k}")
        km = MiniBatchKMeans(n_clusters=k, random_state=random_state, n_init=10, batch_size=2048).fit(X)
        centers = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
        labels = km.labels_
        np.save(raw_centers_file, km.cluster_centers_)
        np.save(centers_file, centers)
    np.save(interim_dir / "intent_vectors.npy", X)

    df["cluster"] = labels
    df["sim_to_center"] = (X * centers[labels]).sum(1)

    summary = []
    for c, g in df.groupby("cluster"):
        g = g.sort_values("sim_to_center", ascending=False)
        summary.append(dict(
            cluster=int(c), n_questions=len(g), n_calls=int(g.uniqueid.nunique()),
            cohesion=round(float(g.sim_to_center.mean()), 3),
            top_terms=top_terms(g.intent_text),
            examples=g.intent_text.head(15).tolist(),
            random_examples=g.intent_text.sample(min(10, len(g)), random_state=random_state).tolist(),
        ))
    summary.sort(key=lambda s: -s["n_calls"])
    json.dump(summary, open(interim_dir / "clusters_summary.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    df.to_pickle(labels_file)
    print(df.cluster.value_counts().describe())


if __name__ == "__main__":
    main()

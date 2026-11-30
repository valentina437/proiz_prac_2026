"""Пути и настройки проекта. Настройки нейросети можно задать в файле .env."""
import os
from pathlib import Path

root = Path(__file__).resolve().parent.parent


def load_env(path):
    if not path.exists():
        return
    # utf-8-sig - если Блокнот сохранил .env с BOM
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env(root / ".env")

data_dir = root / "data"
raw_dir = data_dir / "raw"
interim_dir = data_dir / "interim"
rules_dir = data_dir / "rules"
llm_cache_dir = data_dir / "llm_cache"
db_dir = data_dir / "db"
prompts_dir = root / "prompts"
reports_dir = root / "reports"
fig_dir = reports_dir / "figures"

for d in (raw_dir, interim_dir, llm_cache_dir, db_dir, fig_dir):
    d.mkdir(parents=True, exist_ok=True)

# любой API, совместимый с OpenAI; если адрес не задан, ответы берутся из data/llm_cache
llm_base_url = os.getenv("LLM_BASE_URL", "")
llm_api_key = os.getenv("LLM_API_KEY", "")
llm_model = os.getenv("LLM_MODEL", "")
llm_temperature = float(os.getenv("LLM_TEMPERATURE", "0.2"))

# tfidf - TF-IDF + SVD, работает без интернета; sbert - sentence-transformers
embedder_type = os.getenv("EMBEDDER", "tfidf")
sbert_model = os.getenv("SBERT_MODEL", "cointegrated/rubert-tiny2")
emb_dim = 256

random_state = 42

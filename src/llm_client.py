"""
Запросы к нейросети через API, совместимый с OpenAI (адрес, ключ и модель - в .env).
Каждый ответ сохраняется в data/llm_cache/<задача>/<ключ>.json, при повторном запуске
берётся оттуда - так результат повторяется и не надо платить за запросы ещё раз.
"""
import json
import re
import time

import requests

from config import llm_base_url, llm_api_key, llm_model, llm_temperature, llm_cache_dir, prompts_dir


def load_prompt(name):
    return (prompts_dir / f"{name}.txt").read_text(encoding="utf-8")


def render(template, **kwargs):
    # подстановка {{var}}: одинарные скобки заняты JSON в тексте промпта
    for k, v in kwargs.items():
        template = template.replace("{{" + k + "}}", str(v))
    return template


def extract_json(text):
    # модель иногда оборачивает JSON в ```json ... ``` или пишет текст вокруг
    text = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"(\{.*\}|\[.*\])", text, flags=re.S)
    return json.loads(m.group(1) if m else text)


def chat(prompt, task, key, retries=3):
    path = llm_cache_dir / task / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["response"]
    if not llm_base_url:
        raise RuntimeError(f"Нет ответа в кэше ({path}) и не задан LLM_BASE_URL в .env")

    path.parent.mkdir(parents=True, exist_ok=True)
    headers = {"Authorization": f"Bearer {llm_api_key}"} if llm_api_key else {}
    body = {"model": llm_model, "temperature": llm_temperature,
            "messages": [{"role": "user", "content": prompt}]}
    for attempt in range(retries):
        try:
            r = requests.post(f"{llm_base_url.rstrip('/')}/chat/completions",
                              headers=headers, json=body, timeout=120)
            r.raise_for_status()
            parsed = extract_json(r.json()["choices"][0]["message"]["content"])
            path.write_text(json.dumps({"task": task, "model": llm_model, "prompt": prompt, "response": parsed},
                                       ensure_ascii=False, indent=1), encoding="utf-8")
            return parsed
        except Exception as e:
            print(f"[llm] попытка {attempt + 1}: {e}")
            time.sleep(2 ** attempt)
    raise RuntimeError("Нейросеть не ответила корректно после нескольких попыток")

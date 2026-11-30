"""
Запуск всего пайплайна по шагам.

    python run_pipeline.py                  - все шаги
    python run_pipeline.py --from intents   - начиная с шага
    python run_pipeline.py --only report    - один шаг
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parent
all_steps = [
    ("load", ["src/load_raw.py", "data/raw/pbx_calls_dialog.parquet"], "1. загрузка звонков в базу"),
    ("clean", ["src/cleaning.py"], "2. очистка, роли, персональные данные"),
    ("intents", ["src/intents.py"], "3. вопросы абитуриентов"),
    ("cluster", ["src/clustering.py"], "4. эмбеддинги и кластеризация"),
    ("topics", ["src/topics.py"], "5. темы и боли"),
    ("faq", ["src/faq_generation.py"], "6. генерация FAQ (LLM + RAG)"),
    ("db", ["src/load_faq.py"], "7. загрузка FAQ в базу"),
    ("eval", ["src/search.py", "--eval"], "проверка поиска"),
    ("intents_llm", ["src/intents.py", "--mode", "llm", "--sample", "30"], "интенты нейросетью на 30 звонках"),
    ("intents_eval", ["src/intents_eval.py"], "сравнение: правила и нейросеть"),
    ("report", ["src/report.py"], "графики для отчёта"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default=None)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    names = [s[0] for s in all_steps]
    steps = all_steps
    if args.only:
        steps = [s for s in all_steps if s[0] == args.only]
    elif args.start:
        steps = all_steps[names.index(args.start):]

    for name, cmd, title in steps:
        print(f"\n===== [{name}] {title} =====")
        t0 = time.time()
        script = str(root / cmd[0])
        script_args = [str(root / a) if a.startswith("data/") else a for a in cmd[1:]]
        res = subprocess.run([sys.executable, script, *script_args], cwd=root / "src")
        if res.returncode != 0:
            print(f"Шаг {name} упал, останавливаюсь")
            sys.exit(res.returncode)
        print(f"----- {name}: {time.time() - t0:.1f} c")


if __name__ == "__main__":
    main()

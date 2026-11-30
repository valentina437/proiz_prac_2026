"""
Шаг 1. Загрузка выгрузки звонков (parquet) в базу, таблица raw.pbx_calls_dialog.
Запуск: python src/load_raw.py data/raw/pbx_calls_dialog.parquet
"""
import sys
from datetime import datetime, timezone

import pandas as pd

from config import root, raw_dir
from db import DB


def ts_from_uniqueid(uid):
    # pbx-1780877823.384692 -> время звонка из unix-времени
    try:
        ts = int(uid.split("-")[1].split(".")[0])
        return datetime.fromtimestamp(ts, tz=timezone.utc).replace(tzinfo=None)
    except (IndexError, ValueError):
        return None


def main(path):
    df = pd.read_parquet(path)
    print(f"Прочитано строк: {len(df)}, колонки: {list(df.columns)}")

    df = df.drop_duplicates("uniqueid")
    df["call_ts"] = df["uniqueid"].map(ts_from_uniqueid)
    df["error_text"] = df["error_text"].astype("object").where(df["error_text"].notna(), None)

    db = DB()
    db.execute_file(root / "sql" / "01_raw_schema.sql")
    cols = ["uniqueid", "dialog", "processed", "error", "error_text", "cleaned_dialog", "call_ts"]
    db.insert_df(df[cols], "raw.pbx_calls_dialog")
    n = db.query_df("select count(*) as n from raw.pbx_calls_dialog")["n"][0]
    print(f"Загружено в raw.pbx_calls_dialog: {n}")
    db.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else raw_dir / "pbx_calls_dialog.parquet")

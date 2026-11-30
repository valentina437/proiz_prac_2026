"""
Работа с базой SQLite. Три файла data/db/raw.sqlite, stg.sqlite, faq.sqlite подключаются
к main.sqlite через ATTACH, поэтому в запросах таблицы пишутся как raw.pbx_calls_dialog,
faq.items и т.д. - как схемы в PostgreSQL.
"""
import math
import sqlite3

import numpy as np
import pandas as pd

from config import db_dir

schemas = ("raw", "stg", "faq")


def cos_sim(a, b):
    # векторы нормированы, поэтому косинус = скалярное произведение
    if a is None or b is None:
        return None
    return float(np.dot(np.frombuffer(a, dtype=np.float32), np.frombuffer(b, dtype=np.float32)))


def to_sqlite_value(v):
    if v is None or v is pd.NaT:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    if isinstance(v, (np.integer, np.bool_, bool)):
        return int(v)
    if isinstance(v, np.floating):
        return None if np.isnan(v) else float(v)
    if isinstance(v, pd.Timestamp):
        return v.isoformat(sep=" ")
    return v


class DB:
    def __init__(self):
        self.conn = sqlite3.connect(db_dir / "main.sqlite")
        for s in schemas:
            self.conn.execute(f"ATTACH DATABASE ? AS {s}", (str(db_dir / f"{s}.sqlite"),))
        self.conn.create_function("cos_sim", 2, cos_sim, deterministic=True)

    def execute(self, sql):
        self.conn.executescript(sql)
        self.conn.commit()

    def execute_file(self, path):
        with open(path, encoding="utf-8") as f:
            self.execute(f.read())

    def query_df(self, sql, params=None):
        return pd.read_sql_query(sql, self.conn, params=params)

    def truncate(self, *tables):
        self.execute("".join(f"DELETE FROM {t};" for t in tables))

    def insert_df(self, df, table):
        rows = [tuple(to_sqlite_value(v) for v in r) for r in df.itertuples(index=False, name=None)]
        marks = ",".join("?" * len(df.columns))
        self.conn.executemany(f"INSERT INTO {table} ({','.join(df.columns)}) VALUES ({marks})", rows)
        self.conn.commit()

    @staticmethod
    def vector(v):
        return np.asarray(v, dtype=np.float32).tobytes()

    def close(self):
        self.conn.close()

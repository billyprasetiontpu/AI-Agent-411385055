"""SQLite class record: profile, lesson history, taught words, error notes (long-term memory)."""
import json
import sqlite3
from pathlib import Path

from . import config


def connect(db_path=None):
    path = Path(db_path or config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


SCHEMA = """
CREATE TABLE IF NOT EXISTS classes(
  label TEXT PRIMARY KEY, level TEXT NOT NULL, format TEXT, size INTEGER, goal TEXT);
CREATE TABLE IF NOT EXISTS lessons(
  id INTEGER PRIMARY KEY AUTOINCREMENT, class_label TEXT NOT NULL, topic TEXT, title TEXT,
  text_zh TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS taught_words(
  class_label TEXT NOT NULL, word TEXT NOT NULL, PRIMARY KEY(class_label, word));
CREATE TABLE IF NOT EXISTS error_notes(
  class_label TEXT NOT NULL, word TEXT NOT NULL, note TEXT);
CREATE TABLE IF NOT EXISTS allowed_words(
  class_label TEXT NOT NULL, word TEXT NOT NULL, PRIMARY KEY(class_label, word));
"""


def init_db(db_path=None, seed=True):
    """Create tables; load the synthetic seed classes if the DB is empty."""
    conn = connect(db_path)
    conn.executescript(SCHEMA)
    empty = conn.execute("SELECT COUNT(*) FROM classes").fetchone()[0] == 0
    if seed and empty:
        data = json.loads(Path(config.SEED_PATH).read_text(encoding="utf-8"))
        for c in data["classes"]:
            conn.execute("INSERT INTO classes VALUES(?,?,?,?,?)",
                         (c["label"], c["level"], c["format"], c["size"], c["goal"]))
            for w in c["taught_words"]:
                conn.execute("INSERT OR IGNORE INTO taught_words VALUES(?,?)", (c["label"], w))
            for n in c["error_notes"]:
                conn.execute("INSERT INTO error_notes VALUES(?,?,?)", (c["label"], n["word"], n["note"]))
            for les in c["lessons"]:
                conn.execute("INSERT INTO lessons(class_label,topic,title,text_zh) VALUES(?,?,?,?)",
                             (c["label"], les["topic"], les["title"], les["text_zh"]))
        conn.commit()
    conn.close()

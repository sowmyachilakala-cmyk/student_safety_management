import sqlite3, sys, os

from pathlib import Path
db_path = str(Path(__file__).resolve().parent.parent / 'storage' / 'incidents.db')
conn = sqlite3.connect(db_path)
cur = conn.cursor()
cur.execute("SELECT sql FROM sqlite_master WHERE type='table'")
rows = cur.fetchall()
for row in rows:
    print(row[0])
conn.close()

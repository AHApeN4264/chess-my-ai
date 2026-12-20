import sqlite3
db = sqlite3.connect("data/arena/arena.sqlite3")
tables = [r[0] for r in db.execute(
    "SELECT name FROM sqlite_master WHERE type='table'")]
print(tables)
for t in tables:
    try:
        n = db.execute("SELECT COUNT(*) FROM [%s]" % t).fetchone()[0]
        cols = [c[1] for c in db.execute("PRAGMA table_info([%s])" % t)]
        print(t, n, cols)
    except Exception as e:
        print(t, "ERR", e)

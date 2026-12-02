import sqlite3


class MemoryStore:
    def __init__(self, db_path: str = "agent_memory.db"):
        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fact TEXT UNIQUE
            )
        """)
        self.conn.commit()

    def save_fact(self, fact: str) -> str:
        try:
            self.cursor.execute("INSERT OR IGNORE INTO facts (fact) VALUES (?)", (fact,))
            self.conn.commit()
            return f"[SAVED] {fact}"
        except Exception as e:
            return f"Error: {e}"

    def search_memory(self, query: str) -> str:
        self.cursor.execute("SELECT fact FROM facts")
        rows = self.cursor.fetchall()
        matching = [r[0] for r in rows if any(w.lower() in r[0].lower() for w in query.split())]
        if matching:
            return "\n".join(matching)
        return "No matching memories found."

    def get_all(self):
        self.cursor.execute("SELECT fact FROM facts")
        return [r[0] for r in self.cursor.fetchall()]

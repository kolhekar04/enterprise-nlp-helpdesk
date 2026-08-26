import sqlite3
from datetime import datetime
import pandas as pd

DB_FILE = "complaints_database.db"

def init_db():
    """Initializes the SQLite database table if it doesn't exist."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS complaints
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  customer_name TEXT,
                  category TEXT,
                  product_type TEXT,
                  sentiment TEXT,
                  date_logged TEXT)''')
    conn.commit()
    conn.close()

def log_to_database(data):
    """Inserts extracted JSON data (single dict or list of dicts) into SQLite."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    today = datetime.now().strftime("%Y-%m-%d")

    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                c.execute(
                    "INSERT INTO complaints (customer_name, category, product_type, sentiment, date_logged) VALUES (?, ?, ?, ?, ?)",
                    (
                        item.get("customer_name", "Unknown"),
                        item.get("category", "General"),
                        item.get("product_type", "General"),
                        item.get("sentiment", "Neutral"),
                        today
                    )
                )
    elif isinstance(data, dict):
        c.execute(
            "INSERT INTO complaints (customer_name, category, product_type, sentiment, date_logged) VALUES (?, ?, ?, ?, ?)",
            (
                data.get("customer_name", "Unknown"),
                data.get("category", "General"),
                data.get("product_type", "General"),
                data.get("sentiment", "Neutral"),
                today
            )
        )

    conn.commit()
    conn.close()

def get_all_complaints():
    """Fetches all complaint records as a Pandas DataFrame."""
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query("SELECT * FROM complaints", conn)
    conn.close()
    return df

def clear_database_records():
    """Deletes all records from the complaints table."""
    conn = sqlite3.connect(DB_FILE)
    conn.execute("DELETE FROM complaints")
    conn.commit()
    conn.close()
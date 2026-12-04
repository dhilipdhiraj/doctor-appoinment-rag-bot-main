import sqlite3
from datetime import date, timedelta
from src.config import DB_PATH

SEED_DOCTORS = [
    ("Dr. Ravi Kumar", "Cardiology", 800),
    ("Dr. Meena Iyer", "Dermatology", 600),
    ("Dr. Arjun Reddy", "Orthopedics", 700),
    ("Dr. Suresh Babu", "Neurology", 900),
]

TIMES = [
    "09:00", "09:30", "10:00", "10:30", "11:00",
    "14:00", "14:30", "15:00", "15:30", "16:00",
]

def get_conn():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn

def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = get_conn()
    try:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS doctors (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            specialty TEXT NOT NULL,
            fee INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS slots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doctor_id INTEGER NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            is_booked INTEGER NOT NULL DEFAULT 0,
            FOREIGN KEY (doctor_id) REFERENCES doctors(id),
            UNIQUE (doctor_id, date, time)
        );
        CREATE UNIQUE INDEX IF NOT EXISTS idx_doctors_name
            ON doctors(name);
        CREATE UNIQUE INDEX IF NOT EXISTS idx_slots_doctor_date_time
            ON slots(doctor_id, date, time);
        CREATE TABLE IF NOT EXISTS appointments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT NOT NULL,
            phone TEXT NOT NULL,
            slot_id INTEGER NOT NULL,
            status TEXT DEFAULT 'confirmed',
            FOREIGN KEY (slot_id) REFERENCES slots(id)
        );
        CREATE TABLE IF NOT EXISTS callback_requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            requested_item TEXT NOT NULL,
            item_type TEXT NOT NULL,
            phone TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            status TEXT DEFAULT 'pending'
        );
        """)
        conn.commit()
    finally:
        conn.close()

def purge_unlisted_doctors():
    """Remove doctors/departments outside the four supported departments."""
    conn = get_conn()
    try:
        keep_names = [d[0] for d in SEED_DOCTORS]
        placeholders = ",".join("?" for _ in keep_names)
        stale = conn.execute(
            f"SELECT id FROM doctors WHERE name NOT IN ({placeholders})",
            keep_names
        ).fetchall()
        for row in stale:
            doctor_id = row["id"]
            conn.execute(
                "DELETE FROM appointments WHERE slot_id IN (SELECT id FROM slots WHERE doctor_id = ?)",
                (doctor_id,)
            )
            conn.execute("DELETE FROM slots WHERE doctor_id = ?", (doctor_id,))
            conn.execute("DELETE FROM doctors WHERE id = ?", (doctor_id,))
        conn.commit()
    finally:
        conn.close()

def seed_data():
    purge_unlisted_doctors()
    conn = get_conn()
    try:
        for name, specialty, fee in SEED_DOCTORS:
            conn.execute(
                "INSERT OR IGNORE INTO doctors (name, specialty, fee) VALUES (?, ?, ?)",
                (name, specialty, fee)
            )
            conn.execute(
                "UPDATE doctors SET specialty = ?, fee = ? WHERE name = ?",
                (specialty, fee, name)
            )
        doctors = conn.execute("SELECT id FROM doctors").fetchall()
        for doctor in doctors:
            for offset in range(8):
                day = date.today() + timedelta(days=offset)
                if day.weekday() == 6:
                    continue
                for time_value in TIMES:
                    conn.execute(
                        """INSERT OR IGNORE INTO slots (doctor_id, date, time, is_booked)
                           VALUES (?, ?, ?, 0)""",
                        (doctor["id"], day.isoformat(), time_value)
                    )
        conn.commit()
    finally:
        conn.close()

def get_departments():
    conn = get_conn()
    try:
        rows = conn.execute(
            "SELECT DISTINCT specialty FROM doctors ORDER BY specialty"
        ).fetchall()
        return [row["specialty"] for row in rows]
    finally:
        conn.close()

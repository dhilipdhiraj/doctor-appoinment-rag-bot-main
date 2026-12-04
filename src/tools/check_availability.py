from datetime import datetime

from src.db import get_conn


def check_availability(specialty: str, date: str) -> list[dict]:
    """Return FREE, future slots for a specialty on a date (YYYY-MM-DD).

    Booked slots are never returned, and on today's date the times that
    have already passed are hidden too.
    """

    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    current_time = now.strftime("%H:%M")

    conn = get_conn()

    try:
        rows = conn.execute(
            """
            SELECT s.id AS slot_id, d.name AS doctor, d.specialty, d.fee,
                   s.date, s.time
            FROM slots s
            JOIN doctors d ON d.id = s.doctor_id
            WHERE LOWER(d.specialty) LIKE LOWER(?)
              AND s.date = ?
              AND s.is_booked = 0
              AND (s.date > ? OR s.time > ?)
            ORDER BY d.name, s.time
            """,
            (f"%{specialty}%", date, today, current_time),
        ).fetchall()

        return [dict(r) for r in rows]

    finally:
        conn.close()
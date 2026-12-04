from src.db import get_conn


def cancel_appointment(appointment_id: int, phone: str) -> dict:
    """Cancel an appointment after verifying the phone number."""
    conn = get_conn()
    try:
        appt = conn.execute(
            "SELECT * FROM appointments WHERE id = ? AND phone = ?",
            (appointment_id, phone),
        ).fetchone()

        if appt is None:
            return {"success": False, "message": "No appointment found with that ID and phone number."}
        if appt["status"] != "confirmed":
            return {"success": False, "message": "This appointment is no longer active and cannot be cancelled."}

        conn.execute("UPDATE appointments SET status = 'cancelled' WHERE id = ?", (appointment_id,))
        conn.execute("UPDATE slots SET is_booked = 0 WHERE id = ?", (appt["slot_id"],))
        conn.commit()
        return {"success": True, "message": "Appointment cancelled."}
    finally:
        conn.close()
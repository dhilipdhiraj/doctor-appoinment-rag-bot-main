from src.db import get_conn

def reschedule_appointment(appointment_id: int, phone: str, new_slot_id: int) -> dict:
    """Atomically move a confirmed appointment to a new available slot."""
    conn = get_conn()
    try:
        conn.execute("BEGIN IMMEDIATE")
        appointment = conn.execute(
            """SELECT a.id, a.patient_name, a.phone, a.slot_id, s.doctor_id
               FROM appointments a
               JOIN slots s ON s.id = a.slot_id
               WHERE a.id = ? AND a.phone = ? AND a.status = 'confirmed'""",
            (appointment_id, phone)
        ).fetchone()
        if appointment is None:
            conn.rollback()
            return {"success": False, "message": "No active appointment found with that ID and phone number."}

        slot = conn.execute(
            """SELECT s.id, s.doctor_id, s.date, s.time, s.is_booked,
                      d.name AS doctor, d.specialty, d.fee
               FROM slots s JOIN doctors d ON d.id = s.doctor_id
               WHERE s.id = ?""",
            (new_slot_id,)
        ).fetchone()
        if slot is None or slot["is_booked"]:
            conn.rollback()
            return {"success": False, "message": "The new slot is not available."}
        if int(new_slot_id) == int(appointment["slot_id"]):
            conn.rollback()
            return {"success": False, "message": "This is already your current appointment slot."}
        if int(slot["doctor_id"]) != int(appointment["doctor_id"]):
            conn.rollback()
            return {"success": False, "message": "Rescheduling is available only with the same doctor. Please choose one of that doctor's open slots."}

        updated = conn.execute(
            "UPDATE slots SET is_booked = 1 WHERE id = ? AND is_booked = 0",
            (new_slot_id,)
        )
        if updated.rowcount != 1:
            conn.rollback()
            return {"success": False, "message": "The new slot was just booked. Please choose another slot."}

        conn.execute(
            "UPDATE appointments SET status = 'rescheduled' WHERE id = ?",
            (appointment_id,)
        )
        conn.execute(
            "UPDATE slots SET is_booked = 0 WHERE id = ?",
            (appointment["slot_id"],)
        )
        cursor = conn.execute(
            """INSERT INTO appointments (patient_name, phone, slot_id, status)
               VALUES (?, ?, ?, 'confirmed')""",
            (appointment["patient_name"], phone, new_slot_id)
        )
        conn.commit()
        return {
            "success": True,
            "appointment_id": cursor.lastrowid,
            "doctor": slot["doctor"],
            "department": slot["specialty"],
            "date": slot["date"],
            "time": slot["time"],
            "fee": slot["fee"],
            "message": "Appointment rescheduled."
        }
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

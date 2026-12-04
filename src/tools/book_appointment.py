from src.db import get_conn

def book_appointment(patient_name: str, phone: str, slot_id: int) -> dict:
    """Atomically reserve an available slot and return the database appointment ID."""
    if not patient_name or len(patient_name.strip()) < 2:
        return {"success": False, "message": "Please provide the patient's full name."}
    if not phone or not phone.isdigit() or len(phone) != 10:
        return {"success": False, "message": "A valid 10-digit mobile number is required."}

    conn = get_conn()
    try:
        conn.execute("BEGIN IMMEDIATE")
        slot = conn.execute(
            """
            SELECT s.id, s.date, s.time, s.is_booked, d.name AS doctor,
                   d.specialty, d.fee
            FROM slots s JOIN doctors d ON d.id = s.doctor_id
            WHERE s.id = ?
            """, (slot_id,)
        ).fetchone()
        if slot is None:
            conn.rollback()
            return {"success": False, "message": "The selected slot does not exist. Please check availability again."}
        if slot["is_booked"]:
            conn.rollback()
            return {"success": False, "message": "That slot has just been booked. Please check availability again."}

        updated = conn.execute(
            "UPDATE slots SET is_booked = 1 WHERE id = ? AND is_booked = 0",
            (slot_id,)
        )
        if updated.rowcount != 1:
            conn.rollback()
            return {"success": False, "message": "That slot is no longer available. Please check availability again."}

        cur = conn.execute(
            "INSERT INTO appointments (patient_name, phone, slot_id, status) VALUES (?, ?, ?, 'confirmed')",
            (patient_name.strip(), phone, slot_id)
        )
        appointment_id = cur.lastrowid
        conn.commit()
        return {
            "success": True,
            "appointment_id": appointment_id,
            "slot_id": slot["id"],
            "doctor": slot["doctor"],
            "department": slot["specialty"],
            "date": slot["date"],
            "time": slot["time"],
            "fee": slot["fee"],
            "message": "Appointment confirmed."
        }
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

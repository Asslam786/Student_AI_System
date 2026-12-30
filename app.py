import smtplib
from email.message import EmailMessage
from functools import wraps

import joblib
import mysql.connector
import numpy as np
import pandas as pd
from flask import (
    Flask,
    flash,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

app = Flask(__name__)
app.secret_key = "student_ai_secret_key_change_me"

# Load the trained AI model
ai_model = joblib.load("student_model.pkl")

# Gmail alert settings (leave blank if you don't want emails yet)
SENDER_EMAIL = ""       # e.g. "yourmail@gmail.com"
SENDER_APP_PASS = ""    # 16-character Gmail App Password


def get_db():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="",
        database="student_ai_db",
    )


def get_settings():
    db = get_db()
    cur = db.cursor(dictionary=True)
    cur.execute("SELECT * FROM settings ORDER BY id LIMIT 1")
    row = cur.fetchone()
    cur.close()
    db.close()

    if session.get("institution_name") and session.get("institution_type"):
        return {
            "institution_name": session["institution_name"],
            "institution_type": session["institution_type"],
        }
    return row or {"institution_name": "My Institution", "institution_type": "College"}


def login_required(roles=None):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if "user_id" not in session:
                return redirect(url_for("login"))
            if roles and session.get("role") not in roles:
                flash("You do not have access to that page.", "warning")
                return redirect(url_for("dashboard"))
            return fn(*args, **kwargs)
        return wrapper
    return decorator


def send_low_alert(student_email, parent_email, staff_email, student_name, subject, predicted_pct):
    if not SENDER_EMAIL or not SENDER_APP_PASS:
        return False

    recipients = [e for e in [student_email, parent_email, staff_email] if e]
    if not recipients:
        return False

    msg = EmailMessage()
    msg["Subject"] = f"Low Performance Alert: {student_name} ({subject})"
    msg["From"] = SENDER_EMAIL
    msg["To"] = ", ".join(recipients)
    msg.set_content(
        f"Hello,\n\n"
        f"Our AI Student Performance system has flagged {student_name} as Low / At-Risk "
        f"in {subject} with a predicted semester score of {predicted_pct}%.\n\n"
        f"We recommend scheduling remedial coaching and extra support soon.\n"
    )

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(SENDER_EMAIL, SENDER_APP_PASS)
            smtp.send_message(msg)
        return True
    except Exception as e:
        print("Email alert skipped:", e)
        return False


def predict_mark(attendance, assignment, internal, internal_ab, model_exam, model_ab, prev_sem):
    """Handles normal marks, optional previous sem %, and AB (absent) cases."""
    att = float(attendance or 0)
    asg = float(assignment or 0)
    prev = float(prev_sem) if prev_sem not in (None, "") else None

    if internal_ab and model_ab:
        return None, "Pending", "Re-test Required (Internal & Model Absent)"

    if internal_ab:
        est_internal = (float(model_exam) / 75.0) * 15.0
        est_prev = prev if prev is not None else (float(model_exam) / 75.0) * 100.0
        features = np.array([[att, asg, est_internal, float(model_exam), est_prev]])
        pred = round(float(ai_model.predict(features)[0]), 2)
        note = "Estimated without Internal (AB)"
    elif model_ab:
        base_pct = ((att + asg + float(internal)) / 25.0) * 100.0
        est_model = (base_pct / 100.0) * 75.0
        est_prev = prev if prev is not None else base_pct
        features = np.array([[att, asg, float(internal), est_model, est_prev]])
        pred = round(float(ai_model.predict(features)[0]), 2)
        note = "Model Absent - Provisional Prediction"
    else:
        int_m = float(internal)
        mod_m = float(model_exam)
        est_prev = prev if prev is not None else ((att + asg + int_m + mod_m) / 100.0) * 100.0
        features = np.array([[att, asg, int_m, mod_m, est_prev]])
        pred = round(float(ai_model.predict(features)[0]), 2)
        note = "Normal Prediction"

    pred = max(0.0, min(100.0, pred))
    if pred >= 75:
        category = "Best"
    elif pred >= 50:
        category = "Average"
    else:
        category = "Low"

    return pred, category, note


@app.route("/")
def index():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    settings = get_settings()
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        inst_type = request.form.get("institution_type")
        inst_name = request.form.get("institution_name")

        if inst_type and inst_name:
            session["institution_type"] = inst_type
            session["institution_name"] = inst_name
            db_s = get_db()
            cur_s = db_s.cursor()
            cur_s.execute("SELECT COUNT(*) FROM settings")
            if cur_s.fetchone()[0] == 0:
                cur_s.execute(
                    "INSERT INTO settings (institution_name, institution_type) VALUES (%s, %s)",
                    (inst_name, inst_type),
                )
            else:
                cur_s.execute(
                    "UPDATE settings SET institution_name = %s, institution_type = %s ORDER BY id LIMIT 1",
                    (inst_name, inst_type),
                )
            db_s.commit()
            cur_s.close()
            db_s.close()

        db = get_db()
        cur = db.cursor(dictionary=True)
        cur.execute("SELECT * FROM users WHERE username = %s", (username,))
        user = cur.fetchone()
        cur.close()
        db.close()

        if user and check_password_hash(user["password_hash"], password):
            if user["role"] == "student" and not user.get("is_approved", 0):
                return redirect(url_for("pending"))

            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["full_name"] = user["full_name"]
            session["role"] = user["role"]
            session["department"] = user["department"]
            session["class_name"] = user["class_name"]
            return redirect(url_for("dashboard"))

        flash("Invalid username or password.", "danger")

    return render_template("login.html", settings=settings)


@app.route("/register", methods=["GET", "POST"])
def register():
    settings = get_settings()
    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        role = request.form.get("role", "student")
        department = request.form.get("department", "").strip() or None
        class_name = request.form.get("class_name", "").strip() or None

        is_approved = 0 if role == "student" else 1

        db = get_db()
        cur = db.cursor()
        try:
            pw_hash = generate_password_hash(password)
            cur.execute(
                """INSERT INTO users (username, password_hash, full_name, email, role, department, class_name, is_approved)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                (username, pw_hash, full_name, email, role, department, class_name, is_approved),
            )
            user_id = cur.lastrowid

            if role == "student":
                roll_number = request.form.get("roll_number", "").strip() or f"STU{user_id}"
                semester_or_term = request.form.get("semester_or_term", "Sem 1").strip()
                parent_email = request.form.get("parent_email", "").strip() or None
                cur.execute(
                    """INSERT INTO students (user_id, roll_number, department, class_name, semester_or_term, parent_email)
                       VALUES (%s, %s, %s, %s, %s, %s)""",
                    (user_id, roll_number, department or "General", class_name or "A", semester_or_term, parent_email),
                )

            db.commit()
            if role == "student":
                return redirect(url_for("pending"))
            else:
                flash("Account created! You can now log in.", "success")
                return redirect(url_for("login"))
        except mysql.connector.Error as err:
            db.rollback()
            flash(f"Could not register: {err.msg}", "danger")
        finally:
            cur.close()
            db.close()

    return render_template("register.html", settings=settings)


@app.route("/pending")
def pending():
    settings = get_settings()
    return render_template("pending.html", settings=settings)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/dashboard")
@login_required()
def dashboard():
    settings = get_settings()
    role = session["role"]
    db = get_db()
    cur = db.cursor(dictionary=True)

    marks_list = []
    remedial_list = []
    reports_list = []
    students_list = []
    pending_users = []

    if role == "student":
        cur.execute("SELECT * FROM students WHERE user_id = %s", (session["user_id"],))
        student = cur.fetchone()
        if student:
            cur.execute("SELECT * FROM marks WHERE student_id = %s ORDER BY id DESC", (student["id"],))
            marks_list = cur.fetchall()
            cur.execute("SELECT * FROM remedial_logs WHERE student_id = %s ORDER BY id DESC", (student["id"],))
            remedial_list = cur.fetchall()
            cur.execute("SELECT * FROM reports WHERE student_id = %s ORDER BY id DESC", (student["id"],))
            reports_list = cur.fetchall()
        cur.close()
        db.close()
        return render_template(
            "dashboard_student.html",
            settings=settings,
            student=student,
            marks=marks_list,
            remedial=remedial_list,
            reports=reports_list,
        )

    cur.execute(
        "SELECT id, full_name, username, email, department, class_name FROM users WHERE role = 'student' AND is_approved = 0"
    )
    pending_users = cur.fetchall()

    if role == "principal":
        cur.execute("SELECT s.*, u.full_name, u.email FROM students s JOIN users u ON s.user_id = u.id")
        students_list = cur.fetchall()
        cur.execute("""SELECT m.*, u.full_name, s.roll_number, s.department, s.class_name
                       FROM marks m JOIN students s ON m.student_id = s.id
                       JOIN users u ON s.user_id = u.id ORDER BY m.updated_at DESC""")
        marks_list = cur.fetchall()
        cur.execute("""SELECT r.*, u.full_name FROM reports r
                       LEFT JOIN students s ON r.student_id = s.id
                       LEFT JOIN users u ON s.user_id = u.id ORDER BY r.created_at DESC""")
        reports_list = cur.fetchall()
    elif role == "hod":
        dept = session.get("department")
        cur.execute("SELECT s.*, u.full_name, u.email FROM students s JOIN users u ON s.user_id = u.id WHERE s.department = %s", (dept,))
        students_list = cur.fetchall()
        cur.execute("""SELECT m.*, u.full_name, s.roll_number, s.department, s.class_name
                       FROM marks m JOIN students s ON m.student_id = s.id
                       JOIN users u ON s.user_id = u.id WHERE s.department = %s ORDER BY m.updated_at DESC""", (dept,))
        marks_list = cur.fetchall()
        cur.execute("""SELECT r.*, u.full_name FROM reports r
                       LEFT JOIN students s ON r.student_id = s.id
                       LEFT JOIN users u ON s.user_id = u.id WHERE r.department = %s ORDER BY r.created_at DESC""", (dept,))
        reports_list = cur.fetchall()
    else:
        cls = session.get("class_name")
        cur.execute("SELECT s.*, u.full_name, u.email FROM students s JOIN users u ON s.user_id = u.id WHERE s.class_name = %s", (cls,))
        students_list = cur.fetchall()
        cur.execute("""SELECT m.*, u.full_name, s.roll_number, s.department, s.class_name
                       FROM marks m JOIN students s ON m.student_id = s.id
                       JOIN users u ON s.user_id = u.id WHERE s.class_name = %s ORDER BY m.updated_at DESC""", (cls,))
        marks_list = cur.fetchall()
        cur.execute("""SELECT r.*, u.full_name FROM reports r
                       LEFT JOIN students s ON r.student_id = s.id
                       LEFT JOIN users u ON s.user_id = u.id WHERE s.class_name = %s OR r.is_anonymous = 1 ORDER BY r.created_at DESC""", (cls,))
        reports_list = cur.fetchall()

    cur.execute("""SELECT rl.*, u.full_name FROM remedial_logs rl
                   JOIN students s ON rl.student_id = s.id
                   JOIN users u ON s.user_id = u.id ORDER BY rl.id DESC LIMIT 20""")
    remedial_list = cur.fetchall()

    cur.close()
    db.close()

    return render_template(
        "dashboard_staff.html",
        settings=settings,
        students=students_list,
        marks=marks_list,
        remedial=remedial_list,
        reports=reports_list,
        pending_users=pending_users,
    )


@app.route("/approve_user/<int:user_id>", methods=["POST"])
@login_required(roles=["staff", "hod", "principal"])
def approve_user(user_id):
    db = get_db()
    cur = db.cursor()
    cur.execute("UPDATE users SET is_approved = 1 WHERE id = %s", (user_id,))
    db.commit()
    cur.close()
    db.close()
    flash("Student account approved!", "success")
    return redirect(url_for("dashboard"))


@app.route("/reject_user/<int:user_id>", methods=["POST"])
@login_required(roles=["staff", "hod", "principal"])
def reject_user(user_id):
    db = get_db()
    cur = db.cursor()
    cur.execute("DELETE FROM users WHERE id = %s AND role = 'student'", (user_id,))
    db.commit()
    cur.close()
    db.close()
    flash("Fake/unverified account rejected and removed.", "info")
    return redirect(url_for("dashboard"))


@app.route("/update_settings", methods=["POST"])
@login_required(roles=["principal"])
def update_settings():
    inst_name = request.form.get("institution_name", "My Institution").strip()
    inst_type = request.form.get("institution_type", "College")
    db = get_db()
    cur = db.cursor()
    cur.execute("UPDATE settings SET institution_name = %s, institution_type = %s ORDER BY id LIMIT 1", (inst_name, inst_type))
    db.commit()
    cur.close()
    db.close()
    flash(f"Switched mode to {inst_type}.", "success")
    return redirect(url_for("dashboard"))


@app.route("/add_mark", methods=["POST"])
@login_required(roles=["staff", "hod", "principal"])
def add_mark():
    student_id = request.form.get("student_id")
    subject = request.form.get("subject_name", "").strip()
    term = request.form.get("semester_or_term", "Sem 1").strip()
    attendance = request.form.get("attendance_mark", 0)
    assignment = request.form.get("assignment_mark", 0)
    internal_ab = 1 if request.form.get("internal_absent") else 0
    model_ab = 1 if request.form.get("model_absent") else 0
    internal = None if internal_ab else request.form.get("internal_mark")
    model_exam = None if model_ab else request.form.get("model_exam_mark")
    prev_sem = request.form.get("prev_sem_pct", "").strip() or None

    pred, category, note = predict_mark(
        attendance, assignment, internal, internal_ab, model_exam, model_ab, prev_sem
    )
    is_weak = 1 if (pred is not None and pred < 50) else 0

    db = get_db()
    cur = db.cursor(dictionary=True)
    alert_sent = 0

    if category == "Low":
        cur.execute(
            """SELECT u.full_name, u.email AS student_email, s.parent_email
               FROM students s JOIN users u ON s.user_id = u.id WHERE s.id = %s""",
            (student_id,),
        )
        stu = cur.fetchone()
        cur.execute("SELECT email FROM users WHERE id = %s", (session["user_id"],))
        staff_row = cur.fetchone()
        if stu:
            sent = send_low_alert(
                stu["student_email"],
                stu["parent_email"],
                staff_row["email"] if staff_row else None,
                stu["full_name"],
                subject,
                pred,
            )
            alert_sent = 1 if sent else 0

    cur.execute(
        """INSERT INTO marks (
            student_id, subject_name, semester_or_term,
            attendance_mark, assignment_mark, internal_mark, internal_absent,
            model_exam_mark, model_absent, prev_sem_pct,
            predicted_pct, prediction_note, performance_category, is_weak_subject, alert_sent
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
        (
            student_id, subject, term,
            attendance, assignment, internal, internal_ab,
            model_exam, model_ab, prev_sem,
            pred, note, category, is_weak, alert_sent,
        ),
    )
    db.commit()
    cur.close()
    db.close()

    flash(f"Prediction saved for {subject}: {pred if pred is not None else 'Pending'}% ({category})", "success")
    return redirect(url_for("dashboard"))


@app.route("/add_remedial", methods=["POST"])
@login_required(roles=["staff", "hod", "principal"])
def add_remedial():
    student_id = request.form.get("student_id")
    subject = request.form.get("subject_name", "").strip()
    before_pct = float(request.form.get("before_pct", 0))
    after_pct = float(request.form.get("after_pct", 0))
    notes = request.form.get("coaching_notes", "").strip()

    db = get_db()
    cur = db.cursor()
    cur.execute(
        """INSERT INTO remedial_logs (student_id, subject_name, staff_id, before_pct, after_pct, coaching_notes, coaching_date)
           VALUES (%s, %s, %s, %s, %s, %s, CURDATE())""",
        (student_id, subject, session["user_id"], before_pct, after_pct, notes),
    )
    db.commit()
    cur.close()
    db.close()

    flash("Remedial coaching progress updated!", "success")
    return redirect(url_for("dashboard"))


@app.route("/submit_report", methods=["POST"])
@login_required(roles=["student"])
def submit_report():
    is_anon = 1 if request.form.get("is_anonymous") else 0
    subject = request.form.get("subject_name", "").strip()
    req_type = request.form.get("request_type", "Extra Coaching")
    message = request.form.get("message", "").strip()

    db = get_db()
    cur = db.cursor(dictionary=True)
    cur.execute("SELECT id, department FROM students WHERE user_id = %s", (session["user_id"],))
    stu = cur.fetchone()

    student_id = None if is_anon else (stu["id"] if stu else None)
    dept = stu["department"] if stu else session.get("department")

    cur.execute(
        """INSERT INTO reports (student_id, is_anonymous, department, subject_name, request_type, message)
           VALUES (%s, %s, %s, %s, %s, %s)""",
        (student_id, is_anon, dept, subject, req_type, message),
    )
    db.commit()
    cur.close()
    db.close()

    flash("Your report / coaching request has been sent.", "success")
    return redirect(url_for("dashboard"))


@app.route("/update_report/<int:report_id>", methods=["POST"])
@login_required(roles=["staff", "hod", "principal"])
def update_report(report_id):
    status = request.form.get("status", "Viewed by In-charge")
    reply = request.form.get("staff_reply", "").strip()

    db = get_db()
    cur = db.cursor()
    cur.execute(
        "UPDATE reports SET status = %s, staff_reply = %s WHERE id = %s",
        (status, reply, report_id),
    )
    db.commit()
    cur.close()
    db.close()

    flash("Report status updated.", "success")
    return redirect(url_for("dashboard"))


@app.route("/upload_bulk", methods=["POST"])
@login_required(roles=["staff", "hod", "principal"])
def upload_bulk():
    file = request.files.get("data_file")
    if not file or file.filename == "":
        flash("Please select an Excel or CSV file.", "warning")
        return redirect(url_for("dashboard"))

    try:
        if file.filename.endswith(".csv"):
            df = pd.read_csv(file)
        elif file.filename.endswith((".xlsx", ".xls")):
            df = pd.read_excel(file)
        else:
            flash("Only .csv or .xlsx files are supported right now.", "danger")
            return redirect(url_for("dashboard"))

        db = get_db()
        cur = db.cursor(dictionary=True)
        added_count = 0

        for _, row in df.iterrows():
            roll = str(row.get("roll_number", "")).strip()
            if not roll:
                continue

            cur.execute("SELECT id FROM students WHERE roll_number = %s", (roll,))
            stu = cur.fetchone()
            if not stu:
                continue

            subject = str(row.get("subject_name", "General")).strip()
            term = str(row.get("semester_or_term", "Sem 1")).strip()
            att = float(row.get("attendance", 0))
            asg = float(row.get("assignment", 0))

            int_raw = str(row.get("internal", "")).strip().upper()
            mod_raw = str(row.get("model_exam", "")).strip().upper()

            int_ab = 1 if int_raw in ("AB", "", "NAN") else 0
            mod_ab = 1 if mod_raw in ("AB", "", "NAN") else 0
            internal = None if int_ab else float(int_raw)
            model_exam = None if mod_ab else float(mod_raw)

            prev_raw = str(row.get("prev_sem", "")).strip()
            prev_sem = None if prev_raw in ("", "NAN", "nan") else float(prev_raw)

            pred, category, note = predict_mark(att, asg, internal, int_ab, model_exam, mod_ab, prev_sem)
            is_weak = 1 if (pred is not None and pred < 50) else 0

            cur.execute(
                """INSERT INTO marks (
                    student_id, subject_name, semester_or_term,
                    attendance_mark, assignment_mark, internal_mark, internal_absent,
                    model_exam_mark, model_absent, prev_sem_pct,
                    predicted_pct, prediction_note, performance_category, is_weak_subject, alert_sent
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 0)""",
                (stu["id"], subject, term, att, asg, internal, int_ab, model_exam, mod_ab, prev_sem, pred, note, category, is_weak),
            )
            added_count += 1

        db.commit()
        cur.close()
        db.close()
        flash(f"Successfully uploaded {added_count} student mark records!", "success")
    except Exception as e:
        flash(f"Upload failed: {e}", "danger")

    return redirect(url_for("dashboard"))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

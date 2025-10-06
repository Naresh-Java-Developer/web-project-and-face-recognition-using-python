import os
import cv2
import time
import base64
import numpy as np
from flask import Flask, render_template, Response, request, jsonify, session, redirect, url_for, send_from_directory
from src.facial_rec_core import FacialRecognition, append_attendance
from src.utils import VideoStream

app = Flask(__name__)
app.secret_key = os.urandom(24)

# Initialize facial recognition and video stream
facial_rec = FacialRecognition()
video_stream = None # Defer initialization

def get_video_stream():
    global video_stream
    if video_stream is None:
        video_stream = VideoStream()
        video_stream.start()
    return video_stream

# --- Authentication ---
def is_logged_in():
    return "logged_in" in session and session["logged_in"]

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        if username == "admin" and password == "admin":
            session["logged_in"] = True
            return redirect(url_for("admin"))
        else:
            return render_template("login.html", error="Invalid credentials")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.pop("logged_in", None)
    return redirect(url_for("login"))

# --- Core Pages ---
@app.route("/")
def index():
    if is_logged_in():
        return redirect(url_for("admin"))
    return redirect(url_for("login"))

@app.route("/admin")
def admin():
    if not is_logged_in():
        return redirect(url_for("login"))
    return render_template("admin.html")

@app.route("/register")
def register():
    if not is_logged_in():
        return redirect(url_for("login"))
    return render_template("register.html")

@app.route("/recognize")
def recognize():
    if not is_logged_in():
        return redirect(url_for("login"))
    return render_template("recognize.html")

@app.route("/attendance")
def attendance():
    if not is_logged_in():
        return redirect(url_for("login"))
    return render_template("attendance.html")

@app.route("/manage_users")
def manage_users():
    if not is_logged_in():
        return redirect(url_for("login"))
    return render_template("manage_users.html")

# --- API Endpoints ---
def gen_processed_frames():
    stream = get_video_stream()
    time.sleep(2.0)  # Allow camera to warm up

    last_seen = {}
    cooldown_sec = 30

    while True:
        frame = stream.read()
        if frame is None:
            continue

        display_frame = frame.copy()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        try:
            name, dist, box = facial_rec.recognize_best(rgb_frame)

            if name and box:
                (top, right, bottom, left) = box
                liveness_label, _, liveness_text = facial_rec.do_liveness(rgb_frame, box)
                is_match = dist <= 0.5 # Using default threshold

                color = (127, 127, 127) # Default gray for unknown
                if liveness_label == 1: # Spoof
                    color = (0, 0, 255) # Red
                elif is_match:
                    color = (0, 200, 0) # Green

                cv2.rectangle(display_frame, (left, top), (right, bottom), color, 2)
                label = f"{name if is_match else 'Unknown'} | {liveness_text}"
                cv2.putText(display_frame, label, (left, max(0, top - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                if is_match and liveness_label == 0:
                    now = time.time()
                    if now - last_seen.get(name, 0) > cooldown_sec:
                        append_attendance(name)
                        last_seen[name] = now
        except Exception:
            # Ignore errors during recognition to keep stream alive
            pass

        _, buffer = cv2.imencode('.jpg', display_frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(gen_processed_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/api/register", methods=["POST"])
def api_register():
    if not is_logged_in():
        return jsonify({"success": False, "error": "Unauthorized"}), 401

    name = request.form.get("name")
    image_data = request.form.get("image") # base64 encoded

    if not name or not image_data:
        return jsonify({"success": False, "error": "Missing name or image"}), 400

    try:
        # Decode image
        header, encoded = image_data.split(",", 1)
        binary_data = base64.b64decode(encoded)
        nparr = np.frombuffer(binary_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Add user
        facial_rec.add_user(name, frame)
        return jsonify({"success": True, "message": f"User '{name}' registered."})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/attendance")
def api_attendance():
    if not is_logged_in():
        return jsonify({"success": False, "error": "Unauthorized"}), 401

    try:
        import pandas as pd
        from src.facial_rec_core import ATTENDANCE_CSV
        if os.path.exists(ATTENDANCE_CSV):
            df = pd.read_csv(ATTENDANCE_CSV)
            return df.to_json(orient='records')
        return jsonify([])
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/api/users")
def api_users():
    if not is_logged_in():
        return jsonify({"success": False, "error": "Unauthorized"}), 401
    try:
        import pandas as pd
        from src.facial_rec_core import USERS_CSV
        if os.path.exists(USERS_CSV):
            df = pd.read_csv(USERS_CSV)
            # Add a cache-busting query param to image URLs
            df['profile_image'] = df['profile_image'].apply(lambda p: f"{p}?t={time.time()}")
            return df.to_json(orient='records')
        return jsonify([])
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/api/delete_user", methods=["POST"])
def api_delete_user():
    if not is_logged_in():
        return jsonify({"success": False, "error": "Unauthorized"}), 401

    name = request.form.get("name")
    if not name:
        return jsonify({"success": False, "error": "Missing user name"}), 400

    try:
        from src.facial_rec_core import USERS_CSV, ENCODINGS_PATH, PROFILES_DIR, load_encodings, save_encodings
        import pandas as pd

        # 1. Remove from CSV
        if os.path.exists(USERS_CSV):
            df = pd.read_csv(USERS_CSV)
            df = df[df["name"] != name]
            df.to_csv(USERS_CSV, index=False)

        # 2. Remove from encodings
        encodings = load_encodings()
        if name in encodings:
            del encodings[name]
            save_encodings(encodings)
            facial_rec.refresh_encodings()

        # 3. Delete profile image
        profile_image_path = os.path.join(PROFILES_DIR, f"{name}.jpg")
        if os.path.exists(profile_image_path):
            os.remove(profile_image_path)

        return jsonify({"success": True, "message": f"User '{name}' deleted."})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/data/profiles/<filename>')
def serve_profile_image(filename):
    return send_from_directory(os.path.join('data', 'profiles'), filename)

if __name__ == "__main__":
    app.run(debug=True, threaded=True)
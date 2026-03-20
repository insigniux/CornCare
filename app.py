# =========================================================
# SISTEM DETEKSI PENYAKIT DAUN JAGUNG
# =========================================================

import pandas as pd
from flask import send_file
import io
import os
import json
import numpy as np
from datetime import datetime

from flask import (
    Flask, render_template, request,
    redirect, url_for, session, flash
)
from werkzeug.utils import secure_filename
from flask_sqlalchemy import SQLAlchemy

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# =========================================================
# FLASK CONFIG
# =========================================================

app = Flask(__name__)
app.secret_key = "supersecretkey"

app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///deteksi_jagung.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

# =========================================================
# UPLOAD CONFIG
# =========================================================

UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

def allowed_file(filename):
    ext = os.path.splitext(filename)[1].lower()
    return ext in ALLOWED_EXTENSIONS

# =========================================================
# USER JSON LOGIN
# =========================================================

USER_FILE = "users.json"

def load_users():
    if not os.path.exists(USER_FILE):
        return []
    with open(USER_FILE, "r") as f:
        return json.load(f)

def save_users(users):
    with open(USER_FILE, "w") as f:
        json.dump(users, f, indent=4)

# =========================================================
# DATABASE MODEL
# =========================================================

class DetectionHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    image_name = db.Column(db.String(150))
    disease_name = db.Column(db.String(100))
    confidence = db.Column(db.Float)  # disimpan dalam persen (contoh: 99.92)
    user = db.Column(db.String(100))
    detection_time = db.Column(db.DateTime, default=datetime.utcnow)

with app.app_context():
    db.create_all()

# =========================================================
# LOAD MODEL
# =========================================================

MODEL_PATH = "model_final.keras"
model = load_model(MODEL_PATH)

LABEL_MAP_PATH = "label_map.json"

if os.path.exists(LABEL_MAP_PATH):
    with open(LABEL_MAP_PATH, "r") as f:
        idx2label = {int(k): v for k, v in json.load(f).items()}
else:
    idx2label = {}

label_display = {
    "bacterial_leaf_streak": "Bacterial Leaf Streak",
    "common_rust": "Karat Daun (Common Rust)",
    "gray_leaf_spot": "Gray Leaf Spot",
    "healthy": "Daun Sehat",
    "maize_chlorotic_mottle_virus": "Virus MCMV"
}

# =========================================================
# TRAINING STATS
# =========================================================

def load_training_stats():
    stats = {}
    base_dir = os.path.dirname(os.path.abspath(__file__))

    dataset_path = os.path.join(base_dir, "dataset_split_info.json")
    experiment_path = os.path.join(base_dir, "experiment_results.json")

    if os.path.exists(dataset_path):
        with open(dataset_path) as f:
            dataset = json.load(f)

        stats["train"] = dataset["train"]
        stats["val"] = dataset["val"]
        stats["test"] = dataset["test"]
        stats["total_dataset"] = dataset["train"] + dataset["val"] + dataset["test"]
        stats["num_classes"] = len(dataset["classes"])
    else:
        stats.update({
            "train": 0,
            "val": 0,
            "test": 0,
            "total_dataset": 0,
            "num_classes": 0
        })

    if os.path.exists(experiment_path):
        with open(experiment_path) as f:
            experiments = json.load(f)

        best_key = max(experiments, key=lambda k: experiments[k]["accuracy"])
        best = experiments[best_key]

        stats["test_accuracy"] = round(best["accuracy"] * 100, 2)
        stats["avg_f1"] = round(best["avg_f1"], 3)
    else:
        stats["test_accuracy"] = 0
        stats["avg_f1"] = 0

    return stats

# =========================================================
# PREDICT FUNCTION
# =========================================================

def predict_image(path):
    _, H, W, _ = model.input_shape

    img = load_img(path, target_size=(H, W))
    x = img_to_array(img)
    x = preprocess_input(x)
    x = np.expand_dims(x, axis=0)

    probs = model.predict(x, verbose=0)[0]

    idx = int(np.argmax(probs))
    key = idx2label.get(idx, "unknown")

    pred_label = label_display.get(key, key)

    # 🔥 CONFIDENCE BENAR (dikali 100 SEKALI SAJA)
    confidence_percent = float(probs[idx]) * 100

    class_probs = {}
    for i, p in enumerate(probs):
        label = label_display.get(idx2label.get(i, str(i)), str(i))
        class_probs[label] = float(p)

    return pred_label, confidence_percent, class_probs

# =========================================================
# LOGIN DECORATOR
# =========================================================

def login_required(f):
    def wrapper(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    wrapper.__name__ = f.__name__
    return wrapper

# =========================================================
# AUTH ROUTES
# =========================================================

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        users = load_users()

        for user in users:
            if user["username"] == username:
                flash("Username sudah digunakan!")
                return redirect(url_for("register"))

        users.append({"username": username, "password": password})
        save_users(users)

        flash("Register berhasil, silakan login.")
        return redirect(url_for("login"))

    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        users = load_users()

        for user in users:
            if user["username"] == username and user["password"] == password:
                session["user"] = username
                return redirect(url_for("home"))

        flash("Username atau password salah!")

    return render_template("login.html")

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

# =========================================================
# MAIN ROUTES
# =========================================================

@app.route("/")
@login_required
def home():
    return render_template("index.html")   # ✅ tampilkan halaman home

@app.route("/deteksi")
@login_required
def deteksi():
    return render_template("deteksi.html")

@app.route("/predict", methods=["POST"])
@login_required
def predict():
    if "image" not in request.files:
        return redirect(url_for("deteksi"))

    file = request.files["image"]

    if file.filename == "":
        return redirect(url_for("deteksi"))

    if not allowed_file(file.filename):
        flash("Format file tidak didukung")
        return redirect(url_for("deteksi"))

    filename = secure_filename(file.filename)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_{filename}"

    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    pred, confidence, class_probs = predict_image(filepath)

    history = DetectionHistory(
        image_name=filename,
        disease_name=pred,
        confidence=round(confidence, 2),
        user=session.get("user")
    )

    db.session.add(history)
    db.session.commit()

    return render_template(
        "deteksi.html",
        pred_output=pred,
        confidence=round(confidence, 2),
        class_probs=class_probs,
        user_image=url_for("static", filename=f"uploads/{filename}")
    )

@app.route("/dashboard")
@login_required
def dashboard():
    stats = load_training_stats()
    return render_template("dashboard.html", stats=stats)

@app.route("/evaluasi")
@login_required
def evaluasi():
    return render_template("evaluasi.html")

@app.route("/riwayat")
@login_required
def riwayat():
    data = DetectionHistory.query.order_by(
        DetectionHistory.detection_time.desc()
    ).all()
    return render_template("riwayat.html", data=data)

@app.route("/export_excel")
@login_required
def export_excel():

    records = DetectionHistory.query.order_by(
        DetectionHistory.detection_time.desc()
    ).all()

    data = []
    for r in records:
        data.append({
            "Tanggal": r.detection_time.strftime("%Y-%m-%d %H:%M:%S"),
            "Nama Gambar": r.image_name,
            "Hasil Deteksi": r.disease_name,
            "Confidence (%)": round(r.confidence, 2),
            "User": r.user
        })

    df = pd.DataFrame(data)

    output = io.BytesIO()
    df.to_excel(output, index=False)
    output.seek(0)

    return send_file(
        output,
        download_name="riwayat_deteksi.xlsx",
        as_attachment=True
    )

@app.route("/penanganan")
@login_required
def penanganan():
    return render_template("penanganan.html")

# =========================================================

if __name__ == "__main__":
    app.run(debug=True, port=2022)
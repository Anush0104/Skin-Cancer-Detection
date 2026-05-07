from flask import Flask, render_template, request, redirect, url_for, jsonify, session, make_response
from flask_cors import CORS
import torch
from torchvision import models, transforms
from PIL import Image
import os
from pymongo import MongoClient
from datetime import datetime
from io import BytesIO
from xhtml2pdf import pisa
from bson.objectid import ObjectId
from functools import wraps
from flask_mail import Mail, Message

# ✅ Initialize Flask App
app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-only-change-me")
CORS(app)

# ✅ Mail Configuration
app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USERNAME'] = os.environ.get("MAIL_USERNAME", "")
app.config['MAIL_PASSWORD'] = os.environ.get("MAIL_PASSWORD", "")
mail = Mail(app)

# ✅ MongoDB Setup
client = MongoClient(os.environ.get("MONGODB_URI", "mongodb://localhost:27017/"))
db = client["SkinVisionDB"]
users_collection = db["users"]
reports_collection = db["reports"]

# ✅ Uploads Folder
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ✅ Load Model
class_names = ['Basal Cell Carcinoma', 'Melanoma', 'Seborrheic Keratosis', 'Vascular Tumors']
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.efficientnet_b3(weights=None)
model.classifier[1] = torch.nn.Linear(1536, 4)
model.load_state_dict(torch.load("best_effnetb3_cutmix_model.pth", map_location=device))
model.to(device)
model.eval()

# ✅ Image Preprocessing
transform = transforms.Compose([
    transforms.Resize(320),
    transforms.CenterCrop(300),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ✅ Login Required Decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'email' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# ------------------ Routes ------------------ #

@app.route('/')
def homepage():
    return render_template('homepage01.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        data = request.get_json()
        name = data.get("name")
        email = data.get("email")
        password = data.get("password")
        dob = data.get("dob")
        visit_day = data.get("visit_day")
        location = data.get("location")

        if users_collection.find_one({"email": email}):
            return jsonify({"success": False, "message": "Email already registered!"})

        users_collection.insert_one({
            "name": name,
            "email": email,
            "password": password,
            "dob": dob,
            "visit_day": visit_day,
            "location": location
        })

        return jsonify({"success": True})
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        data = request.get_json()
        email = data.get('email')
        password = data.get('password')

        user = users_collection.find_one({"email": email, "password": password})
        if user:
            session['email'] = email
            return jsonify({"success": True, "redirect": "/upload"})
        else:
            return jsonify({"success": False, "message": "Invalid credentials."})
    return render_template('login.html')

@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload():
    if request.method == 'POST':
        file = request.files.get('image')
        if file and file.filename != '':
            try:
                img_path = os.path.join(UPLOAD_FOLDER, file.filename)
                file.save(img_path)

                img = Image.open(img_path).convert('RGB')
                img_tensor = transform(img).unsqueeze(0).to(device)

                with torch.no_grad():
                    output = model(img_tensor)
                    probs = torch.nn.functional.softmax(output, dim=1)
                    conf, pred = torch.max(probs, 1)
                    predicted_class = class_names[pred.item()]
                    prediction = f"{predicted_class} ({conf.item() * 100:.2f}% confidence)"

                email = session.get("email")
                user = users_collection.find_one({"email": email})
                if not user:
                    return render_template('upload.html', result="User not found in database.")

                doctor = get_doctor(predicted_class)
                medication = get_medication(predicted_class)
                precautions = get_precautions(predicted_class)

                report_data = {
                    "email": email,
                    "name": user.get("name"),
                    "age": user.get("age", "Not provided"),
                    "dob": user.get("dob"),
                    "day": user.get("visit_day"),
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "cancer_type": predicted_class,
                    "confidence": f"{conf.item() * 100:.2f}%",
                    "doctor": doctor,
                    "medication": medication,
                    "precautions": precautions,
                    "filename": file.filename
                }
                reports_collection.insert_one(report_data)

                result_message = f"{prediction}<br><br><b>Doctor:</b> {doctor}<br><b>Medication:</b> {medication}<br><b>Precautions:</b> {precautions}"
                return render_template('upload.html', result=result_message)

            except Exception as e:
                return render_template('upload.html', result=f"Error: {str(e)}")

        return render_template('upload.html', result="No file selected.")
    return render_template('upload.html')

@app.route('/report')
@login_required
def report():
    email = session.get("email")
    reports = list(reports_collection.find({"email": email}))
    return render_template('report.html', reports=reports)

@app.route('/download-report/<report_id>')
@login_required
def download_report(report_id):
    report = reports_collection.find_one({"_id": ObjectId(report_id)})
    if not report:
        return "Report not found", 404

    html = render_template("report_pdf.html", report=report)
    result = BytesIO()
    pisa_status = pisa.CreatePDF(html, dest=result)

    if pisa_status.err:
        return "PDF generation error", 500

    response = make_response(result.getvalue())
    response.headers['Content-Type'] = 'application/pdf'
    response.headers['Content-Disposition'] = 'attachment; filename=SkinVision_Report.pdf'
    return response

@app.route('/doctor')
def doctor(): return render_template('doctor.html')

@app.route('/services')
def services(): return render_template('services.html')

@app.route('/feedback')
def feedback(): return render_template('feedback.html')

@app.route('/subscribe')
def subscribe(): return render_template('subscribe.html')

@app.route('/checker')
def checker(): return render_template('checker.html')

@app.route('/trails')
def trails(): return render_template('trials.html')

@app.route('/support')
def support(): return render_template('support.html')

@app.route('/risk')
def risk(): return render_template('risk.html')

@app.route('/sun-treatment')
def sun_treatment(): return render_template('sun_treatment.html')

@app.route('/treatment')
def treatment(): return render_template('treatment.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/get-appointment', methods=['GET', 'POST'])
def get_appointment():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        age = int(request.form['age'])
        cancer_type = request.form['cancer_type']

        doctor = {
            'melanoma': 'Dr. Harit Chaturvedi',
            'basal cell carcinoma': 'Dr. Surender Kumar Dabas',
        }.get(cancer_type.lower(), 'Dr. Priya Tiwari')

        registered = users_collection.find_one({'email': email})
        if registered:
            msg = Message('Appointment Confirmed',
                          sender='your_email@gmail.com',
                          recipients=[email])
            msg.body = f"Hello {name},\n\nYour appointment has been confirmed with {doctor} for {cancer_type}."
            try:
                mail.send(msg)
            except Exception as e:
                print("Email error:", e)

        return render_template('appointment_result.html', name=name, age=age, cancer_type=cancer_type, doctor=doctor)

    return render_template('get_appointment.html')

@app.route('/appointment', methods=['GET', 'POST'])
@login_required
def appointment():
    if request.method == 'POST':
        name = request.form.get("name")
        email = request.form.get("email")
        date = request.form.get("date")
        time = request.form.get("time")
        reason = request.form.get("reason")
        return render_template("appointment.html", success=True)
    return render_template("appointment.html")

# ✅ Helpers

def get_doctor(cancer_type):
    return {
        "Basal Cell Carcinoma": "Dr. Sharma (Dermatologist)",
        "Melanoma": "Dr. Verma (Oncologist)",
        "Seborrheic Keratosis": "Dr. Iyer (Skin Specialist)",
        "Vascular Tumors": "Dr. Raghav (Vascular Surgeon)"
    }.get(cancer_type, "General Physician")

def get_medication(cancer_type):
    return {
        "Basal Cell Carcinoma": "Topical creams or minor surgery",
        "Melanoma": "Immunotherapy or surgery",
        "Seborrheic Keratosis": "Cryotherapy or laser therapy",
        "Vascular Tumors": "Beta-blockers or surgical removal"
    }.get(cancer_type, "Consult doctor")

def get_precautions(cancer_type):
    return {
        "Basal Cell Carcinoma": "Avoid sunlight, use SPF 50+",
        "Melanoma": "Regular skin checks, avoid tanning",
        "Seborrheic Keratosis": "Keep skin clean and moisturized",
        "Vascular Tumors": "Avoid injury, monitor growth"
    }.get(cancer_type, "Follow healthy lifestyle")

if __name__ == '__main__':
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "5000")),
        debug=os.environ.get("FLASK_DEBUG", "0") == "1",
    )
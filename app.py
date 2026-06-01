from flask import Flask, render_template, Response, request, jsonify
import numpy as np
import cv2
from cvzone.HandTrackingModule import HandDetector
import google.generativeai as genai
from PIL import Image
import base64
import io
from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt
from flask import session, redirect, url_for, flash
import os

app = Flask(__name__)
app.secret_key = "215465255652"
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
db = SQLAlchemy(app)
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), nullable=False, unique=True)
    password = db.Column(db.String(150), nullable=False)

bcrypt = Bcrypt(app)

# Configure Google Gemini API
genai.configure(api_key="AIzaSyBBlxXSAKDg92JfaRBkBHKNJ-oWF56S4as")
model = genai.GenerativeModel('gemini-1.5-flash')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        hashed_pw = bcrypt.generate_password_hash(password).decode('utf-8')
        existing_user = User.query.filter_by(username=username).first()
        if existing_user:
            flash("Username already exists", "danger")
            return redirect('/register')
        new_user = User(username=username, password=hashed_pw)
        db.session.add(new_user)
        db.session.commit()
        flash("Registration successful. Please login.", "success")
        return redirect('/')
    return render_template('register.html')

@app.route('/', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = User.query.filter_by(username=username).first()
        if user and bcrypt.check_password_hash(user.password, password):
            session['user_id'] = user.id
            return redirect('/work')
        flash("Invalid credentials", "danger")
        return redirect('/login')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('user_id', None)
    flash("Logged out successfully", "info")
    return redirect('/login')

# Initialize OpenCV and HandDetector
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)
detector = HandDetector(staticMode=False, maxHands=1, modelComplexity=1, detectionCon=0.7, minTrackCon=0.5)
canvas = None
previousPosition = None

@app.route('/work')
def index():
    if 'user_id' not in session:
        return redirect('/login')
    return render_template('index.html')


def getHandInfo(img):
    hands, img = detector.findHands(img, draw=False, flipType=True)
    if hands:
        hand1 = hands[0]  # Get first detected hand
        lmList = hand1["lmList"]  # Landmark list
        fingers = detector.fingersUp(hand1)
        return fingers, lmList
    return None


def draw(info, previousPosition, canvas):
    fingers, lmlist = info
    currentPosition = None

    if fingers == [0, 1, 0, 0, 0]:  # Drawing mode (index finger)
        currentPosition = lmlist[8][0:2]
        if previousPosition is None:
            previousPosition = currentPosition
        cv2.line(canvas, tuple(previousPosition), tuple(currentPosition), (255, 0, 255), 10)
        previousPosition = currentPosition

    elif fingers == [0, 1, 1, 1, 0]:  # Erase mode (index + middle + ring finger)
        currentPosition = lmlist[8][0:2]
        cv2.circle(canvas, tuple(currentPosition), 30, (0, 0, 0), -1)  # Erase by drawing black circle

    elif fingers == [1, 1, 1, 1, 1]:  # Reset canvas
        if canvas is not None:
            canvas.fill(0)
        previousPosition = None

    else:
        previousPosition = None  # Reset position when no drawing or erasing

    return previousPosition, canvas

history = []  # To store equation and result history

# Add this route below other routes
@app.route('/history')
def get_history():
    return render_template('history.html', history=history)


def sendToGemini(model, canvas, fingers):
    if canvas is None:
        return "Error: No drawing detected"

    if fingers == [1, 1, 1, 1, 0]:  # Send to Gemini
        pil_image = Image.fromarray(canvas)
        response = model.generate_content(["Solve this math problem", pil_image])
        result = response.text.strip()
        history.append({
            "prompt": "Solve this math problem",
            "result": result
        })
        return result
    return ""

def generate_frames():
    global canvas, previousPosition
    while True:
        success, img = cap.read()
        img = cv2.flip(img, 1)
        if canvas is None:
            canvas = np.zeros_like(img)
        info = getHandInfo(img)
        if info:
            fingers, lmlist = info
            previousPosition, canvas = draw(info, previousPosition, canvas)
        combinedImage = cv2.addWeighted(img, 0.7, canvas, 0.3, 0)
        _, buffer = cv2.imencode('.jpg', combinedImage)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/solve', methods=['POST'])
def solve():
    global canvas
    fingers = request.json.get('fingers')
    output = sendToGemini(model, canvas, fingers)
    return jsonify({'result': output})

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)

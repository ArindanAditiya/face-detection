import cv2
from flask import Flask, Response

app = Flask(__name__)

camera = cv2.VideoCapture(0)

def generate_frames():
    while True:
        success, frame = camera.read()

        if not success:
            break

        # Ubah frame menjadi JPEG
        success, buffer = cv2.imencode(".jpg", frame)

        if not success:
            continue

        frame = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame +
            b"\r\n"
        )

@app.route("/")
def index():
    return """
    <h1>Webcam Orange Pi</h1>
    <img src="/video" width="640">
    """

@app.route("/video")
def video():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

app.run(host="0.0.0.0", port=5000)

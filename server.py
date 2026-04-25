from flask import Flask, render_template
from flask_socketio import SocketIO, emit
import webbrowser
from threading import Timer
import cv2
import base64
from gesture_controller import GestureController

app = Flask(__name__, static_folder='frontend', static_url_path='', template_folder='frontend')
socketio = SocketIO(app)
controller = GestureController()

@app.route('/')
def index():
    return render_template('index.html')

@socketio.on('connect')
def test_connect():
    print('Client connected')
    socketio.start_background_task(target=process_frames)

def process_frames():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        annotated_frame, status = controller.process(frame)

        action = status.get("action")
        if action:
            socketio.emit('gesture', {'action': action})

        _, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_data = base64.b64encode(buffer).decode('utf-8')
        socketio.emit('frame', {'image': frame_data})
        socketio.sleep(0.03)

@socketio.on('disconnect')
def test_disconnect():
    print('Client disconnected')

def open_browser():
      webbrowser.open_new('http://127.0.0.1:5000/')

if __name__ == '__main__':
    Timer(1, open_browser).start()
    socketio.run(app, debug=True, use_reloader=False)

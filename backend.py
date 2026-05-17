import os
import glob
import json
import threading
import serial
import serial.tools.list_ports
import librosa
import numpy as np
from flask import Flask, render_template, send_from_directory, jsonify
from flask_socketio import SocketIO

app = Flask(__name__, static_folder='static', template_folder='static')
socketio = SocketIO(app, cors_allowed_origins="*")

SOUNDS_DIR = "sounds"
CATEGORIES = ["layer1_ambient", "layer2_nature", "layer3_melodic"]

audio_db = {}

def analyze_audio(filepath):
    """Deep and advanced categorization using librosa"""
    try:
        # Load a short snippet for fast analysis (first 10 seconds)
        y, sr = librosa.load(filepath, duration=10.0, mono=True)
        
        # Duration
        duration = librosa.get_duration(path=filepath)
        
        # Tempo (BPM)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        tempo = float(tempo[0]) if isinstance(tempo, np.ndarray) else float(tempo)
        
        # Spectral Centroid (Brightness/timbre)
        cent = librosa.feature.spectral_centroid(y=y, sr=sr)
        mean_cent = float(np.mean(cent))
        
        # RMS Energy (Loudness)
        rms = librosa.feature.rms(y=y)
        mean_rms = float(np.mean(rms))
        
        # Zero Crossing Rate (Noisiness)
        zcr = librosa.feature.zero_crossing_rate(y)
        mean_zcr = float(np.mean(zcr))
        
        # Categorize characteristics
        intensity = "High" if mean_rms > 0.1 else "Low"
        tone = "Bright" if mean_cent > 2000 else "Dark"
        texture = "Noisy" if mean_zcr > 0.05 else "Smooth"
        
        return {
            "duration": round(duration, 2),
            "tempo": round(tempo, 2),
            "brightness": round(mean_cent, 2),
            "energy": round(mean_rms, 4),
            "zcr": round(mean_zcr, 4),
            "tags": [intensity, tone, texture]
        }
    except Exception as e:
        print(f"Error analyzing {filepath}: {e}")
        return None

def build_audio_db():
    global audio_db
    print("Building audio database and running deep analysis...")
    for cat in CATEGORIES:
        cat_path = os.path.join(SOUNDS_DIR, cat)
        if not os.path.exists(cat_path):
            os.makedirs(cat_path)
            
        audio_db[cat] = []
        files = glob.glob(os.path.join(cat_path, "*.[mMwWoO]*")) # mp3, wav, ogg
        for f in files:
            filename = os.path.basename(f)
            print(f"Analyzing {filename}...")
            features = analyze_audio(f)
            if features:
                audio_db[cat].append({
                    "filename": filename,
                    "path": f"/sounds/{cat}/{filename}",
                    "features": features
                })
    print("Audio analysis complete.")
    with open('audio_db_log.json', 'w') as f:
        json.dump(audio_db, f, indent=4)

def serial_read_thread():
    import time
    while True:
        # Try to find ESP32 port automatically
        ports = serial.tools.list_ports.comports()
        esp_port = None
        for p in ports:
            if "USB" in p.description or "UART" in p.description or "Serial" in p.description:
                esp_port = p.device
                break
                
        if not esp_port:
            print("No serial port found. Retrying in 3 seconds...")
            socketio.emit('connection_status', {'status': 'ESP Not Found', 'color': 'danger'})
            time.sleep(3)
            continue

        print(f"Connecting to serial port: {esp_port}")
        socketio.emit('connection_status', {'status': 'ESP Connected', 'color': 'success'})
        try:
            ser = serial.Serial(esp_port, 115200, timeout=1)
            while True:
                line = ser.readline().decode('utf-8').strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        data = json.loads(line)
                        socketio.emit('sensor_data', data)
                        socketio.emit('connection_status', {'status': 'HR Sensor is sending data', 'color': 'primary'})
                        with open('sensor_log.jsonl', 'a') as log_f:
                            log_f.write(line + '\n')
                    except json.JSONDecodeError:
                        pass
        except Exception as e:
            print(f"Serial Error: {e}")
            socketio.emit('connection_status', {'status': 'ESP Connection Lost', 'color': 'danger'})
            time.sleep(3)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/sounds')
def api_sounds():
    return jsonify(audio_db)

@app.route('/sounds/<category>/<filename>')
def serve_sound(category, filename):
    return send_from_directory(os.path.join(SOUNDS_DIR, category), filename)

if __name__ == '__main__':
    build_audio_db()
    threading.Thread(target=serial_read_thread, daemon=True).start()
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)

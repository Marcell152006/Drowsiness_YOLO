import time
import threading
import sqlite3
import os
import sys
import glob
import csv
import io
from datetime import datetime
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
from tflite_runtime.interpreter import Interpreter
from gpiozero import Button, Buzzer, LED
from flask import Flask, Response, jsonify, render_template_string, send_file, request

# MQTT communication to the ESP32 hazard controller.
try:
    import paho.mqtt.client as mqtt
except ImportError:
    mqtt = None



# ============================================================
# WEB DASHBOARD
# ============================================================

app = Flask(__name__)

# ============================================================
# LOCAL SQLITE DATABASE
# ============================================================

DB_PATH = "/home/pi/drowsiness/drowsiness.db"
db_lock = threading.Lock()
current_db_session_id = None
last_db_metrics_save = 0.0

def db_now():
    return datetime.now().astimezone().isoformat(timespec="seconds")

def db_connect():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn

def init_database():
    with db_lock:
        conn = db_connect()
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    start_time TEXT NOT NULL,
                    start_epoch REAL NOT NULL,
                    end_time TEXT,
                    duration REAL DEFAULT 0,
                    status TEXT NOT NULL,
                    drowsy_count INTEGER DEFAULT 0,
                    warning_count INTEGER DEFAULT 0,
                    closure_count INTEGER DEFAULT 0,
                    avg_perclos REAL DEFAULT 0,
                    peak_perclos REAL DEFAULT 0
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    event_time TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    reason TEXT,
                    FOREIGN KEY(session_id) REFERENCES sessions(id)
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id)")
            conn.commit()
        finally:
            conn.close()

def recover_interrupted_sessions():
    now_epoch = time.time()
    now_text = db_now()
    with db_lock:
        conn = db_connect()
        try:
            rows = conn.execute("SELECT id, start_epoch FROM sessions WHERE status = 'RUNNING'").fetchall()
            for row in rows:
                duration = max(0.0, now_epoch - float(row["start_epoch"]))
                conn.execute(
                    "UPDATE sessions SET end_time=?, duration=?, status='INTERRUPTED' WHERE id=?",
                    (now_text, duration, row["id"])
                )
            conn.commit()
            if rows:
                print(f"Recovered {len(rows)} interrupted session(s) from previous shutdown.")
        finally:
            conn.close()

def db_create_session():
    global current_db_session_id, last_db_metrics_save
    now_epoch = time.time()
    with db_lock:
        conn = db_connect()
        try:
            cur = conn.execute(
                "INSERT INTO sessions(start_time,start_epoch,status) VALUES(?,?,?)",
                (db_now(), now_epoch, "RUNNING")
            )
            conn.commit()
            current_db_session_id = cur.lastrowid
            last_db_metrics_save = now_epoch
        finally:
            conn.close()

def db_add_event(event_type, reason):
    if current_db_session_id is None:
        return
    with db_lock:
        conn = db_connect()
        try:
            conn.execute(
                "INSERT INTO events(session_id,event_time,event_type,reason) VALUES(?,?,?,?)",
                (current_db_session_id, db_now(), event_type, reason)
            )
            conn.commit()
        finally:
            conn.close()

def db_update_session_metrics(force=False):
    global last_db_metrics_save
    if current_db_session_id is None or session_start_time is None:
        return
    now = time.time()
    if not force and now - last_db_metrics_save < 1.0:
        return
    avg = session_perclos_sum / session_perclos_samples if session_perclos_samples else 0.0
    with db_lock:
        conn = db_connect()
        try:
            conn.execute(
                """UPDATE sessions SET duration=?, drowsy_count=?, warning_count=?,
                   closure_count=?, avg_perclos=?, peak_perclos=? WHERE id=?""",
                (now - session_start_time, session_drowsy_count, session_warning_count,
                 session_closure_count, avg, session_peak_perclos, current_db_session_id)
            )
            conn.commit()
            last_db_metrics_save = now
        finally:
            conn.close()

def db_finalize_session(status="COMPLETED"):
    global current_db_session_id
    if current_db_session_id is None or session_start_time is None:
        return
    now = time.time()
    avg = session_perclos_sum / session_perclos_samples if session_perclos_samples else 0.0
    sid = current_db_session_id
    with db_lock:
        conn = db_connect()
        try:
            conn.execute(
                """UPDATE sessions SET end_time=?, duration=?, status=?, drowsy_count=?,
                   warning_count=?, closure_count=?, avg_perclos=?, peak_perclos=? WHERE id=?""",
                (db_now(), max(0.0, now - session_start_time), status,
                 session_drowsy_count, session_warning_count, session_closure_count,
                 avg, session_peak_perclos, sid)
            )
            conn.commit()
        finally:
            conn.close()
    current_db_session_id = None

def get_history(limit=50):
    limit = max(1, min(int(limit), 200))
    with db_lock:
        conn = db_connect()
        try:
            sessions = [dict(r) for r in conn.execute(
                "SELECT * FROM sessions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()]
            for session in sessions:
                session["events"] = [dict(r) for r in conn.execute(
                    "SELECT event_time,event_type,reason FROM events WHERE session_id=? ORDER BY id DESC",
                    (session["id"],)
                ).fetchall()]
            return sessions
        finally:
            conn.close()

def export_csv(kind="sessions"):
    output = io.StringIO()
    writer = csv.writer(output)
    with db_lock:
        conn = db_connect()
        try:
            if kind == "events":
                writer.writerow(["event_id","session_id","event_time","event_type","reason"])
                rows = conn.execute(
                    "SELECT id,session_id,event_time,event_type,reason FROM events ORDER BY id DESC"
                ).fetchall()
            else:
                writer.writerow(["session_id","start_time","end_time","duration_seconds","status",
                                 "drowsy_count","warning_count","closure_count","avg_perclos","peak_perclos"])
                rows = conn.execute(
                    "SELECT id,start_time,end_time,duration,status,drowsy_count,warning_count,closure_count,avg_perclos,peak_perclos FROM sessions ORDER BY id DESC"
                ).fetchall()
            for row in rows:
                writer.writerow(list(row))
        finally:
            conn.close()
    data = io.BytesIO(output.getvalue().encode("utf-8-sig"))
    data.seek(0)
    return data

init_database()
recover_interrupted_sessions()

web_lock = threading.Lock()
latest_frame_jpeg = None
latest_status = {
    "status": "STANDBY",
    "head": "PRESS BUTTON",
    "horizontal_deviation": 0.0,
    "vertical_deviation": 0.0,
    "left_eye": "N/A",
    "left_confidence": 0.0,
    "right_eye": "N/A",
    "right_confidence": 0.0,
    "face_brightness": 0.0,
    "left_eye_brightness": 0.0,
    "right_eye_brightness": 0.0,
    "left_eye_original_brightness": 0.0,
    "right_eye_original_brightness": 0.0,
    "left_eye_enhanced_brightness": 0.0,
    "right_eye_enhanced_brightness": 0.0,
    "left_eye_contrast": 0.0,
    "right_eye_contrast": 0.0,
    "left_eye_enhanced_contrast": 0.0,
    "right_eye_enhanced_contrast": 0.0,
    "left_eye_processing": "N/A",
    "right_eye_processing": "N/A",
    "left_eye_quality": "N/A",
    "right_eye_quality": "N/A",
    "left_eye_ear": 0.0,
    "right_eye_ear": 0.0,
    "eye": "OPEN",
    "closed_duration": 0.0,
    "perclos": 0.0,
    "drowsy_latched": False,
    "drowsy_elapsed": 0.0,
    "reset_remaining": 0.0,
    "alarm_escalated": False,
    "fps": 0.0,
    "system_running": False,
    "session_elapsed": 0.0,
    "drowsy_count": 0,
    "warning_count": 0,
    "closure_count": 0,
    "avg_perclos": 0.0,
    "peak_perclos": 0.0,
    "events": [],
    "yolo_available": False,
    "yolo_status": "INITIALIZING",
    "yolo_class": "N/A",
    "yolo_confidence": 0.0,
    "yolo_detection_count": 0,
    "yolo_fps": 0.0,
    "yolo_inference_ms": 0.0,
    "yolo_detections": [],
    "yolo_error": "",
}

DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Drowsiness Cockpit</title>
<style>
*{box-sizing:border-box} body{margin:0;font-family:Arial,sans-serif;background:#0b1120;color:#f8fafc}
.container{max-width:1400px;margin:auto;padding:18px}.top{display:flex;justify-content:space-between;align-items:end;gap:16px;margin-bottom:16px}.title{font-size:25px;font-weight:800}.sub{color:#94a3b8;font-size:13px;margin-top:4px}.session{font-size:13px;color:#cbd5e1;text-align:right}
.grid{display:grid;grid-template-columns:minmax(0,1.65fr) minmax(320px,.85fr);gap:16px}.card{background:#111827;border:1px solid #263244;border-radius:14px;padding:14px}.card h2{font-size:15px;margin:0 0 12px;color:#cbd5e1}
.camera-wrap{position:relative;background:#000;border-radius:10px;overflow:hidden}.camera{width:100%;aspect-ratio:4/3;object-fit:contain;display:block}.live{position:absolute;left:10px;top:10px;background:#111827dd;border:1px solid #475569;border-radius:8px;padding:5px 8px;font-size:11px;font-weight:700}.hint{color:#94a3b8;font-size:12px;margin-top:8px}
.status{font-size:27px;font-weight:900;text-align:center;padding:15px;border-radius:10px;background:#334155;margin-bottom:12px}.status.NORMAL{background:#166534}.status.WARNING{background:#92400e}.status.DROWSY{background:#991b1b}.status.STANDBY{background:#334155}.status.STABILIZING{background:#854d0e}.status.HEAD_TURNED,.status.HEAD_UP{background:#1d4ed8}
.stats{display:grid;grid-template-columns:repeat(2,1fr);gap:9px}.stat{background:#0b1220;border:1px solid #253044;border-radius:10px;padding:11px}.stat .v{font-size:22px;font-weight:800}.stat .l{font-size:11px;color:#94a3b8;margin-top:3px}
.rows{display:grid;grid-template-columns:1fr 1fr;gap:0 14px}.row{display:flex;justify-content:space-between;gap:10px;padding:8px 0;border-bottom:1px solid #263244;font-size:13px}.label{color:#94a3b8}.value{font-weight:700;text-align:right}
.analytics{display:grid;grid-template-columns:1.1fr .9fr;gap:16px;margin-top:16px}.events{max-height:270px;overflow:auto}.event{display:grid;grid-template-columns:78px 1fr auto;gap:10px;padding:10px 0;border-bottom:1px solid #263244;font-size:12px}.event .type{font-weight:800}.event.drowsy .type{color:#fca5a5}.event.warning .type{color:#fbbf24}.event .time{color:#94a3b8}.empty{color:#64748b;padding:18px 0;font-size:13px}.meter{height:8px;background:#1e293b;border-radius:99px;overflow:hidden;margin-top:7px}.bar{height:100%;width:0;background:#94a3b8;transition:width .2s}.foot{color:#64748b;font-size:11px;margin-top:10px}.dbbtn{background:#1e293b;color:#f8fafc;border:1px solid #475569;border-radius:8px;padding:8px 10px;font-size:11px;font-weight:700;cursor:pointer}.dbbtn:hover{background:#334155}.history-table{overflow:auto}.history-table table{width:100%;border-collapse:collapse;font-size:12px}.history-table th,.history-table td{padding:9px 8px;border-bottom:1px solid #263244;text-align:left;white-space:nowrap}.history-table th{color:#94a3b8;font-weight:600}.badge{padding:3px 7px;border-radius:99px;background:#334155}.badge.completed{background:#14532d}.badge.interrupted{background:#7f1d1d}
@media(max-width:900px){.grid,.analytics{grid-template-columns:1fr}.top{align-items:start}.session{text-align:left}.rows{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="container">
<div class="top"><div><div class="title">Drowsiness Detection Cockpit</div><div class="sub">Raspberry Pi • USB Webcam • YOLO26n NCNN • MediaPipe • CNN • PERCLOS</div></div><div class="session" id="session">STANDBY</div></div>

<div class="grid">
<section class="card"><h2>LIVE CAMERA</h2><div class="camera-wrap"><img class="camera" src="/video_feed" alt="Live driver camera"><div class="live">● LIVE</div></div><div class="hint">Gunakan tampilan ini untuk memastikan framing wajah dan posisi kamera di mobil sudah pas.</div></section>

<section class="card">
<div id="status" class="status STANDBY">STANDBY</div>
<div class="stats">
<div class="stat"><div class="v" id="drowsy_count">0</div><div class="l">DROWSY EVENTS</div></div>
<div class="stat"><div class="v" id="warning_count">0</div><div class="l">WARNING EVENTS</div></div>
<div class="stat"><div class="v" id="closure_count">0</div><div class="l">LONG CLOSURES</div></div>
<div class="stat"><div class="v" id="session_elapsed">00:00</div><div class="l">SESSION TIME</div></div>
</div>
<h2 style="margin-top:16px">CURRENT ANALYSIS</h2>
<div class="rows">
<div class="row"><span class="label">Head</span><span id="head" class="value">PRESS BUTTON</span></div>
<div class="row"><span class="label">Left Eye</span><span id="left_eye" class="value">N/A</span></div>
<div class="row"><span class="label">Right Eye</span><span id="right_eye" class="value">N/A</span></div>
<div class="row"><span class="label">Eye State</span><span id="eye" class="value">N/A</span></div>
<div class="row"><span class="label">Closed Duration</span><span id="closed_duration" class="value">0.00 s</span></div>
<div class="row"><span class="label">PERCLOS</span><span id="perclos" class="value">0.0%</span></div>
<div class="row"><span class="label">Avg PERCLOS</span><span id="avg_perclos" class="value">0.0%</span></div>
<div class="row"><span class="label">Peak PERCLOS</span><span id="peak_perclos" class="value">0.0%</span></div>
<div class="row"><span class="label">Face Brightness</span><span id="face_brightness" class="value">0.0</span></div>
<div class="row"><span class="label">YOLO Driver State</span><span id="yolo_class" class="value">N/A</span></div>
<div class="row"><span class="label">YOLO Confidence</span><span id="yolo_confidence" class="value">0.0%</span></div>
<div class="row"><span class="label">YOLO Inference</span><span id="yolo_inference_ms" class="value">0.0 ms</span></div>
<div class="row"><span class="label">YOLO FPS</span><span id="yolo_fps" class="value">0.0</span></div>
<div class="row"><span class="label">FPS</span><span id="fps" class="value">0.0</span></div>
</div>
<div class="meter"><div class="bar" id="perclos_bar"></div></div>
<div class="hint" id="alarm">PRESS BUTTON TO START</div>
</section>
</div>

<div class="analytics">
<section class="card"><h2>DROWSINESS EVENT HISTORY</h2><div id="events" class="events"><div class="empty">Belum ada event. Tekan tombol fisik untuk memulai.</div></div></section>
<section class="card"><h2>CAMERA / EYE DIAGNOSTICS</h2><div class="rows">
<div class="row"><span class="label">Left Eye Brightness (Original)</span><span id="left_eye_brightness" class="value">0.0</span></div>
<div class="row"><span class="label">Left Eye Brightness (Enhanced)</span><span id="left_eye_enhanced_brightness" class="value">0.0</span></div>
<div class="row"><span class="label">Left Eye Contrast</span><span id="left_eye_contrast" class="value">0.0</span></div>
<div class="row"><span class="label">Left Eye Contrast (Enhanced)</span><span id="left_eye_enhanced_contrast" class="value">0.0</span></div>
<div class="row"><span class="label">Left Eye Quality</span><span id="left_eye_quality" class="value">N/A</span></div>
<div class="row"><span class="label">Left Eye Processing</span><span id="left_eye_processing" class="value">N/A</span></div>
<div class="row"><span class="label">Left Eye EAR</span><span id="left_eye_ear" class="value">0.000</span></div>
<div class="row"><span class="label">Right Eye Brightness (Original)</span><span id="right_eye_brightness" class="value">0.0</span></div>
<div class="row"><span class="label">Right Eye Brightness (Enhanced)</span><span id="right_eye_enhanced_brightness" class="value">0.0</span></div>
<div class="row"><span class="label">Right Eye Contrast</span><span id="right_eye_contrast" class="value">0.0</span></div>
<div class="row"><span class="label">Right Eye Contrast (Enhanced)</span><span id="right_eye_enhanced_contrast" class="value">0.0</span></div>
<div class="row"><span class="label">Right Eye Quality</span><span id="right_eye_quality" class="value">N/A</span></div>
<div class="row"><span class="label">Right Eye Processing</span><span id="right_eye_processing" class="value">N/A</span></div>
<div class="row"><span class="label">Right Eye EAR</span><span id="right_eye_ear" class="value">0.000</span></div>
<div class="row"><span class="label">Horizontal Deviation</span><span id="horizontal_deviation" class="value">0.00</span></div>
<div class="row"><span class="label">Vertical Deviation</span><span id="vertical_deviation" class="value">0.00</span></div>
<div class="row"><span class="label">Alarm</span><span id="alarm_state" class="value">OFF</span></div>
</div><div class="foot">V6: Original brightness/contrast dibandingkan dengan hasil enhancement. ENHANCED berarti crop gelap/low-contrast diperbaiki dengan adaptive gamma + CLAHE + mild sharpening sebelum CNN. EAR = bukaan mata dari landmark MediaPipe sebagai sanity check.</div></section>
</div>
<section class="card" style="margin-top:16px"><h2>DATABASE HISTORY</h2><div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px"><button class="dbbtn" onclick="loadHistory()">REFRESH</button><button class="dbbtn" onclick="location.href='/export_csv?type=sessions'">EXPORT SESSIONS CSV</button><button class="dbbtn" onclick="location.href='/export_csv?type=events'">EXPORT EVENTS CSV</button></div><div id="history_table" class="history-table"><div class="empty">Loading history...</div></div></section>
</div>
<script>
function fmtTime(sec){sec=Math.max(0,Math.floor(Number(sec)||0));let h=Math.floor(sec/3600),m=Math.floor((sec%3600)/60),s=sec%60;return h?String(h).padStart(2,'0')+':'+String(m).padStart(2,'0')+':'+String(s).padStart(2,'0'):String(m).padStart(2,'0')+':'+String(s).padStart(2,'0')}
function eventHTML(events){if(!events||!events.length)return '<div class="empty">Belum ada event pada session ini.</div>';return events.slice().reverse().map(e=>`<div class="event ${e.type.toLowerCase()}"><span class="type">${e.type}</span><span>${e.reason||'Detection event'}</span><span class="time">${e.time}</span></div>`).join('')}
async function updateStatus(){try{let r=await fetch('/status',{cache:'no-store'}),d=await r.json();
let st=document.getElementById('status');st.textContent=d.status;st.className='status '+d.status;
document.getElementById('session').textContent=d.system_running?'SESSION • '+fmtTime(d.session_elapsed):'STANDBY • PRESS BUTTON';
document.getElementById('drowsy_count').textContent=d.drowsy_count;document.getElementById('warning_count').textContent=d.warning_count;document.getElementById('closure_count').textContent=d.closure_count;document.getElementById('session_elapsed').textContent=fmtTime(d.session_elapsed);
document.getElementById('head').textContent=d.head;document.getElementById('left_eye').textContent=d.left_eye+' ('+Number(d.left_confidence).toFixed(2)+')';document.getElementById('right_eye').textContent=d.right_eye+' ('+Number(d.right_confidence).toFixed(2)+')';document.getElementById('eye').textContent=d.eye;
document.getElementById('closed_duration').textContent=Number(d.closed_duration).toFixed(2)+' s';document.getElementById('perclos').textContent=Number(d.perclos).toFixed(1)+'%';document.getElementById('avg_perclos').textContent=Number(d.avg_perclos).toFixed(1)+'%';document.getElementById('peak_perclos').textContent=Number(d.peak_perclos).toFixed(1)+'%';document.getElementById('perclos_bar').style.width=Math.min(100,Number(d.perclos)||0)+'%';
document.getElementById('face_brightness').textContent=Number(d.face_brightness).toFixed(1);document.getElementById('left_eye_brightness').textContent=Number(d.left_eye_brightness).toFixed(1);document.getElementById('right_eye_brightness').textContent=Number(d.right_eye_brightness).toFixed(1);document.getElementById('left_eye_enhanced_brightness').textContent=Number(d.left_eye_enhanced_brightness).toFixed(1);document.getElementById('right_eye_enhanced_brightness').textContent=Number(d.right_eye_enhanced_brightness).toFixed(1);document.getElementById('left_eye_contrast').textContent=Number(d.left_eye_contrast).toFixed(1);document.getElementById('right_eye_contrast').textContent=Number(d.right_eye_contrast).toFixed(1);document.getElementById('left_eye_enhanced_contrast').textContent=Number(d.left_eye_enhanced_contrast).toFixed(1);document.getElementById('right_eye_enhanced_contrast').textContent=Number(d.right_eye_enhanced_contrast).toFixed(1);document.getElementById('left_eye_quality').textContent=d.left_eye_quality||'N/A';document.getElementById('right_eye_quality').textContent=d.right_eye_quality||'N/A';document.getElementById('left_eye_processing').textContent=d.left_eye_processing||'N/A';document.getElementById('right_eye_processing').textContent=d.right_eye_processing||'N/A';document.getElementById('left_eye_ear').textContent=Number(d.left_eye_ear).toFixed(3);document.getElementById('right_eye_ear').textContent=Number(d.right_eye_ear).toFixed(3);document.getElementById('horizontal_deviation').textContent=Number(d.horizontal_deviation).toFixed(2);document.getElementById('vertical_deviation').textContent=Number(d.vertical_deviation).toFixed(2);document.getElementById('fps').textContent=Number(d.fps).toFixed(1);document.getElementById('yolo_class').textContent=d.yolo_class||'N/A';document.getElementById('yolo_confidence').textContent=(Number(d.yolo_confidence)||0).toFixed(1)+'%';document.getElementById('yolo_inference_ms').textContent=(Number(d.yolo_inference_ms)||0).toFixed(1)+' ms';document.getElementById('yolo_fps').textContent=(Number(d.yolo_fps)||0).toFixed(1);
if(d.status==='STANDBY')document.getElementById('alarm').textContent='PRESS BUTTON TO START';else if(d.drowsy_latched)document.getElementById('alarm').textContent=d.alarm_escalated?'ESCALATED — PRESS BUTTON':'DROWSY LATCHED — PRESS BUTTON TO RESET';else if(d.status==='STABILIZING')document.getElementById('alarm').textContent='STABILIZING '+Number(d.stabilizing_remaining||0).toFixed(1)+' s';else document.getElementById('alarm').textContent='SYSTEM NORMAL';
document.getElementById('alarm_state').textContent=d.alarm_escalated?'FAST':(d.drowsy_latched?'LATCHED':(d.status==='WARNING'?'WARNING':'OFF'));
document.getElementById('events').innerHTML=eventHTML(d.events);
}catch(e){console.log('Status update failed',e)}}
async function loadHistory(){try{let r=await fetch('/history?limit=50',{cache:'no-store'}),d=await r.json();let rows=d.sessions||[];if(!rows.length){document.getElementById('history_table').innerHTML='<div class="empty">Belum ada session tersimpan.</div>';return;}let html='<table><thead><tr><th>#</th><th>START</th><th>END</th><th>DURATION</th><th>STATUS</th><th>DROWSY</th><th>WARNING</th><th>AVG PERCLOS</th><th>PEAK</th></tr></thead><tbody>';for(const s of rows){let dur=fmtTime(s.duration||0);html+=`<tr><td>${s.id}</td><td>${s.start_time}</td><td>${s.end_time||'-'}</td><td>${dur}</td><td><span class="badge ${(s.status||'').toLowerCase()}">${s.status}</span></td><td>${s.drowsy_count}</td><td>${s.warning_count}</td><td>${Number(s.avg_perclos||0).toFixed(1)}%</td><td>${Number(s.peak_perclos||0).toFixed(1)}%</td></tr>`;}html+='</tbody></table>';document.getElementById('history_table').innerHTML=html;}catch(e){document.getElementById('history_table').innerHTML='<div class="empty">History gagal dimuat.</div>';}}
setInterval(updateStatus,500);updateStatus();loadHistory();setInterval(loadHistory,5000);
</script>
</body></html>
"""

@app.route("/")
def dashboard():
    return render_template_string(DASHBOARD_HTML)

@app.route("/status")
def status():
    with web_lock:
        return jsonify(latest_status)

@app.route("/history")
def history_api():
    return jsonify({"sessions": get_history(request.args.get("limit", 50))})

@app.route("/export_csv")
def export_csv_route():
    kind = request.args.get("type", "sessions")
    if kind not in ("sessions", "events"):
        kind = "sessions"
    data = export_csv(kind)
    filename = f"drowsiness_{kind}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return send_file(data, mimetype="text/csv", as_attachment=True, download_name=filename)

@app.route("/video_feed")
def video_feed():
    def generate():
        while True:
            with web_lock:
                frame = latest_frame_jpeg

            if frame is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + frame
                    + b"\r\n"
                )

            time.sleep(0.05)

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

def start_web_server():
    print("Starting web dashboard on http://0.0.0.0:5000")
    app.run(
        host="0.0.0.0",
        port=5000,
        threaded=True,
        use_reloader=False
    )


# ============================================================
# YOLO26n NCNN DRIVER-ATTENTION DETECTOR
# ============================================================
# YOLO is deliberately isolated from the Vigil drowsiness decision path.
# It only reports focused/distracted + bounding boxes. It NEVER changes
# WARNING/DROWSY, PERCLOS, closure timers, GPIO, buzzer, or MQTT state.

YOLO_MODEL_DIR = "/home/pi/drowsiness/models/yolo26n_face"
YOLO_PARAM_PATH = os.path.join(YOLO_MODEL_DIR, "model.ncnn.param")
YOLO_BIN_PATH = os.path.join(YOLO_MODEL_DIR, "model.ncnn.bin")
YOLO_INPUT_SIZE = 640
YOLO_INPUT_NAME = "in0"
YOLO_OUTPUT_NAME = "out0"
YOLO_CLASS_NAMES = {0: "distracted", 1: "focused"}
YOLO_CONF_THRESHOLD = 0.25
YOLO_NMS_IOU_THRESHOLD = 0.45
YOLO_TARGET_FPS = 12.0
YOLO_NCNN_THREADS = 3


def _load_ncnn_module_from_yolo_venv():
    """Import NCNN from its existing venv without changing main-env packages."""
    candidate_paths = glob.glob(
        "/home/pi/vigil-yolo-env/lib/python*/site-packages"
    )
    if not candidate_paths:
        raise ImportError(
            "NCNN site-packages not found under /home/pi/vigil-yolo-env"
        )

    # Prefer the site-packages matching the running Python minor version.
    expected = f"python{sys.version_info.major}.{sys.version_info.minor}"
    matching = [p for p in candidate_paths if expected in p]
    if not matching:
        raise ImportError(
            f"No NCNN package directory matching {expected}; "
            f"running Python is {sys.version.split()[0]}"
        )

    for package_path in matching:
        if package_path not in sys.path:
            sys.path.insert(0, package_path)

    import ncnn  # noqa: F401 - imported from the separate YOLO venv
    return ncnn


def _letterbox_yolo_bgr(frame_bgr, target_size=YOLO_INPUT_SIZE):
    """Ultralytics-style centered letterbox, pad=114, then RGB CHW [0,1]."""
    src_h, src_w = frame_bgr.shape[:2]
    if src_h <= 0 or src_w <= 0:
        raise ValueError("Invalid camera frame dimensions")

    scale = min(target_size / src_w, target_size / src_h)
    new_w = int(round(src_w * scale))
    new_h = int(round(src_h * scale))

    resized = cv2.resize(
        frame_bgr,
        (new_w, new_h),
        interpolation=cv2.INTER_LINEAR
    )

    pad_w = target_size - new_w
    pad_h = target_size - new_h
    left = int(round(pad_w / 2.0 - 0.1))
    right = pad_w - left
    top = int(round(pad_h / 2.0 - 0.1))
    bottom = pad_h - top

    letterboxed = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114)
    )

    rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)
    chw = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    chw = np.ascontiguousarray(chw, dtype=np.float32)

    return chw, scale, left, top, src_w, src_h


def _box_iou_xyxy(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _decode_yolo26_output(output, scale, pad_left, pad_top, frame_w, frame_h):
    """Decode raw YOLO26 output (4 xywh + 2 class scores, 8400 anchors)."""
    pred = np.asarray(output, dtype=np.float32)
    if pred.ndim != 2:
        raise ValueError(f"Unexpected YOLO output rank: {pred.shape}")

    # NCNN/Ultralytics export is usually (6, 8400); tolerate transposed form.
    if pred.shape[0] == 6:
        pred = pred.T
    elif pred.shape[1] != 6:
        raise ValueError(
            f"Expected YOLO output (6,8400) or (8400,6), got {pred.shape}"
        )

    candidates = []
    for row in pred:
        if not np.all(np.isfinite(row[:6])):
            continue

        class_scores = row[4:6]
        class_id = int(np.argmax(class_scores))
        confidence = float(class_scores[class_id])
        # Ultralytics NCNN raw class scores are already probabilities; do not
        # apply sigmoid a second time and do not multiply by objectness.
        if confidence < YOLO_CONF_THRESHOLD or confidence > 1.0:
            continue

        cx, cy, bw, bh = (float(v) for v in row[:4])
        if bw <= 0.0 or bh <= 0.0:
            continue

        x1 = (cx - bw / 2.0 - pad_left) / scale
        y1 = (cy - bh / 2.0 - pad_top) / scale
        x2 = (cx + bw / 2.0 - pad_left) / scale
        y2 = (cy + bh / 2.0 - pad_top) / scale

        x1 = max(0.0, min(float(frame_w - 1), x1))
        y1 = max(0.0, min(float(frame_h - 1), y1))
        x2 = max(0.0, min(float(frame_w - 1), x2))
        y2 = max(0.0, min(float(frame_h - 1), y2))
        if x2 <= x1 or y2 <= y1:
            continue

        candidates.append({
            "class_id": class_id,
            "class_name": YOLO_CLASS_NAMES.get(class_id, str(class_id)),
            "confidence": confidence,
            "bbox": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
        })

    # Class-aware greedy NMS; two different classes do not suppress each other.
    kept = []
    for class_id in YOLO_CLASS_NAMES:
        class_items = [d for d in candidates if d["class_id"] == class_id]
        class_items.sort(key=lambda d: d["confidence"], reverse=True)
        while class_items:
            best = class_items.pop(0)
            kept.append(best)
            class_items = [
                item for item in class_items
                if _box_iou_xyxy(best["bbox"], item["bbox"]) <= YOLO_NMS_IOU_THRESHOLD
            ]

    kept.sort(key=lambda d: d["confidence"], reverse=True)
    return kept


class YOLO26NCNNWorker:
    """Single-owner inference worker with latest-frame queue and cached output."""

    def __init__(self):
        self.lock = threading.Lock()
        self.wake_event = threading.Event()
        self.stop_event = threading.Event()
        self.latest_input_frame = None
        self.latest_detections = []
        self.last_submit_time = 0.0
        self.last_inference_time = 0.0
        self.inference_ms = 0.0
        self.yolo_fps = 0.0
        self.error = ""
        self.status = "DISABLED"
        self.net = None
        self.ncnn = None
        self.thread = None
        self.available = False
        self._load_model_once()

    def _load_model_once(self):
        try:
            if not os.path.isfile(YOLO_PARAM_PATH):
                raise FileNotFoundError(YOLO_PARAM_PATH)
            if not os.path.isfile(YOLO_BIN_PATH):
                raise FileNotFoundError(YOLO_BIN_PATH)

            self.ncnn = _load_ncnn_module_from_yolo_venv()
            self.net = self.ncnn.Net()
            self.net.opt.num_threads = YOLO_NCNN_THREADS
            if hasattr(self.net.opt, "use_vulkan_compute"):
                self.net.opt.use_vulkan_compute = False

            param_result = self.net.load_param(YOLO_PARAM_PATH)
            if param_result != 0:
                raise RuntimeError(f"NCNN load_param returned {param_result}")
            model_result = self.net.load_model(YOLO_BIN_PATH)
            if model_result != 0:
                raise RuntimeError(f"NCNN load_model returned {model_result}")

            self.available = True
            self.status = "READY"
            print(
                "YOLO26n NCNN loaded: "
                f"{YOLO_MODEL_DIR} | input={YOLO_INPUT_NAME} | output={YOLO_OUTPUT_NAME}"
            )
            print(
                f"YOLO runtime: Python {sys.version.split()[0]}, "
                f"NumPy {np.__version__}, NCNN {getattr(self.ncnn, '__version__', 'unknown')}"
            )
        except Exception as exc:
            self.available = False
            self.status = "DISABLED"
            self.error = f"{type(exc).__name__}: {exc}"
            self.net = None
            self.ncnn = None
            print(f"WARNING: YOLO26n NCNN disabled; Vigil continues normally. {self.error}")

    def start(self):
        if not self.available:
            return
        if self.thread is not None and self.thread.is_alive():
            return
        self.thread = threading.Thread(
            target=self._worker_loop,
            name="YOLO26n-NCNN",
            daemon=True
        )
        self.thread.start()

    def submit(self, frame_bgr):
        if not self.available or self.stop_event.is_set():
            return
        now = time.monotonic()
        if now - self.last_submit_time < (1.0 / YOLO_TARGET_FPS):
            return
        self.last_submit_time = now
        # Keep only the newest frame; never build an inference backlog.
        frame_copy = frame_bgr.copy()
        with self.lock:
            self.latest_input_frame = frame_copy
        self.wake_event.set()

    def _infer(self, frame_bgr):
        input_tensor, scale, pad_left, pad_top, frame_w, frame_h = _letterbox_yolo_bgr(frame_bgr)
        # NCNN Mat wraps the NumPy buffer; clone keeps the tensor alive and
        # contiguous for the complete extraction call.
        input_mat = self.ncnn.Mat(input_tensor).clone()
        extractor = self.net.create_extractor()
        input_result = extractor.input(YOLO_INPUT_NAME, input_mat)
        if input_result != 0:
            raise RuntimeError(f"NCNN input({YOLO_INPUT_NAME}) returned {input_result}")
        extract_result, output_mat = extractor.extract(YOLO_OUTPUT_NAME)
        if extract_result != 0:
            raise RuntimeError(f"NCNN extract({YOLO_OUTPUT_NAME}) returned {extract_result}")
        output = np.array(output_mat, dtype=np.float32)
        return _decode_yolo26_output(
            output, scale, pad_left, pad_top, frame_w, frame_h
        )

    def _worker_loop(self):
        while not self.stop_event.is_set():
            self.wake_event.wait(timeout=0.25)
            self.wake_event.clear()
            if self.stop_event.is_set():
                break

            with self.lock:
                frame = self.latest_input_frame
                self.latest_input_frame = None

            if frame is None:
                continue

            started = time.monotonic()
            try:
                detections = self._infer(frame)
                elapsed = time.monotonic() - started
                with self.lock:
                    self.latest_detections = detections
                    self.inference_ms = elapsed * 1000.0
                    self.yolo_fps = 1.0 / elapsed if elapsed > 0 else 0.0
                    self.last_inference_time = time.monotonic()
                    self.error = ""
                    self.status = "READY"
            except Exception as exc:
                with self.lock:
                    self.error = f"{type(exc).__name__}: {exc}"
                    self.status = "ERROR"
                    self.latest_detections = []
                print(f"YOLO inference error (Vigil remains active): {self.error}")
                # Avoid flooding the terminal if the model has a persistent error.
                self.stop_event.wait(1.0)

    def snapshot(self):
        with self.lock:
            detections = [dict(d) for d in self.latest_detections]
            age = (
                time.monotonic() - self.last_inference_time
                if self.last_inference_time > 0 else None
            )
            if age is not None and age > 2.0:
                detections = []
            top = detections[0] if detections else None
            return {
                "yolo_available": bool(self.available),
                "yolo_status": self.status,
                "yolo_class": (
                    top["class_name"] if top else
                    ("YOLO DISABLED" if not self.available else "NO DETECTION")
                ),
                "yolo_confidence": round(top["confidence"] * 100.0, 2) if top else 0.0,
                "yolo_detection_count": len(detections),
                "yolo_fps": round(self.yolo_fps, 2),
                "yolo_inference_ms": round(self.inference_ms, 2),
                "yolo_detections": detections,
                "yolo_error": self.error,
            }, detections

    def stop(self):
        self.stop_event.set()
        self.wake_event.set()
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=5.0)
        # Release NCNN only after its sole inference thread has stopped.
        if self.thread is None or not self.thread.is_alive():
            self.net = None
            self.ncnn = None
        else:
            print("WARNING: YOLO worker did not stop within 5 seconds; "
                  "leaving NCNN objects alive until process exit.")


def draw_yolo_overlay(frame_bgr, detections):
    """Draw cached YOLO boxes on a copy; never mutate Vigil's source frame."""
    display = frame_bgr.copy()
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        class_name = detection["class_name"]
        confidence = detection["confidence"]
        if class_name == "distracted":
            color = (40, 60, 235)
        else:
            color = (50, 190, 70)
        label = f"{class_name} {confidence * 100:.1f}%"
        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
        )
        label_y = max(th + 8, y1)
        cv2.rectangle(
            display,
            (x1, label_y - th - 7),
            (x1 + tw + 7, label_y + baseline - 3),
            color,
            -1
        )
        cv2.putText(
            display,
            label,
            (x1 + 3, label_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )
    return display


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "/home/pi/drowsiness/models/eye_state_cnn_int8.tflite"

IMG_SIZE = 64

# CNN output:
# OPEN  >= 0.5
# CLOSED <  0.5
CNN_THRESHOLD = 0.5


# ============================================================
# EYE CLOSURE
# ============================================================

# Mata tertutup >= 1 detik -> DROWSY
LONG_CLOSURE_THRESHOLD = 1.0


# ============================================================
# PERCLOS
# ============================================================

# Rolling window
PERCLOS_WINDOW = 5.0

# 35% -> WARNING
PERCLOS_WARNING = 35.0

# 50% -> DROWSY
PERCLOS_DROWSY = 50.0


# ============================================================
# HEAD ORIENTATION
# ============================================================

# Hysteresis untuk head turn:
# lebih mudah masuk LEFT/RIGHT, tetapi harus kembali lebih dekat
# ke tengah sebelum dianggap FRONT lagi. Ini mencegah state
# bolak-balik saat kepala berada di batas threshold.
HEAD_TURN_ENTER_DEVIATION = 0.20
HEAD_TURN_EXIT_DEVIATION = 0.15

# Dipertahankan sebagai nama lama untuk kompatibilitas/log.
MAX_HORIZONTAL_DEVIATION = HEAD_TURN_ENTER_DEVIATION

UP_THRESHOLD = -0.35
DOWN_THRESHOLD = 0.35


# ============================================================
# HEAD STABILITY
# ============================================================

# Vertical head direction must remain consistent
# for several frames before accepted.
HEAD_DIRECTION_CONFIRM_FRAMES = 6


# ============================================================
# FRONT STABILIZATION
# ============================================================

# Setelah HEAD TURNED -> FRONT, jangan langsung percaya CNN.
# Waktu lebih panjang membuat crop mata kembali stabil.
FRONT_STABLE_TIME = 1.0

# Setelah FRONT stabil, butuh beberapa frame valid sebelum
# hasil CNN dimasukkan ke PERCLOS/closure timer.
EYE_CNN_WARMUP_FRAMES = 8

# Quality gate untuk menghindari false alarm saat pencahayaan
# ekstrem. Nilai brightness berasal dari eye crop 0-255.
MIN_EYE_BRIGHTNESS = 30.0
MAX_EYE_BRIGHTNESS = 235.0

# Eye-image quality thresholds. These are diagnostics plus a safety gate.
MIN_EYE_CONTRAST = 12.0
MIN_EYE_SHARPNESS = 8.0
MAX_DARK_PIXEL_RATIO = 0.55
MAX_BRIGHT_PIXEL_RATIO = 0.20

# Mild lighting compensation is applied only when the crop is moderately
# dark/bright. Severe lighting still blocks CNN/PERCLOS instead of guessing.
LIGHT_COMPENSATION_DARK_MEAN = 70.0
LIGHT_COMPENSATION_BRIGHT_MEAN = 190.0

# Adaptive low-light enhancement. Only used when the original eye crop is
# classified as LOW LIGHT. The enhanced crop is then re-evaluated before CNN.
# V6: stronger recovery for very dark basement spots; normal images are untouched.
LOW_LIGHT_ENHANCE_TARGET_MEAN = 95.0
LOW_LIGHT_ENHANCE_MIN_MEAN = 45.0
LOW_LIGHT_ENHANCE_MAX_GAMMA = 0.28
LOW_LIGHT_ENHANCE_MIN_GAMMA = 0.75
LOW_LIGHT_ENHANCE_CLAHE_CLIP = 4.0
LOW_LIGHT_ENHANCE_CLAHE_GRID = (6, 6)
LOW_LIGHT_ENHANCE_MIN_CONTRAST = 9.0
LOW_LIGHT_ENHANCE_MIN_SHARPNESS = 4.0

# MediaPipe eye-aspect-ratio sanity check. The CNN remains primary, but if
# CNN says CLOSED while the landmark geometry clearly says OPEN, reject the
# false closed prediction. Baseline is learned from the first stable frames.
EAR_MIN_OPEN_FALLBACK = 0.18
EAR_CLOSED_RATIO = 0.62
EAR_BASELINE_SAMPLES = 30

# Saat wajah baru muncul, sistem menunggu terlebih dahulu
# sebelum mulai menilai arah kepala dan mata.
INITIAL_STABLE_TIME = 1.5


# ============================================================
# LOOKING DOWN
# ============================================================

# Head DOWN >= 5 sec -> WARNING
# Head DOWN >= 10 sec -> DROWSY
DOWN_WARNING_TIME = 5.0
DOWN_DROWSY_TIME = 10.0


# ============================================================
# DROWSY LATCH / ALARM ESCALATION
# ============================================================

# Once DROWSY is detected, the DROWSY state is latched.
# Opening the eyes again does NOT clear the alarm.
# The physical reset button must be pressed.
DROWSY_RESET_TIMEOUT = 5.0

# Before the 5-second timeout, use a slower intermittent alarm.
DROWSY_INITIAL_BEEP_ON_TIME = 0.30
DROWSY_INITIAL_BEEP_OFF_TIME = 0.30

# After 5 seconds without pressing the button, increase the
# buzzer frequency so the alarm becomes much more urgent.
DROWSY_ESCALATED_BEEP_ON_TIME = 0.08
DROWSY_ESCALATED_BEEP_OFF_TIME = 0.08


# ============================================================
# ALARM
# ============================================================

# WARNING:
#   intermittent alarm
#
# DROWSY:
#   continuous alarm
#
# The warning alarm pattern:
#   ON 0.25 sec
#   OFF 0.25 sec
#
WARNING_BEEP_ON_TIME = 0.25
WARNING_BEEP_OFF_TIME = 0.25


# ============================================================
# GPIO
# ============================================================

# Button:
# GPIO17 = Physical Pin 11
BUTTON_PIN = 17

# Buzzer:
# GPIO27 = Physical Pin 13
BUZZER_PIN = 27

# Status LED:
# GPIO22 = Physical Pin 15
LED_PIN = 22


# ============================================================
# CNN MODEL
# ============================================================

print("Loading CNN model...")

interpreter = Interpreter(
    model_path=MODEL_PATH
)

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_index = input_details[0]["index"]
output_index = output_details[0]["index"]

input_scale, input_zero_point = input_details[0]["quantization"]
output_scale, output_zero_point = output_details[0]["quantization"]

print("CNN model loaded successfully.")


# ============================================================
# MEDIAPIPE
# ============================================================

print("Initializing MediaPipe Face Landmarker...")

BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode

FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions

landmarker_options = FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="/home/pi/drowsiness/models/face_landmarker.task"
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_faces=1,
)

landmarker = FaceLandmarker.create_from_options(
    landmarker_options
)

print("MediaPipe initialized successfully.")


# ============================================================
# EYE LANDMARKS
# ============================================================

LEFT_EYE = [
    33,
    160,
    158,
    133,
    153,
    144,
]

RIGHT_EYE = [
    362,
    385,
    387,
    263,
    373,
    380,
]


# ============================================================
# BRIGHTNESS MEASUREMENT
# ============================================================

def calculate_brightness(image):
    """
    Return mean brightness on a 0-255 grayscale scale.
    """
    if image is None or image.size == 0:
        return 0.0

    if len(image.shape) == 2:
        gray = image
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    return float(np.mean(gray))


def enhance_low_light_eye(image):
    """
    V6 low-light recovery for dark eye crops.

    V6 is more aggressive for very dark basement spots. It denoises lightly,
    applies stronger adaptive gamma lifting, uses CLAHE for local contrast,
    then applies restrained sharpening. The original crop is never modified.
    Enhancement cannot recreate detail that the camera sensor never captured.
    """
    if image is None or image.size == 0:
        return None

    rgb = image.copy()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mean_value = float(np.mean(gray))

    # Light bilateral denoising before lifting shadows; eye crops are small,
    # so this is cheaper than a heavy neural denoiser and preserves edges.
    denoised = cv2.bilateralFilter(rgb, d=5, sigmaColor=18, sigmaSpace=18)

    if mean_value <= 1.0:
        gamma = LOW_LIGHT_ENHANCE_MAX_GAMMA
    else:
        ratio = min(1.0, max(0.0, mean_value / LOW_LIGHT_ENHANCE_TARGET_MEAN))
        gamma = (
            LOW_LIGHT_ENHANCE_MAX_GAMMA
            + (LOW_LIGHT_ENHANCE_MIN_GAMMA - LOW_LIGHT_ENHANCE_MAX_GAMMA) * ratio
        )

    table = np.array(
        [((i / 255.0) ** gamma) * 255.0 for i in range(256)],
        dtype=np.uint8
    )
    lifted = cv2.LUT(denoised, table)

    # Stronger local contrast recovery on luminance for the darkest spots.
    lab = cv2.cvtColor(lifted, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=LOW_LIGHT_ENHANCE_CLAHE_CLIP,
        tileGridSize=LOW_LIGHT_ENHANCE_CLAHE_GRID
    )
    l_channel = clahe.apply(l_channel)
    enhanced = cv2.cvtColor(cv2.merge((l_channel, a_channel, b_channel)), cv2.COLOR_LAB2RGB)

    # Restrained unsharp mask: recover remaining edges without strongly
    # amplifying sensor noise or CLAHE artifacts.
    blurred = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
    enhanced = cv2.addWeighted(enhanced, 1.14, blurred, -0.14, 0)

    return np.clip(enhanced, 0, 255).astype(np.uint8)

def calculate_eye_quality(image):
    """
    Diagnose eye-crop image quality. Returns a compact dictionary.
    Brightness alone is not enough: an eye can have normal mean brightness
    while still being overexposed, low-contrast, or blurry.
    """
    if image is None or image.size == 0:
        return {
            "brightness": 0.0,
            "contrast": 0.0,
            "sharpness": 0.0,
            "dark_ratio": 1.0,
            "bright_ratio": 0.0,
            "quality": "NO IMAGE",
        }

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
    gray_f = gray.astype(np.float32)

    brightness = float(np.mean(gray_f))
    contrast = float(np.std(gray_f))
    dark_ratio = float(np.mean(gray_f <= 25.0))
    bright_ratio = float(np.mean(gray_f >= 245.0))

    # Laplacian variance is a simple sharpness/focus indicator.
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if brightness < MIN_EYE_BRIGHTNESS or dark_ratio > MAX_DARK_PIXEL_RATIO:
        quality = "LOW LIGHT"
    elif brightness > MAX_EYE_BRIGHTNESS or bright_ratio > MAX_BRIGHT_PIXEL_RATIO:
        quality = "OVEREXPOSED"
    elif contrast < MIN_EYE_CONTRAST:
        quality = "LOW CONTRAST"
    elif sharpness < MIN_EYE_SHARPNESS:
        quality = "BLURRY"
    else:
        quality = "GOOD"

    return {
        "brightness": brightness,
        "contrast": contrast,
        "sharpness": sharpness,
        "dark_ratio": dark_ratio,
        "bright_ratio": bright_ratio,
        "quality": quality,
    }


def get_eye_aspect_ratio(landmarks, eye_indices):
    """
    Estimate eye openness from the six MediaPipe eye landmarks.
    Higher EAR generally means the eye is more open.
    """
    if not landmarks or len(eye_indices) != 6:
        return 0.0

    pts = []
    for idx in eye_indices:
        pts.append(np.array([landmarks[idx].x, landmarks[idx].y], dtype=np.float32))

    p1, p2, p3, p4, p5, p6 = pts
    horizontal = float(np.linalg.norm(p1 - p4))
    if horizontal <= 1e-6:
        return 0.0

    vertical_1 = float(np.linalg.norm(p2 - p6))
    vertical_2 = float(np.linalg.norm(p3 - p5))
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def get_face_brightness(frame_rgb, landmarks):
    """
    Estimate face-region brightness using the bounding box
    of all MediaPipe face landmarks.
    """
    if frame_rgb is None or frame_rgb.size == 0 or not landmarks:
        return 0.0

    h, w = frame_rgb.shape[:2]

    xs = np.array(
        [int(np.clip(lm.x * w, 0, w - 1)) for lm in landmarks],
        dtype=np.int32
    )
    ys = np.array(
        [int(np.clip(lm.y * h, 0, h - 1)) for lm in landmarks],
        dtype=np.int32
    )

    x_min = int(np.min(xs))
    x_max = int(np.max(xs))
    y_min = int(np.min(ys))
    y_max = int(np.max(ys))

    if x_max <= x_min or y_max <= y_min:
        return 0.0

    face_roi = frame_rgb[y_min:y_max + 1, x_min:x_max + 1]

    return calculate_brightness(face_roi)


# ============================================================
# GET EYE CROP
# ============================================================

def get_eye_crop(frame, landmarks, eye_indices):

    h, w = frame.shape[:2]

    points = []

    for idx in eye_indices:

        x = int(landmarks[idx].x * w)
        y = int(landmarks[idx].y * h)

        points.append((x, y))

    points = np.array(points)

    x_min = np.min(points[:, 0])
    x_max = np.max(points[:, 0])

    y_min = np.min(points[:, 1])
    y_max = np.max(points[:, 1])

    eye_width = x_max - x_min
    eye_height = y_max - y_min

    if eye_width <= 0 or eye_height <= 0:
        return None, None

    padding_x = int(eye_width * 0.5)
    padding_y = int(eye_height * 1.0)

    x1 = max(
        0,
        x_min - padding_x
    )

    x2 = min(
        w,
        x_max + padding_x
    )

    y1 = max(
        0,
        y_min - padding_y
    )

    y2 = min(
        h,
        y_max + padding_y
    )

    crop = frame[
        y1:y2,
        x1:x2
    ]

    if crop.size == 0:
        return None, None

    return crop, (
        x1,
        y1,
        x2,
        y2
    )


# ============================================================
# PREPARE EYE FOR TFLITE
# ============================================================

def prepare_eye(crop):

    if crop is None:
        return None

    # Picamera2 gives RGB. Do not convert RGB -> BGR here.
    # Apply only mild global gamma compensation for moderate lighting shifts.
    # Severe conditions are handled by the quality gate before CNN inference.
    compensated = crop.copy()
    mean_value = float(np.mean(cv2.cvtColor(compensated, cv2.COLOR_RGB2GRAY)))

    if LIGHT_COMPENSATION_DARK_MEAN > mean_value >= MIN_EYE_BRIGHTNESS:
        gamma = 0.78
        table = np.array([((i / 255.0) ** gamma) * 255.0 for i in np.arange(256)]).astype(np.uint8)
        compensated = cv2.LUT(compensated, table)
    elif LIGHT_COMPENSATION_BRIGHT_MEAN < mean_value <= MAX_EYE_BRIGHTNESS:
        gamma = 1.22
        table = np.array([((i / 255.0) ** gamma) * 255.0 for i in np.arange(256)]).astype(np.uint8)
        compensated = cv2.LUT(compensated, table)

    crop_resized = cv2.resize(
        compensated,
        (IMG_SIZE, IMG_SIZE)
    )

    crop_float = (
        crop_resized.astype(np.float32) / 255.0
    )

    # Quantization for int8 model
    if input_details[0]["dtype"] == np.int8:

        crop_quantized = (
            crop_float / input_scale
            + input_zero_point
        )

        crop_quantized = np.clip(
            crop_quantized,
            -128,
            127
        ).astype(np.int8)

        return crop_quantized

    # Fallback if model is float
    return crop_float.astype(np.float32)


# ============================================================
# CNN PREDICTION
# ============================================================

def predict_eye(crop):

    prepared = prepare_eye(crop)

    if prepared is None:
        return None, None

    input_tensor = np.expand_dims(
        prepared,
        axis=0
    )

    interpreter.set_tensor(
        input_index,
        input_tensor
    )

    interpreter.invoke()

    output = interpreter.get_tensor(
        output_index
    )

    raw_value = float(
        output.flatten()[0]
    )

    # Dequantize output if necessary
    if (
        output_scale != 0
        and output_details[0]["dtype"] == np.int8
    ):

        prediction = (
            raw_value - output_zero_point
        ) * output_scale

    else:

        prediction = raw_value

    # CNN output:
    # >= 0.5 = OPEN
    # <  0.5 = CLOSED

    if prediction >= CNN_THRESHOLD:

        state = "OPEN"
        confidence = prediction

    else:

        state = "CLOSED"
        confidence = 1.0 - prediction

    return state, confidence


# ============================================================
# HEAD ORIENTATION
# ============================================================

def get_head_orientation(landmarks):

    # --------------------------------------------------------
    # Face width
    # --------------------------------------------------------

    left_face = landmarks[234]
    right_face = landmarks[454]

    nose = landmarks[1]

    face_center_x = (
        left_face.x +
        right_face.x
    ) / 2.0

    face_width = abs(
        right_face.x -
        left_face.x
    )

    if face_width < 0.001:
        face_width = 0.001

    horizontal_deviation = (
        nose.x -
        face_center_x
    ) / face_width


    # --------------------------------------------------------
    # Eye line
    # --------------------------------------------------------

    left_eye_center_y = (
        landmarks[159].y +
        landmarks[145].y
    ) / 2.0

    right_eye_center_y = (
        landmarks[386].y +
        landmarks[374].y
    ) / 2.0

    eye_line_y = (
        left_eye_center_y +
        right_eye_center_y
    ) / 2.0


    # --------------------------------------------------------
    # Mouth
    # --------------------------------------------------------

    mouth_center_y = (
        landmarks[13].y +
        landmarks[14].y
    ) / 2.0


    # --------------------------------------------------------
    # Vertical position
    # --------------------------------------------------------

    eye_to_mouth = (
        mouth_center_y -
        eye_line_y
    )

    if eye_to_mouth < 0.001:
        eye_to_mouth = 0.001

    vertical_position = (
        nose.y -
        eye_line_y
    ) / eye_to_mouth

    vertical_deviation = (
        vertical_position -
        0.50
    )


    # --------------------------------------------------------
    # Horizontal state
    # --------------------------------------------------------
    # Hysteresis: threshold masuk HEAD TURNED lebih besar
    # daripada threshold kembali ke FRONT.

    if horizontal_deviation < -HEAD_TURN_ENTER_DEVIATION:

        horizontal_state = "LEFT"

    elif horizontal_deviation > HEAD_TURN_ENTER_DEVIATION:

        horizontal_state = "RIGHT"

    elif abs(horizontal_deviation) <= HEAD_TURN_EXIT_DEVIATION:

        horizontal_state = "FRONT"

    else:
        # Area hysteresis: pertahankan state sebelumnya di caller.
        # Untuk raw classification, gunakan FRONT sebagai fallback;
        # caller akan mencegah perubahan state terlalu cepat.
        horizontal_state = "FRONT"


    # --------------------------------------------------------
    # Vertical state
    # --------------------------------------------------------

    if vertical_deviation < UP_THRESHOLD:

        vertical_state = "UP"

    elif vertical_deviation > DOWN_THRESHOLD:

        vertical_state = "DOWN"

    else:

        vertical_state = "FRONT"


    return (
        horizontal_deviation,
        vertical_deviation,
        horizontal_state,
        vertical_state
    )


# ============================================================
# PERCLOS
# ============================================================

def calculate_perclos(history):

    if len(history) < 2:
        return 0.0

    now = time.time()

    recent_history = [
        item
        for item in history
        if now - item[0] <= PERCLOS_WINDOW
    ]

    if len(recent_history) < 2:
        return 0.0

    total_duration = 0.0
    closed_duration = 0.0

    for i in range(
        1,
        len(recent_history)
    ):

        previous_time, previous_closed = (
            recent_history[i - 1]
        )

        current_time, _ = (
            recent_history[i]
        )

        dt = (
            current_time -
            previous_time
        )

        # Prevent a huge time jump
        dt = min(
            dt,
            0.2
        )

        total_duration += dt

        if previous_closed:

            closed_duration += dt

    if total_duration <= 0:
        return 0.0

    return (
        closed_duration /
        total_duration
    ) * 100.0


# ============================================================
# STATUS
# ============================================================

def get_perclos_status(perclos):

    if perclos >= PERCLOS_DROWSY:

        return "DROWSY"

    elif perclos >= PERCLOS_WARNING:

        return "WARNING"

    else:

        return "NORMAL"


# ============================================================
# STATUS PRIORITY
# ============================================================

def get_final_status(
    perclos,
    closure_duration,
    down_duration
):

    # --------------------------------------------------------
    # Highest priority: long eye closure
    # --------------------------------------------------------

    if closure_duration >= LONG_CLOSURE_THRESHOLD:

        return "DROWSY"


    # --------------------------------------------------------
    # Head DOWN >= 10 sec
    # --------------------------------------------------------

    if down_duration >= DOWN_DROWSY_TIME:

        return "DROWSY"


    # --------------------------------------------------------
    # PERCLOS >= 50%
    # --------------------------------------------------------

    if perclos >= PERCLOS_DROWSY:

        return "DROWSY"


    # --------------------------------------------------------
    # Head DOWN >= 5 sec
    # --------------------------------------------------------

    if down_duration >= DOWN_WARNING_TIME:

        return "WARNING"


    # --------------------------------------------------------
    # PERCLOS >= 35%
    # --------------------------------------------------------

    if perclos >= PERCLOS_WARNING:

        return "WARNING"


    # --------------------------------------------------------
    # Otherwise
    # --------------------------------------------------------

    return "NORMAL"


# ============================================================
# RESET DETECTION
# ============================================================

def reset_detection():

    global history
    global closure_start_time
    global down_start_time
    global front_start_time
    global eyes_open_start_time
    global closure_event_registered
    global previous_status
    global current_status
    global drowsy_latched
    global drowsy_trigger_time
    global alarm_escalated
    global manual_reset_time
    global candidate_head_state
    global candidate_head_frames
    global stable_head_state
    global left_ear_samples
    global right_ear_samples

    history.clear()

    closure_start_time = None
    down_start_time = None
    front_start_time = None
    eyes_open_start_time = None
    closure_event_registered = False

    previous_status = "NORMAL"
    current_status = "NORMAL"

    # Clear the latched alarm. The physical button is the only
    # normal way to leave a latched DROWSY state.
    drowsy_latched = False
    drowsy_trigger_time = None
    alarm_escalated = False
    manual_reset_time = time.time()

    # A manual reset must immediately turn the external hazard LEDs OFF.
    set_hazard_state(False)

    candidate_head_state = "FRONT"
    candidate_head_frames = 0
    stable_head_state = "FRONT"

    left_ear_samples.clear()
    right_ear_samples.clear()

    print()
    print("===================================")
    print("DETECTION RESET")
    print("PERCLOS  -> 0.0%")
    print("STATUS   -> NORMAL")
    print("===================================")
    print()


# ============================================================
# HARDWARE
# ============================================================

button = Button(
    BUTTON_PIN,
    pull_up=True,
    bounce_time=0.15
)

buzzer = Buzzer(
    BUZZER_PIN
)

led = LED(LED_PIN)
led.off()

# Button callback is assigned after state variables are initialized.


# ============================================================
# CAMERA
# ============================================================

# USB webcam detected on the Raspberry Pi:
# /dev/video0 = 1080P Web Camera
CAMERA_DEVICE = "/dev/v4l/by-id/usb-SN0002_1080P_Web_Camera_SN0002-video-index0"
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

print("Initializing USB webcam...")
print(f"Camera device: {CAMERA_DEVICE}")

cap = cv2.VideoCapture(CAMERA_DEVICE, cv2.CAP_V4L2)

if not cap.isOpened():
    raise RuntimeError(
        f"Could not open USB webcam at {CAMERA_DEVICE}"
    )

# Request MJPEG from the webcam to reduce USB bandwidth and CPU load.
cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

# Read back the actual values reported by the webcam.
actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
actual_fps = cap.get(cv2.CAP_PROP_FPS)

print(
    f"Camera: USB webcam OK "
    f"({actual_width}x{actual_height} @ {actual_fps:.1f} FPS)"
)
print()

# Load the NCNN model once. Import/load errors disable only YOLO; the original
# MediaPipe + CNN + PERCLOS Vigil pipeline remains available.
yolo_detector = YOLO26NCNNWorker()
yolo_detector.start()

# Start browser dashboard in the background.
web_thread = threading.Thread(
    target=start_web_server,
    daemon=True
)
web_thread.start()



# ============================================================
# STATE VARIABLES
# ============================================================

history = deque()

closure_start_time = None

down_start_time = None

front_start_time = None

eyes_open_start_time = None
closure_event_registered = False

previous_status = "NORMAL"

current_status = "NORMAL"

# ------------------------------------------------------------
# LATCHED DROWSY STATE
# ------------------------------------------------------------
# Once DROWSY is detected, this remains True until the physical
# reset button is pressed. Eye recovery alone cannot clear it.
drowsy_latched = False
drowsy_trigger_time = None
alarm_escalated = False

# Short protection period after a manual reset so the same
# frame/condition does not immediately re-trigger the alarm.
MANUAL_RESET_COOLDOWN = 1.0
manual_reset_time = 0.0

# ------------------------------------------------------------
# SYSTEM MODE
# ------------------------------------------------------------
# Raspberry Pi can boot and keep the dashboard available in
# STANDBY mode. Detection starts only after the physical button
# is pressed.
system_running = False

# ------------------------------------------------------------
# MQTT HAZARD OUTPUT (Raspberry Pi -> ESP32-S3)
# ------------------------------------------------------------
MQTT_BROKER = "127.0.0.1"
MQTT_PORT = 1883
MQTT_TOPIC = "car/hazard"
mqtt_client = None
hazard_state = False


def _mqtt_on_connect(client, userdata, flags, rc, properties=None):
    """Publish the current safe/active hazard state after each connection."""
    if rc == 0:
        print("MQTT connected to local Mosquitto broker.")
        payload = "ON" if drowsy_latched else "OFF"
        client.publish(MQTT_TOPIC, payload, qos=1, retain=True)
        print(f"MQTT {MQTT_TOPIC} -> {payload}")
    else:
        print(f"MQTT connection failed (result code {rc}).")


def set_hazard_state(active):
    """Send hazard ON/OFF only when its requested state changes."""
    global hazard_state
    active = bool(active)
    if active == hazard_state:
        return

    hazard_state = active
    payload = "ON" if active else "OFF"

    if mqtt_client is None:
        print(f"MQTT unavailable; could not send hazard {payload}.")
        return

    try:
        info = mqtt_client.publish(MQTT_TOPIC, payload, qos=1, retain=True)
        if info.rc == mqtt.MQTT_ERR_SUCCESS:
            print(f"MQTT {MQTT_TOPIC} -> {payload}")
        else:
            print(f"MQTT publish queued/failed for hazard {payload} (rc={info.rc}).")
    except Exception as exc:
        print(f"MQTT publish error: {exc}")


if mqtt is not None:
    try:
        try:
            mqtt_client = mqtt.Client(
                mqtt.CallbackAPIVersion.VERSION1,
                client_id="raspberrypi-drowsiness"
            )
        except AttributeError:
            # Compatibility with paho-mqtt 1.x.
            mqtt_client = mqtt.Client(client_id="raspberrypi-drowsiness")

        mqtt_client.on_connect = _mqtt_on_connect
        mqtt_client.reconnect_delay_set(min_delay=1, max_delay=10)
        mqtt_client.connect_async(MQTT_BROKER, MQTT_PORT, keepalive=30)
        mqtt_client.loop_start()
        print(f"MQTT initializing: {MQTT_BROKER}:{MQTT_PORT}, topic={MQTT_TOPIC}")
    except Exception as exc:
        print(f"MQTT initialization failed: {exc}")
        mqtt_client = None
else:
    print("WARNING: paho-mqtt is not installed; hazard MQTT integration is disabled.")

# LED is OFF while the system is in STANDBY.
# Short button press starts/resets detection.
# Holding the button for 3 seconds stops detection.

# ------------------------------------------------------------
# SESSION ANALYTICS
# ------------------------------------------------------------
session_start_time = None
session_drowsy_count = 0
session_warning_count = 0
session_closure_count = 0
session_perclos_sum = 0.0
session_perclos_samples = 0
session_peak_perclos = 0.0
session_events = deque(maxlen=30)

# Adaptive eye-openness baseline for the MediaPipe sanity check.
left_ear_samples = deque(maxlen=EAR_BASELINE_SAMPLES)
right_ear_samples = deque(maxlen=EAR_BASELINE_SAMPLES)


def start_session_analytics():
    global session_start_time
    global session_drowsy_count
    global session_warning_count
    global session_closure_count
    global session_perclos_sum
    global session_perclos_samples
    global session_peak_perclos
    global session_events

    session_start_time = time.time()
    session_drowsy_count = 0
    session_warning_count = 0
    session_closure_count = 0
    session_perclos_sum = 0.0
    session_perclos_samples = 0
    session_peak_perclos = 0.0
    session_events.clear()
    db_create_session()


def add_session_event(event_type, reason):
    session_events.append({
        "type": event_type,
        "reason": reason,
        "time": time.strftime("%H:%M:%S"),
    })
    db_add_event(event_type, reason)


def register_drowsy_event(reason):
    global session_drowsy_count
    session_drowsy_count += 1
    add_session_event("DROWSY", reason)


def register_warning_event(reason):
    global session_warning_count
    session_warning_count += 1
    add_session_event("WARNING", reason)


# ============================================================
# HEAD STABILITY
# ============================================================

candidate_head_state = "FRONT"

candidate_head_frames = 0

stable_head_state = "FRONT"

# Horizontal direction has its own stabilization counter.
# This prevents a single LEFT/RIGHT frame from immediately
# becoming HEAD TURNED.
candidate_horizontal_state = "FRONT"
candidate_horizontal_frames = 0
stable_horizontal_state = "FRONT"

# Jumlah frame CNN valid setelah kembali FRONT.
eye_cnn_warmup_frames = 0

# Time when a face first appears. Used for initial stabilization.
face_detected_start_time = None


# ============================================================
# BUTTON CONTROL
# ============================================================

# Hold the button for 3 seconds to stop detection.
BUTTON_HOLD_TIME = 3.0
button_hold_triggered = False


def handle_button_pressed():
    global button_hold_triggered

    # Only mark the beginning of a press here.
    # Short-press behavior is handled on release so a 3-second hold
    # can be distinguished from a normal click.
    button_hold_triggered = False


def handle_button_held():
    global system_running
    global button_hold_triggered

    button_hold_triggered = True

    if system_running:
        db_update_session_metrics(force=True)
        db_finalize_session("COMPLETED")
        system_running = False
        set_hazard_state(False)
        buzzer.off()
        led.off()

        print()
        print("===================================")
        print("DETECTION STOPPED")
        print("SYSTEM  -> STANDBY")
        print("LED GPIO22 -> OFF")
        print("===================================")
        print()


def handle_button_released():
    global system_running

    # If the 3-second hold already stopped the system, do not
    # execute the short-press action as well.
    if button_hold_triggered:
        return

    if not system_running:
        system_running = True
        led.on()
        start_session_analytics()

        # Start with a clean detection state.
        reset_detection()

        print()
        print("===================================")
        print("DETECTION STARTED")
        print("SYSTEM  -> RUNNING")
        print("LED GPIO22 -> ON")
        print("===================================")
        print()
    else:
        # Short press while running = reset DROWSY/detection state.
        # It does NOT stop the system.
        reset_detection()


button.when_pressed = handle_button_pressed
button.when_held = handle_button_held
button.when_released = handle_button_released


# ============================================================
# FPS
# ============================================================

fps = 0.0

fps_counter = 0

fps_start_time = time.time()


# ============================================================
# ALARM STATE
# ============================================================

warning_alarm_state = False

# Shared toggle timer for WARNING and latched DROWSY alarms.
last_warning_toggle = time.time()


# ============================================================
# START
# ============================================================

print("==============================================")
print(" DROWSINESS DETECTION")
print("==============================================")
print("Camera : USB Webcam")
print("Button : GPIO17 / Pin 11")
print("Buzzer : GPIO27 / Pin 13")
print()
print("PERCLOS:")
print("  < 35%       -> NORMAL")
print("  35% - <50%  -> WARNING")
print("  >= 50%      -> DROWSY")
print()
print("Eye closure >= 1 sec -> DROWSY")
print("Head DOWN >= 5 sec   -> WARNING")
print("Head DOWN >= 10 sec  -> DROWSY")
print()
print("WARNING -> intermittent alarm")
print("DROWSY  -> latched alarm")
print(f"DROWSY reset grace period -> {DROWSY_RESET_TIMEOUT:.0f} sec")
print("After timeout -> buzzer frequency increases")
print()
print("SYSTEM starts in STANDBY.")
print("Press physical button to START detection.")
print("When RUNNING, press the same button to RESET DROWSY.")
print("Ctrl+C to stop.")
print("==============================================")
print()


# ============================================================
# MAIN LOOP
# ============================================================

try:

    while True:

        # ----------------------------------------------------
        # Capture frame
        # ----------------------------------------------------

        # OpenCV/V4L2 returns USB webcam frames as BGR.
        ret, frame = cap.read()

        if not ret or frame is None:
            continue

        # YOLO receives a copied, untouched BGR frame. It runs at a capped
        # rate in its own thread; the camera/main thread never waits for it.
        yolo_detector.submit(frame)
        yolo_payload, yolo_detections = yolo_detector.snapshot()

        # ========================================================
        # STANDBY MODE
        # ========================================================
        # Keep the camera stream and web dashboard alive, but do
        # not run MediaPipe/CNN/buzzer logic until the button is
        # pressed.
        if not system_running:
            now = time.time()

            buzzer.off()
            led.off()
            warning_alarm_state = False
            last_warning_toggle = now

            current_status = "STANDBY"

            display_frame = draw_yolo_overlay(frame, yolo_detections)
            ok, encoded_frame = cv2.imencode(
                ".jpg",
                display_frame,
                [cv2.IMWRITE_JPEG_QUALITY, 80]
            )

            if ok:
                with web_lock:
                    latest_frame_jpeg = encoded_frame.tobytes()

                    latest_status.update({
                        "status": "STANDBY",
                        "head": "PRESS BUTTON",
                        "horizontal_deviation": 0.0,
                        "vertical_deviation": 0.0,
                        "left_eye": "N/A",
                        "left_confidence": 0.0,
                        "right_eye": "N/A",
                        "right_confidence": 0.0,
                        "face_brightness": 0.0,
                        "left_eye_brightness": 0.0,
                        "right_eye_brightness": 0.0,
                        "eye": "N/A",
                        "closed_duration": 0.0,
                        "perclos": 0.0,
                        "drowsy_latched": False,
                        "drowsy_elapsed": 0.0,
                        "reset_remaining": 0.0,
                        "alarm_escalated": False,
                        "stabilizing_remaining": 0.0,
                        "fps": 0.0,
                        "system_running": False,
                        "session_elapsed": 0.0,
                        "drowsy_count": 0,
                        "warning_count": 0,
                        "closure_count": 0,
                        "avg_perclos": 0.0,
                        "peak_perclos": 0.0,
                        "events": [],
                        **yolo_payload,
                    })

            time.sleep(0.03)
            continue

        # MediaPipe and the eye-CNN use RGB.
        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        # ----------------------------------------------------
        # MediaPipe image
        # ----------------------------------------------------

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=frame_rgb
        )

        detection_result = (
            landmarker.detect(mp_image)
        )


        # ----------------------------------------------------
        # DEFAULT VALUES
        # ----------------------------------------------------

        head_text = "NO FACE"

        horizontal_deviation = 0.0

        vertical_deviation = 0.0

        left_state = None
        right_state = None

        left_confidence = 0.0
        right_confidence = 0.0

        face_brightness = 0.0
        left_eye_brightness = 0.0
        right_eye_brightness = 0.0
        left_eye_quality = "N/A"
        right_eye_quality = "N/A"
        left_eye_processing = "ORIGINAL"
        right_eye_processing = "ORIGINAL"
        left_eye_enhanced_brightness = left_eye_brightness
        right_eye_enhanced_brightness = right_eye_brightness
        left_eye_contrast = 0.0
        right_eye_contrast = 0.0
        left_eye_enhanced_contrast = left_eye_contrast
        right_eye_enhanced_contrast = right_eye_contrast
        left_eye_ear = 0.0
        right_eye_ear = 0.0

        perclos = calculate_perclos(history)
        perclos_observation_valid = False

        closure_duration = 0.0

        down_duration = 0.0


        # ====================================================
        # FACE DETECTED
        # ====================================================

        if detection_result.face_landmarks:

            face_landmarks = (
                detection_result.face_landmarks[0]
            )

            landmarks = face_landmarks

            # ------------------------------------------------
            # Start/restart initial face stabilization timer
            # ------------------------------------------------

            if face_detected_start_time is None:

                face_detected_start_time = time.time()

                candidate_head_state = "FRONT"
                candidate_head_frames = 0
                stable_head_state = "FRONT"

                candidate_horizontal_state = "FRONT"
                candidate_horizontal_frames = 0
                stable_horizontal_state = "FRONT"

                history.clear()

                perclos = 0.0
                closure_start_time = None
                eyes_open_start_time = None
                down_start_time = None
                front_start_time = None
                eye_cnn_warmup_frames = 0

            face_stable_duration = (
                time.time()
                -
                face_detected_start_time
            )

            # Measure brightness even during stabilization.
            face_brightness = get_face_brightness(
                frame_rgb,
                landmarks
            )

            # ------------------------------------------------
            # HEAD ORIENTATION
            # ------------------------------------------------

            (
                horizontal_deviation,
                vertical_deviation,
                horizontal_state,
                vertical_state
            ) = get_head_orientation(
                landmarks
            )

            # =================================================
            # INITIAL STABILIZATION
            # =================================================

            if face_stable_duration < INITIAL_STABLE_TIME:

                if drowsy_latched:

                    current_status = "DROWSY"

                else:

                    current_status = "STABILIZING"

                head_text = "STABILIZING"

                history.clear()

                perclos = 0.0
                closure_start_time = None
                eyes_open_start_time = None
                down_start_time = None
                front_start_time = None
                eye_cnn_warmup_frames = 0

                candidate_head_state = "FRONT"
                candidate_head_frames = 0
                stable_head_state = "FRONT"

                candidate_horizontal_state = "FRONT"
                candidate_horizontal_frames = 0
                stable_horizontal_state = "FRONT"

            else:

                # =================================================
                # HORIZONTAL HEAD STABILITY
                # =================================================
                # LEFT/RIGHT sekarang harus konsisten beberapa
                # frame, sama seperti UP/DOWN.

                # ----------------------------------------------------
                # Horizontal state dengan hysteresis.
                # Jika masih berada di area antara EXIT dan ENTER,
                # pertahankan state HEAD TURNED yang sudah stabil.
                # ----------------------------------------------------
                if stable_horizontal_state == "LEFT":
                    if horizontal_deviation < -HEAD_TURN_EXIT_DEVIATION:
                        horizontal_state_for_stability = "LEFT"
                    elif abs(horizontal_deviation) <= HEAD_TURN_EXIT_DEVIATION:
                        horizontal_state_for_stability = "FRONT"
                    else:
                        horizontal_state_for_stability = "LEFT"

                elif stable_horizontal_state == "RIGHT":
                    if horizontal_deviation > HEAD_TURN_EXIT_DEVIATION:
                        horizontal_state_for_stability = "RIGHT"
                    elif abs(horizontal_deviation) <= HEAD_TURN_EXIT_DEVIATION:
                        horizontal_state_for_stability = "FRONT"
                    else:
                        horizontal_state_for_stability = "RIGHT"

                else:
                    horizontal_state_for_stability = horizontal_state

                if horizontal_state_for_stability == candidate_horizontal_state:

                    candidate_horizontal_frames += 1

                else:

                    candidate_horizontal_state = horizontal_state_for_stability

                    candidate_horizontal_frames = 1


                if (
                    candidate_horizontal_frames
                    >= HEAD_DIRECTION_CONFIRM_FRAMES
                ):

                    stable_horizontal_state = (
                        candidate_horizontal_state
                    )


                # =================================================
                # LEFT / RIGHT
                # =================================================

                if stable_horizontal_state != "FRONT":

                    if stable_horizontal_state == "LEFT":

                        head_text = "HEAD LEFT"

                    else:

                        head_text = "HEAD RIGHT"

                    current_status = (
                        "DROWSY"
                        if drowsy_latched
                        else "HEAD TURNED"
                    )

                    history.clear()

                    perclos = 0.0
                    closure_start_time = None
                    eyes_open_start_time = None
                    down_start_time = None
                    front_start_time = None
                    eye_cnn_warmup_frames = 0

                    # Do not run eye detection while looking sideways.

                else:

                    # =================================================
                    # VERTICAL HEAD STABILITY
                    # =================================================

                    if vertical_state == candidate_head_state:

                        candidate_head_frames += 1

                    else:

                        candidate_head_state = (
                            vertical_state
                        )

                        candidate_head_frames = 1


                    if (
                        candidate_head_frames
                        >= HEAD_DIRECTION_CONFIRM_FRAMES
                    ):

                        stable_head_state = (
                            candidate_head_state
                        )


                    # =================================================
                    # HEAD UP
                    # =================================================

                    if stable_head_state == "UP":

                        head_text = "HEAD UP"

                        current_status = (
                            "DROWSY"
                            if drowsy_latched
                            else "HEAD UP"
                        )

                        history.clear()

                        perclos = 0.0

                        closure_start_time = None
                        eyes_open_start_time = None
                        down_start_time = None
                        front_start_time = None


                    # =================================================
                    # HEAD DOWN
                    # =================================================

                    elif stable_head_state == "DOWN":

                        head_text = "HEAD DOWN"

                        front_start_time = None

                        if down_start_time is None:

                            down_start_time = time.time()

                        down_duration = (
                            time.time()
                            -
                            down_start_time
                        )

                        # Eye detection is disabled while DOWN.
                        history.clear()
                        perclos = 0.0

                        closure_start_time = None
                        eyes_open_start_time = None

                        detected_status = get_final_status(
                            perclos=0.0,
                            closure_duration=0.0,
                            down_duration=down_duration
                        )

                        now = time.time()

                        if (
                            detected_status == "DROWSY"
                            and
                            not drowsy_latched
                            and
                            now - manual_reset_time
                            >= MANUAL_RESET_COOLDOWN
                        ):

                            drowsy_latched = True
                            drowsy_trigger_time = now
                            alarm_escalated = False
                            set_hazard_state(True)
                            register_drowsy_event("Long closure / PERCLOS / head-down")

                            print()
                            print(
                                "!!! DROWSY DETECTED - ALARM LATCHED !!!"
                            )
                            print(
                                f"Press reset button within "
                                f"{DROWSY_RESET_TIMEOUT:.0f} seconds."
                            )

                        current_status = (
                            "DROWSY"
                            if drowsy_latched
                            else detected_status
                        )


                    # =================================================
                    # FRONT
                    # =================================================

                    else:

                        head_text = "FRONT"

                        down_start_time = None

                        # ------------------------------------------------
                        # Front stabilization
                        # ------------------------------------------------

                        if front_start_time is None:

                            front_start_time = time.time()

                        front_duration = (
                            time.time()
                            -
                            front_start_time
                        )

                        if (
                            front_duration
                            < FRONT_STABLE_TIME
                        ):

                            current_status = (
                                "DROWSY"
                                if drowsy_latched
                                else "STABILIZING"
                            )

                            history.clear()

                            perclos = 0.0

                            closure_start_time = None
                            eyes_open_start_time = None
                            eye_cnn_warmup_frames = 0

                        else:

                            # =========================================
                            # EYE CROPS
                            # =========================================

                            left_crop, _ = (
                                get_eye_crop(
                                    frame_rgb,
                                    landmarks,
                                    LEFT_EYE
                                )
                            )

                            right_crop, _ = (
                                get_eye_crop(
                                    frame_rgb,
                                    landmarks,
                                    RIGHT_EYE
                                )
                            )

                            # Diagnose the exact eye crops used by the CNN.
                            # Keep the original measurements for the dashboard.
                            left_metrics = calculate_eye_quality(left_crop)
                            right_metrics = calculate_eye_quality(right_crop)

                            left_eye_brightness = left_metrics["brightness"]
                            right_eye_brightness = right_metrics["brightness"]
                            left_eye_contrast = left_metrics["contrast"]
                            right_eye_contrast = right_metrics["contrast"]
                            left_eye_quality = left_metrics["quality"]
                            right_eye_quality = right_metrics["quality"]

                            # =========================================
                            # V6 ADAPTIVE LOW-LIGHT ENHANCEMENT
                            # =========================================
                            left_cnn_crop = left_crop
                            right_cnn_crop = right_crop
                            left_eye_processing = "ORIGINAL"
                            right_eye_processing = "ORIGINAL"

                            left_eye_enhanced_brightness = left_metrics["brightness"]
                            right_eye_enhanced_brightness = right_metrics["brightness"]
                            left_eye_enhanced_contrast = left_metrics["contrast"]
                            right_eye_enhanced_contrast = right_metrics["contrast"]

                            if left_eye_quality in ("LOW LIGHT", "LOW CONTRAST"):
                                enhanced_left = enhance_low_light_eye(left_crop)
                                enhanced_left_metrics = calculate_eye_quality(enhanced_left)
                                left_eye_enhanced_brightness = enhanced_left_metrics["brightness"]
                                left_eye_enhanced_contrast = enhanced_left_metrics["contrast"]

                                if (
                                    enhanced_left_metrics["brightness"] >= LOW_LIGHT_ENHANCE_MIN_MEAN
                                    and enhanced_left_metrics["contrast"] >= LOW_LIGHT_ENHANCE_MIN_CONTRAST
                                    and enhanced_left_metrics["sharpness"] >= LOW_LIGHT_ENHANCE_MIN_SHARPNESS
                                    and enhanced_left_metrics["bright_ratio"] <= MAX_BRIGHT_PIXEL_RATIO
                                ):
                                    left_cnn_crop = enhanced_left
                                    left_eye_processing = "ENHANCED V6"
                                    left_eye_quality = "ENHANCED LOW LIGHT"
                                else:
                                    left_eye_processing = "ENHANCEMENT FAILED"
                                    left_eye_quality = "LOW LIGHT" if enhanced_left_metrics["brightness"] < MIN_EYE_BRIGHTNESS or enhanced_left_metrics["dark_ratio"] > MAX_DARK_PIXEL_RATIO else "LOW CONTRAST"

                            if right_eye_quality in ("LOW LIGHT", "LOW CONTRAST"):
                                enhanced_right = enhance_low_light_eye(right_crop)
                                enhanced_right_metrics = calculate_eye_quality(enhanced_right)
                                right_eye_enhanced_brightness = enhanced_right_metrics["brightness"]
                                right_eye_enhanced_contrast = enhanced_right_metrics["contrast"]

                                if (
                                    enhanced_right_metrics["brightness"] >= LOW_LIGHT_ENHANCE_MIN_MEAN
                                    and enhanced_right_metrics["contrast"] >= LOW_LIGHT_ENHANCE_MIN_CONTRAST
                                    and enhanced_right_metrics["sharpness"] >= LOW_LIGHT_ENHANCE_MIN_SHARPNESS
                                    and enhanced_right_metrics["bright_ratio"] <= MAX_BRIGHT_PIXEL_RATIO
                                ):
                                    right_cnn_crop = enhanced_right
                                    right_eye_processing = "ENHANCED V6"
                                    right_eye_quality = "ENHANCED LOW LIGHT"
                                else:
                                    right_eye_processing = "ENHANCEMENT FAILED"
                                    right_eye_quality = "LOW LIGHT" if enhanced_right_metrics["brightness"] < MIN_EYE_BRIGHTNESS or enhanced_right_metrics["dark_ratio"] > MAX_DARK_PIXEL_RATIO else "LOW CONTRAST"

                            # MediaPipe landmark geometry is used as a second
                            # sanity signal against lighting-induced CNN errors.
                            left_eye_ear = get_eye_aspect_ratio(landmarks, LEFT_EYE)
                            right_eye_ear = get_eye_aspect_ratio(landmarks, RIGHT_EYE)

                            # Build an adaptive OPEN baseline while the driver is
                            # in stable FRONT. This is intentionally collected
                            # before trusting CNN for drowsiness.
                            if left_eye_quality == "GOOD" and left_eye_ear > 0.12:
                                left_ear_samples.append(left_eye_ear)
                            if right_eye_quality == "GOOD" and right_eye_ear > 0.12:
                                right_ear_samples.append(right_eye_ear)

                            left_ear_baseline = (
                                float(np.median(left_ear_samples))
                                if left_ear_samples else EAR_MIN_OPEN_FALLBACK
                            )
                            right_ear_baseline = (
                                float(np.median(right_ear_samples))
                                if right_ear_samples else EAR_MIN_OPEN_FALLBACK
                            )

                            left_ear_open_threshold = max(
                                EAR_MIN_OPEN_FALLBACK,
                                left_ear_baseline * EAR_CLOSED_RATIO
                            )
                            right_ear_open_threshold = max(
                                EAR_MIN_OPEN_FALLBACK,
                                right_ear_baseline * EAR_CLOSED_RATIO
                            )

                            # =========================================
                            # LIGHTING QUALITY GATE
                            # =========================================
                            # Jangan memasukkan prediksi CNN ke PERCLOS
                            # ketika eye crop terlalu gelap/terang.
                            # Face detection masih boleh tetap aktif.
                            eye_brightness_values = (
                                left_eye_brightness,
                                right_eye_brightness
                            )

                            severe_quality_labels = {
                                "LOW LIGHT",
                                "LOW CONTRAST",
                                "BLURRY",
                                "OVEREXPOSED",
                            }

                            lighting_ok = (
                                left_eye_quality not in severe_quality_labels
                                and right_eye_quality not in severe_quality_labels
                            )

                            if not lighting_ok:

                                eye_cnn_warmup_frames = 0
                                history.clear()
                                perclos = 0.0
                                closure_start_time = None
                                eyes_open_start_time = None

                                if "LOW LIGHT" in (left_eye_quality, right_eye_quality):
                                    current_status = (
                                        "DROWSY" if drowsy_latched else "LOW LIGHT"
                                    )
                                    head_text = "LOW LIGHT - INSUFFICIENT DETAIL"
                                elif "OVEREXPOSED" in (left_eye_quality, right_eye_quality):
                                    current_status = (
                                        "DROWSY" if drowsy_latched else "TOO BRIGHT"
                                    )
                                    head_text = "TOO BRIGHT"
                                else:
                                    current_status = (
                                        "DROWSY" if drowsy_latched else "STABILIZING"
                                    )
                                    head_text = "EYE QUALITY CHECK"

                            else:

                                # =========================================
                                # CNN
                                # =========================================

                                left_state, left_confidence = (
                                    predict_eye(
                                        left_cnn_crop
                                    )
                                )

                                right_state, right_confidence = (
                                    predict_eye(
                                        right_cnn_crop
                                    )
                                )

                                # =========================================
                                # LANDMARK SANITY CHECK
                                # =========================================
                                # If CNN says CLOSED but MediaPipe geometry clearly
                                # indicates an open eye, reject the lighting-induced
                                # false CLOSED result. Real closed eyes should have
                                # a substantially lower EAR.
                                if (
                                    left_state == "CLOSED"
                                    and left_eye_ear >= left_ear_open_threshold
                                ):
                                    left_state = "OPEN"
                                    left_confidence = max(0.0, 1.0 - left_confidence)

                                if (
                                    right_state == "CLOSED"
                                    and right_eye_ear >= right_ear_open_threshold
                                ):
                                    right_state = "OPEN"
                                    right_confidence = max(0.0, 1.0 - right_confidence)

                                # =========================================
                                # EYE STATE
                                # =========================================

                                if (
                                    left_state is not None
                                    and
                                    right_state is not None
                                ):

                                    # Warm-up setelah kembali FRONT.
                                    # Selama beberapa frame pertama, CNN hanya
                                    # dipakai untuk memastikan crop sudah stabil;
                                    # belum boleh mempengaruhi PERCLOS/closure timer.
                                    eye_cnn_warmup_frames += 1

                                    if eye_cnn_warmup_frames < EYE_CNN_WARMUP_FRAMES:
                                        history.clear()
                                        perclos = 0.0
                                        closure_start_time = None
                                        eyes_open_start_time = None
                                        current_status = (
                                            "DROWSY" if drowsy_latched else "STABILIZING"
                                        )
                                        head_text = "FRONT - EYE STABILIZING"

                                        # Jangan masukkan frame warm-up ke PERCLOS.
                                        left_state = None
                                        right_state = None

                                    # Default values for frames where eye CNN
                                    # is intentionally skipped (warm-up / bad lighting).
                                    both_closed = False
                                    both_open = False
                                    eyes_valid = (
                                        left_state is not None
                                        and right_state is not None
                                    )
                                    perclos_observation_valid = eyes_valid

                                    if eyes_valid:
                                        both_closed = (
                                            left_state == "CLOSED"
                                            and right_state == "CLOSED"
                                        )

                                        both_open = (
                                            left_state == "OPEN"
                                            and right_state == "OPEN"
                                        )

                                    now = time.time()

                                    # =====================================
                                    # PERCLOS HISTORY
                                    # =====================================
                                    # Do NOT insert a fake OPEN frame when the
                                    # eye CNN was skipped. Keep the previous
                                    # PERCLOS history intact instead.
                                    if eyes_valid:
                                        history.append(
                                            (
                                                now,
                                                both_closed
                                            )
                                        )

                                    while (
                                        history
                                        and
                                        now - history[0][0]
                                        > PERCLOS_WINDOW
                                    ):

                                        history.popleft()


                                    perclos = (
                                        calculate_perclos(
                                            history
                                        )
                                    )


                                    # =====================================
                                    # EYE CLOSURE TIMER
                                    # =====================================

                                    if both_closed:

                                        eyes_open_start_time = None

                                        if closure_start_time is None:

                                            closure_start_time = now

                                        closure_duration = (
                                            now
                                            -
                                            closure_start_time
                                        )

                                    else:

                                        closure_duration = 0.0
                                        closure_start_time = None


                                    # =====================================
                                    # EYES OPEN
                                    # =====================================

                                    if both_open:

                                        closure_event_registered = False

                                        if eyes_open_start_time is None:

                                            eyes_open_start_time = now

                                    else:

                                        eyes_open_start_time = None


                                    # =====================================
                                    # FINAL DETECTION STATUS
                                    # =====================================

                                    if (
                                        closure_duration >= LONG_CLOSURE_THRESHOLD
                                        and not closure_event_registered
                                    ):
                                        session_closure_count += 1
                                        closure_event_registered = True
                                        add_session_event(
                                            "WARNING",
                                            f"Long eye closure ({closure_duration:.1f}s)"
                                        )

                                    detected_status = get_final_status(
                                        perclos,
                                        closure_duration,
                                        0.0
                                    )

                                    if (
                                        detected_status == "DROWSY"
                                        and
                                        not drowsy_latched
                                        and
                                        now - manual_reset_time
                                        >= MANUAL_RESET_COOLDOWN
                                    ):

                                        drowsy_latched = True
                                        drowsy_trigger_time = now
                                        alarm_escalated = False
                                        set_hazard_state(True)
                                        register_drowsy_event("Long closure / PERCLOS")

                                        print()
                                        print(
                                            "!!! DROWSY DETECTED - ALARM LATCHED !!!"
                                        )
                                        print(
                                            f"Press reset button within "
                                            f"{DROWSY_RESET_TIMEOUT:.0f} seconds."
                                        )


                                    # Once latched, opening the eyes,
                                    # looking elsewhere, or losing the face
                                    # cannot clear DROWSY.
                                    if drowsy_latched:

                                        current_status = "DROWSY"

                                    else:

                                        current_status = detected_status


        # ====================================================
        # NO FACE
        # ====================================================

        else:

            head_text = "NO FACE"

            # Losing the face must not clear a latched DROWSY alarm.
            current_status = (
                "DROWSY"
                if drowsy_latched
                else "NO FACE"
            )

            # A new face must go through initial stabilization again.
            face_detected_start_time = None

            history.clear()
            perclos = 0.0

            closure_start_time = None
            eyes_open_start_time = None
            closure_event_registered = False
            down_start_time = None
            front_start_time = None
            eye_cnn_warmup_frames = 0

            candidate_head_state = "FRONT"
            candidate_head_frames = 0
            stable_head_state = "FRONT"

            candidate_horizontal_state = "FRONT"
            candidate_horizontal_frames = 0
            stable_horizontal_state = "FRONT"


                # ====================================================
        # LATCHED DROWSY TIMER / ESCALATION
        # ====================================================

        now = time.time()

        if drowsy_latched:

            current_status = "DROWSY"

            if drowsy_trigger_time is not None:
                drowsy_elapsed = now - drowsy_trigger_time

                if drowsy_elapsed >= DROWSY_RESET_TIMEOUT:
                    alarm_escalated = True
                else:
                    alarm_escalated = False
            else:
                drowsy_elapsed = 0.0

        else:
            drowsy_elapsed = 0.0
            alarm_escalated = False


        # ====================================================
        # ALARM
        # ====================================================

        # IMPORTANT:
        # DROWSY is no longer a continuous buzzer because we want
        # a clear difference between the initial 5-second phase
        # and the escalated phase. Both phases remain latched.

        if current_status == "DROWSY":

            if alarm_escalated:
                beep_on_time = DROWSY_ESCALATED_BEEP_ON_TIME
                beep_off_time = DROWSY_ESCALATED_BEEP_OFF_TIME
            else:
                beep_on_time = DROWSY_INITIAL_BEEP_ON_TIME
                beep_off_time = DROWSY_INITIAL_BEEP_OFF_TIME

            if warning_alarm_state:
                # Currently ON
                if now - last_warning_toggle >= beep_on_time:
                    buzzer.off()
                    warning_alarm_state = False
                    last_warning_toggle = now
            else:
                # Currently OFF
                if now - last_warning_toggle >= beep_off_time:
                    buzzer.on()
                    warning_alarm_state = True
                    last_warning_toggle = now

        elif current_status == "WARNING":

            if warning_alarm_state:

                # Currently ON
                if (
                    now - last_warning_toggle
                    >= WARNING_BEEP_ON_TIME
                ):

                    buzzer.off()

                    warning_alarm_state = False

                    last_warning_toggle = now

            else:

                # Currently OFF
                if (
                    now - last_warning_toggle
                    >= WARNING_BEEP_OFF_TIME
                ):

                    buzzer.on()

                    warning_alarm_state = True

                    last_warning_toggle = now


        # ----------------------------------------------------
        # NORMAL = BUZZER OFF
        # ----------------------------------------------------

        else:

            buzzer.off()

            warning_alarm_state = False

            last_warning_toggle = now


        # ====================================================
        # SAVE PREVIOUS STATUS
        # ====================================================

        # Count WARNING transitions only once per warning episode.
        if (
            current_status == "WARNING"
            and previous_status != "WARNING"
            and not drowsy_latched
        ):
            register_warning_event("Drowsiness warning threshold")

        previous_status = current_status


        # ====================================================
        # FPS
        # ====================================================

        fps_counter += 1

        elapsed = (
            time.time()
            -
            fps_start_time
        )

        if elapsed >= 1.0:

            fps = (
                fps_counter /
                elapsed
            )

            fps_counter = 0

            fps_start_time = time.time()


        # ====================================================
        # SESSION ANALYTICS UPDATE
        # ====================================================

        if system_running and perclos_observation_valid:
            session_perclos_sum += float(perclos)
            session_perclos_samples += 1
            session_peak_perclos = max(session_peak_perclos, float(perclos))

        avg_perclos = (
            session_perclos_sum / session_perclos_samples
            if session_perclos_samples > 0 else 0.0
        )

        session_elapsed = (
            time.time() - session_start_time
            if system_running and session_start_time is not None
            else 0.0
        )

        # Persist current session metrics periodically so a sudden
        # power loss still leaves useful progress in the database.
        db_update_session_metrics()

        # ====================================================
        # WEB DASHBOARD UPDATE
        # ====================================================

        # Draw YOLO boxes on a display copy after MediaPipe/CNN/PERCLOS have
        # finished with the untouched source frame.
        yolo_payload, yolo_detections = yolo_detector.snapshot()
        display_frame = draw_yolo_overlay(frame, yolo_detections)

        # Convert the annotated BGR copy to JPEG for browser streaming.
        ok, encoded_frame = cv2.imencode(
            ".jpg",
            display_frame,
            [cv2.IMWRITE_JPEG_QUALITY, 80]
        )

        if ok:
            with web_lock:
                latest_frame_jpeg = encoded_frame.tobytes()

                latest_status.update({
                    "status": current_status,
                    "head": head_text,
                    "horizontal_deviation": horizontal_deviation,
                    "vertical_deviation": vertical_deviation,
                    "left_eye": left_state if left_state is not None else "N/A",
                    "left_confidence": left_confidence,
                    "right_eye": right_state if right_state is not None else "N/A",
                    "right_confidence": right_confidence,
                    "face_brightness": face_brightness,
                    "left_eye_brightness": left_eye_brightness,
                    "right_eye_brightness": right_eye_brightness,
                    "left_eye_original_brightness": left_eye_brightness,
                    "right_eye_original_brightness": right_eye_brightness,
                    "left_eye_enhanced_brightness": left_eye_enhanced_brightness,
                    "right_eye_enhanced_brightness": right_eye_enhanced_brightness,
                    "left_eye_contrast": left_eye_contrast,
                    "right_eye_contrast": right_eye_contrast,
                    "left_eye_enhanced_contrast": left_eye_enhanced_contrast,
                    "right_eye_enhanced_contrast": right_eye_enhanced_contrast,
                    "left_eye_processing": left_eye_processing,
                    "right_eye_processing": right_eye_processing,
                    "left_eye_quality": left_eye_quality,
                    "right_eye_quality": right_eye_quality,
                    "left_eye_ear": left_eye_ear,
                    "right_eye_ear": right_eye_ear,
                    "eye": "CLOSED" if closure_duration > 0 else "OPEN",
                    "closed_duration": closure_duration,
                    "perclos": perclos,
                    "drowsy_latched": drowsy_latched,
                    "drowsy_elapsed": drowsy_elapsed,
                    "reset_remaining": max(
                        0.0,
                        DROWSY_RESET_TIMEOUT - drowsy_elapsed
                    ) if drowsy_latched else 0.0,
                    "alarm_escalated": alarm_escalated,
                    "stabilizing_remaining": (
                        max(
                            0.0,
                            INITIAL_STABLE_TIME
                            - (
                                time.time()
                                - face_detected_start_time
                            )
                        )
                        if (
                            face_detected_start_time is not None
                            and current_status == "STABILIZING"
                        )
                        else 0.0
                    ),
                    "fps": fps,
                    "system_running": system_running,
                    "session_elapsed": session_elapsed,
                    "drowsy_count": session_drowsy_count,
                    "warning_count": session_warning_count,
                    "closure_count": session_closure_count,
                    "avg_perclos": avg_perclos,
                    "peak_perclos": session_peak_perclos,
                    "events": list(session_events),
                    **yolo_payload,
                })

        # ====================================================
        # HEADLESS TERMINAL OUTPUT
        # ====================================================

        left_text = "N/A"

        right_text = "N/A"

        if left_state is not None:

            left_text = (
                f"{left_state}"
                f"({left_confidence:.2f})"
            )

        if right_state is not None:

            right_text = (
                f"{right_state}"
                f"({right_confidence:.2f})"
            )


        print(
            f"\r"
            f"HEAD={head_text:<11} "
            f"H={horizontal_deviation:+.2f} "
            f"V={vertical_deviation:+.2f} "
            f"LEFT={left_text:<14} "
            f"RIGHT={right_text:<14} "
            f"LQ={left_eye_quality:<19} "
            f"RQ={right_eye_quality:<19} "
            f"EAR={left_eye_ear:.3f}/{right_eye_ear:.3f} "
            f"EYE={'CLOSED' if closure_duration > 0 else 'OPEN':<6} "
            f"CLOSED={closure_duration:.2f}s "
            f"PERCLOS={perclos:5.1f}% "
            f"STATUS={current_status:<7} "
            f"ALARM={'FAST' if alarm_escalated else ('LATCH' if drowsy_latched else 'OFF'):<5} "
            f"RESET={max(0.0, DROWSY_RESET_TIMEOUT - drowsy_elapsed):4.1f}s "
            f"FPS={fps:4.1f}",
            end="",
            flush=True
        )


# ============================================================
# CLEANUP
# ============================================================

except KeyboardInterrupt:

    print()
    print()
    print("Stopping drowsiness detection...")


finally:

    # If the process exits while a session is still running, mark it
    # as interrupted. This is also safe if the service is restarted.
    if current_db_session_id is not None:
        db_update_session_metrics(force=True)
        db_finalize_session("INTERRUPTED")

    set_hazard_state(False)
    if mqtt_client is not None:
        try:
            if mqtt_client.is_connected():
                mqtt_client.publish(MQTT_TOPIC, "OFF", qos=1, retain=True).wait_for_publish(timeout=2.0)
            mqtt_client.loop_stop()
            mqtt_client.disconnect()
        except Exception as exc:
            print(f"MQTT shutdown warning: {exc}")

    buzzer.off()
    led.off()

    button.close()

    buzzer.close()

    yolo_detector.stop()

    cap.release()

    landmarker.close()

    print("Drowsiness detection stopped.")
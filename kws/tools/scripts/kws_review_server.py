#!/usr/bin/env python3
"""Review UI for KWS detections made by kws_detect_file.py. Standard library only.

    .venv-kws/bin/python -I kws/tools/scripts/kws_review_server.py --port 8765      # then open http://<host>:8765

Lists the events of a session, plays each clip, and saves the human verdict (TP / FP / TN / FN + note)
to <root>/<session>/labels.json for later checking. Binds 0.0.0.0 with NO authentication: LAN use only.
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "kws/dataset/review_sessions"
NAME = re.compile(r"[A-Za-z0-9._-]+")
LABELS = {"TP", "FP", "TN", "FN", ""}
LOCK = threading.Lock()

PAGE = r"""<!doctype html><html lang="th"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>KWS review</title>
<style>
body{font-family:system-ui,sans-serif;margin:16px;background:#f6f7f9;color:#1b1f24}
h1{font-size:18px;margin:0 0 8px} .bar{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:10px}
select,input,button{font:inherit;padding:4px 8px} table{border-collapse:collapse;width:100%;background:#fff}
th,td{border-bottom:1px solid #e3e6ea;padding:6px 8px;text-align:left;vertical-align:middle;font-size:14px}
th{background:#eef0f3;position:sticky;top:0} audio{height:32px;width:230px}
.det{color:#0a7a33;font-weight:600} .miss{color:#8a6100} .lab button{margin-right:3px;border:1px solid #b8bec6;background:#fff;border-radius:4px;cursor:pointer}
.lab button.on{color:#fff;border-color:transparent} .TP.on{background:#0a7a33}.FP.on{background:#c0392b}.TN.on{background:#52606d}.FN.on{background:#b9770e}
.note{width:160px} .sum{font-size:14px;color:#444} tr.done{background:#fafcfa} small{color:#667}
</style></head><body>
<h1>KWS v4 — ตรวจผลการ detect</h1>
<div class="bar">Session <select id="ses"></select>
 แสดง <select id="flt"><option value="all">ทั้งหมด</option><option value="det">เฉพาะที่ detect</option>
 <option value="miss">เฉพาะที่ไม่ผ่าน threshold</option><option value="todo">ยังไม่ได้ตรวจ</option></select>
 <span class="sum" id="sum"></span></div>
<div class="sum" id="meta"></div>
<table><thead><tr><th>#</th><th>ไฟล์ / เวลา</th><th>คำ</th><th>โมเดล</th><th>คะแนน</th><th>ฟัง</th><th>ผลตรวจของคุณ</th><th>หมายเหตุ</th></tr></thead>
<tbody id="tb"></tbody></table>
<p><small>TP = โมเดล detect และมีคำนั้นจริง · FP = โมเดล detect แต่ไม่มีคำนั้น · TN = โมเดลไม่ detect และไม่มีคำนั้นจริง · FN = โมเดลไม่ detect แต่มีคำนั้น<br>
แถว "ไม่ผ่าน" คือช่วงที่คะแนนเกือบถึง threshold ไม่ใช่ทุกช่วงเสียงของไฟล์ · บันทึกอัตโนมัติลง labels.json</small></p>
<script>
const $=id=>document.getElementById(id);let D=null,L={};
const fmt=s=>{const m=Math.floor(s/60);return m+':'+(s-m*60).toFixed(2).padStart(5,'0')};
async function sessions(){const s=await (await fetch('api/sessions')).json();
 $('ses').innerHTML=s.map(x=>`<option>${x}</option>`).join('');
 const q=new URLSearchParams(location.search).get('session');if(q&&s.includes(q))$('ses').value=q;if(s.length)load();
 else $('tb').innerHTML='<tr><td colspan=8>ยังไม่มี session — รัน kws_detect_file.py ก่อน</td></tr>';}
async function load(){const s=$('ses').value;const r=await (await fetch('api/events?session='+encodeURIComponent(s))).json();D=r.data;L=r.labels;
 const m=D.meta;$('meta').textContent=`สร้างเมื่อ ${m.created} · ${m.files.length} ไฟล์ · stride ${m.stride_sec}s · threshold ${JSON.stringify(m.thresholds)}`;draw();}
function draw(){const f=$('flt').value,s=$('ses').value;let h='',n=0,c={TP:0,FP:0,TN:0,FN:0};
 D.events.forEach((e,i)=>{const l=(L[e.id]||{}).label||'';if(l)c[l]++;
  if((f=='det'&&!e.detected)||(f=='miss'&&e.detected)||(f=='todo'&&l))return;n++;
  const opts=e.detected?['TP','FP']:['TN','FN'];
  h+=`<tr class="${l?'done':''}"><td>${i+1}</td><td>${e.file_name}<br><small>${fmt(e.start_sec)} – ${fmt(e.end_sec)}</small></td>
  <td>${e.keyword}</td><td class="${e.detected?'det':'miss'}">${e.detected?'detect':'ไม่ผ่าน'}</td>
  <td>${e.score.toFixed(3)}<br><small>thr ${e.threshold}</small></td>
  <td><audio controls preload="none" src="audio/${encodeURIComponent(s)}/${e.clip}"></audio></td>
  <td class="lab">${opts.map(o=>`<button class="${o} ${l==o?'on':''}" onclick="setL('${e.id}','${o}')">${o}</button>`).join('')}</td>
  <td><input class="note" value="${((L[e.id]||{}).note||'').replace(/"/g,'&quot;')}" onchange="setN('${e.id}',this.value)"></td></tr>`;});
 $('tb').innerHTML=h||'<tr><td colspan=8>ไม่มีรายการ</td></tr>';
 const done=c.TP+c.FP+c.TN+c.FN;$('sum').textContent=`แสดง ${n}/${D.events.length} · ตรวจแล้ว ${done} · TP ${c.TP} · FP ${c.FP} · TN ${c.TN} · FN ${c.FN}`;}
async function save(id){const r=await fetch('api/label',{method:'POST',headers:{'Content-Type':'application/json'},
 body:JSON.stringify({session:$('ses').value,id,label:L[id].label||'',note:L[id].note||''})});if(!r.ok)alert('บันทึกไม่สำเร็จ');}
function setL(id,o){L[id]=L[id]||{};L[id].label=L[id].label==o?'':o;save(id);draw();}
function setN(id,v){L[id]=L[id]||{};L[id].note=v;save(id);}
$('ses').onchange=load;$('flt').onchange=draw;sessions();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    root: Path = ROOT

    def log_message(self, *a):  # quiet
        pass

    def send(self, code, body, ctype="application/json"):
        if not isinstance(body, bytes):
            body = (body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if "audio" not in ctype else ""))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def session_dir(self, name):
        if not name or not NAME.fullmatch(name) or not (self.root / name / "events.json").is_file():
            return None
        return self.root / name

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path in ("/", "/index.html"):
            return self.send(200, PAGE, "text/html")
        if u.path == "/api/sessions":
            s = sorted((p.parent.name for p in self.root.glob("*/events.json") if NAME.fullmatch(p.parent.name)), reverse=True)
            return self.send(200, s)
        if u.path == "/api/events":
            d = self.session_dir(q.get("session", [""])[0])
            if not d:
                return self.send(404, {"error": "no such session"})
            lab = d / "labels.json"
            return self.send(200, {"data": json.loads((d / "events.json").read_text()),
                                   "labels": json.loads(lab.read_text()) if lab.is_file() else {}})
        m = re.fullmatch(r"/audio/([A-Za-z0-9._-]+)/clips/([A-Za-z0-9._-]+\.wav)", u.path)
        if m and self.session_dir(m.group(1)):
            f = self.root / m.group(1) / "clips" / m.group(2)
            if f.is_file():
                return self.send(200, f.read_bytes(), "audio/wav")
        self.send(404, {"error": "not found"})

    def do_POST(self):
        if urlparse(self.path).path != "/api/label":
            return self.send(404, {"error": "not found"})
        try:
            b = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 65536)))
            d = self.session_dir(b.get("session"))
            label, eid = b.get("label", ""), b.get("id", "")
            if not d or label not in LABELS or not NAME.fullmatch(eid):
                return self.send(400, {"error": "bad request"})
            ids = {e["id"] for e in json.loads((d / "events.json").read_text())["events"]}
            if eid not in ids:
                return self.send(400, {"error": "unknown event"})
            with LOCK:
                p = d / "labels.json"
                L = json.loads(p.read_text()) if p.is_file() else {}
                L[eid] = {"label": label, "note": str(b.get("note", ""))[:500], "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
                tmp = p.with_suffix(".tmp")
                tmp.write_text(json.dumps(L, ensure_ascii=False, indent=1))
                tmp.replace(p)
            self.send(200, {"ok": True})
        except Exception as e:  # noqa: BLE001
            self.send(400, {"error": str(e)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    H.root = a.root
    print(f"KWS review UI on http://{a.host}:{a.port}  (sessions in {a.root})", flush=True)
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()

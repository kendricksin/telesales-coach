import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import asyncio
import queue
import threading
import tempfile
import wave
import json
import pyaudio
import nemo.collections.asr as nemo_asr
from openai import OpenAI
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from collections import deque
import uvicorn

# ---------------------------------------------------------------------------
# Script — material sales + delivery upsell
# ---------------------------------------------------------------------------
SCRIPT = [
    {
        "id": "greeting",
        "title": "Greeting & Intro",
        "thai": "ทักทายและแนะนำตัว",
        "done_when": "Sales rep has greeted the customer and introduced themselves and their company",
        "suggestion": "สวัสดีครับ ผม [ชื่อ] จาก [บริษัท] ครับ\nวันนี้โทรมาเกี่ยวกับวัสดุก่อสร้างและบริการจัดส่งของเราครับ\nมีเวลาคุยสักครู่ไหมครับ?",
    },
    {
        "id": "qualify",
        "title": "Understand Need",
        "thai": "ค้นหาความต้องการ",
        "done_when": "Rep has asked what materials the customer needs or about their current project",
        "suggestion": "ตอนนี้ลูกค้ากำลังมีโปรเจกต์อะไรอยู่บ้างครับ?\nต้องการวัสดุประเภทไหนครับ\nเช่น ปูน เหล็ก อิฐ หรือสี?",
    },
    {
        "id": "present",
        "title": "Present Materials",
        "thai": "นำเสนอสินค้า",
        "done_when": "Rep has presented specific materials, prices, or product details to the customer",
        "suggestion": "เรามีวัสดุครบครันสินค้าคุณภาพมาตรฐาน มอก. ครับ\n• ปูนซีเมนต์ ราคาเริ่ม ฿180/ถุง\n• เหล็กเส้น ราคาเริ่ม ฿22,000/ตัน\n• รับประกันคุณภาพทุกชิ้น",
    },
    {
        "id": "upsell_delivery",
        "title": "Upsell Delivery",
        "thai": "เสนอบริการจัดส่ง",
        "done_when": "Rep has offered or discussed the delivery service to the customer's site",
        "suggestion": "เรามีบริการจัดส่งถึงไซต์งานด้วยนะครับ\n• จัดส่งภายใน 24 ชั่วโมง\n• รถ 6 ล้อ / 10 ล้อ ตามปริมาณสินค้า\n• ฟรีค่าขนส่ง เมื่อสั่งซื้อครบ ฿50,000",
    },
    {
        "id": "invoice",
        "title": "Invoice Details",
        "thai": "ข้อมูลใบแจ้งหนี้",
        "done_when": "Rep has asked for invoice information such as company name, tax ID, or billing address",
        "suggestion": "ขอข้อมูลสำหรับออกใบแจ้งหนี้ด้วยนะครับ\n• ชื่อบริษัท / ชื่อผู้รับ\n• เลขประจำตัวผู้เสียภาษี\n• ที่อยู่สำหรับออกใบแจ้งหนี้\n• เบอร์ติดต่อ",
    },
    {
        "id": "close",
        "title": "Confirm & Close",
        "thai": "ยืนยันและปิดการขาย",
        "done_when": "Rep has summarised the order and asked the customer to confirm the purchase",
        "suggestion": "สรุปออเดอร์ให้ลูกค้าฟังอีกครั้งครับ\n'ขอยืนยันออเดอร์ [รายการ] จัดส่งที่ [ที่อยู่]\nถูกต้องไหมครับ? ชำระโอนหรือเครดิตครับ?'",
    },
]

# ---------------------------------------------------------------------------
# Globals
# ---------------------------------------------------------------------------
app = FastAPI()
clients: list[WebSocket] = []
transcript_queue: queue.Queue = queue.Queue()
asr_model = None
qwen_client = OpenAI(
    api_key=os.environ["DASHSCOPE_API_KEY"],
    base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
)
current_stage = 0
transcript_window: deque = deque(maxlen=40)
checking = False
call_ended = False
token_usage = {"input": 0, "output": 0, "calls": 0}


# ---------------------------------------------------------------------------
# Audio capture + ASR  (background thread)
# ---------------------------------------------------------------------------
def audio_loop():
    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    RATE = 16000
    CHUNK = 1600
    BUFFER_CHUNKS = int(1.0 * RATE / CHUNK)

    p = pyaudio.PyAudio()
    stream = p.open(format=FORMAT, channels=CHANNELS, rate=RATE,
                    input=True, frames_per_buffer=CHUNK, input_device_index=0)

    buffer = []
    while True:
        if call_ended:
            break
        data = stream.read(CHUNK, exception_on_overflow=False)
        buffer.append(data)

        if len(buffer) >= BUFFER_CHUNKS:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                tmp_path = f.name
            with wave.open(tmp_path, "wb") as wf:
                wf.setnchannels(CHANNELS)
                wf.setsampwidth(p.get_sample_size(FORMAT))
                wf.setframerate(RATE)
                wf.writeframes(b"".join(buffer))
            buffer = []

            transcriptions = asr_model.transcribe(audio=[tmp_path])
            os.remove(tmp_path)

            if transcriptions:
                result = transcriptions[0]
                text = result.text if hasattr(result, "text") else result
                if text:
                    transcript_queue.put(text)

    stream.stop_stream()
    stream.close()
    p.terminate()


# ---------------------------------------------------------------------------
# LLM helpers  (blocking, run via executor)
# ---------------------------------------------------------------------------
def check_stage_sync(stage: dict, transcript: str) -> bool:
    resp = qwen_client.chat.completions.create(
        model=os.environ.get("LLM_MODEL", "qwen-turbo"),
        max_tokens=5,
        messages=[{
            "role": "user",
            "content": (
                f"You monitor a Thai telesales call transcript.\n"
                f"Stage: {stage['title']}\n"
                f"Complete when: {stage['done_when']}\n\n"
                f"Transcript:\n{transcript}\n\n"
                f"Has this stage been completed? Reply YES or NO only."
            ),
        }],
    )
    if resp.usage:
        token_usage["input"] += resp.usage.prompt_tokens
        token_usage["output"] += resp.usage.completion_tokens
        token_usage["calls"] += 1
    return resp.choices[0].message.content.strip().upper().startswith("YES")


def generate_summary_sync(transcript: str) -> dict:
    resp = qwen_client.chat.completions.create(
        model=os.environ.get("LLM_MODEL", "qwen-turbo"),
        max_tokens=800,
        messages=[{
            "role": "user",
            "content": (
                "You are a telesales coach reviewing a completed sales call transcript.\n\n"
                f"Transcript:\n{transcript}\n\n"
                "Respond in JSON with exactly this structure:\n"
                '{"summary": "2-3 sentence call summary in Thai", '
                '"tips": ["tip 1 in Thai", "tip 2 in Thai", "tip 3 in Thai"]}\n'
                "Tips should be specific, actionable coaching feedback on what went well and what to improve."
            ),
        }],
    )
    if resp.usage:
        token_usage["input"] += resp.usage.prompt_tokens
        token_usage["output"] += resp.usage.completion_tokens
        token_usage["calls"] += 1
    raw = resp.choices[0].message.content.strip()
    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    try:
        result = json.loads(raw.strip())
    except Exception:
        result = {"summary": raw, "tips": []}
    log_token_usage()
    return result


def log_token_usage():
    total = token_usage["input"] + token_usage["output"]
    print(
        f"\n{'─'*40}\n"
        f"  LLM Token Usage\n"
        f"{'─'*40}\n"
        f"  Calls   : {token_usage['calls']}\n"
        f"  Input   : {token_usage['input']:,} tokens\n"
        f"  Output  : {token_usage['output']:,} tokens\n"
        f"  Total   : {total:,} tokens\n"
        f"{'─'*40}\n"
    )


# ---------------------------------------------------------------------------
# Stage advance helper
# ---------------------------------------------------------------------------
async def advance_stage():
    global current_stage
    if current_stage < len(SCRIPT):
        current_stage += 1
        if current_stage < len(SCRIPT):
            s = SCRIPT[current_stage]
            await broadcast({
                "type": "coach",
                "completed": current_stage - 1,
                "stage_index": current_stage,
                "stage_title": s["title"],
                "stage_thai": s["thai"],
                "suggestion": s["suggestion"],
            })
        else:
            await broadcast({"type": "script_done"})


# ---------------------------------------------------------------------------
# Coaching coroutine  (asyncio event loop)
# ---------------------------------------------------------------------------
async def coaching_loop():
    global checking
    loop = asyncio.get_event_loop()

    while True:
        if call_ended:
            break

        new_text = None
        try:
            while True:
                chunk = transcript_queue.get_nowait()
                transcript_window.append(chunk)
                new_text = chunk
        except queue.Empty:
            pass

        if new_text:
            await broadcast({"type": "transcript", "text": new_text})

            if current_stage < len(SCRIPT) and not checking:
                checking = True
                stage = SCRIPT[current_stage]
                full_transcript = " ".join(transcript_window)

                async def do_check():
                    global checking
                    try:
                        done = await loop.run_in_executor(
                            None, check_stage_sync, stage, full_transcript
                        )
                        if done:
                            await advance_stage()
                    except Exception as e:
                        print(f"[LLM check] {e}")
                    finally:
                        checking = False

                asyncio.create_task(do_check())

        await asyncio.sleep(0.05)


# ---------------------------------------------------------------------------
# Broadcast
# ---------------------------------------------------------------------------
async def broadcast(data: dict):
    dead = []
    msg = json.dumps(data, ensure_ascii=False)
    for ws in clients:
        try:
            await ws.send_text(msg)
        except Exception:
            dead.append(ws)
    for ws in dead:
        if ws in clients:
            clients.remove(ws)


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
HTML = """<!DOCTYPE html>
<html lang="th">
<head>
  <meta charset="UTF-8"/>
  <title>Typhoon — Telesales Coach</title>
  <style>
    *{box-sizing:border-box;margin:0;padding:0}
    body{background:#0d1117;color:#e2e8f0;font-family:'Segoe UI',sans-serif;
         display:flex;flex-direction:column;height:100vh;overflow:hidden}

    /* Header */
    header{display:flex;align-items:center;gap:12px;padding:10px 20px;
           background:#161b22;border-bottom:1px solid #30363d;flex-shrink:0}
    header h1{font-size:1rem;color:#7dd3fc;font-weight:600}
    .dot{width:9px;height:9px;border-radius:50%;background:#ef4444;flex-shrink:0}
    .dot.live{background:#22c55e;animation:pulse 1.4s infinite}
    @keyframes pulse{0%,100%{opacity:1}50%{opacity:.25}}
    #status{font-size:.8rem;color:#64748b}
    #btn-end{margin-left:auto;padding:6px 16px;background:#7f1d1d;color:#fca5a5;
             border:1px solid #991b1b;border-radius:6px;font-size:.8rem;cursor:pointer;
             transition:background .2s}
    #btn-end:hover{background:#991b1b}

    /* Layout */
    main{display:flex;flex:1;overflow:hidden}

    /* Sidebar */
    aside{width:210px;background:#161b22;border-right:1px solid #30363d;
          padding:12px 10px;display:flex;flex-direction:column;gap:6px;
          overflow-y:auto;flex-shrink:0}
    aside h2{font-size:.65rem;text-transform:uppercase;letter-spacing:.1em;
             color:#475569;margin-bottom:2px}
    .stage{border-radius:8px;padding:7px 8px;transition:background .2s;
           border:1px solid transparent}
    .stage.active{background:#1e3a5f;border-color:#2563eb44}
    .stage.done{opacity:.45}
    .stage-top{display:flex;align-items:center;gap:7px}
    .stage-icon{font-size:.9rem;flex-shrink:0}
    .stage-text .en{font-size:.75rem;font-weight:600;color:#cbd5e1}
    .stage-text .th{font-size:.68rem;color:#64748b}
    .btn-skip{margin-top:5px;margin-left:22px;padding:3px 10px;
              background:#1e293b;color:#94a3b8;border:1px solid #334155;
              border-radius:4px;font-size:.68rem;cursor:pointer;transition:all .15s}
    .btn-skip:hover{background:#334155;color:#e2e8f0}
    .stage.done .btn-skip,.stage:not(.active) .btn-skip{display:none}

    /* Right panel */
    section{flex:1;display:flex;flex-direction:column;overflow:hidden}

    /* Coach box */
    #coach{flex-shrink:0;padding:16px 20px;background:#0d1117;
           border-bottom:1px solid #1e293b}
    #coach-label{font-size:.62rem;text-transform:uppercase;letter-spacing:.12em;
                 color:#7dd3fc;margin-bottom:8px;display:flex;align-items:center;gap:6px}
    #coach-label span{background:#1e3a5f;color:#7dd3fc;padding:2px 8px;
                      border-radius:99px;font-size:.62rem}
    #suggestion{background:#1e2330;border:1px solid #2563eb33;border-radius:8px;
                padding:14px 18px;font-size:1rem;line-height:1.8;color:#f1f5f9;
                white-space:pre-line;min-height:72px;transition:border-color .3s,background .3s}
    #suggestion.flash{border-color:#22c55e;background:#0d2818}

    /* Transcript */
    #tx-wrap{flex:1;display:flex;flex-direction:column;overflow:hidden;
             padding:12px 20px 12px}
    #tx-wrap h2{font-size:.62rem;text-transform:uppercase;letter-spacing:.12em;
                color:#475569;margin-bottom:8px}
    #transcript{flex:1;overflow-y:auto;display:flex;flex-direction:column;gap:5px;
                font-size:.88rem;line-height:1.6}
    .tpara{background:#161b22;border-radius:6px;padding:6px 12px;
           animation:fadein .2s ease}
    @keyframes fadein{from{opacity:0;transform:translateY(3px)}to{opacity:1;transform:translateY(0)}}

    /* ── End-call modal ── */
    #modal{display:none;position:fixed;inset:0;background:#000000cc;
           z-index:100;align-items:center;justify-content:center}
    #modal.show{display:flex}
    #modal-box{background:#161b22;border:1px solid #30363d;border-radius:12px;
               width:min(680px,95vw);max-height:88vh;display:flex;flex-direction:column;
               overflow:hidden}
    #modal-header{padding:16px 20px;border-bottom:1px solid #30363d;
                  display:flex;align-items:center;gap:10px}
    #modal-header h2{font-size:1rem;color:#f1f5f9;flex:1}
    #btn-new{padding:6px 14px;background:#1e3a5f;color:#7dd3fc;border:none;
             border-radius:6px;font-size:.8rem;cursor:pointer}
    #modal-body{overflow-y:auto;padding:20px;display:flex;flex-direction:column;gap:18px}
    .modal-section h3{font-size:.65rem;text-transform:uppercase;letter-spacing:.1em;
                      color:#475569;margin-bottom:8px}
    #summary-text{background:#0d1117;border-radius:8px;padding:12px 16px;
                  font-size:.9rem;line-height:1.7;color:#cbd5e1}
    #tips-list{display:flex;flex-direction:column;gap:8px}
    .tip{display:flex;gap:10px;background:#0d1117;border-radius:8px;
         padding:10px 14px;font-size:.88rem;line-height:1.6;color:#cbd5e1}
    .tip-num{color:#7dd3fc;font-weight:700;flex-shrink:0}
    #full-transcript{background:#0d1117;border-radius:8px;padding:12px 16px;
                     font-size:.82rem;line-height:1.7;color:#94a3b8;
                     max-height:160px;overflow-y:auto;white-space:pre-wrap}
    .loading{color:#64748b;font-size:.9rem;text-align:center;padding:20px}
  </style>
</head>
<body>
<header>
  <div class="dot" id="dot"></div>
  <h1>🌪️ Typhoon Telesales Coach</h1>
  <span id="status">Connecting…</span>
  <button id="btn-end" onclick="endCall()">End Call</button>
</header>

<main>
  <aside>
    <h2>Script</h2>
    <div id="stages"></div>
  </aside>

  <section>
    <div id="coach">
      <div id="coach-label">Coach Suggestion <span id="stage-badge">—</span></div>
      <div id="suggestion">Loading…</div>
    </div>
    <div id="tx-wrap">
      <h2>Live Transcript</h2>
      <div id="transcript"></div>
    </div>
  </section>
</main>

<!-- End-call modal -->
<div id="modal">
  <div id="modal-box">
    <div id="modal-header">
      <h2>📋 Call Summary</h2>
      <button id="btn-new" onclick="newCall()">New Call</button>
    </div>
    <div id="modal-body">
      <div class="loading" id="modal-loading">Generating coaching feedback…</div>
    </div>
  </div>
</div>

<script>
const dot = document.getElementById('dot');
const statusEl = document.getElementById('status');
const stagesEl = document.getElementById('stages');
const suggestionEl = document.getElementById('suggestion');
const stageBadge = document.getElementById('stage-badge');
const transcriptEl = document.getElementById('transcript');

let script = [];
let currentStage = 0;
let lastTranscriptTime = 0;
let currentPara = null;
const PARA_BREAK_MS = 4000; // new paragraph after 4s silence

// ── Sidebar ──
function renderStages() {
  stagesEl.innerHTML = '';
  script.forEach((s, i) => {
    const div = document.createElement('div');
    div.className = 'stage' + (i === currentStage ? ' active' : '') + (i < currentStage ? ' done' : '');
    div.id = 'stage-' + i;
    div.innerHTML = `
      <div class="stage-top">
        <span class="stage-icon">${i < currentStage ? '✅' : i === currentStage ? '▶' : '○'}</span>
        <span class="stage-text">
          <div class="en">${s.title}</div>
          <div class="th">${s.thai}</div>
        </span>
      </div>
      ${i === currentStage ? `<button class="btn-skip" onclick="skipStage()">Skip →</button>` : ''}`;
    stagesEl.appendChild(div);
  });
}

// ── Compact transcript ──
function addTranscript(text) {
  const now = Date.now();
  const gap = now - lastTranscriptTime;
  lastTranscriptTime = now;

  if (!currentPara || gap > PARA_BREAK_MS) {
    currentPara = document.createElement('div');
    currentPara.className = 'tpara';
    transcriptEl.appendChild(currentPara);
    // Trim to 40 paragraphs
    while (transcriptEl.children.length > 40) transcriptEl.removeChild(transcriptEl.firstChild);
  } else {
    currentPara.textContent += ' ';
  }
  currentPara.textContent += text;
  transcriptEl.scrollTop = transcriptEl.scrollHeight;
}

// ── WebSocket ──
let ws;
function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);

  ws.onopen = () => {
    dot.classList.add('live');
    statusEl.textContent = 'Listening…';
  };

  ws.onmessage = (e) => {
    const msg = JSON.parse(e.data);
    if (msg.type === 'init') {
      script = msg.script;
      currentStage = msg.current_stage;
      suggestionEl.textContent = msg.suggestion;
      stageBadge.textContent = script[0]?.title || '—';
      renderStages();
    } else if (msg.type === 'transcript') {
      addTranscript(msg.text);
    } else if (msg.type === 'coach') {
      currentStage = msg.stage_index;
      renderStages();
      suggestionEl.textContent = msg.suggestion;
      stageBadge.textContent = msg.stage_title;
      suggestionEl.classList.add('flash');
      setTimeout(() => suggestionEl.classList.remove('flash'), 1200);
    } else if (msg.type === 'script_done') {
      suggestionEl.textContent = '🎉 All stages complete! Click End Call for summary.';
      stageBadge.textContent = 'Done';
      currentStage = script.length;
      renderStages();
    }
  };

  ws.onclose = () => {
    dot.classList.remove('live');
    statusEl.textContent = 'Disconnected';
  };
}
connect();

// ── Skip stage ──
function skipStage() {
  ws.send(JSON.stringify({type: 'skip'}));
}

// ── End call ──
async function endCall() {
  document.getElementById('modal').classList.add('show');
  const body = document.getElementById('modal-body');
  body.innerHTML = '<div class="loading" id="modal-loading">Generating coaching feedback…</div>';

  // Collect full transcript text
  const fullText = Array.from(transcriptEl.querySelectorAll('.tpara'))
    .map(p => p.textContent).join('\\n');

  try {
    const resp = await fetch('/close', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({transcript: fullText}),
    });
    const data = await resp.json();

    const tips = (data.tips || []).map((t, i) =>
      `<div class="tip"><span class="tip-num">${i+1}.</span><span>${t}</span></div>`
    ).join('');

    body.innerHTML = `
      <div class="modal-section">
        <h3>Summary</h3>
        <div id="summary-text">${data.summary || '—'}</div>
      </div>
      <div class="modal-section">
        <h3>Coaching Tips</h3>
        <div id="tips-list">${tips || '<div class="tip"><span>No tips generated.</span></div>'}</div>
      </div>
      <div class="modal-section">
        <h3>Full Transcript</h3>
        <div id="full-transcript">${fullText || '(no transcript)'}</div>
      </div>`;
  } catch(err) {
    body.innerHTML = `<div class="loading">Error: ${err.message}</div>`;
  }
}

// ── New call ──
function newCall() {
  location.reload();
}
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# FastAPI routes
# ---------------------------------------------------------------------------
@app.on_event("startup")
async def startup():
    global asr_model
    print("Loading Typhoon ASR model on CPU…")
    asr_model = nemo_asr.models.ASRModel.from_pretrained(
        model_name=os.environ.get("ASR_MODEL", "scb10x/typhoon-asr-realtime"),
        map_location="cpu",
    )
    asr_model.eval()
    threading.Thread(target=audio_loop, daemon=True).start()
    asyncio.create_task(coaching_loop())
    print("--- Ready. Open http://localhost:8000 ---")


@app.get("/")
async def index():
    return HTMLResponse(HTML)


@app.post("/close")
async def close_call(body: dict):
    transcript = body.get("transcript", " ".join(transcript_window))
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, generate_summary_sync, transcript)
    return result


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()
    clients.append(websocket)
    await websocket.send_text(json.dumps({
        "type": "init",
        "script": [{"id": s["id"], "title": s["title"], "thai": s["thai"]} for s in SCRIPT],
        "current_stage": current_stage,
        "suggestion": SCRIPT[current_stage]["suggestion"] if current_stage < len(SCRIPT) else "",
    }, ensure_ascii=False))
    try:
        while True:
            try:
                data = await asyncio.wait_for(websocket.receive_text(), timeout=30)
                msg = json.loads(data)
                if msg.get("type") == "skip":
                    await advance_stage()
            except asyncio.TimeoutError:
                pass
    except (WebSocketDisconnect, Exception):
        if websocket in clients:
            clients.remove(websocket)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

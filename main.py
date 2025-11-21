import base64
import os
import re
import uuid
from io import BytesIO

import requests
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException
from starlette.middleware.cors import CORSMiddleware

from retrieve import search_chunks  # used by retrieve_for_tutor

# ---------------- RAMS: client + helpers ----------------
import os, json, asyncio, inspect, traceback
from agent_memory_client import MemoryAPIClient, MemoryClientConfig
from mem_ltm import ensure_ltm_index, search_memories, add_memories
ensure_ltm_index(overwrite=False)


MEMORY_BASE_URL = os.getenv("MEMORY_BASE_URL", "http://localhost:8000")
# Some SDKs need MemoryClientConfig; this works on both
try:
    memory_client = MemoryAPIClient(base_url=MEMORY_BASE_URL)
except TypeError:
    memory_client = MemoryAPIClient(MemoryClientConfig(base_url=MEMORY_BASE_URL))

def _maybe_await(result):
    """Await if coroutine, otherwise return synchronously."""
    if inspect.iscoroutine(result):
        return asyncio.run(result)
    return result

def mem_get_or_create(session_id):
    """returns (created: bool, wm)"""
    return _maybe_await(memory_client.get_or_create_working_memory(session_id))

def mem_set_working(session_id, payload_dict):
    # NOTE: set_working_memory_data -> set_working_memory (correct method)
    return _maybe_await(memory_client.set_working_memory(session_id, payload_dict))

def mem_search_long_term(text, user_id, limit=5):
    return _maybe_await(memory_client.search_long_term_memory(text=text, user_id=user_id, limit=limit))

def _memory_context(session_id: str, user_id: str, query_text: str) -> str:
    """Short context for tutor: last few turns + relevant long-term snippets."""
    created, wm = mem_get_or_create(session_id)
    steps = []
    try:
        for m in (getattr(wm, "messages", None) or [])[-5:]:
            role = "Student" if getattr(m, "role", "") == "user" else "Mentor"
            steps.append(f"{role}: {getattr(m, 'content', '')[:200]}")
    except Exception:
        pass

    snippets = []
    try:
        ltm_hits = search_memories(user_id=user_id, query=query_text, k=5)
        for h in ltm_hits:
            t = (h.get("text") or "").strip()
            if t:
                snippets.append(t[:240])
    except Exception as e:
        print(f"[LTM] search failed: {e}")

    blocks = []
    if steps:    blocks.append("Recent progress:\n- " + "\n- ".join(steps))
    if snippets: blocks.append("Learner profile nuggets:\n- " + "\n- ".join(snippets))
    return "\n\n".join(blocks)
# --------------------------------------------------------

# Lightning AI OpenAI-compatible client
from openai import OpenAI
client = OpenAI(
    base_url="https://lightning.ai/api/v1/",
    api_key="",
)

class UploadRequest(BaseModel):
    image_base64: str = Field(..., description="Raw base64 or data URL (data:image/...;base64,XXXX)")

class UploadResponse(BaseModel):
    response: str

from PIL import Image

def shrink_to_data_url(data_or_b64: str, max_side: int = 1024, quality: int = 85) -> str:
    m = re.match(r"^data:(image/[\w.+-]+);base64,(.*)$", data_or_b64, flags=re.DOTALL | re.I)
    if m:
        _mime, b64 = m.group(1).lower(), m.group(2)
    else:
        b64 = data_or_b64
    raw = base64.b64decode(b64, validate=True)
    img = Image.open(BytesIO(raw)).convert("RGB")
    w, h = img.size
    scale = max(w / max_side, h / max_side, 1)
    if scale > 1:
        img = img.resize((int(w / scale), int(h / scale)), Image.LANCZOS)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    out_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{out_b64}"

def get_response(url):
    img_url = shrink_to_data_url(url)
    completion = client.chat.completions.create(
        model="openai/gpt-4o",
        messages=[
            {"role": "system", "content": "You're an AI vision helper. You will output exactly what text you're seeing. Nothing else. Make sure it's not latex formatted, it has to be in plain text."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What text is present in this image?"},
                    {"type": "image_url", "image_url": {"url": img_url, "detail": "low"}},
                ],
            },
        ],
    )
    return completion.choices[0].message.content

def get_final_response(question, data, mem_ctx: str = ""):
    # YOUR PROMPT (unchanged)
    system = ("You are an engineering AI tutor, your goals and tasks are as follows :  The user will then upload a question that you have to help with. "
              "The question will be in an image that the user uploaded"
              "Understand the problem and you MUST call 'document_retriever' to gather the formulas/definitions/methodology you will use to guide the user towards the solution"
              "To help the user you will perform the below actions : You create a step by step plan to tackle the problem. Don't output the plan as a part of your answer. Just come up with a plan in your memory. "
              "You will use these steps to nudge the user towards the solution. Always begin the nudge with a short, friendly welcoming phrase (e.g., 'Great! Let's get started...', 'Alright, first thing we need to do is...')"
              "All Nudges. should have meaningful action to do next. Do not include trivial steps like 'Write down the equation'."
              "After a question has been uploaded your response will be the first nudge. Don't read out the question that was uploaded, simply only return the nudge. DO NOT DESCRIBE THE QUESTION IN YOUR NUDGE AFTER THE QUESTION IS UPLOADED"
              "User will then continue to send you images showing their progress. So keep helping them like I asked you to earlier."
              "When you're generating subsequent nudges, don't expand too much on the answer the user just gave you in the previous nudge if the answer was correct. Simply say something encouraging and friendly and move on."
              "ALL OF YOUR ANSWERS HAVE TO BE SHORT AND CRISP, DO NOT GENERATE LONG ANSWERS")

    msgs = [{"role": "system", "content": system}]

    # Add learner memory as its own user message, without altering your prompt
    if mem_ctx:
        msgs.append({"role": "user", "content": [{"type": "text", "text": "[LEARNER MEMORY]\n" + mem_ctx}]})

    # Your original payload
    msgs.append({
        "role": "user",
        "content": [{"type": "text", "text": "Help with " + question + ", using data " + data}],
    })

    completion = client.chat.completions.create(
        model="google/gemini-2.5-flash",
        messages=msgs,
        temperature=0.2,
        max_tokens=160,
    )
    return completion.choices[0].message.content

app = FastAPI()
ALLOWED_ORIGINS = [
    "http://localhost:3000", "http://127.0.0.1:3000",
    "http://localhost:5173", "http://127.0.0.1:5173",
    "http://localhost:5500", "http://127.0.0.1:5500",
    "null",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    max_age=86400,
)

# ---------------- RAG helper ----------------
from retrieve import search_chunks
def retrieve_for_tutor(q, course=None, unit=None, lesson=None):
    return "".join(value["text"] for value in search_chunks(q))
# --------------------------------------------

class TTSRequest(BaseModel):
    text: str
    voiceName: str | None = None

from fastapi.responses import StreamingResponse

ELEVEN_MODEL_ID = "eleven_multilingual_v2"
VOICE_ID_MAP = {
    "Alloy": "qBDvhofpxp92JgXJxDjB",
    "Bella": "EXAVITQu4vr4xnSDxMaL",
}
DEFAULT_VOICE_ID = VOICE_ID_MAP["Alloy"]

@app.post("/mentor", response_model=UploadResponse)
def upload_image(req: UploadRequest):
    try:
        session_id = "anon-session"
        user_id = "anon-user"

        # 1) OCR (image -> text)
        user_text = get_response(req.image_base64)

        # 2) RAG grounding
        data = retrieve_for_tutor(user_text)

        # 3) RAMS memory context
        mem_ctx = _memory_context(session_id, user_id, user_text)

        # 4) Tutor nudge (prompt unchanged; memory added as extra user message)
        assistant_text = get_final_response(user_text, data, mem_ctx)

        # 5) Persist working memory (append this turn)
        _created, wm = mem_get_or_create(session_id)
        msgs = []
        if wm and getattr(wm, "messages", None):
            msgs = [{"role": m.role, "content": m.content} for m in wm.messages]
        msgs += [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ]
        mem_set_working(session_id, {"messages": msgs})

        return UploadResponse(response=assistant_text)

    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        traceback.print_exc()  # <-- see real stack in terminal
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")

@app.post("/tts")
def tts(req: TTSRequest):
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Missing 'text'")

    api_key = ""
    if not api_key:
        raise HTTPException(status_code=500, detail="ELEVENLABS_API_KEY not set")

    voice_id = VOICE_ID_MAP.get(req.voiceName, DEFAULT_VOICE_ID)

    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    params = {"output_format": "mp3_44100_128"}
    headers = {"xi-api-key": api_key, "Accept": "audio/mpeg", "Content-Type": "application/json"}
    payload = {"text": text, "model_id": ELEVEN_MODEL_ID}

    try:
        r = requests.post(url, headers=headers, params=params, json=payload, stream=True, timeout=60)
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Upstream error: {e}")

    if not r.ok:
        detail = r.text[:1000] if r.text else f"Status {r.status_code}"
        raise HTTPException(status_code=r.status_code, detail=detail)

    def stream():
        for chunk in r.iter_content(chunk_size=65536):
            if chunk:
                yield chunk

    return StreamingResponse(stream(), media_type="audio/mpeg")

if __name__ == "__main__":
    import uvicorn
    print(retrieve_for_tutor("Solve 3x^2 + 2x + 5 = 0 using completing the square."))
    uvicorn.run(app, host="0.0.0.0", port=8002)

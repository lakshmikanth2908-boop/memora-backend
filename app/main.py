import time
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional

import jwt
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import config as C
from . import face, llm, store

app = FastAPI(title="Memora")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

SESSIONS: Dict[str, dict] = defaultdict(lambda: {
    "person": None, "history": [], "counts": defaultdict(int)
})
ALERTS: List[dict] = []

class LoginIn(BaseModel):
    passcode: str

class ChatIn(BaseModel):
    text: str
    session_id: str = "default"

class ObjectIn(BaseModel):
    label: str
    location: str
    note: str = ""

def require_caregiver(authorization: Optional[str] = Header(None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Not signed in.")
    try:
        jwt.decode(authorization.split(" ", 1)[1], C.JWT_SECRET, algorithms=["HS256"])
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Session expired.")

def _parse_memories(raw: str) -> List[str]:
    return [line.strip() for line in (raw or "").splitlines() if line.strip()]

@app.get("/api/profile")
def get_profile():
    return {"name": C.PATIENT_NAME, "home": C.PATIENT_HOME,
            "timezone": C.TIMEZONE}

@app.post("/api/auth/login")
def login(body: LoginIn):
    if body.passcode != C.CAREGIVER_PASSCODE:
        raise HTTPException(status_code=401, detail="Wrong passcode.")
    token = jwt.encode({"role": "caregiver", "iat": int(time.time())},
                       C.JWT_SECRET, algorithm="HS256")
    return {"token": token}

@app.get("/api/people")
def api_list_people():
    return store.list_people()

@app.post("/api/people", dependencies=[Depends(require_caregiver)])
async def api_add_person(name: str = Form(...), relation: str = Form(...),
                         memories: str = Form(""), photos: List[UploadFile] = File(...)):
    vectors = []
    for photo in photos:
        data = await photo.read()
        if data:
            vec = face.embed(data)
            if vec is not None:
                vectors.append(vec)
    if not vectors:
        raise HTTPException(status_code=400, detail="No clear face found in those photos.")
    pid = store.add_person(name.strip(), relation.strip(), _parse_memories(memories), vectors)
    return {"person_id": pid, "faces_used": len(vectors)}

@app.post("/api/people/{person_id}", dependencies=[Depends(require_caregiver)])
async def api_update_person(person_id: str, name: str = Form(...),
                           relation: str = Form(...), memories: str = Form(""),
                           photos: List[UploadFile] = File(default=[])):
    vectors = []
    for photo in photos:
        if photo.filename:
            data = await photo.read()
            if data:
                vec = face.embed(data)
                if vec is not None:
                    vectors.append(vec)
    store.update_person(person_id, name.strip(), relation.strip(),
                        _parse_memories(memories), vectors)
    for sess in SESSIONS.values():
        if sess["person"] and sess["person"].get("person_id") == person_id:
            sess["person"] = {"person_id": person_id, "name": name.strip(),
                              "relation": relation.strip(),
                              "memories": _parse_memories(memories)}
    return {"person_id": person_id, "faces_used": len(vectors)}

@app.delete("/api/people/{person_id}", dependencies=[Depends(require_caregiver)])
def api_delete_person(person_id: str):
    store.delete_person(person_id)
    for sess in SESSIONS.values():
        if sess["person"] and sess["person"].get("person_id") == person_id:
            sess["person"] = None
    return {"ok": True}

@app.get("/api/objects")
def api_list_objects():
    return store.list_objects()

@app.post("/api/objects", dependencies=[Depends(require_caregiver)])
def api_add_object(body: ObjectIn):
    store.add_object(body.label, body.location.strip(), body.note.strip())
    return {"ok": True}

@app.delete("/api/objects/{point_id}", dependencies=[Depends(require_caregiver)])
def api_delete_object(point_id: str):
    store.delete_object(point_id)
    return {"ok": True}

@app.get("/api/alerts", dependencies=[Depends(require_caregiver)])
def api_list_alerts():
    return ALERTS

@app.post("/api/recognize")
async def api_recognize(photo: UploadFile = File(...),
                        session_id: str = Form("default")):
    sess = SESSIONS[session_id]
    vec = face.embed(await photo.read())
    if vec is None:
        sess["person"] = None
        return {"status": "no_face"}
    score, payload = store.search_face(vec)
    if not payload or score < C.SIM_THRESHOLD:
        sess["person"] = None
        return {"status": "unknown", "score": round(float(score), 4)}
    prev = sess["person"]
    if not prev or prev.get("person_id") != payload["person_id"]:
        sess["history"] = []
    sess["person"] = dict(payload)
    return {"status": "known", "person_id": payload["person_id"],
            "name": payload["name"], "relation": payload["relation"],
            "memories": payload.get("memories", []),
            "score": round(float(score), 4)}

@app.post("/api/transcribe")
async def api_transcribe(audio: UploadFile = File(...)):
    text = llm.transcribe(await audio.read(), audio.filename or "speech.webm")
    return {"text": text}

@app.post("/api/chat")
def api_chat(body: ChatIn):
    sess = SESSIONS[body.session_id]
    text = body.text.strip()
    norm = llm.normalize(text)
    if norm:
        sess["counts"][norm] += 1
    repeat_n = sess["counts"][norm] if norm else 1
    distressed = llm.is_distressed(text)
    if distressed or repeat_n >= 3:
        ALERTS.append({"said": text, "time": datetime.now().strftime("%I:%M %p"),
                       "reason": "distress" if distressed else f"asked {repeat_n} times"})
    prompt = llm.system_prompt(sess["person"], store.list_objects(),
                               repeat_n, distressed)
    reply = llm.chat(prompt, sess["history"], text)
    sess["history"].append({"role": "user", "content": text})
    sess["history"].append({"role": "assistant", "content": reply})
    return {"reply": reply}

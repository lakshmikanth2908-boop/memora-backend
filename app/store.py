"""Persistent JSON memory store for the cloud backend."""
from collections import defaultdict
import copy, json, math, os, threading, uuid
from . import config as C

os.makedirs(C.QDRANT_PATH, exist_ok=True)
_FILE = os.path.join(C.QDRANT_PATH, "memora_store.json")
_lock = threading.Lock()
_db = {"faces": [], "objects": []}
if os.path.exists(_FILE):
    with open(_FILE, encoding="utf-8") as f:
        _db.update(json.load(f))

def _save():
    tmp = _FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_db, f)
    os.replace(tmp, _FILE)

def _cos(a, b):
    d = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return d / (na * nb) if na and nb else 0.0

def _best_consensus(scored_payloads):
    scores_by_pid = defaultdict(list)
    payload_by_pid = {}
    for score, payload in scored_payloads:
        if not payload or "person_id" not in payload:
            continue
        pid = payload["person_id"]
        scores_by_pid[pid].append(float(score))
        payload_by_pid[pid] = copy.deepcopy(payload)
    if not scores_by_pid:
        return (0.0, None)
    best_pid = max(scores_by_pid.keys(), key=lambda pid: max(scores_by_pid[pid]))
    return (max(scores_by_pid[best_pid]), payload_by_pid[best_pid])

def _add_faces(payload, vectors):
    with _lock:
        _db["faces"] += [{"vector": v, "payload": copy.deepcopy(payload)} for v in vectors]
        _save()

def search_face(vec):
    with _lock:
        scored = [(_cos(vec, r["vector"]), r["payload"]) for r in _db["faces"]]
    scored.sort(key=lambda t: t[0], reverse=True)
    return _best_consensus(scored[:5])

def _all_faces():
    with _lock:
        return [copy.deepcopy(r["payload"]) for r in _db["faces"]]

def _set_details(pid, payload):
    with _lock:
        for r in _db["faces"]:
            if r["payload"]["person_id"] == pid:
                r["payload"] = copy.deepcopy(payload)
        _save()

def delete_person(pid):
    with _lock:
        _db["faces"] = [r for r in _db["faces"] if r["payload"]["person_id"] != pid]
        _save()

def add_object(label, location, note):
    with _lock:
        _db["objects"].append({"id": str(uuid.uuid4()), "label": label.lower().strip(),
                               "location": location, "note": note})
        _save()

def list_objects():
    with _lock:
        return list(_db["objects"])

def delete_object(point_id):
    with _lock:
        _db["objects"] = [o for o in _db["objects"] if o["id"] != point_id]
        _save()

def add_person(name, relation, memories, vectors):
    pid = str(uuid.uuid4())
    _add_faces({"person_id": pid, "name": name, "relation": relation,
                "memories": list(memories)}, vectors)
    return pid

def update_person(pid, name, relation, memories, vectors):
    payload = {"person_id": pid, "name": name, "relation": relation,
               "memories": list(memories)}
    _set_details(pid, payload)
    if vectors:
        _add_faces(payload, vectors)

def list_people():
    people = {}
    for p in _all_faces():
        d = people.setdefault(p["person_id"], {**copy.deepcopy(p), "photos": 0})
        d["photos"] += 1
    return list(people.values())

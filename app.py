# agent/app.py
import asyncio, json, threading, queue, time
from pathlib import Path
import numpy as np
import sounddevice as sd
from fastapi import FastAPI, Request, Body
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from faster_whisper import WhisperModel

# ------------------- CONFIG -------------------
APP_ROOT = Path(__file__).resolve().parent.parent
PUBLIC = APP_ROOT / "public"

AUDIO_SR   = 16_000        # 16kHz mono for Whisper
CHUNK_SEC  = 0.8           # shorter chunk = lower latency
WHISPER_ID = "small.en"    # good CPU accuracy for English ("medium.en" if strong CPU/GPU)
WHISPER_DEV = "cpu"        # "cuda" if you have NVIDIA + proper drivers
WHISPER_PREC = "int8"      # "float16" if GPU

# ------------------- FASTAPI -------------------
app = FastAPI()
app.mount("/public", StaticFiles(directory=str(PUBLIC), html=True), name="public")

@app.get("/")
async def index():
    return FileResponse(PUBLIC / "index.html")

# SSE broadcast infra
subscribers: set[asyncio.Queue] = set()
loop = asyncio.get_event_loop()

async def broadcast(evt: dict):
    data = json.dumps(evt, ensure_ascii=False)
    dead = []
    for q in subscribers:
        try:
            q.put_nowait(data)
        except Exception:
            dead.append(q)
    for q in dead:
        subscribers.discard(q)

@app.get("/stream")
async def stream(request: Request):
    q: asyncio.Queue = asyncio.Queue()
    subscribers.add(q)

    async def gen():
        try:
            await q.put(json.dumps({"type": "hello", "ts": time.time()}))
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    yield ":\n\n"  # SSE comment = keep-alive
                    continue
                yield f"data: {msg}\n\n"
        finally:
            subscribers.discard(q)

    return StreamingResponse(gen(), media_type="text/event-stream")

# ------------------- HINT ENGINE -------------------
def hint_cards(text: str) -> list[dict]:
    """Rule-based + broad triggers for reliable cards."""
    t = text.lower()
    cards = []
    def card(title, bullets, conf=0.8):
        cards.append({"type":"hint.card","title":title,"bullets":bullets,"confidence":conf})

    # ---------- DSA ----------
    two_sum_trigs = [
        "two sum","2 sum","pair sum","target sum","indices add up",
        "find two numbers","sum equals target","add up to target"
    ]
    if any(k in t for k in two_sum_trigs):
        card("Pattern: HashMap (Two Sum)", [
            "Use dict(value→index) while scanning once",
            "For x at i, check target-x in dict",
            "Time O(n), Space O(n)"])

    bfs_trigs = ["bfs","breadth first","shortest path","unweighted shortest","levels of graph","minimum edges"]
    if any(k in t for k in bfs_trigs):
        card("Pattern: BFS on Graph", [
            "Queue for frontier; visit by levels",
            "Maintain visited to avoid cycles",
            "Unweighted shortest path = BFS"])

    bin_search_trigs = ["binary search","lower bound","upper bound","sorted array"]
    if any(k in t for k in bin_search_trigs):
        card("Pattern: Binary Search", [
            "Maintain l..r; mid = (l+r)//2",
            "Move side based on predicate",
            "Watch infinite loop (update bounds)"], 0.85)

    dp_trigs = ["dp","dynamic program","memoization","tabulation","knapsack","longest increasing"]
    if any(k in t for k in dp_trigs):
        card("Pattern: DP", [
            "Define state & recurrence",
            "Memoized top-down or bottom-up table",
            "Mind base cases & iteration order"])

    # ---------- Backend / System Design ----------
    cache_trigs = ["cache","caching","redis","lru","hot keys"]
    if any(k in t for k in cache_trigs):
        card("Caching Strategy", [
            "Identify hot keys & TTL; avoid stampede",
            "Write-through vs write-back",
            "Eviction: LRU; add request coalescing"])

    queue_trigs = ["kafka","rabbitmq","queue","pub sub","stream","consumer group"]
    if any(k in t for k in queue_trigs):
        card("Queues: Kafka vs RabbitMQ", [
            "Kafka: partitions, high throughput, replay",
            "RabbitMQ: routing (topic/direct), acks/retries",
            "Use DLQ; idempotent consumers"])

    idem_trigs = ["idempotent","idempotency","duplicate request","at least once"]
    if any(k in t for k in idem_trigs):
        card("Idempotency", [
            "Idempotency key per request",
            "Store processed keys (Redis/DB)",
            "Retry with backoff is safe"])

    db_trigs = ["postgres","mysql","index","query plan","explain analyze","transaction","isolation"]
    if any(k in t for k in db_trigs):
        card("SQL Indexing & TX", [
            "Composite indexes for common WHERE/ORDER",
            "Use EXPLAIN ANALYZE to verify",
            "Isolation levels & locks trade-offs"], 0.85)

    design_trigs = ["design","scale","high availability","sla","p95","microservices","load balancer"]
    if any(k in t for k in design_trigs):
        card("Design Blueprint (8 pillars)", [
            "APIs + Auth + Rate limits",
            "Storage schema (SQL/NoSQL) + indexes",
            "Cache (Redis) + TTL + stampede control",
            "Queues/Streams + consumer scaling",
            "Consistency model + idempotency",
            "Failure modes + retries + DLQ",
            "Observability (logs, metrics, traces)",
            "Security (TLS, IAM, secrets)"], 0.9)

    if not cards:
        card("General Approach", [
            "Clarify constraints & edge cases",
            "Propose brute → optimize",
            "State time/space complexity target"], 0.6)

    return cards

# ------------------- CODE SNIPPETS -------------------
def code_snippet_for(text: str):
    t = text.lower()

    if any(k in t for k in [
        "two sum","2 sum","pair sum","target sum","find two numbers",
        "sum equals target","add up to target"
    ]):
        body = """def two_sum(nums, target):
    # map value->index for quick lookup
    seen = {}
    # scan once over array
    for i, num in enumerate(nums):
        # complement needed to hit target
        need = target - num
        # if we've seen the complement, return indices
        if need in seen:
            return [seen[need], i]
        # otherwise remember current value's index
        seen[num] = i
    return []  # no pair found

# Time: O(n), Space: O(n)
# Edge cases: duplicates, negatives, very large arrays
"""
        return {"type":"code.snippet","lang":"python","filename":"two_sum.py","body":body}

    if any(k in t for k in ["bfs","breadth first","shortest path","unweighted shortest","levels of graph"]):
        body = """from collections import deque

def bfs_shortest(start, adj):
    # queue for level-order traversal
    q = deque([start])
    # visited nodes to prevent cycles
    seen = {start}
    # distance by levels (optional)
    dist = {start: 0}
    while q:
        node = q.popleft()
        for nei in adj.get(node, []):
            if nei not in seen:
                seen.add(nei)                 # mark visited
                dist[nei] = dist[node] + 1    # level distance
                q.append(nei)                 # push next frontier
    return dist

# Time: O(V+E), Space: O(V)
# Edge cases: disconnected graph, high branching factor
"""
        return {"type":"code.snippet","lang":"python","filename":"bfs.py","body":body}

    if any(k in t for k in ["binary search","lower bound","upper bound","sorted array"]):
        body = """def lower_bound(arr, x):
    # search first index with arr[i] >= x
    l, r = 0, len(arr)
    while l < r:
        m = (l + r) // 2
        # move left/right based on predicate
        if arr[m] < x:
            l = m + 1
        else:
            r = m
    return l

# Time: O(log n), Space: O(1)
# Edge cases: empty array, all < x, all >= x
"""
        return {"type":"code.snippet","lang":"python","filename":"binary_search.py","body":body}

    if any(k in t for k in ["lru","cache","caching","least recently used"]):
        body = """from collections import OrderedDict

class LRUCache:
    # capacity-bounded cache with LRU eviction
    def __init__(self, capacity: int):
        self.cap = capacity
        self.map = OrderedDict()

    def get(self, key: int) -> int:
        # return value and mark as most-recent
        if key in self.map:
            self.map.move_to_end(key)
            return self.map[key]
        return -1  # not found

    def put(self, key: int, value: int) -> None:
        # insert/update and mark as most-recent
        if key in self.map:
            self.map.move_to_end(key)
        self.map[key] = value
        # evict least-recent if over capacity
        if len(self.map) > self.cap:
            self.map.popitem(last=False)

# get/put: O(1) average
# Edge cases: cap=0, frequent updates on one key
"""
        return {"type":"code.snippet","lang":"python","filename":"lru_cache.py","body":body}

    return None

# ------------------- DESIGN SNIPPETS (BONUS) -------------------
def design_snippet_for(text: str):
    t = text.lower()
    if any(k in t for k in ["design","scale","high availability","microservices","sla","p95","load balancer"]):
        body = """# Backend Service Blueprint (8 pillars)
- APIs: REST/gRPC, auth (JWT), pagination, idempotency keys
- Storage: Postgres (primary), composite indexes; Redis for hot keys
- Cache: TTL, stampede protection (locking), write-through
- Queue/Stream: Kafka (partitions per key), consumer autoscale, DLQ
- Consistency: eventual for non-critical paths; strong where needed
- Failures: retries w/ backoff, circuit breakers, timeouts
- Observability: structured logs, Prometheus metrics, OTel traces
- Security: TLS, IAM least-privilege, secrets manager, PII redaction
"""
        return {"type":"code.snippet","lang":"md","filename":"design.md","body":body}
    return None

# ------------------- AUDIO + ASR THREAD -------------------
audio_q: "queue.Queue[np.ndarray]" = queue.Queue()
asr_model = WhisperModel(WHISPER_ID, device=WHISPER_DEV, compute_type=WHISPER_PREC)

def audio_callback(indata, frames, time_info, status):
    audio_q.put(indata.copy())

def audio_worker():
    sd.default.samplerate = AUDIO_SR
    sd.default.channels = 1
    buf = np.empty((0,1), dtype=np.float32)
    last_emit = time.time()
    with sd.InputStream(callback=audio_callback):
        while True:
            chunk = audio_q.get()
            buf = np.vstack([buf, chunk])
            if time.time() - last_emit >= CHUNK_SEC:
                last_emit = time.time()
                samples = buf.flatten().astype(np.float32)
                buf = np.empty((0,1), dtype=np.float32)
                if len(samples) == 0:
                    continue
                segments, info = asr_model.transcribe(
                    samples,
                    language="en",
                    beam_size=1,
                    vad_filter=False,          # friendlier on short chunks
                    without_timestamps=True,
                    temperature=0.0,
                    task="transcribe"
                )
                parts = []
                for seg in segments:
                    s = (seg.text or "").strip()
                    if s:
                        parts.append(s)
                if not parts:
                    continue
                text = " ".join(parts)

                # Build & push events
                asyncio.run_coroutine_threadsafe(broadcast(
                    {"type":"transcript.partial","ts":time.time(),"text":text}), loop)

                for h in hint_cards(text):
                    asyncio.run_coroutine_threadsafe(broadcast(h), loop)

                code_evt = code_snippet_for(text) or design_snippet_for(text)
                if code_evt:
                    asyncio.run_coroutine_threadsafe(broadcast(code_evt), loop)

# startup
@app.on_event("startup")
async def _startup():
    threading.Thread(target=audio_worker, daemon=True).start()

# ------------------- MANUAL TEST ENDPOINT -------------------
@app.post("/inject")
async def inject(text: str = Body(..., embed=True)):
    await broadcast({"type":"transcript.partial","ts":time.time(),"text":text})
    for h in hint_cards(text):
        await broadcast(h)
    code_evt = code_snippet_for(text) or design_snippet_for(text)
    if code_evt:
        await broadcast(code_evt)
    return {"ok": True}


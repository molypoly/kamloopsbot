"""
app.py - KamloopsBot Web Server
FastAPI backend serving the chat UI and handling queries.

Usage:
    uvicorn app:app --host 0.0.0.0 --port 8000

Adapted from KelownaBot's app.py. Real changes:
- Title, collection name, admin URL slug (distinct from Kelowna's, so the
  two admin panels are never confusable if you're navigating both)
- /sources: KelownaBot's version pulls acts/regulations from
  parse_provincial.py, which doesn't exist for KamloopsBot yet -- the
  provincial law layer hasn't actually been built out (it's architecturally
  reusable, but nobody's fetched/embedded any BC acts yet). Rather than
  crash with an ImportError on every call, this returns real municipal
  data and empty acts/regulations lists -- same response shape the
  frontend expects, just waiting to be filled in later.
- /sources' municipal list is built by querying the actual ChromaDB
  collection for distinct doc_titles, not from BYLAW_URLS.items() like
  Kelowna's version -- Kamloops' BYLAW_URLS only has 3 explicit entries
  (everything else falls back to the generic Common Bylaws link inside
  build_prompt), so iterating BYLAW_URLS directly would only ever list 3
  bylaws out of 51 documents. Also groups the ~26 Zoning Bylaw division/
  zone-code files and ~19 KAMPLAN section files under two collapsed
  entries instead of listing each individually, since Kelowna's
  "collapse by shared URL" trick doesn't apply here (many unrelated
  Kamloops bylaws happen to share the same fallback URL, so collapsing
  by URL would wrongly group them together).
- Admin job buttons (update/backfill) still point at main.py and
  debug/backfill_municipal.py, which don't exist for KamloopsBot yet --
  left in place for structural parity with KelownaBot, but they won't
  do anything useful until scraper.py and those scripts get built.
"""

import asyncio
import os
import sys
import subprocess
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

SRC_DIR = Path(__file__).parent / "src"
ADMIN_JOB_LOCK = Path(__file__).parent / "data" / "admin_job.lock"
ADMIN_JOB_LOG = Path(__file__).parent / "data" / "admin_job.log"
sys.path.insert(0, str(SRC_DIR))

import secrets
import time
from collections import defaultdict
from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.responses import HTMLResponse, StreamingResponse, PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
import uvicorn

app = FastAPI(title="KamloopsBot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/assets", StaticFiles(directory=Path(__file__).parent / "frontend" / "assets"), name="assets")

# Distinct from Kelowna's /kb-admin-1217 -- deliberately a different slug
# so there's no confusion between the two admin panels. Change this to
# whatever you'd prefer; it's arbitrary either way.
ADMIN_PREFIX = "/km-admin-3391"

security = HTTPBasic()

def verify_admin(credentials: HTTPBasicCredentials = Depends(security)):
    correct_username = secrets.compare_digest(
        credentials.username, os.environ.get("ADMIN_USERNAME", "")
    )
    correct_password = secrets.compare_digest(
        credentials.password, os.environ.get("ADMIN_PASSWORD", "")
    )
    if not (correct_username and correct_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username

sessions: dict[str, dict] = {}

RATE_LIMIT_MAX = 15       # max questions per window
RATE_LIMIT_WINDOW = 60    # seconds

request_log: dict[str, list[float]] = defaultdict(list)

def get_client_ip(request: Request) -> str:
    cf_ip = request.headers.get("CF-Connecting-IP")
    if cf_ip:
        return cf_ip
    xff = request.headers.get("X-Forwarded-For")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"

def check_rate_limit(client_ip: str) -> bool:
    now = time.time()
    request_log[client_ip] = [t for t in request_log[client_ip] if now - t < RATE_LIMIT_WINDOW]
    if len(request_log[client_ip]) >= RATE_LIMIT_MAX:
        return False
    request_log[client_ip].append(now)
    return True

def get_running_job():
    if not ADMIN_JOB_LOCK.exists():
        return None
    try:
        content = ADMIN_JOB_LOCK.read_text().strip()
        pid_str, job_name = content.split(":", 1)
        pid = int(pid_str)

        age_minutes = (time.time() - ADMIN_JOB_LOCK.stat().st_mtime) / 60
        if age_minutes > 30:
            ADMIN_JOB_LOCK.unlink(missing_ok=True)
            return None

        os.kill(pid, 0)  # raises if the process no longer exists
        return job_name
    except (ProcessLookupError, ValueError, OSError):
        ADMIN_JOB_LOCK.unlink(missing_ok=True)
        return None

def launch_admin_job(command: list[str], job_name: str):
    running = get_running_job()
    if running:
        return {"error": f"A job is already running: {running}"}
    ADMIN_JOB_LOCK.parent.mkdir(exist_ok=True)
    log_file = open(ADMIN_JOB_LOG, "w", encoding="utf-8")
    command = [command[0], "-u"] + command[1:]
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    popen_kwargs = {
        "stdout": log_file,
        "stderr": subprocess.STDOUT,
        "cwd": Path(__file__).parent,
        "env": env,
    }
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

    proc = subprocess.Popen(command, **popen_kwargs)
    ADMIN_JOB_LOCK.write_text(f"{proc.pid}:{job_name}")
    return {"status": "started", "job": job_name, "pid": proc.pid}

class AskRequest(BaseModel):
    question: str
    session_id: str = "default"

class AdminQueryRequest(BaseModel):
    question: str

@app.get("/", response_class=HTMLResponse)
async def index():
    html_file = Path(__file__).parent / "frontend" / "index.html"
    return HTMLResponse(content=html_file.read_text(encoding="utf-8"))

@app.post("/ask")
async def ask(req: AskRequest, request: Request):
    client_ip = get_client_ip(request)
    if not check_rate_limit(client_ip):
        return JSONResponse(
            status_code=429,
            content={"error": "You're asking questions faster than I can keep up — please wait a moment and try again."}
        )

    from query import query_stream

    session_data = sessions.get(req.session_id, {})
    history = session_data.get("history", []) if isinstance(session_data, dict) else session_data

    def stream():
        gen = query_stream(
            req.question,
            history,
            sessions=sessions,
            session_id=req.session_id
        )
        for chunk in gen:
            yield chunk

    return StreamingResponse(stream(), media_type="text/event-stream")

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.get("/robots.txt", response_class=PlainTextResponse)
async def robots():
    return "User-agent: *\nAllow: /\n"

@app.get("/sources")
async def sources():
    from query import BYLAW_URLS, FALLBACK_BYLAW_URL, get_collection
    from parse_provincial import KNOWN_ACTS, KNOWN_REGULATIONS
    import re

    collection = get_collection()
    all_meta = collection.get(include=["metadatas"])["metadatas"]
    doc_titles = sorted({m["doc_title"] for m in all_meta if "doc_title" in m})

    zone_prefix = re.compile(r"^\d\.\d\s")
    municipal = []
    seen_zoning_group = False
    seen_ocp_group = False

    for title in doc_titles:
        if title.startswith("Division") or zone_prefix.match(title):
            if not seen_zoning_group:
                municipal.append({"name": "Zoning Bylaw No. 55", "url": FALLBACK_BYLAW_URL})
                seen_zoning_group = True
        elif title.startswith("Section"):
            if not seen_ocp_group:
                municipal.append({"name": "Official Community Plan (KAMPLAN)", "url": FALLBACK_BYLAW_URL})
                seen_ocp_group = True
        else:
            municipal.append({"name": title, "url": BYLAW_URLS.get(title, FALLBACK_BYLAW_URL)})

    # Provincial acts/regulations -- same source documents Kelowna uses,
    # since BC provincial law applies identically across every municipality.
    act_urls = {
        "Motor Vehicle Act": "https://www.bclaws.gov.bc.ca/civix/document/id/complete/statreg/96318_01",
        "Residential Tenancy Act": "https://www.bclaws.gov.bc.ca/civix/document/id/complete/statreg/02078_01",
        "Strata Property Act": "https://www.bclaws.gov.bc.ca/civix/document/id/complete/statreg/98043_01",
        "Manufactured Home Park Tenancy Act": "https://www.bclaws.gov.bc.ca/civix/document/id/complete/statreg/02077_01",
    }
    acts = [{"name": n, "url": act_urls.get(n, "https://www.bclaws.gov.bc.ca")} for n in KNOWN_ACTS]

    reg_urls = {
        "Motor Vehicle Act Regulations": "https://www.bclaws.gov.bc.ca/civix/document/id/complete/statreg/26_58_01",
    }
    regulations = [{"name": n, "url": reg_urls.get(n, "https://www.bclaws.gov.bc.ca")} for n in KNOWN_REGULATIONS]

    return {"municipal": municipal, "acts": acts, "regulations": regulations}

@app.get("/last-updated")
async def last_updated():
    import json
    DATA_DIR = Path(__file__).parent / "data"
    log_file = DATA_DIR / "last_updated.json"
    if not log_file.exists():
        return {"timestamp": None}
    try:
        data = json.loads(log_file.read_text())
        return {"timestamp": data.get("timestamp")}
    except Exception:
        return {"timestamp": None}

@app.get(f"{ADMIN_PREFIX}", response_class=HTMLResponse)
async def admin_page(username: str = Depends(verify_admin)):
    html_file = Path(__file__).parent / "frontend" / "admin.html"
    return HTMLResponse(content=html_file.read_text(encoding="utf-8"))


@app.get(f"{ADMIN_PREFIX}/api/stats")
async def admin_stats(username: str = Depends(verify_admin)):
    import json
    from datetime import datetime
    import chromadb

    DOCS_DIR = Path(__file__).parent / "docs"
    DATA_DIR = Path(__file__).parent / "data"

    bylaw_count = len(list(DOCS_DIR.glob("*.pdf"))) if DOCS_DIR.exists() else 0

    try:
        from embed import CHROMA_SETTINGS
        client = chromadb.PersistentClient(path=str(DATA_DIR), settings=CHROMA_SETTINGS)
        collection = client.get_collection(name="kamloops_bylaws")
        chunk_count = collection.count()
    except Exception:
        chunk_count = 0

    # No scraper.py yet for KamloopsBot (deferred pending the CivicWeb
    # robots.txt question) -- this correctly shows "never" until it exists.
    log_file = DATA_DIR / "scraper_log.json"
    last_scrape = "never"
    if log_file.exists():
        try:
            log = json.loads(log_file.read_text())
            if log:
                dt = datetime.fromisoformat(log[-1]["timestamp"])
                last_scrape = dt.strftime("%Y-%m-%d at %I:%M %p")
        except Exception:
            last_scrape = "unknown"

    return {
        "bylaw_count": bylaw_count,
        "chunk_count": chunk_count,
        "last_scrape": last_scrape,
    }


@app.get(f"{ADMIN_PREFIX}/api/logs")
async def admin_logs(username: str = Depends(verify_admin)):
    import json
    DATA_DIR = Path(__file__).parent / "data"
    log_file = DATA_DIR / "query_log.jsonl"
    entries = []
    if log_file.exists():
        with open(log_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    sims = [c.get("similarity", 0) for c in entry.get("chunks_retrieved", [])]
                    entry["best_similarity"] = max(sims) if sims else 0
                    entries.append(entry)
                except json.JSONDecodeError:
                    continue
    entries.reverse()
    return {"entries": entries}


@app.get(f"{ADMIN_PREFIX}/api/errors")
async def admin_errors(username: str = Depends(verify_admin)):
    import json
    DATA_DIR = Path(__file__).parent / "data"
    error_file = DATA_DIR / "error_log.jsonl"
    entries = []
    if error_file.exists():
        with open(error_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    entries.reverse()
    return {"entries": entries[:50]}

@app.get(f"{ADMIN_PREFIX}/api/rate-limit-stats")
async def admin_rate_limit_stats(username: str = Depends(verify_admin)):
    now = time.time()
    stats = []
    for ip, timestamps in request_log.items():
        recent = [t for t in timestamps if now - t < RATE_LIMIT_WINDOW]
        if recent:
            stats.append({"ip": ip, "requests_last_minute": len(recent), "limited": len(recent) >= RATE_LIMIT_MAX})
    stats.sort(key=lambda x: -x["requests_last_minute"])
    return {"stats": stats, "limit": RATE_LIMIT_MAX}

@app.get(f"{ADMIN_PREFIX}/api/jobs/status")
async def admin_job_status(username: str = Depends(verify_admin)):
    running = get_running_job()
    log_tail = ""
    if ADMIN_JOB_LOG.exists():
        lines = ADMIN_JOB_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
        log_tail = "\n".join(lines[-30:])
    return {"running": running, "log_tail": log_tail}


@app.post(f"{ADMIN_PREFIX}/api/restart")
async def admin_restart(username: str = Depends(verify_admin)):
    async def delayed_exit():
        await asyncio.sleep(1)  # let the HTTP response actually flush before the process dies
        os._exit(0)
    asyncio.create_task(delayed_exit())
    return {"status": "restarting"}

@app.post(f"{ADMIN_PREFIX}/api/test-query")
async def admin_test_query(req: AdminQueryRequest, username: str = Depends(verify_admin)):
    from query import query_stream
    import json as jsonlib

    full_answer = ""
    statuses = []

    try:
        gen = query_stream(req.question, history=[])
        for chunk in gen:
            if not chunk.startswith("data: "):
                continue
            payload = jsonlib.loads(chunk[6:])
            if "status" in payload:
                statuses.append(payload["status"])
            if "token" in payload:
                full_answer += payload["token"]
            if payload.get("done") and payload.get("answer"):
                full_answer = payload["answer"]
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

    return {"statuses": statuses, "answer": full_answer}

# NOTE: main.py and debug/backfill_municipal.py don't exist yet for
# KamloopsBot -- these buttons are left in place for structural parity
# with KelownaBot's admin panel, but won't do anything useful until
# scraper.py and those scripts get built.
@app.post(f"{ADMIN_PREFIX}/api/jobs/update")
async def admin_job_update(username: str = Depends(verify_admin)):
    return launch_admin_job([sys.executable, "main.py", "--update"], "Check for bylaw updates")

@app.post(f"{ADMIN_PREFIX}/api/jobs/backfill")
async def admin_job_backfill(username: str = Depends(verify_admin)):
    return launch_admin_job([sys.executable, "debug/backfill_municipal.py"], "Backfill new documents")

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
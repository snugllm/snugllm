"""SQLite experiment database: reproducible provenance (NN-11, ADR-006)."""
from __future__ import annotations

import datetime as _dt
import json
import sqlite3
import threading
import uuid
from pathlib import Path

from ..config import db_path

SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
  fingerprint TEXT PRIMARY KEY, path TEXT, name TEXT, model_type TEXT, bytes INTEGER, license TEXT, seen_at TEXT);
CREATE TABLE IF NOT EXISTS experiments (
  id TEXT PRIMARY KEY, model_fp TEXT, kind TEXT, plan TEXT, workload TEXT, status TEXT, verdict TEXT,
  output_path TEXT, output_fp TEXT, estimate TEXT, measurements TEXT, policy TEXT, manifest TEXT, error TEXT,
  parent_id TEXT, created_at TEXT, finished_at TEXT);
CREATE TABLE IF NOT EXISTS fingerprints (
  model_fp TEXT, workload TEXT, result TEXT, created_at TEXT, PRIMARY KEY (model_fp, workload));
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY, type TEXT, args TEXT, status TEXT, progress REAL, message TEXT, result TEXT, error TEXT,
  attempts INTEGER DEFAULT 0, created_at TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS importance (
  model_fp TEXT, profile TEXT, evidence TEXT, result TEXT, created_at TEXT, PRIMARY KEY (model_fp, profile, evidence));
"""
JSON_COLS = ("plan", "estimate", "measurements", "policy", "manifest")
JOB_JSON = ("args", "result")
_lock = threading.Lock()


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else db_path()
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self):
        c = sqlite3.connect(self.path, timeout=30)
        c.row_factory = sqlite3.Row
        return c

    # -------------------------------------------------------------- models
    def upsert_model(self, model) -> None:
        with _lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO models VALUES (?,?,?,?,?,?,?)",
                      (model.fingerprint, str(model.ckpt.path), model.name, model.report.model_type,
                       model.ckpt.total_bytes, model.ckpt.license, _now()))

    # --------------------------------------------------------- experiments
    def create(self, model_fp: str, kind: str, plan: dict, workload: str, policy: dict, estimate: dict,
               parent_id: str | None = None) -> str:
        eid = _dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        with _lock, self._conn() as c:
            c.execute("INSERT INTO experiments (id, model_fp, kind, plan, workload, status, policy, estimate, "
                      "parent_id, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (eid, model_fp, kind, json.dumps(plan), workload, "running", json.dumps(policy),
                       json.dumps(estimate, default=str), parent_id, _now()))
        return eid

    def update(self, eid: str, **fields) -> None:
        if not fields:
            return
        cols, vals = [], []
        for k, v in fields.items():
            cols.append(f"{k}=?")
            vals.append(json.dumps(v, default=str) if k in JSON_COLS else v)
        if fields.get("status") in ("done", "failed"):
            cols.append("finished_at=?")
            vals.append(_now())
        with _lock, self._conn() as c:
            c.execute(f"UPDATE experiments SET {', '.join(cols)} WHERE id=?", (*vals, eid))

    def get(self, eid: str) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM experiments WHERE id=?", (eid,)).fetchone()
        return self._row(r) if r else None

    def list(self, model_fp: str | None = None, limit: int = 100, *, parent_id: str | None = None) -> list[dict]:
        filters = {k: v for k, v in (("model_fp", model_fp), ("parent_id", parent_id)) if v is not None}
        q = "SELECT * FROM experiments"
        if filters:
            q += " WHERE " + " AND ".join(f"{k}=?" for k in filters)
        with self._conn() as c:
            rows = c.execute(q + " ORDER BY created_at DESC, rowid DESC LIMIT ?", (*filters.values(), limit)).fetchall()
        return [self._row(r) for r in rows]

    @staticmethod
    def _row(r) -> dict:
        d = dict(r)
        for k in JSON_COLS:
            if d.get(k):
                d[k] = json.loads(d[k])
        return d

    def mark_interrupted(self) -> int:
        """Called at startup: anything left running by a crash/reboot becomes 'interrupted' (resumable)."""
        with _lock, self._conn() as c:
            n = c.execute("UPDATE jobs SET status='interrupted', message='interrupted (process stopped)', "
                          "updated_at=? WHERE status IN ('running','cancelling','finalizing')", (_now(),)).rowcount
            c.execute("UPDATE experiments SET status='interrupted', verdict='unknown' WHERE status='running'")
        return n

    # ---------------------------------------------------------------- jobs
    def create_job(self, jid: str, jtype: str, args: dict) -> None:
        with _lock, self._conn() as c:
            c.execute("INSERT INTO jobs (id, type, args, status, progress, message, created_at, updated_at) "
                      "VALUES (?,?,?,?,?,?,?,?)", (jid, jtype, json.dumps(args), "queued", 0.0, "queued", _now(), _now()))

    def update_job(self, jid: str, *, expected_status: str | None = None, **fields) -> bool:
        cols, vals = [], []
        for k, v in fields.items():
            cols.append(f"{k}=?")
            vals.append(json.dumps(v, default=str) if k in JOB_JSON else v)
        cols.append("updated_at=?")
        vals.append(_now())
        clause = "id=?" if expected_status is None else "id=? AND status=?"
        conditions = (jid,) if expected_status is None else (jid, expected_status)
        with _lock, self._conn() as c:
            return c.execute(f"UPDATE jobs SET {', '.join(cols)} WHERE {clause}", (*vals, *conditions)).rowcount == 1

    def get_job(self, jid: str) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
        if not r:
            return None
        d = dict(r)
        for k in JOB_JSON:
            if d.get(k):
                d[k] = json.loads(d[k])
        return d

    def list_jobs(self, limit: int = 50) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT id, type, args, status, progress, message, error, attempts, created_at, updated_at, "
                             "result IS NOT NULL AS has_result "
                             "FROM jobs ORDER BY CASE WHEN status IN ('queued','running','cancelling','finalizing') "
                             "THEN 0 ELSE 1 END, created_at DESC, rowid DESC LIMIT ?", (limit,)).fetchall()
        jobs = []
        for row in rows:
            job = dict(row)
            args = json.loads(job.pop("args"))
            job["model"] = args.get("path") or args.get("tag")
            jobs.append(job)
        return jobs

    def queued_job_ids(self) -> list[str]:
        with self._conn() as c:
            return [r[0] for r in c.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY rowid")]

    # ------------------------------------------------------- fingerprints
    def save_fingerprint(self, model_fp: str, workload: str, result: dict) -> None:
        with _lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO fingerprints VALUES (?,?,?,?)",
                      (model_fp, workload, json.dumps(result, default=str), _now()))

    def get_fingerprint(self, model_fp: str, workload: str) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT result FROM fingerprints WHERE model_fp=? AND workload=?",
                          (model_fp, workload)).fetchone()
        return json.loads(r[0]) if r else None

    # ---------------------------------------------------------- importance
    def save_importance(self, model_fp: str, profile: str, evidence: str, result: dict) -> None:
        with _lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO importance VALUES (?,?,?,?,?)",
                      (model_fp, profile, evidence, json.dumps(result, default=str), _now()))

    def get_importance(self, model_fp: str, profile: str | None = None) -> dict | None:
        q = "SELECT result FROM importance WHERE model_fp=?"
        a: tuple = (model_fp,)
        if profile:
            q += " AND profile=?"
            a += (profile,)
        q += " ORDER BY CASE evidence WHEN 'calibration' THEN 0 ELSE 1 END, created_at DESC LIMIT 1"
        with self._conn() as c:
            r = c.execute(q, a).fetchone()
        return json.loads(r[0]) if r else None

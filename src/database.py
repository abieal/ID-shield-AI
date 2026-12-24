"""SQLite database layer for registered identities and masked scan audit logs."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

import config
from src.models import VerificationResult
from src.security import mask_id_number, mask_name


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def normalize_id_number(raw: str) -> str:
    """Normalize ID numbers for reliable indexed lookups."""
    return "".join(ch for ch in raw.upper().strip() if ch.isalnum() or ch in {"-", "/"})


@contextmanager
def get_connection(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    """Open a WAL-mode SQLite connection with row access by column name."""
    target = Path(db_path or config.DB_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[Path] = None) -> None:
    """Create schema tables and indexes if they do not already exist."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS registered_identities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                id_number TEXT NOT NULL UNIQUE,
                full_name TEXT NOT NULL,
                department TEXT NOT NULL,
                institution TEXT NOT NULL,
                program_role TEXT DEFAULT 'Student',
                valid_until TEXT,
                status TEXT NOT NULL DEFAULT 'active'
                    CHECK (status IN ('active', 'expired', 'revoked', 'suspended')),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_identities_id_number
                ON registered_identities (id_number);
            CREATE INDEX IF NOT EXISTS idx_identities_status
                ON registered_identities (status);

            CREATE TABLE IF NOT EXISTS scan_history (
                scan_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                source TEXT NOT NULL,
                filename_sanitized TEXT NOT NULL,
                image_sha256 TEXT NOT NULL,
                verdict TEXT NOT NULL CHECK (verdict IN ('GENUINE', 'SUSPICIOUS', 'FAKE')),
                confidence_label TEXT NOT NULL,
                risk_score REAL NOT NULL,
                extracted_id_masked TEXT,
                extracted_name_masked TEXT,
                extracted_department TEXT,
                extracted_institution TEXT,
                db_match_status TEXT NOT NULL,
                forensic_score REAL NOT NULL,
                gemini_status TEXT NOT NULL,
                gemini_score REAL,
                summary_reason TEXT NOT NULL,
                recommended_action TEXT NOT NULL,
                report_json TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_scans_created_at
                ON scan_history (created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_scans_verdict
                ON scan_history (verdict);
            """
        )


def upsert_identity(
    id_number: str,
    full_name: str,
    department: str,
    institution: str,
    program_role: str = "Student",
    valid_until: Optional[str] = None,
    status: str = "active",
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Insert or update a registered identity record."""
    norm_id = normalize_id_number(id_number)
    if not norm_id:
        raise ValueError("ID number cannot be empty.")
    if status not in {"active", "expired", "revoked", "suspended"}:
        raise ValueError(f"Invalid identity status: {status}")

    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO registered_identities (
                id_number, full_name, department, institution,
                program_role, valid_until, status, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id_number) DO UPDATE SET
                full_name = excluded.full_name,
                department = excluded.department,
                institution = excluded.institution,
                program_role = excluded.program_role,
                valid_until = excluded.valid_until,
                status = excluded.status,
                updated_at = excluded.updated_at
            """,
            (
                norm_id,
                full_name.strip(),
                department.strip(),
                institution.strip(),
                program_role.strip() or "Student",
                (valid_until or "").strip() or None,
                status,
                now,
                now,
            ),
        )
        row = conn.execute(
            "SELECT * FROM registered_identities WHERE id_number = ?",
            (norm_id,),
        ).fetchone()
    return dict(row)


def get_identity_by_number(
    id_number: str, db_path: Optional[Path] = None
) -> Optional[dict[str, Any]]:
    """Fetch a registered identity using normalized ID number matching."""
    norm_id = normalize_id_number(id_number)
    if not norm_id:
        return None
    compact_target = "".join(ch for ch in norm_id if ch.isalnum())

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM registered_identities WHERE id_number = ?",
            (norm_id,),
        ).fetchone()
        if row:
            return dict(row)

        # Secondary pass: match ignoring punctuation/hyphens (handles OCR dash drops)
        rows = conn.execute("SELECT * FROM registered_identities").fetchall()
        for r in rows:
            compact_db = "".join(ch for ch in r["id_number"] if ch.isalnum())
            if compact_db == compact_target:
                return dict(r)
    return None


def list_identities(
    search: str = "",
    status_filter: str = "all",
    masked: bool = True,
    db_path: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """List registered identities with optional search, status filter, and PII masking."""
    query = "SELECT * FROM registered_identities WHERE 1=1"
    params: list[Any] = []
    if status_filter and status_filter != "all":
        query += " AND status = ?"
        params.append(status_filter)
    if search.strip():
        like = f"%{search.strip()}%"
        query += (
            " AND (id_number LIKE ? OR full_name LIKE ? OR department LIKE ? OR institution LIKE ?)"
        )
        params.extend([like, like, like, like])
    query += " ORDER BY id_number ASC"

    with get_connection(db_path) as conn:
        rows = [dict(r) for r in conn.execute(query, params).fetchall()]

    if masked:
        for row in rows:
            row["id_number_display"] = mask_id_number(row["id_number"])
            row["full_name_display"] = mask_name(row["full_name"])
    else:
        for row in rows:
            row["id_number_display"] = row["id_number"]
            row["full_name_display"] = row["full_name"]
    return rows


def count_identities(db_path: Optional[Path] = None) -> int:
    with get_connection(db_path) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM registered_identities").fetchone()[0])


def delete_identity(id_number: str, db_path: Optional[Path] = None) -> bool:
    norm_id = normalize_id_number(id_number)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM registered_identities WHERE id_number = ?",
            (norm_id,),
        )
        return cur.rowcount > 0


def record_scan(result: VerificationResult, db_path: Optional[Path] = None) -> None:
    """Persist a privacy-minimized scan record to the SQLite audit log."""
    masked_payload = result.to_masked_dict()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO scan_history (
                scan_id, created_at, source, filename_sanitized, image_sha256,
                verdict, confidence_label, risk_score,
                extracted_id_masked, extracted_name_masked,
                extracted_department, extracted_institution,
                db_match_status, forensic_score,
                gemini_status, gemini_score,
                summary_reason, recommended_action, report_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result.scan_id,
                result.timestamp,
                result.source,
                result.filename_sanitized,
                result.image_sha256,
                result.verdict,
                result.confidence_label,
                float(result.risk_score),
                mask_id_number(result.extracted.id_number),
                mask_name(result.extracted.name),
                result.extracted.department,
                result.extracted.institution,
                result.identity_match.status,
                float(result.forensics.overall_indicator_score),
                result.gemini.status,
                result.gemini.visual_risk_score,
                result.summary_reason,
                result.recommended_action,
                json.dumps(masked_payload, ensure_ascii=False),
            ),
        )


def list_scans(
    limit: int = 100,
    verdict_filter: str = "all",
    search: str = "",
    db_path: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Retrieve masked scan history records ordered newest first."""
    query = """
        SELECT scan_id, created_at, source, filename_sanitized, image_sha256,
               verdict, confidence_label, risk_score,
               extracted_id_masked, extracted_name_masked,
               extracted_department, extracted_institution,
               db_match_status, forensic_score,
               gemini_status, gemini_score,
               summary_reason, recommended_action
        FROM scan_history
        WHERE 1=1
    """
    params: list[Any] = []
    if verdict_filter and verdict_filter != "all":
        query += " AND verdict = ?"
        params.append(verdict_filter.upper())
    if search.strip():
        like = f"%{search.strip()}%"
        query += (
            " AND (scan_id LIKE ? OR filename_sanitized LIKE ? OR "
            "COALESCE(extracted_department,'') LIKE ? OR "
            "COALESCE(extracted_institution,'') LIKE ? OR "
            "db_match_status LIKE ?)"
        )
        params.extend([like, like, like, like, like])

    query += " ORDER BY created_at DESC LIMIT ?"
    params.append(max(1, min(limit, 500)))

    with get_connection(db_path) as conn:
        return [dict(r) for r in conn.execute(query, params).fetchall()]


def get_scan(scan_id: str, db_path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    """Fetch a single scan audit record including its masked JSON report."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM scan_history WHERE scan_id = ?", (scan_id,)
        ).fetchone()
    if not row:
        return None
    record = dict(row)
    record["report"] = json.loads(record.pop("report_json"))
    return record


def delete_scan(scan_id: str, db_path: Optional[Path] = None) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM scan_history WHERE scan_id = ?", (scan_id,))
        return cur.rowcount > 0


def get_dashboard_stats(db_path: Optional[Path] = None) -> dict[str, Any]:
    """Compute summary metrics for the ID Shield dashboard."""
    with get_connection(db_path) as conn:
        total = int(conn.execute("SELECT COUNT(*) FROM scan_history").fetchone()[0])
        by_verdict_rows = conn.execute(
            "SELECT verdict, COUNT(*) AS cnt FROM scan_history GROUP BY verdict"
        ).fetchall()
        by_verdict = {"GENUINE": 0, "SUSPICIOUS": 0, "FAKE": 0}
        for r in by_verdict_rows:
            by_verdict[r["verdict"]] = int(r["cnt"])

        avg_risk_row = conn.execute(
            "SELECT AVG(risk_score) AS avg_risk FROM scan_history"
        ).fetchone()
        avg_risk = float(avg_risk_row["avg_risk"] or 0.0)

        source_rows = conn.execute(
            "SELECT source, COUNT(*) AS cnt FROM scan_history GROUP BY source"
        ).fetchall()
        by_source = {r["source"]: int(r["cnt"]) for r in source_rows}

        match_rows = conn.execute(
            "SELECT db_match_status, COUNT(*) AS cnt FROM scan_history GROUP BY db_match_status"
        ).fetchall()
        by_match = {r["db_match_status"]: int(r["cnt"]) for r in match_rows}

        registered_total = int(
            conn.execute("SELECT COUNT(*) FROM registered_identities").fetchone()[0]
        )
        registered_active = int(
            conn.execute(
                "SELECT COUNT(*) FROM registered_identities WHERE status = 'active'"
            ).fetchone()[0]
        )

    return {
        "total_scans": total,
        "genuine_count": by_verdict["GENUINE"],
        "suspicious_count": by_verdict["SUSPICIOUS"],
        "fake_count": by_verdict["FAKE"],
        "avg_risk_score": round(avg_risk, 1),
        "by_verdict": by_verdict,
        "by_source": by_source,
        "by_match_status": by_match,
        "registered_total": registered_total,
        "registered_active": registered_active,
    }

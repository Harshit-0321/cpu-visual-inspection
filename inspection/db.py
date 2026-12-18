"""MySQL persistence for inspections and reviewer verdicts (PyMySQL, plain SQL)."""
from __future__ import annotations

import os
from datetime import datetime, timezone

import pymysql
from pymysql.cursors import DictCursor

from .config import PROJECT_ROOT

OUTCOMES = ("good", "confirmed_defect", "unsure")


class DatabaseUnavailable(RuntimeError):
    """MySQL could not be reached or rejected the connection."""


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        pass


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class ReviewStore:
    def __init__(self, host: str, port: int, user: str, password: str, database: str, connect_timeout: int = 3):
        self.params = dict(host=host, port=int(port), user=user, password=password, database=database,
                           connect_timeout=connect_timeout, cursorclass=DictCursor, autocommit=False)

    @classmethod
    def from_env(cls) -> "ReviewStore":
        _load_dotenv()
        return cls(
            host=os.environ.get("MYSQL_HOST", "127.0.0.1"),
            port=int(os.environ.get("MYSQL_PORT", "3306")),
            user=os.environ.get("MYSQL_USER", "inspector"),
            password=os.environ.get("MYSQL_PASSWORD", ""),
            database=os.environ.get("MYSQL_DATABASE", "capsule_inspection"),
        )

    def _connect(self):
        try:
            return pymysql.connect(**self.params)
        except pymysql.MySQLError as e:
            raise DatabaseUnavailable(f"MySQL unavailable at {self.params['host']}:{self.params['port']} ({e.args[0] if e.args else e})") from e

    def available(self) -> bool:
        try:
            conn = self._connect()
            conn.close()
            return True
        except DatabaseUnavailable:
            return False

    def init_schema(self) -> None:
        sql = (PROJECT_ROOT / "sql" / "schema.sql").read_text(encoding="utf-8")
        statements = [s.strip() for s in "\n".join(
            line for line in sql.splitlines() if not line.strip().startswith("--")).split(";") if s.strip()]
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                for s in statements:
                    cur.execute(s)
            conn.commit()
        finally:
            conn.close()

    def save_inspection(self, rec: dict) -> None:
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO inspections (inspection_id, created_at, image_name, detector_name, detector_version,"
                    " score, recommendation, review_cutoff, flag_cutoff, latency_ms, model_ms)"
                    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    (rec["inspection_id"], rec["created_at"], rec.get("image_name"), rec["detector_name"],
                     rec["detector_version"], rec["score"], rec["recommendation"], rec["review_cutoff"],
                     rec.get("flag_cutoff"), rec["latency_ms"], rec["model_ms"]),
                )
            conn.commit()
        except pymysql.MySQLError as e:
            conn.rollback()
            raise DatabaseUnavailable(str(e)) from e
        finally:
            conn.close()

    def save_review(self, inspection_id: str, outcome: str) -> dict:
        """Insert a verdict. Raises KeyError if the inspection is unknown. Returns the stored row."""
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {OUTCOMES}")
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT inspection_id FROM inspections WHERE inspection_id = %s", (inspection_id,))
                if cur.fetchone() is None:
                    raise KeyError(inspection_id)
                now = utc_now()
                cur.execute("INSERT INTO reviews (inspection_id, reviewed_at, outcome) VALUES (%s, %s, %s)",
                            (inspection_id, now, outcome))
                review_id = cur.lastrowid
            conn.commit()
            # Read it back so the caller only reports success for a row that really exists.
            with conn.cursor() as cur:
                cur.execute("SELECT review_id, inspection_id, reviewed_at, outcome FROM reviews WHERE review_id = %s", (review_id,))
                return cur.fetchone()
        except pymysql.MySQLError as e:
            conn.rollback()
            raise DatabaseUnavailable(str(e)) from e
        finally:
            conn.close()

    def recent(self, limit: int = 20) -> list[dict]:
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT i.inspection_id, i.created_at, i.image_name, i.detector_name, i.detector_version,"
                    " i.score, i.recommendation, i.latency_ms, r.outcome AS reviewer_outcome, r.reviewed_at"
                    " FROM inspections i"
                    " LEFT JOIN reviews r ON r.review_id = ("
                    "   SELECT MAX(r2.review_id) FROM reviews r2 WHERE r2.inspection_id = i.inspection_id)"
                    " ORDER BY i.created_at DESC LIMIT %s",
                    (int(limit),),
                )
                return list(cur.fetchall())
        except pymysql.MySQLError as e:
            raise DatabaseUnavailable(str(e)) from e
        finally:
            conn.close()

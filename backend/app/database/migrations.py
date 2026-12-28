"""
Idempotent, inspect-driven schema migrations compatible with both SQLite and MySQL.

Design rules:
- Never drops, recreates, or overwrites existing tables or data.
- Checks existing tables, columns, and indexes via SQLAlchemy `inspect(engine)`
  before executing DDL.
- Does NOT silently swallow unexpected DDL errors; logs and re-raises them.
- Creates only explicitly registered additive tables (does not substitute
  `Base.metadata.create_all()` for versioned/targeted migrations).
"""
import logging
from datetime import datetime
from typing import Dict, List, Tuple

from sqlalchemy import inspect, text

logger = logging.getLogger(__name__)

# (table_name, column_name, column_ddl)
COLUMN_MIGRATIONS: List[Tuple[str, str, str]] = [
    # PatientProfile enhancements
    ("patient_profiles", "emergency_active", "BOOLEAN DEFAULT 0"),
    ("patient_profiles", "date_of_birth", "VARCHAR(20)"),
    ("patient_profiles", "gender", "VARCHAR(50)"),
    ("patient_profiles", "phone", "VARCHAR(50)"),
    # CaregiverProfile enhancements
    ("caregiver_profiles", "address", "VARCHAR(255)"),
    # PatientCaregiver linking status & metadata
    ("patient_caregivers", "status", "VARCHAR(50) DEFAULT 'approved'"),
    ("patient_caregivers", "notes", "TEXT"),
    ("patient_caregivers", "updated_at", "DATETIME"),
    # Phase 3 correction: deterministic recurring reminder occurrence key
    ("reminder_events", "occurrence_key", "VARCHAR(100)"),
]

# (table_name, index_name, column_name)
INDEX_MIGRATIONS: List[Tuple[str, str, str]] = [
    ("reminder_events", "ix_reminder_events_occurrence_key", "occurrence_key"),
]

# Explicitly registered additive tables created only if missing on existing DBs
ADDITIVE_TABLE_NAMES = [
    "reminder_events",
    "voice_interaction_events",
]


def _backfill_reminder_occurrence_keys(conn) -> int:
    """
    Backfills `reminder_events.occurrence_key` strictly from persisted
    `(reminder_id, scheduled_for)` values without fabricating timestamps or rows.
    """
    rows = conn.execute(
        text(
            "SELECT id, reminder_id, scheduled_for FROM reminder_events "
            "WHERE occurrence_key IS NULL"
        )
    ).fetchall()

    updated = 0
    for row in rows:
        ev_id, reminder_id, sched_raw = row[0], row[1], row[2]
        if sched_raw is None:
            occ_key = f"rem:{reminder_id}@unscheduled"
        else:
            if isinstance(sched_raw, datetime):
                sched_dt = sched_raw
            else:
                sched_str = str(sched_raw).strip()
                sched_dt = None
                for fmt in (
                    "%Y-%m-%d %H:%M:%S.%f",
                    "%Y-%m-%d %H:%M:%S",
                    "%Y-%m-%dT%H:%M:%S.%f",
                    "%Y-%m-%dT%H:%M:%S",
                    "%Y-%m-%d %H:%M",
                ):
                    try:
                        sched_dt = datetime.strptime(sched_str, fmt)
                        break
                    except ValueError:
                        continue
            if sched_dt is not None:
                occ_key = f"rem:{reminder_id}@{sched_dt.strftime('%Y-%m-%dT%H:%M:%S')}"
            else:
                occ_key = f"rem:{reminder_id}@unscheduled"

        conn.execute(
            text("UPDATE reminder_events SET occurrence_key = :occ_key WHERE id = :ev_id"),
            {"occ_key": occ_key, "ev_id": ev_id},
        )
        updated += 1
    return updated


def apply_database_migrations(engine) -> Dict[str, int]:
    """
    Applies safe, idempotent, inspect-driven migrations for SQLite and MySQL.
    Preserves all existing records and relationships.

    Returns a summary dict of applied actions (tables_created, columns_added,
    indexes_created, backfilled_rows).
    """
    from app.database.db import Base
    import app.database.models  # noqa: F401

    summary = {
        "tables_created": 0,
        "columns_added": 0,
        "indexes_created": 0,
        "backfilled_rows": 0,
    }

    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())

    # 1. Create explicitly registered additive tables only if core anchor tables exist
    #    (or create them directly if missing so fresh+existing DBs both stay consistent).
    if "patient_profiles" in existing_tables and "reminders" in existing_tables:
        for table_name in ADDITIVE_TABLE_NAMES:
            if table_name not in existing_tables:
                table_obj = Base.metadata.tables.get(table_name)
                if table_obj is not None:
                    logger.info("Creating additive table '%s'.", table_name)
                    table_obj.create(bind=engine, checkfirst=True)
                    summary["tables_created"] += 1
                    existing_tables.add(table_name)

    # Refresh inspector after any table creation
    inspector = inspect(engine)
    columns_by_table: Dict[str, set] = {}
    indexes_by_table: Dict[str, set] = {}
    for tbl in existing_tables:
        columns_by_table[tbl] = {col["name"] for col in inspector.get_columns(tbl)}
        indexes_by_table[tbl] = {idx["name"] for idx in inspector.get_indexes(tbl) if idx.get("name")}

    with engine.begin() as conn:
        # 2. Add missing columns (no bare except swallowing real errors)
        for table_name, col_name, col_ddl in COLUMN_MIGRATIONS:
            if table_name not in existing_tables:
                continue
            if col_name in columns_by_table.get(table_name, set()):
                continue
            stmt = f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_ddl}"
            logger.info("Applying column migration: %s", stmt)
            conn.execute(text(stmt))
            columns_by_table[table_name].add(col_name)
            summary["columns_added"] += 1

        # 3. Create missing indexes (SQLite + MySQL compatible syntax)
        for table_name, idx_name, col_name in INDEX_MIGRATIONS:
            if table_name not in existing_tables:
                continue
            if col_name not in columns_by_table.get(table_name, set()):
                continue
            if idx_name in indexes_by_table.get(table_name, set()):
                continue
            stmt = f"CREATE INDEX {idx_name} ON {table_name} ({col_name})"
            logger.info("Applying index migration: %s", stmt)
            conn.execute(text(stmt))
            indexes_by_table[table_name].add(idx_name)
            summary["indexes_created"] += 1

        # 4. Data-preserving idempotent backfills
        if "patient_caregivers" in existing_tables and "status" in columns_by_table.get("patient_caregivers", set()):
            conn.execute(
                text(
                    "UPDATE patient_caregivers SET status = 'approved' "
                    "WHERE status IS NULL OR status = ''"
                )
            )

        if "patient_profiles" in existing_tables and "emergency_active" in columns_by_table.get("patient_profiles", set()):
            conn.execute(
                text("UPDATE patient_profiles SET emergency_active = 0 WHERE emergency_active IS NULL")
            )

        if "reminder_events" in existing_tables and "occurrence_key" in columns_by_table.get("reminder_events", set()):
            summary["backfilled_rows"] = _backfill_reminder_occurrence_keys(conn)

    print(f"[MIGRATION] Safe schema migrations applied successfully ({summary}).")
    return summary

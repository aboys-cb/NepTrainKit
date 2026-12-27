from __future__ import annotations

import os
import shutil
import sqlite3
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Column,
    MetaData,
    String,
    Table,
    create_engine,
    delete,
    event,
    inspect,
    select,
    update,
)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from NepTrainKit import module_path
from NepTrainKit.paths import get_user_config_path


def _load_sqlite_config_rows_readonly(db_path: Path) -> dict[tuple[str, str], str]:
    """Read key-value pairs from a SQLite config DB in strict read-only mode."""
    rows: dict[tuple[str, str], str] = {}
    if not db_path.is_file():
        return rows
    base_uri = db_path.resolve().as_uri()
    for query in ("mode=ro", "mode=ro&immutable=1"):
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(f"{base_uri}?{query}", uri=True)
            for section, option, value in conn.execute(
                "SELECT section, option, value FROM config"
            ):
                rows[(str(section), str(option))] = value
            return rows
        except (OSError, sqlite3.Error):
            rows.clear()
        finally:
            if conn is not None:
                conn.close()
    return {}


def _apply_saved_log_level_locked() -> None:
    from NepTrainKit.logging_config import (
        DEFAULT_LOG_LEVEL,
        get_pinned_level,
        normalize_log_level,
        set_log_level,
    )

    # A caller that pinned a level (the workflow/MCP CLI) owns it: connecting
    # config must not silently undo that choice.
    if get_pinned_level() is not None:
        return
    stored = Config.get("logging", "level", DEFAULT_LOG_LEVEL)
    set_log_level(normalize_log_level(stored))


class Config:

    _instance = None
    init_flag = False
    _missing = object()
    _value_cache: dict[tuple[str, str], Any] = {}
    _lock = threading.RLock()
    _log_level_applied = False

    def __new__(cls, *args):
        with cls._lock:
            if cls._instance is None:
                cls._instance = object.__new__(cls)
                cls._instance.engine = None
                cls._instance._metadata = None
                cls._instance._config_table = None
                cls._instance._read_only_fallback = False
                cls._instance._memory_store = {}
            return cls._instance

    def __init__(self):
        Config._ensure_connected()

    @classmethod
    def _ensure_connected(cls, *, strict: bool = False) -> Config:
        with cls._lock:
            if cls._instance is not None and cls.init_flag:
                return cls._instance
            cfg = cls.__new__(cls)
            try:
                cfg.connect_db(strict=strict)
                cls.init_flag = True
            except (OSError, SQLAlchemyError):
                cls._dispose_instance_engine(cfg)
                cls._instance = None
                cls.init_flag = False
                raise
            if not cls._log_level_applied:
                cls._log_level_applied = True
                _apply_saved_log_level_locked()
            return cfg

    @staticmethod
    def _dispose_instance_engine(cfg: Config) -> None:
        engine = getattr(cfg, "engine", None)
        if engine is not None:
            try:
                engine.dispose()
            except Exception:
                pass
            cfg.engine = None
        cfg._config_table = None
        cfg._metadata = None

    @staticmethod
    def _seed_db_file(user_config_path: Path, db_file: Path) -> None:
        if db_file.exists():
            return
        user_config_path.mkdir(parents=True, exist_ok=True)
        if db_file.exists():
            return
        bundled = module_path / "Config/config.sqlite"
        with tempfile.NamedTemporaryFile(
            prefix=".config-",
            suffix=".sqlite.tmp",
            dir=user_config_path,
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
        try:
            shutil.copyfile(bundled, tmp_path)
            if db_file.exists():
                return
            try:
                os.replace(tmp_path, db_file)
            except (FileExistsError, PermissionError):
                if not db_file.exists():
                    raise
        finally:
            tmp_path.unlink(missing_ok=True)

    def _activate_readonly_fallback(self, db_file: Path | None = None) -> None:
        self._dispose_instance_engine(self)
        bundled = module_path / "Config/config.sqlite"
        store = _load_sqlite_config_rows_readonly(bundled)
        if db_file is not None:
            store.update(_load_sqlite_config_rows_readonly(db_file))
        self._memory_store = store
        self._read_only_fallback = True
        Config._value_cache.clear()

    def connect_db(self, *, strict: bool = False):
        with Config._lock:
            Config._value_cache.clear()
            self._dispose_instance_engine(self)
            self._read_only_fallback = False
            self._memory_store = {}
            db_file: Path | None = None
            try:
                user_config_path = get_user_config_path()
                db_file = user_config_path / "config.sqlite"
                self._seed_db_file(user_config_path, db_file)

                # Initialize SQLAlchemy engine for SQLite
                url = f"sqlite:///{db_file.as_posix()}"
                # check_same_thread=False to be safe with GUI/worker thread contexts
                engine: Engine = create_engine(
                    url,
                    future=True,
                    connect_args={"check_same_thread": False, "timeout": 5.0},
                )

                @event.listens_for(engine, "connect")
                def _configure_sqlite(dbapi_conn, _connection_record):
                    cursor = dbapi_conn.cursor()
                    try:
                        cursor.execute("PRAGMA busy_timeout=5000;")
                        cursor.execute("PRAGMA journal_mode=WAL;")
                    finally:
                        cursor.close()

                self.engine = engine

                # Ensure the table exists (reflect if present, otherwise create)
                self._metadata = MetaData()
                inspector = inspect(self.engine)
                if inspector.has_table("config"):
                    self._config_table = Table(
                        "config", self._metadata, autoload_with=self.engine
                    )
                else:
                    self._config_table = Table(
                        "config",
                        self._metadata,
                        Column("section", String, primary_key=True),
                        Column("option", String, primary_key=True),
                        Column("value", String),
                    )
                    self._metadata.create_all(self.engine)
            except (OSError, SQLAlchemyError):
                if strict:
                    self._dispose_instance_engine(self)
                    raise
                if db_file is None:
                    try:
                        db_file = get_user_config_path(create=False) / "config.sqlite"
                    except Exception:
                        db_file = None
                self._activate_readonly_fallback(db_file)

    @classmethod
    def get_path(cls, section="setting", option="last_path") -> Path:
        """Return the last-used path as a :class:`Path` instance."""
        raw = cls.get(section, option)
        if raw:
            candidate = Path(raw)
            if candidate.exists():
                return candidate
        return Path("./")

    @classmethod
    def has_option(cls, section, option) -> bool:
        return cls.get(section, option) is not None

    @classmethod
    def getboolean(cls, section, option, fallback=None) -> bool | None:
        raw = cls.get(section, option, fallback)
        if isinstance(raw, bool):
            return raw
        if raw is None:
            return fallback
        if isinstance(raw, (int, float)):
            return bool(raw)
        if isinstance(raw, str):
            s = raw.strip().lower()
            if s in {"1", "true", "yes", "on"}:
                return True
            if s in {"0", "false", "no", "off"}:
                return False
        return fallback

    @classmethod
    def getint(cls, section, option, fallback=None) -> int | None:
        raw = cls.get(section, option, fallback)
        if isinstance(raw, int):
            return raw
        if raw is None:
            return fallback
        try:
            return int(str(raw).strip())
        except Exception:
            return fallback

    @classmethod
    def getfloat(cls, section, option, fallback=None) -> float | None:
        raw = cls.get(section, option, fallback)
        if isinstance(raw, float):
            return raw
        if isinstance(raw, int):
            return float(raw)
        if raw is None:
            return fallback
        try:
            return float(str(raw).strip())
        except Exception:
            return fallback

    @classmethod
    def get(cls, section, option, fallback=None) -> Any:
        cache_key = (section, option)
        with cls._lock:
            cfg = cls._ensure_connected()
            if cache_key in cls._value_cache:
                cached = cls._value_cache[cache_key]
                if cached is cls._missing:
                    return fallback
                return cached
            if cfg._read_only_fallback:
                if cache_key in cfg._memory_store:
                    val = cfg._memory_store[cache_key]
                    cls._value_cache[cache_key] = val
                    return val
                cls._value_cache[cache_key] = cls._missing
                return fallback
            try:
                table = cfg._config_table
                with cfg.engine.connect() as conn:
                    stmt = (
                        select(table.c.value)
                        .where(table.c.section == section, table.c.option == option)
                        .limit(1)
                    )
                    result = conn.execute(stmt).scalar_one_or_none()
                if result is None:
                    cls._value_cache[cache_key] = cls._missing
                    return fallback
                cls._value_cache[cache_key] = result
                return result
            except (SQLAlchemyError, OSError):
                # Fallback behavior in case of unexpected DB errors
                return fallback

    @classmethod
    def list_options(cls, section: str) -> list[str]:
        """Return all option keys under a section."""
        with cls._lock:
            cfg = cls._ensure_connected()
            if cfg._read_only_fallback:
                return [opt for sec, opt in cfg._memory_store if sec == section]
            try:
                table = cfg._config_table
                with cfg.engine.connect() as conn:
                    stmt = select(table.c.option).where(table.c.section == section)
                    result = conn.execute(stmt).scalars().all()
                return list(result)
            except (SQLAlchemyError, OSError):
                return []

    @classmethod
    def get_section(cls, section: str) -> dict[str, Any]:
        """Return a mapping of option->value for a section."""
        with cls._lock:
            cfg = cls._ensure_connected()
            if cfg._read_only_fallback:
                return {
                    opt: val
                    for (sec, opt), val in cfg._memory_store.items()
                    if sec == section
                }
            try:
                table = cfg._config_table
                with cfg.engine.connect() as conn:
                    stmt = select(table.c.option, table.c.value).where(
                        table.c.section == section
                    )
                    result = conn.execute(stmt).fetchall()
                return {row[0]: row[1] for row in result}
            except (SQLAlchemyError, OSError):
                return {}

    @classmethod
    def set(cls, section, option, value):
        with cls._lock:
            if option == "theme":
                cls.theme = value
            cfg = cls._ensure_connected()
            val_str = str(value)
            if cfg._read_only_fallback:
                cfg._memory_store[(section, option)] = val_str
                cls._value_cache[(section, option)] = val_str
                return
            table = cfg._config_table
            with cfg.engine.begin() as conn:
                # Try update first; if no row affected, insert
                upd = (
                    update(table)
                    .where(table.c.section == section, table.c.option == option)
                    .values(value=val_str)
                )
                res = conn.execute(upd)
                if res.rowcount == 0:
                    ins = table.insert().values(
                        section=section, option=option, value=val_str
                    )
                    conn.execute(ins)
            cls._value_cache[(section, option)] = val_str

    @classmethod
    def update_section(cls, old, new):
        with cls._lock:
            cfg = cls._ensure_connected()
            if cfg._read_only_fallback:
                updated: dict[tuple[str, str], str] = {}
                for (sec, opt), val in cfg._memory_store.items():
                    updated[(new if sec == old else sec, opt)] = val
                cfg._memory_store = updated
                cls._value_cache.clear()
                return
            table = cfg._config_table
            with cfg.engine.begin() as conn:
                stmt = update(table).where(table.c.section == old).values(section=new)
                conn.execute(stmt)
            cls._value_cache.clear()

    @classmethod
    def delete(cls, section: str, option: str) -> int:
        """Delete a single config entry and return the number of rows removed."""
        with cls._lock:
            cfg = cls._ensure_connected()
            if cfg._read_only_fallback:
                removed = 1 if cfg._memory_store.pop((section, option), None) is not None else 0
                cls._value_cache.pop((section, option), None)
                return removed
            try:
                table = cfg._config_table
                with cfg.engine.begin() as conn:
                    stmt = delete(table).where(
                        table.c.section == section, table.c.option == option
                    )
                    res = conn.execute(stmt)
                cls._value_cache.pop((section, option), None)
                return int(getattr(res, "rowcount", 0) or 0)
            except (SQLAlchemyError, OSError):
                return 0

    @classmethod
    def delete_section(cls, section: str) -> int:
        """Delete all entries under ``section`` and return rows removed."""
        with cls._lock:
            cfg = cls._ensure_connected()
            if cfg._read_only_fallback:
                keys = [key for key in cfg._memory_store if key[0] == section]
                for key in keys:
                    cfg._memory_store.pop(key, None)
                for key in list(cls._value_cache):
                    if key[0] == section:
                        cls._value_cache.pop(key, None)
                return len(keys)
            try:
                table = cfg._config_table
                with cfg.engine.begin() as conn:
                    stmt = delete(table).where(table.c.section == section)
                    res = conn.execute(stmt)
                for key in list(cls._value_cache):
                    if key[0] == section:
                        cls._value_cache.pop(key, None)
                return int(getattr(res, "rowcount", 0) or 0)
            except (SQLAlchemyError, OSError):
                return 0


# Desktop startup imports NepTrainKit.startup before NepTrainKit.config so an
# unusable configuration directory fails closed with an actionable error.
# All other callers (CLI, MCP, headless core, read-only containers) stay lazy.
if "NepTrainKit.startup" in sys.modules:
    Config._ensure_connected(strict=True)

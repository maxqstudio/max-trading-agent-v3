from __future__ import annotations

from pathlib import Path
import sys
import asyncio
import sqlite3

from backend.core.config import EnvSettings, load_trading_config
from backend.storage.database import Database, copy_legacy_v3_database
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mt5_ea


ROOT = Path(__file__).resolve().parents[1]
V3_BRIDGE = "v3_bridge_unique_test_token_123456789"
V3_CONTROL = "v3_control_unique_test_token_987654321"


def test_default_configuration_uses_distinct_v3_identity() -> None:
    config = load_trading_config(ROOT / "config" / "default.yaml", local_path=None)

    assert config.app.name == "Max Trading Agent V3 Lite"
    assert config.app.version.startswith("v3")
    assert config.app.database_path == "data/max_agent_lite_v3.db"
    assert config.app.snapshots_dir == "data/snapshots_v3"
    assert config.app.kill_switch_path == "data/kill_switch_v3.json"
    assert config.app.port == 8766
    assert config.instruments.magic_number == 202603


def test_environment_uses_only_v3_credentials_and_port(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "BRIDGE_AUTH_TOKEN=legacy_bridge_token_should_not_be_used\n"
        "CONTROL_API_TOKEN=legacy_control_token_should_not_be_used\n"
        "API_PORT=8765\n"
        f"V3_BRIDGE_AUTH_TOKEN={V3_BRIDGE}\n"
        f"V3_CONTROL_API_TOKEN={V3_CONTROL}\n"
        "V3_API_PORT=8766\n",
        encoding="utf-8",
    )

    settings = EnvSettings(_env_file=env_file)

    assert settings.bridge_auth_token == V3_BRIDGE
    assert settings.control_api_token == V3_CONTROL
    assert settings.api_port == 8766


def test_installer_uses_v3_ea_without_touching_v2_artifacts(tmp_path: Path) -> None:
    term = tmp_path / "MetaQuotes" / "Terminal" / "terminal" / "MQL5"
    experts = term / "Experts"
    presets = term / "Presets"
    experts.mkdir(parents=True)
    presets.mkdir(parents=True)
    v2_source = experts / "MaxTradingBridge.mq5"
    v2_binary = experts / "MaxTradingBridge.ex5"
    v2_preset = presets / "MaxTradingBridge_Demo.set"
    v2_source.write_text("V2 source", encoding="utf-8")
    v2_binary.write_bytes(b"V2 binary")
    v2_preset.write_text("V2 preset", encoding="utf-8")

    results = mt5_ea.ensure_ea(
        V3_BRIDGE, appdata=tmp_path, runner=lambda *_a, **_k: None, verbose=False
    )

    assert len(results) == 1
    assert v2_source.read_text(encoding="utf-8") == "V2 source"
    assert v2_binary.read_bytes() == b"V2 binary"
    assert v2_preset.read_text(encoding="utf-8") == "V2 preset"
    assert (experts / "MaxTradingBridgeLiteV3.mq5").exists()
    assert (presets / "MaxTradingBridgeLiteV3_Demo.set").exists()
    assert "8766" in (experts / "MaxTradingBridgeLiteV3.mq5").read_text(encoding="utf-8")
    assert "202603" in (experts / "MaxTradingBridgeLiteV3.mq5").read_text(encoding="utf-8")


def test_mql5_position_mutations_gate_ticket_ownership_and_netting_history() -> None:
    source = (ROOT / "mql5" / "MaxTradingBridgeLiteV3.mq5").read_text(encoding="utf-8")

    assert "bool IsBridgeOwnedPosition(const ulong ticket)" in source
    assert "HistorySelectByPosition" in source
    for action in ("CLOSE", "PARTIAL_CLOSE", "MODIFY"):
        block = source.split(f'if(action == "{action}")', 1)[1].split("return;", 1)[0]
        assert "IsBridgeOwnedPosition(ticket)" in block
    flatten_start = source.index("void FlattenAllPositions")
    flatten_end = source.index("\n}\n", flatten_start)
    flatten = source[flatten_start:flatten_end]
    assert "IsBridgeOwnedPosition" in flatten


def test_database_identity_is_marked_and_foreign_identity_is_refused(tmp_path: Path) -> None:
    db_path = tmp_path / "v3.db"
    db = Database(db_path)
    asyncio.run(db.connect())
    assert asyncio.run(_application_id(db)) == 0x4D544133
    asyncio.run(db.close())

    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA application_id=1234")
    rejected = Database(db_path)
    try:
        asyncio.run(rejected.connect())
    except RuntimeError as exc:
        assert "different application identity" in str(exc)
    else:
        raise AssertionError("foreign application database was opened")


async def _application_id(db: Database) -> int:
    row = await (await db.conn.execute("PRAGMA application_id")).fetchone()
    return int(row[0])


def test_legacy_database_is_copied_without_modifying_source(tmp_path: Path) -> None:
    source = tmp_path / "data" / "max_agent.db"
    target = tmp_path / "data" / "max_agent_lite_v3.db"
    source.parent.mkdir()
    with sqlite3.connect(source) as conn:
        conn.execute("CREATE TABLE history(value TEXT NOT NULL)")
        conn.execute("INSERT INTO history VALUES ('kept')")

    assert copy_legacy_v3_database(source, target) is True
    assert copy_legacy_v3_database(source, target) is False
    with sqlite3.connect(source) as conn:
        assert conn.execute("SELECT value FROM history").fetchone() == ("kept",)
    with sqlite3.connect(target) as conn:
        assert conn.execute("SELECT value FROM history").fetchone() == ("kept",)


def test_startup_rejects_non_v3_port_before_any_ea_installation(tmp_path, monkeypatch):
    from scripts import setup_all, start_all
    env_file = tmp_path / "fixture.env"
    env_file.write_text("V3_API_PORT=8765\n")
    monkeypatch.setattr(setup_all, "ENV_FILE", env_file)
    monkeypatch.setattr(start_all, "ENV_FILE", env_file)
    assert not setup_all.v3_api_port_is_available()
    assert not start_all.v3_port_is_available()


def test_runtime_rejects_wrong_port_before_database_migration(monkeypatch):
    import pytest
    from backend import main
    monkeypatch.setattr(main, "EnvSettings", lambda: EnvSettings(api_port=8765, _env_file=None))
    def forbidden(*args, **kwargs):
        raise AssertionError("database migration must not run with a conflicting port")
    monkeypatch.setattr(main, "copy_legacy_v3_database", forbidden)
    with pytest.raises(ValueError, match="must be 8766"):
        main.build_runtime()

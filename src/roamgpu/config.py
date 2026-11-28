"""Runtime configuration management for RoamGPU."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class RoamConfig:
    """Controller-wide persistent configuration stored in ~/.roamgpu/config.json."""

    workspace: str = "~/.roamgpu/workspace"
    web_host: str = "127.0.0.1"
    web_port: int = 8080
    tunnel_port_start: int = 22100
    tunnel_port_end: int = 22199
    stale_timeout_sec: int = 45
    offline_timeout_sec: int = 120
    scheduler_interval_sec: float = 2.0
    monitor_interval_sec: float = 10.0
    extra: dict[str, str] = field(default_factory=dict)


def get_roamgpu_home() -> Path:
    """Return the RoamGPU runtime directory (overrideable via ROAMGPU_HOME)."""
    env_home = os.environ.get("ROAMGPU_HOME")
    if env_home:
        return Path(env_home).expanduser().resolve()
    return Path.home() / ".roamgpu"


def ensure_runtime_dirs(home: Path | None = None) -> Path:
    """Create controller runtime subdirectories and return the base home path."""
    base = home or get_roamgpu_home()
    for sub in ("", "keys", "ssh", "jobs"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    return base


def load_config(home: Path | None = None) -> RoamConfig:
    """Load configuration from config.json, returning defaults if missing."""
    base = ensure_runtime_dirs(home)
    cfg_path = base / "config.json"
    if not cfg_path.exists():
        return RoamConfig()
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    known = {k: v for k, v in data.items() if k in RoamConfig.__dataclass_fields__}
    return RoamConfig(**known)


def save_config(cfg: RoamConfig, home: Path | None = None) -> Path:
    """Persist configuration to config.json."""
    base = ensure_runtime_dirs(home)
    cfg_path = base / "config.json"
    cfg_path.write_text(json.dumps(asdict(cfg), indent=2) + "\n", encoding="utf-8")
    return cfg_path

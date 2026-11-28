"""Tests for workspace creation, rsync code sync, and dataset deduplication."""

from __future__ import annotations

from pathlib import Path

from roamgpu.sync import compute_dataset_fingerprint, ensure_remote_workspace, sync_code, sync_dataset
from roamgpu.transport import LocalTransport


def test_ensure_workspace_and_sync_code(tmp_path: Path) -> None:
    src = tmp_path / "project"
    src.mkdir()
    (src / "train.py").write_text("print('hello')\n", encoding="utf-8")
    (src / ".roamgpuignore").write_text("*.ckpt\n", encoding="utf-8")
    (src / "huge.ckpt").write_text("skip me", encoding="utf-8")

    remote_ws = tmp_path / "remote_ws" / "nested"
    tr = LocalTransport()
    resolved = ensure_remote_workspace(tr, str(remote_ws))
    assert Path(resolved).is_dir()

    sync_code(tr, str(src), resolved)
    assert (remote_ws / "train.py").exists()
    assert not (remote_ws / "huge.ckpt").exists()


def test_dataset_fingerprint_skips_recopy(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    ds = tmp_path / "my_dataset"
    ds.mkdir()
    (ds / "data.bin").write_bytes(b"123456")

    fp1, count, total = compute_dataset_fingerprint(ds)
    assert count == 1
    assert total == 6

    tr = LocalTransport()
    remote_dir = sync_dataset(tr, f"{ds}:my_ds")
    manifest = Path(remote_dir.replace("~", str(tmp_path / "fakehome"))) / ".roamgpu_manifest.json"
    assert manifest.exists()

    # Second call should hit manifest cache and skip rsync
    calls: list[str] = []
    orig_push = tr.rsync_push

    def spy_push(*args, **kwargs):
        calls.append("pushed")
        return orig_push(*args, **kwargs)

    monkeypatch.setattr(tr, "rsync_push", spy_push)
    sync_dataset(tr, f"{ds}:my_ds")
    assert calls == []

"""End-to-end portable workflow test using ROAMGPU_HOME and LocalTransport."""

from __future__ import annotations

import time
from pathlib import Path

from roamgpu.cli import gcancel, glog, gqueue, gsubmit, gworkers, main as roamgpu_main
from roamgpu.daemon import run_once
from roamgpu.db import Database
from roamgpu.models import JobStatus


def test_portable_e2e_submit_run_log_and_cancel(tmp_path: Path, monkeypatch, capsys) -> None:
    roam_home = tmp_path / "roam_home"
    fake_home = tmp_path / "user_home"
    fake_home.mkdir()
    ws_dir = tmp_path / "remote_workspace"

    monkeypatch.setenv("ROAMGPU_HOME", str(roam_home))
    monkeypatch.setenv("HOME", str(fake_home))

    # 1. Configure default workspace and register local worker
    assert roamgpu_main.main(["config", "set", "workspace", str(ws_dir)]) == 0
    assert roamgpu_main.main(["worker", "add-local", "--name", "test-local"]) == 0
    assert gworkers.main([]) == 0
    out = capsys.readouterr().out
    assert "test-local" in out
    assert "ONLINE" in out

    # 2. Submit a CPU-only (req_gpus=0) job so test passes even on GPU-less CI machines
    proj_dir = tmp_path / "my_proj"
    proj_dir.mkdir()
    (proj_dir / "hello.py").write_text("print('roamgpu-e2e-ok')\n", encoding="utf-8")

    assert gsubmit.main(["--gpu", "0", "--sync", str(proj_dir), "--name", "hello", "python3 hello.py"]) == 0
    submit_out = capsys.readouterr().out
    job_id = submit_out.split()[2]

    db = Database(roam_home / "controller.db")
    run_once(db, home=roam_home)

    # Wait briefly for background setsid job to complete and be reaped
    for _ in range(20):
        run_once(db, home=roam_home)
        j = db.get_job(job_id)
        if j and j.status == JobStatus.COMPLETED:
            break
        time.sleep(0.2)

    j = db.get_job(job_id)
    assert j is not None
    assert j.status == JobStatus.COMPLETED
    assert j.exit_code == 0

    assert glog.main([job_id]) == 0
    assert "roamgpu-e2e-ok" in capsys.readouterr().out

    # 3. Submit a long-running job and cancel it
    assert gsubmit.main(["--gpu", "0", "--name", "sleeper", "sleep 30"]) == 0
    sleep_id = capsys.readouterr().out.split()[2]
    run_once(db, home=roam_home)
    assert gcancel.main([sleep_id]) == 0
    for _ in range(20):
        run_once(db, home=roam_home)
        if db.get_job(sleep_id).status == JobStatus.CANCELLED:
            break
        time.sleep(0.1)
    assert db.get_job(sleep_id).status == JobStatus.CANCELLED
    assert gqueue.main(["--all"]) == 0

"""听不懂、不能做的话，不动手上的活（docs/gen2/pause.md 第 12 节）：设计原文不变；合成检查全过，手上有活的每一种在改之前的代码上都查得出；
"每一项都不变"的比法漏不掉任何一项；25 回合的比法查得出故意弄错的一处；合成检查没过就拒绝跑。不需要 LIBERO。"""
import copy
import hashlib
import importlib.util
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from cerebel.evaluation import refuse_synth as syn

ROOT = Path(__file__).resolve().parents[1]
DESIGN, SHA256, BYTES = "docs/gen2/pause.md", "8fedf3cd65dd8822da7e5be6fa7a719dc872d079671d803333238a24280b0b72", 15000


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("gen2_refuse", ROOT / "scripts/gen2_refuse.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_design_text_is_untouched():
    assert hashlib.sha256((ROOT / DESIGN).read_bytes()[:BYTES]).hexdigest() == SHA256


def test_synthetic_checks():
    if subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", syn.BEFORE + "^{commit}"], capture_output=True).returncode:
        pytest.skip(f"这份克隆里没有提交 {syn.BEFORE}，取不到改之前的代码")
    with tempfile.TemporaryDirectory() as d:
        res = syn.items(d)
    assert len(res) == 8 and not [(n, t) for n, ok, t in res if not ok]


def test_snapshot_sees_every_field(tmp_path):
    """把执行器和中间层的每一项各改一处，都要看得出。"""
    (tmp_path / "a").mkdir()
    store = syn.skill_cards(tmp_path / "a")
    mid = syn.skill_run({0: ["rule-1"]}, store, until=30).mid
    a = syn.snapshot(mid)
    assert syn.changed(a, syn.snapshot(mid)) == [] and {"执行器.plan", "执行器.watch", "执行器.t0", "执行器.idle", "执行器.fresh", "执行器.late", "中间层.gen", "中间层.queue", "中间层.done_count", "中间层.instr_step", "中间层.stall", "中间层.repositioner", "中间层.hist"} <= set(a)
    for k in ("todo", "watch", "late", "skipped", "finished", "reported", "name", "cur", "fresh", "t0", "idle", "plan"):
        keep = getattr(mid, k)
        setattr(mid, k, "别的")
        assert syn.changed(a, syn.snapshot(mid)) == [f"执行器.{k}"]
        setattr(mid, k, keep)
    mid.inner.gen.manual_seed(1)
    mid.inner.queue.append(np.zeros(7))
    mid.inner.stall.reset(mid.inner.state)
    assert {"中间层.gen", "中间层.queue"} <= set(syn.changed(a, syn.snapshot(mid)))


def test_compare_catches_each_single_fault(script):
    p = ROOT / "runs/gen2_memory/memory/mem/A_ep000.npz"
    if not p.exists():
        pytest.skip("没有旧记录")
    from cerebel.evaluation import handoff_stats as hs
    old = hs.load(p)

    def new(change=lambda r: None):
        r = {k: v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v) for k, v in old.items()}
        change(r)
        return script.compare(r, old)[3]
    put = lambda k, i, v: lambda r: r[k].__setitem__(i, v)
    assert new() == [] and new(lambda r: r["meta"].update(pid=1, seconds=2, git_commit="x", batch="y")) == []
    faults = (put("action_cmd", (5, 0), old["action_cmd"][5, 0] + 1e-9), put("contact_mask", (3, 0), 7), put("pred_stove", 9, not old["pred_stove"][9]), lambda r: r.pop("pred"), lambda r: r.update(more=np.zeros(3)), lambda r: r["meta"]["log"].pop(), lambda r: r["meta"].update(steps=1), lambda r: r["meta"].pop("report"), lambda r: r["meta"].update(more=1))
    assert not [i for i, f in enumerate(faults) if not new(f)]


def test_refuses_before_the_synthetic_checks(script, tmp_path, monkeypatch):
    monkeypatch.setattr(script, "BASE", tmp_path)
    with pytest.raises(SystemExit, match="还没有过"):
        script.run(1)
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth/report.json").write_text(json.dumps({"passed": True, "commit": "x"}))
    monkeypatch.setattr(script.batch, "same_code", lambda c: False)
    with pytest.raises(SystemExit, match="之后改过代码"):
        script.run(1)
    assert len(script.tasks()) == 25

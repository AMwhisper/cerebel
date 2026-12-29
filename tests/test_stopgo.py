"""停、继续、换、取消 · 甲和补一（docs/gen2/stop_go.md）：设计原文不变；合成检查全过，每种规矩故意弄错一次都查得出；清单；逐位比的办法查得出每一种不同；
合成检查没过就拒绝跑；没有乙的入口；这一层没有装进任何现有的入口。不需要 LIBERO。"""
import copy
import hashlib
import importlib.util
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import stopgo_design as sd
from cerebel.evaluation import stopgo_fix_synth as fix
from cerebel.evaluation import stopgo_stats as st
from cerebel.evaluation import stopgo_synth as syn

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("gen2_stopgo", ROOT / "scripts/gen2_stopgo.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_design_text_is_untouched():
    assert hashlib.sha256((ROOT / sd.DESIGN).read_bytes()[:sd.DESIGN_BYTES]).hexdigest() == sd.DESIGN_SHA256


def test_synthetic_checks():
    if subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", sd.BEFORE + "^{commit}"], capture_output=True).returncode:
        pytest.skip(f"这份克隆里没有提交 {sd.BEFORE}，取不到改之前的代码")
    with tempfile.TemporaryDirectory() as d:
        res = syn.items(d)
    assert len(res) == len(syn.CHECKS) + 1 and not [(n, t) for n, ok, t in res if not ok]


def test_fix_checks():
    """补一 a～f、补二：真代码上没有问题，每条规矩故意弄错一次都查得出。"""
    with tempfile.TemporaryDirectory() as d:
        res = fix.items(d)
    assert len(res) == len(fix.CHECKS) + 1 and not [(n, t) for n, ok, t in res if not ok]
    assert {n[0] for n, _ in fix.FAULTS} == set("abcdef补")


def test_every_step_is_really_every_step():
    """不是抽几步：每种执行器从第 1 步到最后一件做完以后，一步不漏，停 20 步和 80 步各一次。"""
    jobs = {(way, n): [t for w, _, t, m, _ in syn.every_step("x") if (w, m) == (way, n)] for way in syn.LAST for n in (20, 80)}
    assert all(ts == list(range(1, syn.LAST[way] + 1)) for (way, _), ts in jobs.items())
    assert min(syn.LAST[w] for w in ("明说", "照卡片")) > syn.Line("明说").lit and syn.LAST["裸的"] > syn.PairLine().two == syn.LAST["教一次"]


def test_task_lists(script, monkeypatch):
    w = sd.tasks("wrap")
    assert len(w) == 30 and [t["episode"] for t in w] == sorted(t["episode"] for t in w) and {t["arm"] for t in w} == {"off", "off_card", "on", "on_card"}
    left = [t for t in script.ad.tasks() if t["arm"] != "entry" and t["file"] not in {x["file"] for x in w}]
    assert max(t["episode"] for t in w) <= min(t["episode"] for t in left)      # 从小到大取，没有跳过
    stops = {f"{k}_{e}": 1 + k + e for k in range(11) for e in range(100)}
    s = sd.tasks("same", stops)
    assert len(s) == 110 and {(t["instr"], t["episode"]) for t in s} == {(k, e) for k in range(11) for e in range(10)} and all(t["arm"] == "C" and t["seed"] == 98000 + 100 * t["instr"] + t["episode"] and t["t"] == stops[f"{t['instr']}_{t['episode']}"] for t in s)
    assert len(sd.tasks("memory")) == 25 and set(sd.BATCHES) == {"memory", "wrap", "same", "swap"}
    # 补一的 30 回合：换去哪儿和专题里那张表相同
    table = {1: (5, 9, 5, 9, 5), 5: (9, 1, 9, 1, 9), 9: (1, 5, 1, 5, 1)}
    x = sd.tasks("swap")
    assert len(x) == len({t["file"] for t in x}) == 30 and {(t["arm"], t["target"], t["episode"]): t["to"] for t in x} == {(a, k, e): table[k][e] for a in ("on", "on_card") for k in table for e in range(5)} and all((t["at"], t["hold"], t["seed"], t["wait"]) == (10, 20, 97000 + t["episode"], 80) for t in x)


@pytest.mark.parametrize("batch, path", [("memory", "runs/gen2_refuse/memory/mem/A_ep000.npz"), ("wrap", "runs/gen2_refuse/flow/run/on_card/retreat_1_ep001.npz"), ("same", "runs/gen2_pause/bcd/steps/C_i04_ep003.npz")])
def test_compare_catches_each_single_fault(batch, path):
    p = ROOT / path
    if not p.exists():
        pytest.skip("没有旧记录")
    old = hs.load(p)

    def new(change=lambda r: None):
        r = {k: v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v) for k, v in old.items()}
        if batch == "wrap":
            r["pause"] = np.zeros(len(r["action_cmd"]), np.int16)
        r["meta"].update({k: [] for k in st.EXTRA[batch][1]})
        change(r)
        return r
    diff = lambda f=lambda r: None: st.compare(new(f), old, batch)[3]
    put = lambda k, i, v: lambda r: r[k].__setitem__(i, v)
    assert diff() == [] and diff(lambda r: r["meta"].update(pid=1, seconds=2, git_commit="x", batch="y", old="z")) == []
    faults = [put("action_cmd", (5, 0), np.nextafter(old["action_cmd"][5, 0], 9)), put("contact_mask", (3, 0), 7), put("flat", (9, 2), 1e-9), put("gripper_action", (4, 1), 0.123), lambda r: r.pop("pred"), lambda r: r.update(more=np.zeros(3)), lambda r: r["meta"].update(steps=1), lambda r: r["meta"].pop("finish"), lambda r: r["meta"].update(more=1), lambda r: r.update(state_eef_pos=r["state_eef_pos"][:-1])]
    if batch == "wrap":
        faults += [put("pause", 7, 1), lambda r: r["meta"].update(layer=[{"kind": "paused"}]), lambda r: r["meta"]["samples"][0].update(noise="x")]
    assert not [i for i, f in enumerate(faults) if not diff(f)]
    g, ok = np.random.default_rng(3), new()
    assert not [w for r, w in (st.spoiled(ok, g, batch) for _ in range(60)) if not st.compare(r, old, batch)[3]]


def test_refuses_before_the_synthetic_checks(script, tmp_path, monkeypatch):
    monkeypatch.setattr(script, "BASE", tmp_path)
    with pytest.raises(SystemExit, match="还没有过"):
        script.run("wrap", 1)
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth/report.json").write_text(json.dumps({"passed": True, "commit": "x"}))
    monkeypatch.setattr(script.batch, "same_code", lambda c: False)
    with pytest.raises(SystemExit, match="之后改过代码"):
        script.run("wrap", 1)


def test_not_installed_anywhere():
    """默认不装：除了这一份核对自己的接线，src 和 scripts 里没有别的地方用到它。"""
    mine = {"src/cerebel/runtime/pause.py", "src/cerebel/evaluation/stopgo.py", "src/cerebel/evaluation/stopgo_synth.py", "src/cerebel/evaluation/stopgo_fix_synth.py", "src/cerebel/evaluation/stopgo_b.py", "src/cerebel/evaluation/stopgo_b_synth.py", "src/cerebel/evaluation/entry_synth.py", "src/cerebel/evaluation/entry_rig.py", "src/cerebel/evaluation/entry_b_synth.py", "src/cerebel/evaluation/entry_b_quit.py", "src/cerebel/evaluation/feel.py", "src/cerebel/evaluation/feel_synth.py", "src/cerebel/evaluation/align.py", "src/cerebel/evaluation/coast.py", "src/cerebel/evaluation/rejoin.py", "src/cerebel/evaluation/walk.py", "src/cerebel/runtime/follow.py", "src/cerebel/evaluation/inflow.py"}      # entry_rig：新入口的装配，只有打字的脚本和核对用它
    used = {str(p.relative_to(ROOT)) for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py") if "runtime.pause" in (t := p.read_text()).replace("runtime/pause", "") or "import pause" in t and "runtime import" in t and "Pausable" in t}
    assert used <= mine and "src/cerebel/evaluation/stopgo.py" in used

"""新入口 · 乙（docs/gen2/new_entry.md）：补充原文不变；清单和时刻表；合成检查，每条规矩故意弄错一次都查得出；假批次从头走完核对，弄错一处就停；
前一步没过、换了提交都拒绝；打字的脚本不联网、不读 key；传话的上层只依赖 protocols；另写的重算脚本不导入 cerebel。不需要 LIBERO。"""
import ast
import hashlib
import importlib.util
import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import pytest

from cerebel.evaluation import entry_b_design as bd
from cerebel.evaluation import entry_b_script as es
from cerebel.evaluation import entry_b_synth as syn

ROOT = Path(__file__).resolve().parents[1]
ADDENDUM_SHA256, ADDENDUM_BYTES = "33c73daac7a1d54ba0b7a9df974162e77aa3fe94431ead3202d0cbe2bfcb8d9d", 4360


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen2_entry_b", ROOT / "scripts/gen2_entry_b.py")
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gen2_entry_b", m)             # 多进程要能按名字找到它
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m.batch, "need_clean", lambda: None)
    return m


def test_addendum_text_is_untouched():
    text = (ROOT / "docs/gen2/new_entry.md").read_bytes()
    a = text.index("# 新入口 · 乙的补充".encode())
    assert hashlib.sha256(text[a:a + ADDENDUM_BYTES]).hexdigest() == ADDENDUM_SHA256


def test_task_lists():
    T = {g: [(t["target"], t["episode"]) for t in bd.tasks(g)] for g in bd.GROUPS}
    ten, last = (0, 1, 2, 4, 5, 6, 7, 8, 9, 10), (0, 2, 4, 5, 6, 7, 8, 9, 10, 11)
    assert T["run"] == [(k, e) for k, v in ((1, ten), (5, last), (9, last)) for e in v] and len(T["swap"]) == len(set((t["way"], t["target"], t["episode"]) for t in bd.tasks("swap"))) == 30
    assert T["stop"] == [(k, e) for k, v in ((1, (0, 17, 19, 22, 23, 41, 48, 55, 68, 85)), (5, (0, 1, 2, 6, 9, 36, 47, 48, 70, 97)), (9, (0, 1, 5, 6, 14, 15, 20, 55, 67, 81))) for e in v]
    assert T["card"] == [(k, e) for k, v in ((1, (0, 1, 2, 3, 4)), (5, (0, 1, 2, 3, 4)), (9, (0, 2, 3, 4, 5))) for e in v]
    cut = bd.tasks("cut")
    assert [t["nth"] for t in cut] == list(range(30)) and [(t["target"], t["episode"]) for t in cut] == T["run"] and len({t["file"] for t in bd.tasks("replay")}) == 135
    m = {"steps": 300, "commands": [{"step": 0, "kind": "instruct", "instruction": "拿起碗"}, {"step": 66, "kind": "instruct", "instruction": "put the bowl on the stove"}, {"step": 200, "kind": "instruct", "instruction": "turn on the stove"}, {"step": 300, "kind": "finish", "instruction": None}],
         "layer": [{"kind": "paused", "step": 66, "info": {}}, {"kind": "unpaused", "step": 146, "info": {"switched": None}}]}
    assert bd.times(m) == {"first": "拿起碗", "when": {66: "放到炉子", 200: "打开炉子", 146: "继续"}, "late": {66: "停"}, "end": 300}      # 同一步又说又停：先说再停
    assert [bd.times(m, (n, 46))["when"].get(s) for n, s in ((0, 61), (1, 76), (2, 61), (5, 76), (6, 61), (9, 76))] == ["打开炉子", "打开炉子", "打开上层抽屉", "拿起碗", "把盘子推到炉子前", "打开炉子"]
    old = ROOT / bd.OLD_B / "drop/steps"
    if old.exists():
        assert {f"X_{k}_ep{e:03d}.npz" for k, e in T["drop"]} == {p.name for p in old.glob("*.npz")}


def test_the_typing_script_is_the_registered_one():
    said = [[x[2] for x in part] for part in es.SCRIPT]
    assert said == [["开饭", "备餐", "放到柜顶", "停", "换成盘子", "停", "继续", "停", "继续", "取消", "打开上层抽屉", "重来"], ["备餐", "盘子", "停", "继续", "停", "继续", "打开炉子", "只放到炉子", "取消", "打开上层抽屉", "停", "继续", "重来"], ["拿起碗", "放到盘子", "退出"]]
    assert es.SCRIPT[0][3][1] == 1.0                                # 过 1 秒说停


STUB = """import argparse, json, pathlib, sys, time
ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ("--init", "--seed", "--out")]; [ap.add_argument(x, action="store_true") for x in ("--no_show", "--no_video")]
a = ap.parse_args(); said = []
print("仿真自己打印的：没做成", flush=True); print("——第 1 轮。说吧——", flush=True)
for line in sys.stdin: said.append(line.strip())
pathlib.Path(a.out).mkdir(parents=True); (pathlib.Path(a.out) / "session.jsonl").write_text(json.dumps(said))
print("结束，记录在那儿", flush=True)
"""


def test_a_stuck_run_is_closed_and_kept(script, tmp_path, capsys):
    """打字的脚本一直不回话：过了规定的时间，先关输入，让它把这一轮存下来，再算没过。"""
    (tmp_path / "stub.py").write_text(STUB)
    assert not script.feed(tmp_path / "out", human=es.Human(quiet=1.0), chat=tmp_path / "stub.py")
    text = (tmp_path / "out/transcript.txt").read_text()
    assert json.loads((tmp_path / "out/session.jsonl").read_text()) == ["开饭"] and "什么都没等到，关输入" in text and "硬关" not in text and text.rstrip().endswith("结束，记录在那儿") and "仿真自己打印的" not in text and "没有都走完" in capsys.readouterr().out
    assert (es.QUIET, es.TRIES, es.SOON) == (90.0, 3, 0.5) and es.FAILS == ("没做成", "没拿起来", "没拿稳", "没有退开")


DEAF = """import signal, sys, time
signal.signal(signal.SIGINT, lambda s, f: print("听见了", flush=True))
print("——第 1 轮。说吧——", flush=True); sys.stdin.readline(); print("[    2 步] 好，备餐：先拿起碗", flush=True)
end = time.time() + 60
while time.time() < end: time.sleep(0.05)
"""


def test_ctrl_c_is_sent_once_with_the_input_left_open(script, tmp_path):
    """按 Ctrl+C 的入口：按了不走的，到时间关掉，算没过；脚本自己早退的，不傻等；不关输入，只发一次。"""
    (tmp_path / "deaf.py").write_text(DEAF)
    talk, code = script.press_once("a", tmp_path / "out", chat=tmp_path / "deaf.py", limit=5.0)
    text = (tmp_path / "out/screen.txt").read_text()
    assert code == -9 and text.count("听见了") == 1 and "关掉它" in talk[-1] and script.bs.strike_check("a", tmp_path / "out", text.splitlines(), code)[1]
    (tmp_path / "dead.py").write_text("raise SystemExit(3)")
    t0 = time.monotonic()
    talk, code = script.press_once("b", tmp_path / "out2", chat=tmp_path / "dead.py", limit=60.0)
    assert code == 3 and time.monotonic() - t0 < 30 and not any("Ctrl+C" in x for x in talk)


def test_ctrl_c_checks_cover_what_was_registered():
    """按 Ctrl+C 的清单：每一处都有，两轮之间也有，一直不停手的有在按以前就开始喊的；逐行插走到的行，传话和中间层都有；九种故意弄错都在，而且要靠结果查出来。"""
    from cerebel.evaluation import entry_b_quit as eq
    root = syn.fake_root()
    J = eq.jobs(root)
    n = Counter(j[0].__name__ for j in J)
    assert n == {"as_typed": 10857, "mixed": 10800, "endless": 8400 + 1575, "slowest": 2, "turned_down": 1, "rechecked": 2, "afterwards": 36, "while_leaving": 3, "halfway": 1, "each_line": 24, "shouting": 60, "locked": 2} and set(n) == {j[0].__name__ for j in eq.jobs(root, few=True)}
    spots = {p[2] for f, _, p in (j[:3] for j in J if j[0] is eq.as_typed)}
    assert spots == {*eq.SEAMS, *eq.BETWEEN} and min(j[3] for j in J if j[0] is eq.endless) == -4
    t = eq.tally(root)
    assert t["其中传话"] > 100 and t["其中中间层"] > 100 and t["真信号的局数"] == 720
    names = [name for name, _ in syn.FAULTS]
    assert len(names) == len(set(names)) and len([x for x in syn.REAL if "退出" in x or "标志" in x or "长度" in x or "补报" in x or "走了以后" in x]) == 9 and set(syn.REAL) <= set(names)


def test_synthetic_checks():
    with tempfile.TemporaryDirectory() as d:
        res = syn.items(d)
    assert len(res) == len(syn.CHECKS) + 1 and not [(n, t) for n, ok, t in res if not ok]


def test_only_the_registered_differences_are_allowed():
    """按在一半和按在结清以后，回话许不同的只有写死的几样，各自只在自己的情形里算数：多一句、少一句、换到别的步、换成别的话，都要报。停还没有回音又说停，两边现在说的一样。"""
    root = syn.fake_root()
    pair = lambda way, k, word: [syn.Mid(root, way, k, word, how, until=5) for how in ("half", "late")]
    told = lambda t: sorted(x["text"] for x in t.told)
    seen = {}
    for name, way, k, word in (("停撞上拿稳了", "备餐", 30, "停"), ("取消撞上拿稳了", "备餐", 30, "取消"), ("刚说出去的那句", "备餐", 37, "取消"), ("撞上做完", "备餐", 183, "取消"), ("停还没有回音又说停，没有不同", "先停过再继续", 13, "停"), ("撞上换成", "换过地方", 64, "取消"), ("没有撞上什么，没有不同", "备餐", 20, "取消")):
        a, b = pair(way, k, word)
        assert syn.unlike(a, b, word) == [] and (told(a) == told(b)) == ("没有不同" in name), name
        for t in (a, b):
            keep = list(t.told)
            t.told += [{"text": syn.WHERE, "step": k, "word": None, "kind": "ask"}] * 2      # 多问了两句（取消撞上拿稳了，按在一半的那边多问一句正好和另一边一样，要靠直接断言查）
            assert syn.unlike(a, b, word), name
            t.told[:] = keep
        a.k = b.k = k - 1                                           # 不在那一步，就不许
        assert bool(syn.unlike(a, b, word)) == ("没有不同" not in name), name
        a.k = b.k = k
        seen[name] = (a, b)
    for one, other in (("停撞上拿稳了", "取消"), ("取消撞上拿稳了", "停"), ("撞上做完", "停"), ("撞上换成", "停"), ("刚说出去的那句", "停")):      # 停的不许用在取消上，反过来也不许
        assert syn.unlike(*seen[one], other), one
    a, b = seen["刚说出去的那句"]                                    # 另一侧要是没有回过那句"好"，或者回了两次、不在那一步，都要报
    i = next(i for i, x in enumerate(b.told) if x["kind"] == "ok" and x["step"] == 37)
    assert b.told[i]["word"] == next(x["word"] for x in a.told if x["text"] == syn.GONE)
    keep = list(b.told)
    for change in (lambda: b.told.pop(i), lambda: b.told.append(b.told[i]), lambda: b.told.__setitem__(i, dict(b.told[i], step=38)), lambda: b.told.__setitem__(i, dict(b.told[i], word=0))):
        change()
        assert syn.unlike(a, b, "取消"), "刚说出去的那句，另一侧的“好”不对"
        b.told[:] = keep
    assert not syn.unlike(a, b, "取消")


def test_presses_in_a_row_are_the_registered_ones():
    """连着按的清单：几串、每种都在；挑出来给故意弄错用的那些里，两批、三批、撞在同一步、补报、反例都有。"""
    n = lambda few: Counter(j[0].__name__ for j in syn.burst_jobs(few))
    assert n(False) == {"named": 4, "together": 4, "bursts": 28224 + 4320, "rechecked": 672} and set(n(True)) == set(n(False))
    plans = [p for f, _, p in (j for j in syn.burst_jobs() if j[0] is syn.bursts)]
    keys = lambda x: tuple(y for y in x if y in ("停", "取消"))
    assert len(syn.KEYS) == len(set(syn.KEYS)) == 14 and {(keys(p[0][1]), keys(p[1][1]), p[1][0] - p[0][0]) for p in plans if len(p) == 2} == {(a, b, g) for a in syn.KEYS for b in syn.KEYS for g in (1, 2)}
    assert all([k - p[0][0] for k, _ in p] == [0, 1, 2] for p in plans if len(p) == 3) and len({tuple(keys(x) for _, x in p) for p in plans if len(p) == 3}) == 6 ** 3
    assert set(syn.REAL) <= {name for name, _ in syn.FAULTS}


def test_fake_batch_and_deliberate_errors(script, tmp_path):
    res = script.fake(tmp_path / "fake")
    assert len(res) == 2 and not [(n, t) for n, ok, t in res if not ok] and script.BASE == tmp_path


def test_refuses_out_of_order(script, tmp_path, monkeypatch):
    for f in (lambda: script.run("replay", 1), script.typed, script.verify):
        with pytest.raises(SystemExit, match="合成检查还没有过"):
            f()
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth/report.json").write_text(json.dumps({"passed": True, "commit": "x"}))
    monkeypatch.setattr(script.batch, "same_code", lambda c: False)
    with pytest.raises(SystemExit, match="之后改过代码"):
        script.run("replay", 1)
    monkeypatch.setattr(script.batch, "same_code", lambda c: True)
    (tmp_path / "replay").mkdir()
    (tmp_path / "replay/plan.json").write_text(json.dumps({"tasks": [], "commit": "别的提交"}))
    for f in (lambda: script.run("cut", 1), script.typed):
        with pytest.raises(SystemExit, match="同一个提交"):
            f()


def imports(path):
    tree = ast.parse((ROOT / path).read_text())
    return {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}


def test_who_imports_what():
    assert {x.split(".")[0] for x in imports("scripts/gen2_entry_b_recount.py")} == {"argparse", "json", "multiprocessing", "pathlib", "numpy"}
    assert {x for x in imports("src/cerebel/upper/relay.py") if x.startswith("cerebel")} == {"cerebel.protocols"}
    text = (ROOT / "scripts/chat_entry.py").read_text()             # 打字的脚本：不联网，不调用大模型，不读 key
    assert not {"openai", "requests", "urllib", "socket", "http"} & {x.split(".")[0] for x in imports("scripts/chat_entry.py")} and "OPENAI" not in text and "API_KEY" not in text and "LLMPlanner" not in text


def test_the_switches_come_from_one_place():
    text = (ROOT / "src/cerebel/evaluation/entry_rig.py").read_text()
    assert "flow=ENTRY" in text and "LiftOff(" not in text and "always=True" not in text and "guard=True" not in text

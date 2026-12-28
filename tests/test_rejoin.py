"""接回去（M，docs/gen2/rejoin.md）：设计原文不变；登记时写死的 192、171 个编号、清单、两条线；核对那边的清单从设计原文推，和跑批的一样；开关只关“换第一口”，关着就是 L 的顺着停；合成检查，跑的时候弄错、记录被改了、数法错了都查得出；
假批次从不换的到全部报表走完，弄错一处就停、不写报表；前一步没过、换了提交、旧记录变了的都拒绝；另写的重算脚本不导入 cerebel；没有装到别处。不需要 LIBERO；清单要读 L 的 plan.json，没有就跳过那一条。"""
import ast
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from cerebel.evaluation import align_design as ad
from cerebel.evaluation import coast_stats as ct
from cerebel.evaluation import rejoin_design as rd
from cerebel.evaluation import rejoin_stats as rj
from cerebel.evaluation import rejoin_synth as syn

ROOT = Path(__file__).resolve().parents[1]
MINE = {"src/cerebel/evaluation/rejoin.py", "src/cerebel/evaluation/rejoin_design.py", "src/cerebel/evaluation/rejoin_stats.py", "src/cerebel/evaluation/rejoin_synth.py", "scripts/gen2_rejoin.py", "scripts/gen2_rejoin_recount.py"}


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen2_rejoin", ROOT / "scripts/gen2_rejoin.py")
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gen2_rejoin", m)              # 多进程要能按名字找到它
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m.batch, "need_clean", lambda: None)
    return m


def test_design_text_is_untouched():
    text = (ROOT / rd.DOC).read_bytes()
    a = text.index("# 接回去（简称 M）".encode())
    assert hashlib.sha256(text[a: a + rd.DESIGN_BYTES]).hexdigest() == rd.DESIGN_SHA256 == "0c054c3ae8a5edf58e6c1e59148c8e2fc43f98c9236842d62eea0b9b671a7b7f"
    assert text[:a].decode().rstrip().endswith("---") and text[a + rd.DESIGN_BYTES:].decode().lstrip().startswith("---")
    assert all(f"`{sha}`".encode() in text and f"`{rd.SEALS[k][0]}`".encode() in text for k, sha in rd.SEAL_SHA.items())      # 清单自己的校验值，登记里也写着


def test_numbers_and_ids():
    x = rj.ids()
    assert {k: len(v) for k, v in x.items()} == {"put": 192, "grab": 171} and all(len({tuple(z) for z in v}) == len(v) and all(k in ct.THING and 0 <= e < 100 for k, e in v) for v in x.values()) and not {tuple(z) for z in x["put"]} & {tuple(z) for z in x["grab"]}
    assert {w: len({(k, e % ad.STARTS) for k, e in v}) for w, v in x.items()} == {"put": 164, "grab": 145}
    assert rj.LINE == {"put": 2.73, "grab": 4.07} and rj.EXPECT == {"put": 192, "grab": 171, "put clusters": 164, "grab clusters": 145, "put dropped": 6, "moving": 735, "sixteen": 685}
    assert (rj.HOLD, rj.CHUNK, rj.MOST, rj.LEVEL, rj.EIGHT, rj.SIXTEEN) == (80, 8, 300, 3.0, 8, 16) and rj.GROUPS == ((0, 8), (8, 16), (16, 24), (24, 10 ** 9)) and rj.SCALE == {} and (ct.SEED_DRAW, ct.DRAWS, ct.DROP, ct.FAST, ad.STARTS) == (20270602, 10_000, 0.08, 0.005, 50)
    from cerebel.evaluation import redirect as rx
    assert rj.rs.FRAMES == rx.FRAME_KEYS and rj.FED == syn.rr.FED      # 两边的摘要按同一个次序


def test_lists():
    X = rj.registered()
    n = {b: [x for x in X if x["batch"] == b] for b in rd.BATCHES}
    assert {b: len(v) for b, v in n.items()} == {"off": 110, "one": 1100} and len({x["path"] for x in X}) == 1210 and {x["swap"] for x in n["one"]} == {True} and {x["swap"] for x in n["off"]} == {False}
    assert {"one/steps/C_i04_ep006.npz", "off/steps/C_i10_ep009.npz", "one/steps/C_i06_ep065.npz", "one/steps/C_i07_ep070.npz"} <= {x["path"] for x in X} and "off/steps/C_i10_ep010.npz" not in {x["path"] for x in X}
    if not (ROOT / rd.L / "plan.json").exists():
        pytest.skip("没有旧记录")
    run = {f"{b}/{t['file']}": t for b in rd.BATCHES for t in rd.tasks(b)}
    assert set(run) == {x["path"] for x in X} and all((run[x["path"]]["instr"], run[x["path"]]["episode"], run[x["path"]]["arm"]) == (x["instr"], x["episode"], "C") for x in X)      # arm 照旧，不拿批次名换
    t = [run[x["path"]]["t"] for x in n["one"]]
    assert sorted(rj.firsts(v) for v in t)[:3] == [5, 6, 8] and sum(map(rj.firsts, t)) == 1098 * 8 + 6 + 5 and t.count(1) == 12


def test_the_switch_and_who_uses_it():
    from cerebel.evaluation import coast as co
    rr = syn.rr
    assert rr.Rejoin.__bases__ == (co.CoastPause,) and rr.RejoinOff.__bases__ == (rr.Rejoin,) and (rr.Rejoin.swap, rr.RejoinOff.swap, rr.Rejoin.on, rr.RejoinOff.on) == (True, False, True, True)      # 只关“换第一口”，顺着滑照旧开着
    assert {k for k in vars(rr.Rejoin) if not k.startswith("__")} == {"swap", "reset", "_pause", "_go", "look"} and {k for k in vars(rr.RejoinOff) if not k.startswith("__")} == {"swap"}
    assert {str(p.relative_to(ROOT)) for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py") if "evaluation.rejoin" in (t := p.read_text()) or "import rejoin" in t} <= MINE


def test_synthetic_checks():
    res = syn.items()
    assert len(res) == 7 and not [(n, t) for n, ok, t in res if not ok]


def test_fake_batch_and_deliberate_errors(script, tmp_path):
    keep = ad.STARTS, ct.DRAWS, dict(rj.OLD), rj.IDS, ct.IDS, dict(rj.EXPECT), rd.SEALS, syn.FALLS
    res = script.fake(tmp_path / "small", small=True)
    assert len(res) == 2 and not [(n, t) for n, ok, t in res if not ok]
    assert (ad.STARTS, ct.DRAWS, rj.OLD, rj.IDS, ct.IDS, rj.EXPECT, rd.SEALS, syn.FALLS) == keep and rj.SCALE == {} and script.BASE == tmp_path      # 缩小的规模用完就还原


def test_refuses_out_of_order(script, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="还没有过"):
        script.run("off", 1)
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth/report.json").write_text(json.dumps({"passed": True, "commit": "x"}))
    monkeypatch.setattr(script.batch, "same_code", lambda c: False)
    with pytest.raises(SystemExit, match="之后改过代码"):
        script.run("off", 1)
    monkeypatch.setattr(script.batch, "same_code", lambda c: True)
    with pytest.raises(SystemExit, match="off 还没有跑完"):
        script.run("one", 1)
    (tmp_path / "off").mkdir()
    (tmp_path / "off/plan.json").write_text(json.dumps({"tasks": [], "commit": "别的提交"}))
    with pytest.raises(SystemExit, match="同一个提交"):
        script.run("one", 1)
    monkeypatch.setattr(script.batch, "head", lambda: "别的提交")
    monkeypatch.setattr(script, "sealed", lambda: (["L 变了"], 3))
    for name in rd.BATCHES:
        with pytest.raises(SystemExit, match="旧记录变了"):
            script.run(name, 1)
    monkeypatch.setattr(script, "sealed", lambda: ([], 3))
    monkeypatch.setattr(script, "off_same", lambda: False)
    with pytest.raises(SystemExit, match="不换第一口的和 L 的记录不同"):
        script.run("one", 1)
    monkeypatch.setattr(script, "off_same", lambda: True)
    monkeypatch.setattr(script, "golden_same", lambda: (False, ""))
    with pytest.raises(SystemExit, match="golden"):
        script.run("one", 1)


def test_infinite_ends_are_words(script):
    """无穷写成两个词，逐字比；一边是无穷一边是空、写反了、一边是数，都算不同。"""
    same = script.same_value
    assert same("正无穷", "正无穷") and not same("正无穷", "负无穷") and not same("正无穷", None) and not same("负无穷", 0.0) and same([1.0, "负无穷"], [1.0 + 1e-12, "负无穷"]) and not same(1, 1.0 + 1e-8) and not same(True, 1)
    text = script.dump({"a": (float("-inf"), 2.0), "b": [float("inf")]})
    assert "负无穷" in text and "正无穷" in text and "Infinity" not in text
    with pytest.raises(ValueError):
        script.dump({"a": float("nan")})


def test_the_recount_is_written_separately():
    tree = ast.parse((ROOT / "scripts/gen2_rejoin_recount.py").read_text())
    used = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert used == {"argparse", "json", "math", "fractions", "multiprocessing", "pathlib", "numpy"}

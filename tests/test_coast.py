"""顺着停（L，docs/gen2/coast.md）：设计原文不变；登记时写死的 735 个、50 个停点、清单、几条线；核对那边的清单从设计原文和旧记录推，和跑批的一样；关着开关走的就是原来的停法；合成检查，跑的时候弄错、记录被改了、数法错了都查得出；
假批次从关着的到全部报表走完，弄错一处就停、不写报表；前一步没过、换了提交、旧记录变了、甲没过的都拒绝；另写的重算脚本不导入 cerebel；没有装到别处。不需要 LIBERO；清单要读旧记录的 plan.json，没有就跳过那一条。"""
import ast
import hashlib
import importlib.util
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from cerebel.evaluation import align_design as ad
from cerebel.evaluation import coast_design as cd
from cerebel.evaluation import coast_stats as ct
from cerebel.evaluation import coast_synth as syn

ROOT = Path(__file__).resolve().parents[1]
MINE = {"src/cerebel/evaluation/coast.py", "src/cerebel/evaluation/coast_design.py", "src/cerebel/evaluation/coast_stats.py", "src/cerebel/evaluation/coast_synth.py", "scripts/gen2_coast.py", "scripts/gen2_coast_recount.py"}
MORE = {"src/cerebel/evaluation/rejoin.py", "src/cerebel/evaluation/rejoin_stats.py", "src/cerebel/evaluation/rejoin_synth.py", "scripts/gen2_rejoin.py"}      # 接回去（M）的类是它的子类


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen2_coast", ROOT / "scripts/gen2_coast.py")
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gen2_coast", m)               # 多进程要能按名字找到它
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m.batch, "need_clean", lambda: None)
    return m


def test_design_text_is_untouched():
    text = (ROOT / cd.DOC).read_bytes()
    a = text.index("# 顺着停（简称 L）".encode())
    assert hashlib.sha256(text[a: a + cd.DESIGN_BYTES]).hexdigest() == cd.DESIGN_SHA256 == "4a715d4f8bd464350379d404f9c730886f35ab0f3d3a9fb058f5e1fe0f8d6129"
    assert text[:a].decode().rstrip().endswith("---") and text[a + cd.DESIGN_BYTES:].decode().lstrip().startswith("---")
    assert all(f"`{sha}`".encode() in text and f"`{cd.SEALS[k][0]}`".encode() in text for k, sha in cd.SEAL_SHA.items())      # 清单自己的校验值，登记里也写着


def test_numbers_and_ids():
    x = ct.ids()
    assert {k: len(v) for k, v in x.items()} == {"moving": 735, "still": 50} and all(len({tuple(z) for z in v}) == len(v) and all(0 <= k < 11 and 0 <= e < 100 for k, e in v) for v in x.values()) and not {tuple(z) for z in x["moving"]} & {tuple(z) for z in x["still"]}
    assert (cd.SLOW, cd.TURN, cd.SLIDE, cd.TINY) == (ct.MILLI, ct.HALF, ct.MOST_GLIDE, ct.SPIN) == (0.001, 0.5, 20, 1e-6)
    assert (ct.HOLD, ct.EIGHT, ct.FAST, ct.DROP, ct.AWAY, ct.SEED_DRAW, ct.DRAWS) == (80, 8, 0.005, 0.08, 1e-7, 20270602, 10_000) and ct.SCALE == {}
    assert ct.LINE == {"甲一": (0.5, 1.5), "甲二": Fraction(-5, 2), "乙一": (8.5, 25.5), "乙二": 0} and ct.EXPECT == {"moving": 735, "still": 50, "pairs": 640, "starts": 45} and ct.FIVE == {"等权": -5, "每条": -10}


def test_lists():
    L = ct.registered()
    n = {b: [x for x in L if x["batch"] == b] for b in cd.BATCHES}
    assert {b: len(v) for b, v in n.items()} == {"off/F": 110, "off/K": 24, "one": 1100, "two": 3200} and len({x["path"] for x in L}) == 4434
    assert {"one/steps/C_i04_ep006.npz", "off/F/steps/C_i10_ep009.npz", "two/steps/here_align_all10_i07_ep004.npz", "off/K/steps/here_align_all15_i09_ep095.npz", "off/K/steps/here_align_all15_i07_ep003.npz"} <= {x["path"] for x in L}
    if not all((ROOT / p / "plan.json").exists() for p in (cd.F, cd.K)):
        pytest.skip("没有旧记录")
    run = {f"{b}/{t['file']}": t for b in cd.BATCHES for t in cd.tasks(b)}
    assert set(run) == {x["path"] for x in L} and all((run[x["path"]]["instr"], run[x["path"]]["episode"], run[x["path"]].get("mm")) == (x["instr"], x["episode"], x["mm"]) for x in L)
    assert all((t["arm"], t["t"] is None) == (("C", False) if p.split("/steps")[0] in ("one", "off/F") else ("A", True)) for p, t in run.items())      # arm 照旧，不拿批次名换


def test_the_switch_and_who_uses_it():
    from cerebel.runtime import pause
    co = syn.co
    assert (co.CoastPause.on, co.CoastBlur.on, co.CoastPauseOff.on, co.CoastBlurOff.on) == (True, True, False, False) and co.CoastPauseOff.__bases__ == (co.CoastPause,) and co.CoastBlurOff.__bases__ == (co.CoastBlur,)
    assert issubclass(co.CoastPause, pause.Pausable) and issubclass(co.CoastBlur, co.bl.Blur) and {co.Coast} == set(co.CoastPause.__bases__) & set(co.CoastBlur.__bases__)      # 两边用同一份规矩
    assert {str(p.relative_to(ROOT)) for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py") if "evaluation.coast" in (t := p.read_text()) or "import coast" in t} <= MINE | MORE


def test_synthetic_checks():
    res = syn.items()
    assert len(res) == 9 and not [(n, t) for n, ok, t in res if not ok]


def test_fake_batch_and_deliberate_errors(script, tmp_path):
    keep = ad.STARTS, ct.DRAWS, dict(ct.OLD), ct.IDS, dict(ct.EXPECT), cd.SEALS
    res = script.fake(tmp_path / "small", small=True)
    assert len(res) == 2 and not [(n, t) for n, ok, t in res if not ok]
    assert (ad.STARTS, ct.DRAWS, ct.OLD, ct.IDS, ct.EXPECT, cd.SEALS) == keep and ct.SCALE == {} and script.BASE == tmp_path      # 缩小的规模用完就还原


def test_refuses_out_of_order(script, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="还没有过"):
        script.run("off", 1)
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth/report.json").write_text(json.dumps({"passed": True, "commit": "x"}))
    monkeypatch.setattr(script.batch, "same_code", lambda c: False)
    with pytest.raises(SystemExit, match="之后改过代码"):
        script.run("off", 1)
    monkeypatch.setattr(script.batch, "same_code", lambda c: True)
    with pytest.raises(SystemExit, match="off/F 还没有跑完"):
        script.run("one", 1)
    for x in ("off/F", "off/K"):
        (tmp_path / x).mkdir(parents=True)
        (tmp_path / x / "plan.json").write_text(json.dumps({"tasks": [], "commit": "别的提交"}))
    with pytest.raises(SystemExit, match="同一个提交"):
        script.run("one", 1)
    monkeypatch.setattr(script.batch, "head", lambda: "别的提交")
    monkeypatch.setattr(script, "sealed", lambda: (["F 变了"], 3))
    with pytest.raises(SystemExit, match="旧记录变了"):
        script.run("one", 1)
    monkeypatch.setattr(script, "sealed", lambda: ([], 3))
    monkeypatch.setattr(script, "off_same", lambda: False)
    with pytest.raises(SystemExit, match="关着开关的和旧记录不同"):
        script.run("one", 1)
    monkeypatch.setattr(script, "off_same", lambda: True)
    monkeypatch.setattr(script, "golden_same", lambda: (False, ""))
    with pytest.raises(SystemExit, match="golden"):
        script.run("one", 1)
    with pytest.raises(SystemExit, match="one 还没有跑完"):
        script.run("two", 1)
    (tmp_path / "one").mkdir()
    (tmp_path / "one/plan.json").write_text(json.dumps({"tasks": [], "commit": "别的提交"}))
    monkeypatch.setattr(script, "golden_same", lambda: (True, ""))
    for rep in (False, {"甲": {"passed": False}}):                  # 核对没过、判据没过，都不跑乙
        monkeypatch.setattr(script, "verify", lambda what, save, rep=rep: rep)
        with pytest.raises(SystemExit, match="甲没有过"):
            script.run("two", 1)


def test_the_recount_is_written_separately():
    tree = ast.parse((ROOT / "scripts/gen2_coast_recount.py").read_text())
    used = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert used == {"argparse", "json", "math", "fractions", "multiprocessing", "pathlib", "numpy"}


def test_the_controller_angle():
    """控制器的朝向目标离"绕世界 +z 转 1e-6"多远：比向量，反号、换轴、没有换目标的都看得出。"""
    from scipy.spatial.transform import Rotation as R
    E = R.from_euler("xyz", [170, 20, -40], degrees=True).as_matrix()
    far = lambda v: ct.off_z({"cap_goal_ori": np.array([R.from_rotvec(v).as_matrix() @ E]), "cap_ee_ori": np.array([E])}, 0)
    assert far([0, 0, 1e-6]) < 1e-12 and all(far(v) > ct.AWAY for v in ([0, 0, -1e-6], [0, 1e-6, 0], [0, 0, 0], [0, 0, 1.2e-6], [0.02, 0, 0])) and far([0, 5e-8, 1e-6]) < ct.AWAY

"""移位卡住的诊断：清单、肘部几何、接触归类、核对、时序和末段、预测。全部用合成记录，包括故意错一处要能查出来；限位行用单关节的 MuJoCo 小模型。不需要 LIBERO 场景。

    python tests/test_jam.py
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_jam.py
真实模型上的限位行、力与力矩的对齐：python scripts/gen2_jam.py recorder。
"""
import copy
import hashlib
import importlib.util
import tempfile
from pathlib import Path

import numpy as np

from cerebel.evaluation import jam_stats as js

ROOT = Path(__file__).resolve().parents[1]
G = js.elbow()
JOINTS = [*(f"robot0_joint{i}" for i in range(1, 8)), "gripper0_finger_joint1"]
RANGE = np.array([[-2.8973, 2.8973], [-1.7628, 1.7628], [-2.8973, 2.8973], [-3.0718, -0.0698], [-2.8973, 2.8973], [-0.0175, 3.7525], [-2.8973, 2.8973], [0, 0.04]])
BODIES = ["world", "table", "robot0_base", "robot0_link0", *(f"robot0_link{i}" for i in range(1, 8)), "robot0_right_hand", "gripper0_right_gripper", "gripper0_leftfinger",
          "gripper0_finger_joint1_tip", "gripper0_rightfinger", "mount0_pedestal", "akita_black_bowl_1_main", "plate_1_main", "wooden_cabinet_1_cabinet_top", "wine_rack_1_main"]
BOWL, LEFT, PALM, CAB = "akita_black_bowl_1_main", "gripper0_leftfinger", "gripper0_right_gripper", "wooden_cabinet_1_cabinet_top"
REGION = {"pos_mean": [0.0, 0.0, 0.0]}


def record(r=4, n=12, T=30, q4=None, contacts=(), clip=(), far=0.25, eef=None, ep=6):
    """手工造的一条前后自洽的记录。q4：T·25 + 1 个角度（子步开始时的）；contacts = [(子步号, 刚体, 刚体, 力)]；clip = [(子步号, 关节 1～7)] 请求力矩超过上限。"""
    N = js.SUB * T
    q = np.tile([0.1, 0.2, 0.3, -1.5, 0.4, 1.0, 0.5], (N + 1, 1))
    if q4 is not None:
        q[:, 3] = q4
    qd = np.vstack([np.zeros(7), np.diff(q, axis=0) / js.DT])
    tau = np.ones((N, 7))
    for i, j in clip:
        tau[i, j - 1] = 100.0
    lim = np.array([80.0] * 5 + [12.0] * 2)
    s, over = [np.flatnonzero(q[:N, 3] > RANGE[3, 1])], None
    over = s[0]
    f = np.full(len(over), 7.0)
    qc = np.full((N, 7), 0.05)
    qc[over, 3] -= f
    con = sorted(contacts)
    rho = js.reach(q[:N, 3], G)
    hand = {b: [(i, x) for i, a, c, _ in con for x in [i % js.SUB] if {a, c} == {BOWL, b}] for b in (LEFT, PALM)}
    mask = np.zeros((T, 2), np.uint32)
    for col, b in enumerate((LEFT, PALM)):
        for i, j in hand[b]:
            mask[i // js.SUB, col] |= np.uint32(1 << j)
    flat = np.zeros((T + 1, 79))
    flat[:, 1:8] = q[::js.SUB]
    eef = np.tile([far, 0.0, 0.0], (T + 1, 1)) if eef is None else np.asarray(eef, float)
    phases = {"lift": 3, "move_xy": n - 3, "lower": 0, "rotate": 0}
    chk = {"dist": 0.3, "threshold": 0.043, "repositioned": True, "dist_after": far, "ang_after_deg": 15.0, "steps": n, "phase_steps": phases}
    eye = np.tile(np.eye(3), (N, 1, 1))
    return {"action_cmd": np.zeros((T, 7)), "flat": flat, "state_eef_pos": eef, "contact_mask": mask, "contact_bodies": np.array([LEFT, PALM]), "contact_class": np.array(["finger_l", "palm"]),
            "jam_q": q[:N], "jam_qd": qd[:N], "jam_goal_pos": np.tile([0.05, 0, 0], (N, 1)), "jam_goal_ori": eye, "jam_ee_pos": np.zeros((N, 3)), "jam_ee_ori": eye.copy(),
            "jam_shoulder": np.zeros((N, 3)), "jam_wrist": np.c_[rho, np.zeros((N, 2))], "jam_tau_req": tau, "jam_tau_ctrl": np.clip(tau, -lim, lim), "jam_tau_range": np.c_[-lim, lim],
            "jam_qfrc_constraint": qc, "jam_qfrc_actuator": np.clip(tau, -lim, lim), "jam_limit_sub": over.astype(np.int64), "jam_limit_joint": np.full(len(over), 3, np.int16),
            "jam_limit_side": np.ones(len(over), np.int8), "jam_limit_force": f, "jam_limit_dist": RANGE[3, 1] - q[over, 3], "jam_contact_sub": np.array([c[0] for c in con], np.int64),
            "jam_contact_body": np.array([[BODIES.index(c[1]), BODIES.index(c[2])] for c in con], np.int16).reshape(-1, 2), "jam_contact_force": np.array([float(c[3]) for c in con]),
            "jam_contact_dist": np.zeros(len(con)), "jam_joints": np.array(JOINTS), "jam_joint_range": RANGE, "jam_bodies": np.array(BODIES),
            "jam_links": np.array([[0, -0.316, 0], [0.0825, 0, 0], [-0.0825, 0.384, 0], [0, 0, 0]]),
            "meta": {"episode": ep, "start": ep % 50, "seed": 54000 + ep, "r": r, "r2": None, "steps": T, "finish": "timeout", "success": False, "start_checks": [chk], "events": [], "git_commit": "a", "batch": "jam",
                     "git_dirty": False, "seconds": 1.0}}


def ramp(points, N):
    """分段线性的 q4：points = [(子步号, 角度)]。"""
    return np.interp(np.arange(N + 1), *zip(*points))


def broken(rec, **arrays):
    """拷贝一份，改几个数组：arrays = {键: 函数}。"""
    out = {k: v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v) for k, v in rec.items()}
    for k, f in arrays.items():
        out[k] = f(out[k])
    return out


def raises(kind, f, *a):
    try:
        f(*a)
    except kind as e:
        return str(e)
    raise AssertionError(f"应当报 {kind.__name__}")


# ---------------------------------------------------------------- 登记的设计、清单、几何
def test_design_text_untouched():
    raw = (ROOT / js.DESIGN).read_bytes()
    assert hashlib.sha256(raw[:js.DESIGN_BYTES]).hexdigest() == js.DESIGN_SHA256


def test_episode_list():
    chk = lambda d, rep=True: [{"repositioned": rep, "dist_after": d, "threshold": 0.043}]
    M = {0: {"r": 5, "start": 0, "steps": 10, "start_checks": chk(0.01)}, 1: {"r": 5, "start": 1, "steps": 20, "start_checks": chk(0.2)}, 2: {"r": None, "start": 1, "steps": 300, "start_checks": []},
         51: {"r": 5, "start": 1, "steps": 40, "start_checks": chk(0.043)}, 52: {"r": 5, "start": 2, "steps": 80, "start_checks": chk(0.01)}}
    assert js.episode_list(M) == ((1,), (1,), (1, 51), 60)          # 起点 1 上没交接的不进清单；恰好等于阈值算到位
    t = js.jam_tasks((1, 51))
    assert [(x["episode"], x["seed"], x["start"], x["offset"], x["second"]) for x in t] == [(1, 54001, 1, 1_000_000, True), (51, 54051, 1, 1_000_000, True)]
    assert len(js.STUCK) == 17 and len(js.STARTS_) == 15 and {e % 50 for e in js.STUCK} == set(js.STARTS_)


def test_elbow_geometry():
    assert (G["a"], G["d3"], G["d5"]) == (0.0825, 0.316, 0.384) and abs(G["q_star"] + 0.4670) < 5e-5 and abs(G["l1"] + G["l2"] - 0.7194) < 5e-5
    q = np.linspace(-3.07, -0.0698, 200001)                         # 独立算法：两根杆的正运动学，逐点找最远
    up, fore = np.array([G["a"], G["d3"]]), np.array([-G["a"], G["d5"]])      # 上臂：肩 → 肘轴；前臂：肘轴 → 腕（q4 = 0 时伸直）
    rho = {k: np.hypot(up[0] + np.cos(q) * fore[0] - k * np.sin(q) * fore[1], up[1] + k * np.sin(q) * fore[0] + np.cos(q) * fore[1]) for k in (1, -1)}
    same = [k for k, v in rho.items() if np.abs(v - js.reach(q, G)).max() < 1e-9]      # 转动的正方向有两种取法，只有一种是这台手臂的
    assert len(same) == 1 and abs(q[np.argmax(rho[same[0]])] - G["q_star"]) < 2e-5
    assert abs(js.reach(-0.0698, G) - 0.7053) < 5e-5


# ---------------------------------------------------------------- 归类
def test_kinds():
    k = js.kind_of
    assert k("robot0_link0", "table") is None and k("mount0_pedestal", "world") is None and k("robot0_base", "mount0_pedestal") is None      # 固定安装件
    assert k("robot0_link0", "robot0_link5") == "self" and k("robot0_link6", "robot0_link2") == "self" and k(LEFT, PALM) == "self"         # 可动部分碰着自己，含碰着固定安装件
    assert k("gripper0_rightfinger", "gripper0_finger_joint1_tip") == "fingers"
    assert k("robot0_link6", BOWL) == k(BOWL, LEFT) == "bowl" and k("robot0_link0", BOWL) is None
    assert [k("robot0_link5", b) for b in ("plate_1_main", CAB, "flat_stove_1_button", "wine_rack_1_main", "table", "world")] == ["object", "cabinet", "stove_rack", "stove_rack", "table", "world"]
    assert "认不出的机器人刚体" in raises(ValueError, k, "robot0_link8", "table") and "认不出的刚体" in raises(ValueError, k, LEFT, "lamp")
    raises(ValueError, k, BOWL, "table")


def test_pairs_merge_points():
    P = js.pairs(record(contacts=[(5, LEFT, CAB, 2.0), (5, CAB, LEFT, 3.0), (5, PALM, BOWL, 1.0), (6, "robot0_link5", "robot0_link2", 4.0), (6, "robot0_link2", "robot0_link5", 1.0), (7, "robot0_link0", "table", 9.0)]))
    got = sorted(zip(P["sub"].tolist(), P["kind"], P["name"], P["force"]))
    assert got == [(5, "bowl", f"{PALM} – {BOWL}", 1.0), (5, "cabinet", f"{LEFT} – {CAB}", 5.0), (6, "self", "robot0_link2 – robot0_link5", 5.0), (7, "fixed", "robot0_link0 – table", 9.0)]
    assert len(js.pairs(record())["sub"]) == 0


# ---------------------------------------------------------------- 核对：好的能过，错一处能查出来
def good():
    N = js.SUB * 30
    q4 = ramp([(0, -1.0), (60, -0.4), (200, -0.0695), (N, -0.0695)], N)
    return record(q4=q4, contacts=[(3, LEFT, BOWL, 2.0), (27, PALM, BOWL, 1.0), (28, PALM, BOWL, 1.0), (150, "robot0_link6", CAB, 5.0), (400, "robot0_link0", "table", 3.0)], clip=[(120, 4)])


def test_checks_pass_and_catch():
    z = good()
    assert js.self_check(z, G) == [] and js.cross_diff(z, z) == [] and js.whole_diff(z, z)[1] == []
    self_bad = lambda **k: js.self_check(broken(z, **k), G)
    cross = lambda **k: js.cross_diff(broken(z, **k), z)
    # 子步错位：整体晚一个子步
    roll = lambda v: np.roll(v, 1, axis=0)
    assert "关节角" in cross(jam_q=roll) and "限位行的关节、方向或子步与角度对不上" in self_bad(jam_limit_sub=lambda v: v - 1)
    assert any("碗与手的接触" in x for x in cross(jam_contact_sub=lambda v: v + 1)) and "执行器力矩不等于同一子步的 ctrl" in self_bad(jam_qfrc_actuator=roll)
    assert any("相邻子步" in x for x in self_bad(jam_qd=roll)) and any("总约束力" in x for x in self_bad(jam_qfrc_constraint=lambda v: np.roll(v, 30, axis=0)))
    # 限位编号、方向、缺一行、反力记错
    assert "限位行有缺或多" in self_bad(jam_limit_joint=lambda v: v + 1) and "限位行的关节、方向或子步与角度对不上" in self_bad(jam_limit_side=lambda v: -v)
    less = {k: (lambda v: v[1:]) for k in ("jam_limit_sub", "jam_limit_joint", "jam_limit_side", "jam_limit_force", "jam_limit_dist")}
    assert "限位行有缺或多" in self_bad(**less) and any("总约束力" in x for x in self_bad(jam_limit_force=lambda v: v * 1.1))
    # 刚体类别：手掌记成法兰、碗的接触少一个子步、出现认不出的刚体
    swap = lambda a, b: lambda v: np.where(v == BODIES.index(a), BODIES.index(b), v)
    assert cross(jam_contact_body=swap(PALM, "robot0_right_hand")) == [f"碗与手的接触：['{PALM}']"] and cross(jam_contact_body=swap(LEFT, PALM))
    assert any("认不出的机器人刚体" in x for x in self_bad(jam_bodies=lambda v: np.where(v == "robot0_link6", "robot0_link6b", v)))
    # 裁剪、肘部
    assert any("裁剪后的力矩" in x for x in self_bad(jam_tau_req=lambda v: v * 1.5)) and any("肘部尺寸" in x for x in self_bad(jam_links=lambda v: v * 1.01))
    assert any("肩到腕" in x for x in self_bad(jam_wrist=lambda v: v + 1e-4))


def test_whole_diff():
    old = good()
    old["meta"].update(git_commit="b", batch="formal", seconds=9.0)      # 不比的三项
    new = good()
    assert js.whole_diff(new, {k: v for k, v in old.items() if not k.startswith("jam_")}) == (4, [])
    flip = broken(new, contact_bodies=lambda v: v[::-1], contact_class=lambda v: v[::-1], contact_mask=lambda v: v[:, ::-1])
    assert js.whole_diff(flip, old)[1] == []                        # 刚体表的顺序不同没关系，按名字比

    def tiny(v):
        v[9, 40] = 1e-300
        return v
    assert js.whole_diff(broken(new, flat=tiny), old)[1] == ["flat"]

    def bit(v):
        v[3, 0] ^= 1
        return v
    assert js.whole_diff(broken(new, contact_mask=bit), old)[1] == ["contact"]
    new["meta"]["events"] = [{"kind": "done"}]
    new["meta"]["r"] = 5
    assert js.whole_diff(new, old)[1] == ["meta.events", "meta.r"]


# ---------------------------------------------------------------- 末段与时序
def test_last_segment():
    p = np.array([[0.30, 0, 0], [0.105, 0, 0], [0.20, 0, 0], [0.1099, 0, 0], [0.1, 0, 0], [0.1, 0, 0]])
    assert js.last_segment(p) == 3                                  # 第 1 个也在 1 厘米以内，但中间出去过，不算
    assert js.segment_ok(p, 3) and not js.segment_ok(p, 2) and not js.segment_ok(p, 4)      # 范围错一步就查得出
    assert js.last_segment(np.zeros((4, 3))) == 0 and js.segment_ok(np.zeros((4, 3)), 0)
    p[3, 0] = 0.11 + 1e-9
    assert js.last_segment(p) == 4                                  # 恰好到 1 厘米就不算


def test_timeline():
    r, n, T = 4, 12, 30
    N, b = js.SUB * T, js.SUB * (r + n)
    q4 = np.full(N + 1, -1.0)
    q4[40:60] = -0.4                                                # 子步 39 里越过（第 2 步），子步 59 里回来（第 3 步）
    q4[126:] = -0.3                                                 # 子步 125 里又越过：第 6 步的第 0 个子步
    q4[140:] = -0.0690                                              # 从子步 140（第 6 步）起有限位行
    eef = np.tile([0.25, 0, 0], (T + 1, 1))
    eef[r + 5] = [0.1, 0, 0]                                        # 移位第 5 步离目标最近，之后又远了
    eef[:r + 5, 0] = 0.4
    eef[r + 8:r + 10] += [0, 0.02, 0]                               # 第 8、9 步还在 1 厘米以外
    z = record(r, n, T, q4=q4, eef=eef, contacts=[(10, LEFT, BOWL, 1.0), (30, "robot0_link5", CAB, 2.0), (30, "robot0_link7", "table", 2.0), (210, "robot0_link6", CAB, 6.0), (b, "robot0_link6", CAB, 99.0),
                                                 (b - 1, PALM, BOWL, 3.0), (b - 1, "gripper0_rightfinger", LEFT, 2.0)], clip=[(b - 1, 4), (b - 1, 7), (b - 30, 4), (b, 2), (99, 1)])
    assert js.self_check(z, G) == []
    row = js.row_of(z, G, REGION)
    t = row["time"]
    assert (t["cross"], t["cross_last"], t["crossings"], t["outside_end"]) == (-2, 2, 2, True)
    assert t["limit4"] == 2 and t["lift_end"] == 3 and (t["nearest"], round(t["nearest_dist"], 6)) == (5, 0.1)
    assert t["hit_any"] == {"k": -2, "who": ["robot0_link5 – wooden_cabinet_1_cabinet_top（柜子和抽屉）", "robot0_link7 – table（桌面）"]}      # 碗不算碰撞
    assert t["hit_move"]["k"] == 5 and t["hit_second"]["k"] == n + 1
    assert t["k0"] == 10 and row["states"] == 3 and row["tail"]["subs"] == 2 * js.SUB and row["move"]["subs"] == n * js.SUB
    w = row["tail"]                                                 # 第 r + 11、r + 12 步
    assert w["collision"] == 0 and w["contact"]["bowl"] == {"subs": 1, "max": 3.0, "who": {f"{PALM} – {BOWL}": [1, 3.0]}} and w["contact"]["fingers"]["subs"] == 1
    assert (w["clip"], w["clip_joint"]) == (2, [0, 0, 0, 2, 0, 0, 1]) and w["limit4"] == {"rows": 50, "active": 50, "median": 7.0, "max": 7.0}
    assert row["move"]["collision"] == 1 and row["move"]["contact"]["cabinet"]["max"] == 6.0 and row["move"]["limit4"]["active"] == b - 140 and row["move"]["clip"] == 2      # 移位之后的（子步 b）不进来
    assert abs(w["pos"]["end"] - 0.05) < 1e-12 and w["ang"]["end"] == 0
    zero = broken(z, jam_limit_force=lambda v: v * 0, jam_qfrc_constraint=lambda v: v * 0)
    row = js.row_of(zero, G, REGION)                                # 有约束行但反力是 0：两样分开数
    assert row["tail"]["limit4"] == {"rows": 50, "active": 0, "median": None, "max": 0.0} and row["time"]["limit4"] is None
    late = js.row_of(record(r, n, T, q4=np.r_[np.full(b, -1.0), np.full(N + 1 - b, -0.4)]), G, REGION)["time"]
    assert (late["cross"], late["outside_end"], late["hit_any"]) == (n, True, None)      # 移位最后一个子步里越过也算


def test_predictions_and_report():
    def row(e, stuck, hit=0, tail_hit=0, clip=0, active=20, move_active=0):
        w = lambda c, k, a: {"subs": 100, "collision": c, "contact": {x: {"subs": 0, "max": None, "who": {}} for x in js.ALL_KINDS}, "clip": k, "clip_joint": [k, 0, 0, 0, 0, 0, 0],
                             "limit4": {"rows": a, "active": a, "median": 1.0 if a else None, "max": 1.0 if a else None}, "limit_other": {}, "pos": {"end": 0.05, "median": 0.05}, "ang": {"end": 1.0, "median": 1.0}}
        return {"episode": e, "start": e % 50, "r": 10, "n": 60, "stuck": stuck, "states": 21, "dist_after": 0.2, "ang_after_deg": 15.0, "move": w(hit, clip, move_active), "tail": w(tail_hit, clip, active),
                "time": {"cross": -3, "cross_last": None, "crossings": 1, "limit4": 1, "hit_any": None, "hit_move": None, "lift_end": 3, "nearest": 9, "nearest_dist": 0.1, "k0": 40, "outside_end": stuck}}
    S = [row(e, True, hit=i < 6, tail_hit=i < 1, clip=9 if i < 14 else 10, active=51 if i < 15 else 50) for i, e in enumerate(js.STUCK)]
    H = [row(1000 + i, False, move_active=i >= 32) for i in range(36)]
    P = lambda rows: [ok for *_, ok in js.predictions(rows)]
    assert P(S + H) == [True] * 5
    S[1]["tail"]["collision"], S[6]["move"]["collision"], S[13]["tail"]["clip"], S[14]["tail"]["limit4"]["active"], H[31]["move"]["limit4"]["active"] = 1, 1, 10, 50, 1
    assert P(S + H) == [False] * 5                                  # 每条都恰好差一个
    assert P(S[1:] + H) == [None, None, None, None, False]          # 不齐：不可判
    text = "\n".join(js.report(S + H, G))
    assert text.count("| 卡住 |") == 18 and text.count("| 到位 |") == 37 and "**末段不到 10 步的，读的时候要当心**：没有" in text and "关节 1：9.0%" in text


# ---------------------------------------------------------------- 限位行（单关节小模型）与入口
def script():
    spec = importlib.util.spec_from_file_location("gen2_jam", ROOT / "scripts/gen2_jam.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_limit_rows_on_hinge():
    assert all(ok for _, ok, _ in script().limit_on_hinge())


def test_run_needs_recorder_check():
    m = script()
    with tempfile.TemporaryDirectory() as d:
        m.BASE = Path(d)
        assert "记录器还没有核过" in raises(SystemExit, m.run, 1) and "记录器还没有核过" in raises(SystemExit, m.worker, 0, 1)
        (Path(d) / "recorder").mkdir()
        (Path(d) / "recorder/recorder.json").write_text('{"passed": false}')
        assert "记录器还没有核过" in raises(SystemExit, m.allowed)
        (Path(d) / "report").mkdir()
        assert "不覆盖" in raises(SystemExit, m.verify)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("通过", name)

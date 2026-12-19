"""scripts/augment_fixtures.py 的检查（需要 LIBERO 环境、原始示教和 data/cerebel/ 下的提取数据）。

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_augment_fixtures.py -s
    python tests/test_augment_fixtures.py

  1. 不改关节（value=None）时，读出的 site_pos / fixture_qpos 与原提取逐位相同
  2. 改抽屉后的标记点位置与 verify_extraction.py 只用 XML 文本算出的位置一致（独立来源，不经过 LIBERO / MuJoCo）
  3. 完整重读（LIBERO 的 set_state + read_state）：物体、末端、夹爪与原片段逐位相同，标记点、设施关节与变体逐位相同，
     帧数与动作数相同——变体只存 site_pos、fixture_qpos、其余字段与动作取原片段的依据
  4. 原有支撑接触：碗放在上层抽屉里时改这个抽屉 → 拒绝（防止物体悬空）
  5. 新增接触：构造"碗悬在上层抽屉拉开后的位置"，再拉开抽屉 → 拒绝
  6. 目标谓词：把"打开中层抽屉"片段里的中层抽屉改成关着 → 拒绝
  7. 放碗片段里改旋钮 → 接收
"""
import sys

import h5py
import numpy as np

from cerebel.config import ROOT, Config
from cerebel.data.libero_goal import load_segments
from cerebel.envs.libero.specs import COMPOSITE_TASK
from cerebel.envs.libero import JOINTS, LiberoGoalScene, instruction_specs, task_id_by_name

sys.path.insert(0, str(ROOT / "scripts"))
from augment_fixtures import RAW_DIR, FixtureAugmenter, segment_end   # noqa: E402
from verify_extraction import site_positions_from_xml                 # noqa: E402  独立来源：只用 XML 文本

CFG = Config()
GOAL = {s["text"]: s["goal"] for s in instruction_specs()}
_cache = {}


def segments():
    if "segments" not in _cache:
        _cache["segments"], _cache["instructions"], _ = load_segments(CFG)
    return _cache["segments"], _cache["instructions"]


def augmenter(task):
    if task not in _cache:
        _cache[task] = FixtureAugmenter(LiberoGoalScene(task_id_by_name(task)))
    return _cache[task]


def segment(task, demo, second=False):
    """（片段, 指令文本, 原始 states, model_file, 提取的数组）。second=True 取任务 3 的第二段。"""
    segs, instr = segments()
    s = [s for s in segs if s["task"] == task and s["demo"] == demo][1 if second else 0]
    with h5py.File(RAW_DIR / f"{task}_demo.hdf5", "r") as raw:
        states, model_file = raw["data"][demo]["states"][()], raw["data"][demo].attrs["model_file"]
    with h5py.File(CFG.states_path, "r") as f:
        ext = {k: f[task][demo][k][()] for k in f[task][demo].keys()}
    return s, instr[s["instr"]], states, model_file, ext


def run(task, demo, joint, values, second=False):
    s, text, states, model_file, ext = segment(task, demo, second)
    aug = augmenter(task)
    aug.scene.use_demo_fixtures(model_file)
    start, n = s["start"], len(s["action"])
    res = aug.check(states, start, n, segment_end(start, n, len(states)), joint, values, GOAL[text])
    return res, s, states, model_file, ext, aug


def test_noop_matches_extraction():
    for task, demo, second in (("turn_on_the_stove", "demo_0", False), (COMPOSITE_TASK, "demo_0", True)):
        (r,), s, _, _, ext, _ = run(task, demo, JOINTS[1], [None], second)
        sl = slice(s["start"], s["start"] + len(s["action"]))
        assert np.array_equal(r["site_pos"], ext["site_pos"][sl]), task
        assert np.array_equal(r["fixture_qpos"], ext["fixture_qpos"][sl]), task
        print(f"  不改关节：{task} 第 {'二' if second else '一'}段 {len(s['action'])} 帧与原提取逐位相同")


def test_drawer_variant_matches_xml_and_full_reread():
    j, v = "wooden_cabinet_1_middle_level", -0.12
    (r,), s, states, model_file, ext, aug = run("turn_on_the_stove", "demo_0", j, [v])
    n, ji = len(s["action"]), JOINTS.index(j)
    assert r["ok"], r["flags"]
    assert r["site_pos"].shape[0] == n == r["fixture_qpos"].shape[0]
    assert np.all(r["fixture_qpos"][:, ji] == v)
    others = [k for k in range(len(JOINTS)) if k != ji]
    assert np.array_equal(r["fixture_qpos"][:, others], ext["fixture_qpos"][:n, others])
    # 2. 独立来源：只用 XML 文本（沿刚体链组合 pos/quat，抽屉区域加滑动关节位移）算标记点
    xml = site_positions_from_xml(model_file, r["fixture_qpos"])
    err = np.abs(xml - r["site_pos"]).max()
    assert err < 1e-6, err
    moved = np.linalg.norm(r["site_pos"] - ext["site_pos"][:n], axis=-1).max(0)     # 每个标记点最大位移
    assert abs(moved[2] - abs(v - ext["fixture_qpos"][0, ji])) < 1e-3 and np.all(np.delete(moved, 2) == 0), moved
    print(f"  中层抽屉改成 {v}：标记点与 XML 计算的最大差 {err * 1000:.4f} 毫米；只有中层抽屉区域移动了 {moved[2] * 100:.1f} 厘米")
    # 3. 完整重读：走 LIBERO 的 set_state + read_state（与提取同一条路径）
    for t in (0, n // 2, n - 1):
        st = aug.scene.set_state(aug.modified(states[s["start"] + t], j, v))
        for k in ("obj_pos", "obj_quat", "eef_pos", "eef_quat", "gripper_qpos"):
            assert np.array_equal(st[k], ext[k][s["start"] + t]), (k, t)
        assert np.array_equal(st["site_pos"], r["site_pos"][t]) and np.array_equal(st["fixture_qpos"], r["fixture_qpos"][t]), t
    assert len(ext["actions"]) >= n
    print("  完整重读：物体 / 末端 / 夹爪与原片段逐位相同，标记点 / 设施关节与变体逐位相同")


def test_rejects_support_contact():
    """碗放在上层抽屉里（任务 3 示教最后一帧）时改上层抽屉：原有支撑接触。"""
    _, _, states, model_file, _ = segment(COMPOSITE_TASK, "demo_0", second=True)
    aug = augmenter(COMPOSITE_TASK)
    aug.scene.use_demo_fixtures(model_file)
    T = len(states)
    (r,) = aug.check(states, T - 1, 1, T - 1, "wooden_cabinet_1_top_level", [-0.10], GOAL["put the bowl in the top drawer of the cabinet"])
    assert not r["ok"] and r["flags"]["support_contact"] and "akita_black_bowl_1" in r["partners"], r
    print(f"  碗在抽屉里时改抽屉：拒绝，原因 {r['flags']}，接触 {r['partners']}")


def test_rejects_new_contact():
    """构造：上层抽屉关着时把碗悬在它拉开后会占据的位置；再把抽屉拉开 → 抽屉撞上碗（新增接触），原状态没有接触。

    位置：从拉开后的区域标记点往下搜，取第一个"关着时不接触、拉开后接触"的高度（区域标记点本身在抽屉内部空间中间，
    碗放在那里两种状态都不接触；再高一点又会碰到关着的抽屉前部）。
    """
    _, _, states, model_file, _ = segment("turn_on_the_stove", "demo_0")
    aug = augmenter("turn_on_the_stove")
    aug.scene.use_demo_fixtures(model_file)
    j = "wooden_cabinet_1_top_level"
    aug._set(aug.modified(states[0], j, -0.16))
    p_open = aug.read()[0][1]                                       # 上层抽屉拉开后的区域标记点
    m = aug.model
    bowl = m.body_name2id(aug.scene.physics.object_root_body("akita_black_bowl_1"))
    qadr = int(m.jnt_qposadr[m.body_jntadr[bowl]])                  # 碗的自由关节：位置 3 + 四元数 4
    flat = None
    for dz in np.arange(0.0, -0.15, -0.005):
        cand = np.array(states[0], copy=True)
        cand[1 + qadr: 1 + qadr + 3] = p_open + [0, 0, dz]
        if not aug.touching_at(cand, j) and aug.touching_at(aug.modified(cand, j, -0.16), j):
            flat = cand
            break
    assert flat is not None, "找不到只在抽屉拉开后才接触的位置"
    (r,) = aug.check(flat[None], 0, 1, 0, j, [-0.16], GOAL["turn on the stove"])
    assert r["flags"]["new_contact"] and not r["flags"]["support_contact"] and "akita_black_bowl_1" in r["partners"], r
    print(f"  拉开抽屉撞上碗：拒绝，原因 {r['flags']}")


def test_rejects_goal_predicate():
    """"打开中层抽屉"片段里把中层抽屉改成关着：片段结束时 open 为假。"""
    (r,), *_ = run("open_the_middle_drawer_of_the_cabinet", "demo_0", "wooden_cabinet_1_middle_level", [0.0])
    assert not r["ok"] and r["flags"]["goal_predicate"], r["flags"]
    print(f"  中层抽屉改成关着：拒绝，原因 {r['flags']}")


def test_knob_variant_accepted():
    (r,), s, _, _, _, _ = run("put_the_bowl_on_the_stove", "demo_0", "flat_stove_1_button", [0.8])
    assert r["ok"], r["flags"]
    assert np.all(r["fixture_qpos"][:, JOINTS.index("flat_stove_1_button")] == 0.8)
    print(f"  放碗片段改旋钮 0.8：接收（{len(s['action'])} 帧）")


def teardown_module(module=None):
    """显式关闭场景（否则进程退出时 EGL 上下文的析构会报错刷屏）。"""
    for v in list(_cache.values()):
        if isinstance(v, FixtureAugmenter):
            v.scene.close()
    _cache.clear()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    teardown_module()
    print("全部通过")

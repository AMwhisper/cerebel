"""scripts/augment_objects.py 的检查（需要 LIBERO 环境、原始示教和 data/cerebel/ 下的提取数据）。

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_augment_objects.py -s
    python tests/test_augment_objects.py

  1. 不换物体（pose=None）时，读出的 obj_pos / obj_quat 与原提取逐位相同，且通过检查
  2. S2 换算与 XML 独立核对：酒瓶在"放到酒架"示教最后一帧的位姿，换到"打开中层抽屉"示教的场景（不加抖动）后，
     它相对酒架标记点的位置与源示教相同——两边的酒架标记点都只用 XML 文本算（verify_extraction.py，不经过 LIBERO / MuJoCo）
  3. 完整重读（LIBERO 的 set_state + read_state）：酒瓶放稳在酒架上的变体，物体与变体逐位相同，末端 / 夹爪 / 标记点 /
     设施关节与原片段逐位相同——变体只存 obj_pos、obj_quat、其余字段与动作取原片段的依据
  4. 机械臂接触：把酒瓶放在片段中途末端所在的位置 → 拒绝
  5. 运动部件接触：奶酪放在中层抽屉拉开后会占据、关着时空着的位置 → 拉开抽屉时撞上（设施部件接触）→ 拒绝
  6. 其他物体接触："把碗放到盘子上"里把盘子平移 3 厘米 → 碗落下时碰到它 → 拒绝
  7. 谓词改变："把碗放到盘子上"里把盘子挪远 → 结束时碗不在盘子上 → 拒绝
  8. 支撑件移动：奶酪放在关着的上层抽屉里，"打开上层抽屉"把抽屉拉开 → 拒绝
  9. variant_obs 换物体、load_variants 读物体变体、数据集把 A′ 与物体变体合在一起
"""
import os
import sys
import tempfile
from argparse import Namespace

import h5py
import numpy as np

from cerebel.config import ROOT, Config
from cerebel.data.libero_goal import load_segments, load_variants, split_by_demo, variant_obs
from cerebel.envs.libero.specs import COMPOSITE_TASK
from cerebel.obs.libero_goal import build_obs
from cerebel.envs.libero import OBJECTS, SITES, LiberoGoalScene, instruction_specs, task_id_by_name

sys.path.insert(0, str(ROOT / "scripts"))
from augment_objects import RAW_DIR, ObjectAugmenter, primary, segment_end, wxyz_to_xyzw, xyzw_to_wxyz  # noqa: E402
from verify_extraction import site_positions_from_xml                 # noqa: E402  独立来源：只用 XML 文本

CFG = Config()
GOAL = {s["text"]: s["goal"] for s in instruction_specs()}
MID, RACK, PLATE_TASK = "open_the_middle_drawer_of_the_cabinet", "put_the_wine_bottle_on_the_rack", "put_the_bowl_on_the_plate"
NO_JITTER = Namespace(s2_pos_sigma=0.0, s2_tilt_sigma_deg=0.0, s2_lift=0.0)
_cache = {}


def train_segments():
    if "train" not in _cache:
        segs, instr, _ = load_segments(CFG)
        _cache["train"], _ = split_by_demo(segs, 2, 42)
        _cache["instructions"] = instr
    return _cache["train"], _cache["instructions"]


def augmenter(task):
    if task not in _cache:
        _cache[task] = ObjectAugmenter(LiberoGoalScene(task_id_by_name(task)))
    return _cache[task]


def segment(task, k=0, second=False):
    """第 k 个训练片段（任务 3 可取第二段）：（片段, 指令文本, 原始 states, model_file, 提取的数组, 增强工具）。"""
    train, instr = train_segments()
    segs = [s for s in train if s["task"] == task and (s["start"] > 0) == second]
    s = segs[k]
    with h5py.File(RAW_DIR / f"{task}_demo.hdf5", "r") as raw:
        states, model_file = raw["data"][s["demo"]]["states"][()], raw["data"][s["demo"]].attrs["model_file"]
    with h5py.File(CFG.states_path, "r") as f:
        ext = {key: f[task][s["demo"]][key][()] for key in f[task][s["demo"]].keys()}
    aug = augmenter(task)
    aug.scene.use_demo_fixtures(model_file)
    return s, instr[s["instr"]], states, model_file, ext, aug


def run(task, o, pose, k=0, second=False):
    s, text, states, model_file, ext, aug = segment(task, k, second)
    start, n = s["start"], len(s["action"])
    return aug.check(states, start, n, segment_end(start, n, len(states)), o, pose, GOAL[text]), s, states, ext, aug


def original_pose(ext, t, o):
    i = OBJECTS.index(o)
    return np.concatenate([ext["obj_pos"][t, i], xyzw_to_wxyz(ext["obj_quat"][t, i])])


def bottle_on_rack():
    """酒瓶在"放到酒架"第一个训练片段最后一帧的终态（S2 来源），以及源示教的 model_file 与那一帧。"""
    s, _, states, model_file, ext, aug = segment(RACK)
    t = s["start"] + len(s["action"]) - 1
    src, why = aug.end_state(states[t], "wine_bottle_1")
    assert src is not None and src["fixture"] == "wine_rack_1", why
    return src, model_file, ext, t


def test_noop_matches_extraction():
    for task, o, second in ((MID, "wine_bottle_1", False), (COMPOSITE_TASK, "plate_1", True)):
        r, s, _, ext, _ = run(task, o, None, second=second)
        sl = slice(s["start"], s["start"] + len(s["action"]))
        assert np.array_equal(r["obj_pos"], ext["obj_pos"][sl]) and np.array_equal(r["obj_quat"], ext["obj_quat"][sl]), task
        assert r["ok"], r["flags"]
        print(f"  不换物体：{task} {'第二段 ' if second else ''}{len(s['action'])} 帧与原提取逐位相同，通过检查（支撑 {r['support']}）")


def test_s2_transform_matches_xml():
    src, src_xml, src_ext, t_src = bottle_on_rack()
    s, _, _, tgt_xml, tgt_ext, aug = segment(MID)
    pose, _ = aug.sample_s2(np.random.default_rng(0), src, NO_JITTER)
    rack = SITES.index("wine_rack_1_top_region")
    site_src = site_positions_from_xml(src_xml, src_ext["fixture_qpos"][t_src:t_src + 1])[0, rack]
    site_tgt = site_positions_from_xml(tgt_xml, tgt_ext["fixture_qpos"][s["start"]:s["start"] + 1])[0, rack]
    bottle_src = src_ext["obj_pos"][t_src, OBJECTS.index("wine_bottle_1")]
    err = np.abs((pose[:3] - site_tgt) - (bottle_src - site_src)).max()
    assert err < 1e-9, err
    q_err = 1 - abs(np.dot(wxyz_to_xyzw(pose[3:]), src_ext["obj_quat"][t_src, OBJECTS.index("wine_bottle_1")]))
    assert q_err < 1e-12, q_err
    shift = np.linalg.norm(site_tgt - site_src) * 1000
    print(f"  S2 换算：酒瓶相对酒架标记点（XML 计算）的位置与源示教相差 {err * 1000:.6f} 毫米，朝向不变；两个示教的酒架相差 {shift:.1f} 毫米")


def test_bottle_on_rack_variant_full_reread():
    src, *_ = bottle_on_rack()
    s, text, states, _, ext, aug = segment(MID)
    start, n = s["start"], len(s["action"])
    pose, _ = aug.sample_s2(np.random.default_rng(0), src, Namespace(s2_pos_sigma=0.0, s2_tilt_sigma_deg=0.0, s2_lift=0.01))
    settled, why, support = aug.settle(states[start], "wine_bottle_1", pose, 3000)
    assert settled is not None, why
    r = aug.check(states, start, n, segment_end(start, n, len(states)), "wine_bottle_1", settled, GOAL[text])
    assert r["ok"], r
    i = OBJECTS.index("wine_bottle_1")
    assert any(x.startswith("wine_rack_1") for x in r["support"]) and r["obj_pos"][0, i, 2] > 1.10, r["support"]
    others = [k for k in range(len(OBJECTS)) if k != i]
    assert np.array_equal(r["obj_pos"][:, others], ext["obj_pos"][start:start + n, others])
    for t in (0, n // 2, n - 1):
        st = aug.scene.set_state(aug.placed(states[start + t], "wine_bottle_1", settled))
        assert np.array_equal(st["obj_pos"], r["obj_pos"][t]) and np.array_equal(st["obj_quat"], r["obj_quat"][t]), t
        for k in ("eef_pos", "eef_quat", "gripper_qpos", "site_pos", "fixture_qpos"):
            assert np.array_equal(st[k], ext[k][start + t]), (k, t)
    tilt = np.degrees(np.arccos(np.clip(2 * (settled[3] ** 2 + settled[6] ** 2) - 1, -1, 1)))
    print(f"  酒瓶放稳在酒架上（高 {settled[2]:.3f} 米，倾斜 {tilt:.0f}°，支撑 {r['support']}）：接收；"
          f"完整重读：物体与变体、末端 / 夹爪 / 标记点 / 设施关节与原片段逐位相同")


def test_rejects_robot_contact():
    s, _, _, _, ext, _ = segment(MID)
    t = s["start"] + len(s["action"]) // 2
    pose = np.concatenate([ext["eef_pos"][t], original_pose(ext, t, "wine_bottle_1")[3:]])
    r, *_ = run(MID, "wine_bottle_1", pose)
    assert r["flags"]["robot_contact"] and primary(r["flags"]) == "robot_contact" and "robot" in r["partners"], r["flags"]
    print(f"  酒瓶放在片段中途的末端位置：拒绝，主原因 {primary(r['flags'])}，接触 {r['partners']}")


def test_rejects_moving_part_contact():
    """中层抽屉拉开后的区域标记点往下搜：取第一个"第一帧（关着）不接触任何东西、结束帧（拉开）接触柜子"的高度。"""
    s, _, states, _, ext, aug = segment(MID)
    start, n = s["start"], len(s["action"])
    end = segment_end(start, n, len(states))
    site_open = ext["site_pos"][end - 1 if end >= len(ext["site_pos"]) else end, SITES.index("wooden_cabinet_1_middle_region")]
    q = original_pose(ext, start, "cream_cheese_1")[3:]
    pose = None
    for dz in np.arange(0.0, -0.15, -0.005):
        cand = np.concatenate([site_open + [0, 0, dz], q])
        aug._set(aug.placed(states[start], "cream_cheese_1", cand))
        p0 = aug.partners("cream_cheese_1")
        aug._set(aug.placed(states[end], "cream_cheese_1", cand))
        p1 = aug.partners("cream_cheese_1")
        if not p0 and any(aug.label(b).startswith("wooden_cabinet_1") for b in p1):
            pose = cand
            break
    assert pose is not None, "找不到只在抽屉拉开后才接触的位置"
    r, *_ = run(MID, "cream_cheese_1", pose)
    assert r["flags"]["fixture_contact"] and not r["flags"]["robot_contact"] and not r["flags"]["object_contact"], r["flags"]
    print(f"  拉开中层抽屉撞上奶酪：拒绝，主原因 {primary(r['flags'])}，接触 {r['partners']}")


def test_rejects_object_contact():
    s, _, _, _, ext, _ = segment(PLATE_TASK)
    pose = original_pose(ext, s["start"], "plate_1") + np.array([0.03, 0, 0, 0, 0, 0, 0])
    r, *_ = run(PLATE_TASK, "plate_1", pose)
    assert r["flags"]["object_contact"] and "akita_black_bowl_1" in r["partners"], r
    print(f"  盘子平移 3 厘米：拒绝，原因 {[k for k, v in r['flags'].items() if v]}，接触 {r['partners']}")


def test_rejects_goal_predicate():
    s, _, _, _, ext, _ = segment(PLATE_TASK)
    pose = original_pose(ext, s["start"], "plate_1") + np.array([0, 0.25, 0, 0, 0, 0, 0])
    r, *_ = run(PLATE_TASK, "plate_1", pose)
    assert r["flags"]["goal_predicate"], r["flags"]
    print(f"  盘子挪远 25 厘米：拒绝，原因 {[k for k, v in r['flags'].items() if v]}")


def test_rejects_support_moved():
    """奶酪放在关着的上层抽屉里（从区域标记点往下搜到第一个接触上层抽屉的高度），"打开上层抽屉"片段把抽屉拉开。"""
    s, _, states, _, ext, aug = segment(COMPOSITE_TASK)
    start = s["start"]
    site = ext["site_pos"][start, SITES.index("wooden_cabinet_1_top_region")]
    q = original_pose(ext, start, "cream_cheese_1")[3:]
    pose = None
    for dz in np.arange(0.0, -0.15, -0.002):
        cand = np.concatenate([site + [0, 0, dz], q])
        aug._set(aug.placed(states[start], "cream_cheese_1", cand))
        p = {aug.label(b) for b in aug.partners("cream_cheese_1")}
        if p and all(x.startswith("wooden_cabinet_1:wooden_cabinet_1_cabinet_top") for x in p):
            pose = cand
            break
    assert pose is not None, "找不到只接触上层抽屉的高度"
    r, *_ = run(COMPOSITE_TASK, "cream_cheese_1", pose)
    assert r["flags"]["support_moved"] and r["support_move"] > 0.1, (r["flags"], r["support_move"])
    print(f"  奶酪放在上层抽屉里、抽屉被拉开：拒绝，支撑件移动 {r['support_move'] * 100:.1f} 厘米，原因 {[k for k, v in r['flags'].items() if v]}")


def test_variant_obs_and_loading():
    """variant_obs 换物体；load_variants 读物体变体；数据集把 A′ 与物体变体合在一起。"""
    src, *_ = bottle_on_rack()
    s, text, states, _, ext, aug = segment(MID)
    start, n = s["start"], len(s["action"])
    pose, _ = aug.sample_s2(np.random.default_rng(0), src, Namespace(s2_pos_sigma=0.0, s2_tilt_sigma_deg=0.0, s2_lift=0.01))
    settled, *_ = aug.settle(states[start], "wine_bottle_1", pose, 3000)
    r = aug.check(states, start, n, segment_end(start, n, len(states)), "wine_bottle_1", settled, GOAL[text])
    with h5py.File(CFG.states_path, "r") as f:
        raw = f[MID][s["demo"]]
        same = variant_obs(raw, start, n, obj_pos=raw["obj_pos"][start:start + n], obj_quat=raw["obj_quat"][start:start + n])
        assert np.array_equal(same, s["obs"])                       # 换成原值 = 原片段
        obs = variant_obs(raw, start, n, obj_pos=r["obj_pos"], obj_quat=r["obj_quat"])
        d = {k: raw[k][start:start + n] for k in ("obj_pos", "obj_quat", "site_pos", "fixture_qpos", "eef_pos", "eef_quat", "gripper_qpos")}
        d["obj_pos"], d["obj_quat"] = r["obj_pos"], r["obj_quat"]
        assert np.array_equal(obs, build_obs(d))
        i = OBJECTS.index("wine_bottle_1")
        changed = np.where(np.any(obs != s["obs"], axis=0))[0]
        assert set(changed) <= set(range(9 * i, 9 * i + 9)), changed      # 只有酒瓶的 9 维变了
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "obj.hdf5")
        with h5py.File(path, "w") as f:
            f.attrs.update(n_val_demos=2, split_seed=42)
            g = f.create_group(f"{MID}/{s['demo']}/s{start}")
            g.attrs.update(start=start, length=n)
            v = g.create_group("v0")
            v.create_dataset("obj_pos", data=r["obj_pos"])
            v.create_dataset("obj_quat", data=r["obj_quat"])
        train, _ = train_segments()
        var, starts = load_variants(CFG, train, path, 2, 42)
        k = next(j for j, x in enumerate(train) if (x["task"], x["demo"], x["start"]) == (MID, s["demo"], start))
        assert starts[k] == [0] and np.array_equal(var, obs) and sum(map(len, starts)) == 1
        from cerebel.data.libero_goal import AUG_PATH, LiberoGoalTokenDataset
        segs, instr, _ = load_segments(CFG)
        one = LiberoGoalTokenDataset(CFG, train=True, segments=segs, instructions=instr, aug_path=str(AUG_PATH))
        both = LiberoGoalTokenDataset(CFG, train=True, segments=segs, instructions=instr, aug_path=[str(AUG_PATH), path])
        assert np.array_equal(both.n_variants - one.n_variants, np.eye(len(one.n_variants), dtype=int)[k])
        assert np.array_equal(both.var_obs72[:len(one.var_obs72)], one.var_obs72)
        assert np.array_equal(both.var_obs72[both.var_start[k][-1]:both.var_start[k][-1] + n], obs)
    print(f"  variant_obs 只改酒瓶的 9 维；load_variants 读到 1 个物体变体；A′ + 物体变体合并后该片段多 1 个变体，A′ 部分不变")


def teardown_module(module=None):
    """显式关闭场景（否则进程退出时 EGL 上下文的析构会报错刷屏）。"""
    for v in list(_cache.values()):
        if isinstance(v, ObjectAugmenter):
            v.scene.close()
    _cache.clear()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    teardown_module()
    print("全部通过")

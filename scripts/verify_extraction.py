"""对照验证重新提取的数据（extract_states.py 的输出），用与提取管线无关的来源。

    python scripts/verify_extraction.py --old data/cerebel/libero_goal_states_v1_fixed_placement.hdf5

  a. 来自 states 的量（obj_pos、obj_quat、fixture_qpos、eef_pos、eef_quat、gripper_qpos）和 actions，
     新旧数据应逐位相同：设施摆放只影响标记点，不影响这些量。
  b. site_pos 与每条示教 model_file（MuJoCo XML）里的设施位置一致。期望值由本脚本直接从 XML 文本算出：
     沿刚体链组合 pos / quat，抽屉区域再加滑动关节的位移（关节值取自 states）。不经过 LIBERO 或 MuJoCo，
     是独立于提取管线的来源。同时报告 site_pos 在不同示教之间的变化（v1 数据在同一任务内完全不变）。
  c. 原文件 obs/ee_pos 错开一步比较（obs[t] 对应 states[t+1]），末端位置偏差应在 1 毫米以内。

教训：提取管线与 LiberoGoalScene 共用同一套读取代码，"两条管线逐位相同"只能说明它们一致，
不能说明它们正确（v1 数据就是两边都用了同一个错误的设施摆放）。正确性要用独立来源验证。
"""
import argparse
import xml.etree.ElementTree as ET

import h5py
import numpy as np

from cerebel.config import ROOT, Config

RAW_DIR = ROOT / "data/LIBERO-datasets/libero_goal"
FROM_STATES = ["obj_pos", "obj_quat", "fixture_qpos", "eef_pos", "eef_quat", "gripper_qpos", "actions"]
SITES = ["wooden_cabinet_1_top_side", "wooden_cabinet_1_top_region", "wooden_cabinet_1_middle_region",
         "wooden_cabinet_1_bottom_region", "flat_stove_1_cook_region", "flat_stove_1_default_site",
         "wine_rack_1_top_region"]                              # 顺序与 extract_states.py 的 SITES 相同
JOINTS = ["wooden_cabinet_1_top_level", "wooden_cabinet_1_middle_level",
          "wooden_cabinet_1_bottom_level", "flat_stove_1_button"]   # 顺序与 fixture_qpos 相同
STATIC_SITES = [0, 4, 5, 6]                                     # 不随关节移动的标记点（柜顶、炉灶两个、酒架）


def quat_wxyz_to_mat(q):
    """MuJoCo 的 wxyz 四元数 → 旋转矩阵。"""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def vec(el, name, default):
    return np.array(el.get(name, default).split(), float)


def site_positions_from_xml(model_file, fixture_qpos):
    """只用 XML 文本计算 7 个标记点在每一帧的世界坐标 → [T, 7, 3]。

    刚体链：x_body = x_parent + R_parent · pos，R_body = R_parent · R(quat)；
    滑动关节：子树沿 R_body · axis 平移 q（ref 必须为 0）；标记点：x_site = x_body + R_body · site_pos。
    遇到不支持的写法（euler / axisangle / 链上的转动关节）直接报错，不静默算错。
    """
    root = ET.fromstring(model_file.decode() if isinstance(model_file, bytes) else model_file)
    parent = {c: p for p in root.iter() for c in p}
    T = len(fixture_qpos)
    out = np.zeros((T, len(SITES), 3))
    for i, name in enumerate(SITES):
        site = next(e for e in root.iter("site") if e.get("name") == name)
        chain, p = [], parent[site]
        while p.tag == "body":
            chain.append(p)
            p = parent[p]
        x, R, slide = np.zeros(3), np.eye(3), np.zeros((T, 3))
        for body in reversed(chain):                              # 从根到标记点所在的刚体
            assert not {"euler", "axisangle", "xyaxes", "zaxis"} & set(body.attrib), body.attrib
            x = x + R @ vec(body, "pos", "0 0 0")
            R = R @ quat_wxyz_to_mat(vec(body, "quat", "1 0 0 0"))
            for j in body.findall("joint"):
                assert j.get("type") == "slide" and float(j.get("ref", "0")) == 0, j.attrib
                q = fixture_qpos[:, JOINTS.index(j.get("name"))]
                slide = slide + q[:, None] * (R @ vec(j, "axis", "0 0 1"))[None]
        assert not {"euler", "axisangle", "xyaxes", "zaxis"} & set(site.attrib), site.attrib
        out[:, i] = x + R @ vec(site, "pos", "0 0 0") + slide
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)                     # 旧数据（对照 a、b）
    ap.add_argument("--new", default=Config().states_path)      # 新提取的数据
    args = ap.parse_args()

    worst_a, a_ok = {k: 0.0 for k in FROM_STATES}, True
    site_err_new, site_err_old, eef_err = [], [], 0.0
    first_frame = {"new": [], "old": []}                        # 每条示教第一帧的静态标记点 [n_demo, 4, 3]
    with h5py.File(args.new, "r") as new, h5py.File(args.old, "r") as old:
        assert set(new.keys()) == set(old.keys()), (set(new.keys()) ^ set(old.keys()))
        n_demos = 0
        for task in sorted(new.keys(), key=lambda k: new[k].attrs["task_id"]):
            assert set(new[task].keys()) == set(old[task].keys()), task
            with h5py.File(RAW_DIR / f"{task}_demo.hdf5", "r") as raw:
                for d in new[task]:
                    gn, go, gr = new[task][d], old[task][d], raw["data"][d]
                    for k in FROM_STATES:                        # a
                        same = np.array_equal(gn[k][()], go[k][()])
                        a_ok &= same
                        if not same:
                            worst_a[k] = max(worst_a[k], float(np.abs(gn[k][()] - go[k][()]).max()))
                    expect = site_positions_from_xml(gr.attrs["model_file"], gn["fixture_qpos"][()])  # b
                    site_err_new.append(np.linalg.norm(gn["site_pos"][()] - expect, axis=-1).max())
                    site_err_old.append(np.linalg.norm(go["site_pos"][()] - expect, axis=-1).mean())
                    first_frame["new"].append(gn["site_pos"][0, STATIC_SITES])
                    first_frame["old"].append(go["site_pos"][0, STATIC_SITES])
                    eef_err = max(eef_err, float(np.abs(gn["eef_pos"][()][1:] - gr["obs/ee_pos"][()][:-1]).max()))  # c
                    n_demos += 1

    print(f"共 {n_demos} 条示教\n")
    print("[a] 来自 states 的量与旧数据逐位相同：", "✓" if a_ok else "✗")
    if not a_ok:
        print("    最大差异：", {k: v for k, v in worst_a.items() if v})
    e_new, e_old = np.array(site_err_new) * 1000, np.array(site_err_old) * 1000
    print(f"\n[b] site_pos 与 model_file（XML 直接计算）的偏差")
    print(f"    新数据：每条示教的最大偏差，最大 {e_new.max():.4f} 毫米  {'✓' if e_new.max() < 0.01 else '✗'}")
    print(f"    旧数据：每条示教的平均偏差，均值 {e_old.mean():.1f} 毫米，最大 {e_old.max():.1f} 毫米（v1 的问题）")
    for tag in ("new", "old"):
        ff = np.array(first_frame[tag])                          # [n_demo, 4, 3]
        spread = (ff.max(0) - ff.min(0))[..., :2].max(-1) * 1000  # 各静态标记点 xy 的极差
        print(f"    {'新' if tag == 'new' else '旧'}数据：静态标记点在不同示教之间的 xy 极差（毫米）"
              + "，".join(f"{SITES[s].replace('wooden_cabinet_1_', 'cabinet_').replace('flat_stove_1_', 'stove_').replace('wine_rack_1_', 'rack_')} {v:.1f}"
                         for s, v in zip(STATIC_SITES, spread)))
    print(f"\n[c] 末端位置与原文件 obs/ee_pos（错开一步）的最大偏差 {eef_err * 1000:.3f} 毫米  "
          f"{'✓' if eef_err < 1e-3 else '✗'}")


if __name__ == "__main__":
    main()

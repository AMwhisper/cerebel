"""检查 LiberoGoalScene 是否可靠。三项检查，全部通过才能进入训练和评估。

    python scripts/check_libero_scene.py

  1. 状态一致性：把原始示教的 states 设回场景，read_state 读出的值必须和
     extract_states.py 提取的训练数据逐项相同。这保证训练和评估看到的是同一套输入。
  2. 完成谓词：每个任务的目标谓词，在示教第一帧应为假、最后一帧应为真。
  3. 任务 3 的切分点：比较我们的切分规则（上抽屉达到最终拉开量的 90%）
     和 LIBERO 自己的 open 谓词第一次成立的时刻。
     如果切分时 open 谓词还不成立，说明"打开上层抽屉"那一段被切得太早了，
     训练数据里的这条指令其实没有真正完成。
"""
import argparse

import h5py
import numpy as np

from cerebel.config import ROOT, Config
from cerebel.data.libero_goal import TOP_DRAWER, find_split
from cerebel.envs.libero.specs import COMPOSITE_TASK
from cerebel.envs.libero import OPEN_TOP_DRAWER, LiberoGoalScene

RAW_DIR = ROOT / "data/LIBERO-datasets/libero_goal"
FIELDS = ["obj_pos", "obj_quat", "site_pos", "fixture_qpos", "eef_pos", "eef_quat", "gripper_qpos"]


def demo_names(group):
    return sorted(group.keys(), key=lambda s: int(s.split("_")[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip_basic", action="store_true", help="跳过已经通过的检查 1 和 2")
    args = ap.parse_args()
    cfg = Config()
    ext = h5py.File(cfg.states_path, "r")
    tasks = sorted(ext.keys(), key=lambda k: ext[k].attrs["task_id"])
    if not args.skip_basic:
        basic_checks(ext, tasks)
    split_checks(cfg, ext, tasks)
    ext.close()


def basic_checks(ext, tasks):
    # ---------------- 检查 1：状态一致性 ----------------
    print("[1] 状态一致性（每个任务抽查前 2 条示教的全部帧）")
    worst = {k: 0.0 for k in FIELDS}
    for name in tasks:
        scene = LiberoGoalScene(int(ext[name].attrs["task_id"]))
        with h5py.File(RAW_DIR / f"{name}_demo.hdf5", "r") as raw:
            for d in demo_names(raw["data"])[:2]:
                states = raw["data"][d]["states"][()]
                scene.use_demo_fixtures(raw["data"][d].attrs["model_file"])   # 设施放回该示教录制时的位置
                for t, s in enumerate(states):
                    live = scene.set_state(s)
                    for k in FIELDS:
                        worst[k] = max(worst[k], float(np.abs(live[k] - ext[name][d][k][t]).max()))
        scene.close()
    for k in FIELDS:
        print(f"    {k:<14} 最大差异 {worst[k]:.2e}")

    # ---------------- 检查 2：完成谓词 ----------------
    print("\n[2] 目标谓词：示教第一帧应为假，最后一帧应为真（每个任务抽查 10 条）")
    for name in tasks:
        tid = int(ext[name].attrs["task_id"])
        scene = LiberoGoalScene(tid)
        preds = scene.goal_predicates
        first_true, last_true = 0, 0
        with h5py.File(RAW_DIR / f"{name}_demo.hdf5", "r") as raw:
            demos = demo_names(raw["data"])[:10]
            for d in demos:
                states = raw["data"][d]["states"][()]
                scene.use_demo_fixtures(raw["data"][d].attrs["model_file"])   # 设施放回该示教录制时的位置
                scene.set_state(states[0]); first_true += scene.check(preds)
                scene.set_state(states[-1]); last_true += scene.check(preds)
        scene.close()
        flag = "✓" if first_true == 0 and last_true == len(demos) else "✗"
        print(f"    {flag} [{tid}] 第一帧为真 {first_true}/{len(demos)}，最后一帧为真 {last_true}/{len(demos)}   {preds}")


def split_checks(cfg, ext, tasks):
    # ---------------- 检查 3：任务 3 的切分点 ----------------
    print("\n[3] 任务 3 切分点：90% 规则 vs LIBERO 的 open 谓词")
    tid = int(ext[COMPOSITE_TASK].attrs["task_id"])
    scene = LiberoGoalScene(tid)
    open_preds = OPEN_TOP_DRAWER                         # 任务 3 的 BDDL 里没有 open，需要显式给出
    rows = []
    with h5py.File(RAW_DIR / f"{COMPOSITE_TASK}_demo.hdf5", "r") as raw:
        for d in demo_names(raw["data"]):
            states = raw["data"][d]["states"][()]
            scene.use_demo_fixtures(raw["data"][d].attrs["model_file"])   # 设施放回该示教录制时的位置
            q = ext[COMPOSITE_TASK][d]["fixture_qpos"][()][:, TOP_DRAWER]
            cut = find_split(q, cfg.split_ratio)
            scene.set_state(states[cut])
            open_at_cut = scene.check(open_preds)
            first_open = None
            for t, s in enumerate(states):                  # 从头找 open 谓词第一次成立的帧
                scene.set_state(s)
                if scene.check(open_preds):
                    first_open = t
                    break
            rows.append((cut, first_open, open_at_cut, q[first_open] if first_open is not None else np.nan))
    scene.close()

    cut = np.array([r[0] for r in rows]); fo = np.array([r[1] if r[1] is not None else -1 for r in rows])
    print(f"    open 谓词在示教中从未成立的条数：{int((fo < 0).sum())}/{len(rows)}")
    ok = fo >= 0
    print(f"    切分时 open 谓词已成立：{int(sum(r[2] for r in rows))}/{len(rows)}")
    print(f"    open 首次成立的帧 − 90% 切分帧：均值 {np.mean(fo[ok] - cut[ok]):+.1f}，"
          f"范围 {np.min(fo[ok] - cut[ok]):+d} ~ {np.max(fo[ok] - cut[ok]):+d}（正数表示切早了）")
    print(f"    open 首次成立时的抽屉拉开量：{-np.nanmean([r[3] for r in rows]) * 100:.1f} 厘米（均值），"
          f"最小 {-np.nanmax([r[3] for r in rows]) * 100:.1f} 厘米")
    print(f"    90% 切分点时的抽屉拉开量：{-np.mean([ext[COMPOSITE_TASK][demo_names(ext[COMPOSITE_TASK])[i]]['fixture_qpos'][()][rows[i][0], TOP_DRAWER] for i in range(len(rows))]) * 100:.1f} 厘米（均值）")

    # ---------------- 检查 4：对照组，任务 0 的 open 谓词 ----------------
    # 任务 0 的 open 谓词来自官方 BDDL，用它确认 open 的判断方式和我们的显式写法一致
    print("\n[4] 对照：任务 0（中层抽屉）的 open 谓词首次成立时的拉开量")
    tid0 = int(ext[tasks[0]].attrs["task_id"])
    scene = LiberoGoalScene(tid0)
    preds0, amounts = scene.goal_predicates, []
    with h5py.File(RAW_DIR / f"{tasks[0]}_demo.hdf5", "r") as raw:
        for d in demo_names(raw["data"])[:10]:
            states = raw["data"][d]["states"][()]
            scene.use_demo_fixtures(raw["data"][d].attrs["model_file"])   # 设施放回该示教录制时的位置
            q_mid = ext[tasks[0]][d]["fixture_qpos"][()][:, 1]
            for t, s in enumerate(states):
                scene.set_state(s)
                if scene.check(preds0):
                    amounts.append(-q_mid[t] * 100)
                    break
    scene.close()
    print(f"    {preds0}：首次成立时中层抽屉拉开 {np.mean(amounts):.1f} 厘米（均值），"
          f"范围 {np.min(amounts):.1f} ~ {np.max(amounts):.1f} 厘米")


if __name__ == "__main__":
    main()
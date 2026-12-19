"""回放一条示教并录成视频，画面上叠加：当前原子指令、帧号、上层抽屉拉开量、完成谓词是否成立。

    python scripts/render_demo.py --task 3 --demo 0
    python scripts/render_demo.py --task 3 --demo 0 --wrist      # 同时显示腕部相机

只设置状态、不推进物理，所以画面就是示教当时的真实情况。
任务 3 会在切分点那一帧加红框，并显示切分前后对应的两条原子指令。
切分点优先读取 compute_split_points.py 写入的 split_frame（open 谓词首次成立的帧），
没有时才退回 90% 规则；画面上会标明用的是哪一种。
"""
import argparse

import h5py

from cerebel.config import ROOT, Config
from cerebel.data.libero_goal import TOP_DRAWER, find_split
from cerebel.envs.libero.specs import COMPOSITE_TASK, SPLIT_INSTRUCTIONS
from cerebel.envs.libero import OPEN_TOP_DRAWER, LiberoGoalScene
from cerebel.envs.render import VideoRecorder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=3)
    ap.add_argument("--demo", type=int, default=0)
    ap.add_argument("--wrist", action="store_true", help="同时显示腕部相机")
    ap.add_argument("--size", type=int, default=256)
    args = ap.parse_args()

    cfg = Config()
    scene = LiberoGoalScene(args.task)
    name, d = scene.task.name, f"demo_{args.demo}"
    with h5py.File(ROOT / f"data/LIBERO-datasets/libero_goal/{name}_demo.hdf5", "r") as raw:
        states = raw["data"][d]["states"][()]
        scene.use_demo_fixtures(raw["data"][d].attrs["model_file"])   # 设施放回该示教录制时的位置
    with h5py.File(cfg.states_path, "r") as ext:
        drawer = ext[name][d]["fixture_qpos"][()][:, TOP_DRAWER]
        split_frame = ext[name][d].attrs.get("split_frame")              # open 谓词算出的切分点，可能不存在

    composite = name == COMPOSITE_TASK
    cut, cut_src = None, ""
    if composite:
        if split_frame is not None:                                      # 与 data/libero_goal.py 的优先顺序一致
            cut, cut_src = int(split_frame), "open"
        else:
            cut, cut_src = find_split(drawer, cfg.split_ratio), "90%"
    goal = scene.goal_predicates
    open_preds = OPEN_TOP_DRAWER if composite else None

    cams = ("agentview", "robot0_eye_in_hand") if args.wrist else ("agentview",)
    rec = VideoRecorder(scene, cameras=cams, size=args.size)
    for t, s in enumerate(states):
        scene.set_state(s)
        if composite:
            instr = SPLIT_INSTRUCTIONS[0] if t < cut else SPLIT_INSTRUCTIONS[1]
            lines = [instr, f"frame {t}/{len(states) - 1}   cut @ {cut} ({cut_src})",
                     f"top drawer {-drawer[t] * 100:.1f} cm",
                     f"open: {scene.check(open_preds)}   full goal: {scene.check(goal)}"]
        else:
            lines = [scene.task.language, f"frame {t}/{len(states) - 1}", f"goal: {scene.check(goal)}"]
        rec.capture(lines, highlight=(t == cut))
    path = rec.save(ROOT / f"outputs/videos/demo_{name}_{d}.mp4")
    scene.close()
    print(f"已保存到 {path}")


if __name__ == "__main__":
    main()
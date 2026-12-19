"""用 LIBERO 的 open 谓词计算复合任务 3 的切分点，写回提取好的数据文件。

    python scripts/compute_split_points.py

切分点 = 上层抽屉的 open 谓词第一次成立的那一帧。
这样训练数据里"打开上层抽屉"这一段结束的位置，与运行时完成判断放行的时刻是同一个定义。
（原来的"最终拉开量的 90%"规则只是碰巧接近 LIBERO 的 14 厘米门槛，仍有 7/50 条切早了 1~3 帧。）

结果写在 libero_goal_states.hdf5 里每条示教的属性 split_frame 上，
data/libero_goal.py 读取数据时优先使用它。
"""
import h5py
import numpy as np

from cerebel.config import ROOT, Config
from cerebel.data.libero_goal import TOP_DRAWER, find_split
from cerebel.envs.libero.specs import COMPOSITE_TASK
from cerebel.envs.libero import OPEN_TOP_DRAWER, LiberoGoalScene, task_id_by_name

RAW = ROOT / f"data/LIBERO-datasets/libero_goal/{COMPOSITE_TASK}_demo.hdf5"


def main():
    cfg = Config()
    scene = LiberoGoalScene(task_id_by_name(COMPOSITE_TASK))
    shifts, amounts = [], []
    with h5py.File(RAW, "r") as raw, h5py.File(cfg.states_path, "a") as ext:
        g = ext[COMPOSITE_TASK]
        for d in sorted(g.keys(), key=lambda s: int(s.split("_")[1])):
            states = raw["data"][d]["states"][()]
            scene.use_demo_fixtures(raw["data"][d].attrs["model_file"])   # 设施放回该示教录制时的位置
            q = g[d]["fixture_qpos"][()][:, TOP_DRAWER]
            first_open = None
            for t, s in enumerate(states):                       # 逐帧找 open 谓词第一次成立的时刻
                scene.set_state(s)
                if scene.check(OPEN_TOP_DRAWER):
                    first_open = t
                    break
            if first_open is None:                               # 抽屉始终没打开：不写切分点，读取数据时会被跳过
                print(f"  {d}：open 谓词从未成立，不写入切分点")
                if "split_frame" in g[d].attrs:
                    del g[d].attrs["split_frame"]
                continue
            g[d].attrs["split_frame"] = first_open
            shifts.append(first_open - find_split(q, cfg.split_ratio))
            amounts.append(-q[first_open] * 100)
    scene.close()

    shifts = np.array(shifts)
    print(f"已写入 {len(shifts)} 条示教的切分点")
    print(f"  与原 90% 规则相比：相同 {(shifts == 0).sum()} 条，推后 {(shifts > 0).sum()} 条，"
          f"提前 {(shifts < 0).sum()} 条（范围 {shifts.min():+d} ~ {shifts.max():+d} 帧）")
    print(f"  切分时上层抽屉拉开量：{np.mean(amounts):.1f} 厘米（均值），最小 {np.min(amounts):.1f} 厘米")


if __name__ == "__main__":
    main()

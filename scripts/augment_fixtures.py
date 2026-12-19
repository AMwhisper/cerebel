"""反事实数据增强（A′）：只改示教里"没动过"的设施关节，逐帧设状态重新读观测，检查接触与目标谓词。

    python -u scripts/augment_fixtures.py                    # → data/cerebel/libero_goal_states_aug.hdf5 + _stats.json
    python -u scripts/augment_fixtures.py --tasks turn_on_the_stove --out /tmp/x.hdf5   # 只处理部分任务（试跑）

为什么：训练数据里除了"把碗放进上层抽屉"，所有片段开头的设施关节都是 0，且非目标关节在片段内几乎不动；
策略因此依赖这些与任务无关的状态（C2 的旋钮、C1 的中层抽屉，见 CLAUDE.md"没动过的关节换成训练值"）。

做法（不开环重放动作——CLAUDE.md 已验证开环重放会累积误差）：
  1. 对每个训练片段，找出片段内变化范围小于 5 毫米（滑动关节）/ 0.05 弧度（转动关节）的设施关节（"没动过"）。
     关节类型从 MuJoCo 模型读。数据集里所有帧的取值范围也小于这个阈值的关节（下层抽屉）没有可抽的值，不增强。
  2. 每个没动过的关节抽 --trials 个新值，在数据集里该关节出现过的范围 [min, max] 内均匀抽取，整个片段用同一个值
     （每个变体只改一个关节）。
  3. 先恢复该示教录制时的设施摆放，再逐帧：设原状态 → 记录与"被改关节带动的刚体"接触的机器人 / 物体；
     改关节（qpos = 新值，qvel = 0）→ forward → 再记录接触，读 7 个标记点位置与 4 个设施关节。
  4. 拒绝条件（按优先级给出主原因，另外记录全部命中的条件）：
       原有支撑接触  原始帧里任何物体或机器人接触被改关节带动的刚体（改了它，物体会悬空或穿透）
       新增接触      改后出现原始帧里没有的接触（机器人或物体与被移动的刚体相撞）
       目标谓词      改后片段第一帧的目标谓词为真，或片段结束时为假（结束 = 片段后一帧；整条示教的片段为最后一帧）
  5. 被改关节只带动设施自己的刚体，又排除了任何与它接触的机器人与物体，所以物体、末端、夹爪的状态与原片段相同；
     变体只存会变的 site_pos、fixture_qpos，其余字段和动作取原片段（tests/test_augment_fixtures.py 用完整重读核对）。
只处理训练集片段（与 train_libero.py 相同的划分），验证集不生成变体。

输出 hdf5：/{任务}/{示教}/s{片段起点}/v{k}/{site_pos, fixture_qpos}；片段组的属性有指令、起点、长度、结束帧、没动过的关节，
变体的属性有关节名、下标、新值、片段内原值均值。文件属性记录全部参数与划分。统计存到同名的 _stats.json。
"""
import argparse
import json
import os
import time
from collections import defaultdict

import h5py
import numpy as np

from cerebel.config import ROOT, Config
from cerebel.data.libero_goal import load_segments, split_by_demo
from cerebel.envs.libero import JOINTS, OBJECTS, SITES, LiberoGoalScene, instruction_specs, task_id_by_name

RAW_DIR = ROOT / "data/LIBERO-datasets/libero_goal"
OUT = ROOT / "data/cerebel/libero_goal_states_aug.hdf5"
UNMOVED_TOL = {"slide": 0.005, "hinge": 0.05}                       # 片段内变化小于它算"没动过"（米 / 弧度）
REASONS = ("support_contact", "new_contact", "goal_predicate")      # 主原因的优先级从高到低
REASON_ZH = {"support_contact": "原有支撑接触", "new_contact": "新增接触", "goal_predicate": "目标谓词"}


class FixtureAugmenter:
    """一个场景上的增强工具：给定示教 states、片段区间、关节和新值，逐帧检查并读出改后的标记点与设施关节。"""

    def __init__(self, scene):
        self.scene = scene
        m, ph = self.model, scene.physics                          # LIBERO / MuJoCo 专用的入口
        chains = [self._chain(b) for b in range(m.nbody)]
        subtree = lambda b0: {b for b in range(m.nbody) if b0 in chains[b]}
        self.partner = {}                                           # 刚体 → "robot" / 物体名（接触检查的对象）
        for b in subtree(m.body_name2id(ph.robot_root_body())):
            self.partner[b] = "robot"
        for o in OBJECTS:
            for b in subtree(m.body_name2id(ph.object_root_body(o))):
                self.partner[b] = o
        self.joint = {}
        for j in JOINTS:
            jid = m.joint_name2id(j)
            self.joint[j] = {"qpos": 1 + int(m.jnt_qposadr[jid]),             # 展平状态 = [time, qpos, qvel]
                             "qvel": 1 + m.nq + int(m.jnt_dofadr[jid]),
                             "kind": {2: "slide", 3: "hinge"}[int(m.jnt_type[jid])],
                             "bodies": subtree(int(m.jnt_bodyid[jid]))}       # 这个关节带动的刚体（子树）

    @property
    def sim(self):                                                  # 每次重新取：scene.reset 会重建仿真
        return self.scene.physics.sim

    @property
    def model(self):
        return self.sim.model

    def _chain(self, b):
        out = [b]
        while b != 0:
            b = int(self.model.body_parentid[b])
            out.append(b)
        return out

    def _set(self, flat):
        self.sim.set_state_from_flattened(flat)
        self.sim.forward()

    def touching(self, joint):
        """当前状态下与 joint 带动的刚体接触的机器人 / 物体（标签集合）。所有 geom 的 margin 为 0，接触表里的都是真接触。"""
        d, m, bodies = self.sim.data, self.model, self.joint[joint]["bodies"]
        out = set()
        for c in d.contact[:d.ncon]:
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            for a, b in ((b1, b2), (b2, b1)):
                if a in bodies and b in self.partner:
                    out.add(self.partner[b])
        return out

    def read(self):
        """当前状态的 7 个标记点位置与 4 个设施关节（与 envs/libero/scene.py 的 read_state 同一套读法）。"""
        d = self.sim.data
        return (np.stack([d.get_site_xpos(s).copy() for s in SITES]),
                np.array([float(d.get_joint_qpos(j)) for j in JOINTS]))

    def modified(self, flat, joint, value):
        """展平状态里把 joint 改成 value（None = 不改）。返回新数组。"""
        flat = np.array(flat, copy=True)
        if value is not None:
            flat[self.joint[joint]["qpos"]] = value
            flat[self.joint[joint]["qvel"]] = 0.0
        return flat

    def check(self, states, start, n, end, joint, values, goal):
        """片段 states[start:start+n]（目标在 states[end] 判断）里把 joint 分别改成 values 中的每个值。

        返回列表，每项 {"value", "ok", "flags", "partners", "site_pos" [n,7,3], "fixture_qpos" [n,4]}。
        原始帧的接触与 value 无关，只算一次。
        """
        frames = list(range(start, start + n)) + ([end] if end >= start + n else [])
        support = {t: self.touching_at(states[t], joint) for t in frames}
        out = []
        for v in values:
            flags = dict.fromkeys(REASONS, False)
            partners = set()
            site_pos, fix = [], []
            g_start = g_end = None
            for t in frames:
                if support[t]:
                    flags["support_contact"] = True
                    partners |= support[t]
                self._set(self.modified(states[t], joint, v))
                new = self.touching(joint) - support[t]
                if new:
                    flags["new_contact"] = True
                    partners |= new
                if t == start:
                    g_start = self.scene.check(goal)
                if t == end:
                    g_end = self.scene.check(goal)
                if t < start + n:
                    sp, fq = self.read()
                    site_pos.append(sp)
                    fix.append(fq)
            flags["goal_predicate"] = bool(g_start) or not g_end
            out.append({"value": v, "ok": not any(flags.values()), "flags": flags, "partners": sorted(partners),
                        "site_pos": np.stack(site_pos), "fixture_qpos": np.stack(fix)})
        return out

    def touching_at(self, flat, joint):
        self._set(flat)
        return self.touching(joint)

    def goal_ok(self, states, start, end, goal):
        """原片段本身：第一帧目标谓词为假、结束帧为真。"""
        self._set(states[start])
        g0 = self.scene.check(goal)
        self._set(states[end])
        return not g0 and self.scene.check(goal)


def segment_end(start, n, T):
    """判断目标用的帧：片段后一帧（任务 3 第一段 = split_frame）；片段到示教结尾时用最后一帧。"""
    return start + n if start + n < T else T - 1


def primary_reason(flags):
    return next((r for r in REASONS if flags[r]), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=2)                # 每个（片段, 没动过的关节）抽几个新值
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_val_demos", type=int, default=2)           # 与 train_libero.py 相同的划分
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--tasks", default=None)                        # 只处理这些任务（逗号分隔的任务名），试跑用
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    if os.path.exists(args.out):                                    # 不覆盖已有结果
        raise SystemExit(f"{args.out} 已存在，请换一个 --out 或先手动移走")
    stats_path = os.path.splitext(args.out)[0] + "_stats.json"

    cfg = Config()
    segments, instructions, _ = load_segments(cfg)
    train, _ = split_by_demo(segments, args.n_val_demos, args.split_seed)
    if args.tasks:
        keep = set(args.tasks.split(","))
        train = [s for s in train if s["task"] in keep]
    goal_of = {s["text"]: s["goal"] for s in instruction_specs()}
    with h5py.File(cfg.states_path, "r") as f:                      # 每个关节在整个数据集里出现过的取值范围
        allq = np.concatenate([f[t][d]["fixture_qpos"][()] for t in f for d in f[t]])
    lo, hi = allq.min(0), allq.max(0)
    rng = np.random.default_rng(args.seed)
    print(f"{len(train)} 个训练片段；每个（片段, 没动过的关节）抽 {args.trials} 个值；关节取值范围 "
          + "，".join(f"{j} [{a:.4g}, {b:.4g}]" for j, a, b in zip(JOINTS, lo, hi)), flush=True)

    stats = defaultdict(lambda: {"segments": 0, "untouched": 0, "trials": 0, "accepted": 0,
                                 "primary": dict.fromkeys(REASONS, 0), "flags": dict.fromkeys(REASONS, 0),
                                 "partners": defaultdict(int)})
    skipped, n_variants, t0 = [], [], time.time()
    by_task = defaultdict(list)
    for s in train:
        by_task[s["task"]].append(s)
    with h5py.File(args.out, "w") as out, h5py.File(cfg.states_path, "r") as ext:
        out.attrs.update(source=cfg.states_path, trials=args.trials, seed=args.seed, n_val_demos=args.n_val_demos,
                         split_seed=args.split_seed, unmoved_tol=json.dumps(UNMOVED_TOL), joints=json.dumps(JOINTS),
                         value_lo=lo, value_hi=hi, created=time.strftime("%Y-%m-%d %H:%M:%S"))
        for task, segs in by_task.items():
            scene = LiberoGoalScene(task_id_by_name(task))
            aug = FixtureAugmenter(scene)
            usable = [j for j in JOINTS if hi[JOINTS.index(j)] - lo[JOINTS.index(j)] >= UNMOVED_TOL[aug.joint[j]["kind"]]]
            with h5py.File(RAW_DIR / f"{task}_demo.hdf5", "r") as raw:
                for s in sorted(segs, key=lambda s: (int(s["demo"].split("_")[1]), s["start"])):
                    d = raw["data"][s["demo"]]
                    scene.use_demo_fixtures(d.attrs["model_file"])  # 设施放回录制时的位置
                    states = d["states"][()]
                    text, start, n = instructions[s["instr"]], s["start"], len(s["action"])
                    end = segment_end(start, n, len(states))
                    q = ext[task][s["demo"]]["fixture_qpos"][start:start + n]
                    untouched = [j for j in JOINTS
                                 if np.ptp(q[:, JOINTS.index(j)]) < UNMOVED_TOL[aug.joint[j]["kind"]]]
                    st = stats[text]
                    st["segments"] += 1
                    if not aug.goal_ok(states, start, end, goal_of[text]):   # 原片段本身不满足目标谓词：跳过
                        skipped.append(f"{task}/{s['demo']}@{start}")
                        continue
                    g = out.require_group(f"{task}/{s['demo']}").create_group(f"s{start}")
                    g.attrs.update(instruction=text, start=start, length=n, end=end, untouched=json.dumps(untouched))
                    k = 0
                    for j in untouched:
                        sj = stats[(text, j)]
                        sj["untouched"] += 1
                        if j not in usable:
                            continue
                        ji = JOINTS.index(j)
                        values = rng.uniform(lo[ji], hi[ji], args.trials)
                        for r in aug.check(states, start, n, end, j, values, goal_of[text]):
                            sj["trials"] += 1
                            for reason, hit in r["flags"].items():
                                sj["flags"][reason] += hit
                            if r["ok"]:
                                sj["accepted"] += 1
                                v = g.create_group(f"v{k}")
                                v.create_dataset("site_pos", data=r["site_pos"])
                                v.create_dataset("fixture_qpos", data=r["fixture_qpos"])
                                v.attrs.update(joint=j, joint_index=ji, value=float(r["value"]),
                                               original_mean=float(q[:, ji].mean()))
                                k += 1
                            else:
                                sj["primary"][primary_reason(r["flags"])] += 1
                                for p in r["partners"]:
                                    sj["partners"][p] += 1
                    g.attrs["n_variants"] = k
                    n_variants.append(k)
            scene.close()
            print(f"  {task}：{len(segs)} 个片段，累计 {time.time() - t0:.0f}s", flush=True)

    # ---------------- 汇总 ----------------
    print(f"\n原片段本身不满足目标谓词、跳过：{len(skipped)} {skipped[:5]}")
    nv = np.array(n_variants)
    print(f"每个片段的变体数：平均 {nv.mean():.2f}，分布 {np.bincount(nv).tolist()}（下标 = 变体数）；共 {nv.sum()} 个变体")
    print("\n接收率（每条指令 × 每个关节：接收 / 尝试；括号里是被拒绝的主原因：支撑 / 新增接触 / 谓词）")
    table = {}
    for text in instructions:
        if text not in stats:
            continue
        cells = []
        for j in JOINTS:
            sj = stats.get((text, j))
            if sj is None or sj["untouched"] == 0:
                cells.append(f"{'动过':>22s}")
                continue
            if sj["trials"] == 0:
                cells.append(f"{'不增强（数据里没动过）':>18s}")
                continue
            pr = sj["primary"]
            cells.append(f"{sj['accepted']:4d}/{sj['trials']:<4d}({pr['support_contact']}/{pr['new_contact']}/{pr['goal_predicate']})")
            table[f"{text} | {j}"] = {k_: (dict(v_) if isinstance(v_, defaultdict) else v_) for k_, v_ in sj.items()}
        print(f"  {text[:40]:40s} " + "  ".join(cells))
    print("  列：" + "、".join(JOINTS))
    tot = {r: sum(v["primary"][r] for v in table.values()) for r in REASONS}
    flg = {r: sum(v["flags"][r] for v in table.values()) for r in REASONS}
    trials = sum(v["trials"] for v in table.values())
    acc = sum(v["accepted"] for v in table.values())
    partners = defaultdict(int)
    for v in table.values():
        for p, c in v["partners"].items():
            partners[p] += c
    print(f"\n总计：接收 {acc}/{trials} = {acc / max(trials, 1):.1%}；拒绝的主原因 "
          + "，".join(f"{REASON_ZH[r]} {tot[r]}" for r in REASONS)
          + "；命中次数（不互斥）" + "，".join(f"{REASON_ZH[r]} {flg[r]}" for r in REASONS)
          + f"；接触对象 {dict(partners)}；耗时 {time.time() - t0:.0f}s")
    with open(stats_path, "w") as fp:
        json.dump({"args": vars(args), "value_range": {j: [float(a), float(b)] for j, a, b in zip(JOINTS, lo, hi)},
                   "skipped": skipped, "variants_per_segment": np.bincount(nv).tolist(), "total_variants": int(nv.sum()),
                   "accepted": acc, "trials": trials, "primary": tot, "flags": flg, "partners": dict(partners),
                   "per_instruction_joint": table}, fp, ensure_ascii=False, indent=1)
    print(f"已保存 {args.out} 和 {stats_path}")


if __name__ == "__main__":
    main()

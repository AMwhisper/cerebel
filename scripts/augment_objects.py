"""物体状态增强：只改片段里"没被移动过"的一个物体的位姿，逐帧设状态检查接触与目标谓词（与 A′ 同一套做法）。

    python -u scripts/augment_objects.py                     # → data/cerebel/libero_goal_states_objaug.hdf5 + _stats.json
    python -u scripts/augment_objects.py --tasks open_the_middle_drawer_of_the_cabinet --out /tmp/x.hdf5   # 只处理部分任务（试跑）
    python -u scripts/augment_objects.py --coverage data/cerebel/libero_goal_states_objaug.hdf5            # 只读：覆盖统计

为什么：C3（酒瓶放到酒架 → 打开中层抽屉）里，"打开中层抽屉"的训练数据中酒瓶从没在酒架上，策略遇到这个状态就变差
（CLAUDE.md"C3 第二步"）。A′ 只增强设施关节，这里对物体做同样的反事实增强。

做法（不开环重放动作——CLAUDE.md 已验证开环重放会累积误差）：
  1. 非目标物体：与 run_chain.py --reset_unmoved_objects 同一条数据规则（直接导入 unmoved_objects）——该原子指令的每个
     训练片段里，物体相对片段第一帧的最大位移都 < 1 厘米。按原子指令划分（任务 3 的两段分开）。
  2. 每个（训练片段, 非目标物体）生成 --per_object 个变体，每个变体以概率 --s2_frac 用 S2，否则用 S1；
     同一种采样最多试 --max_attempts 次，直到被接受。
       S1 投放：投放区 = 训练数据里物体出现过的 xy 范围（全部训练片段、全部物体、全部帧的并集，与 set 模态共享归一化
          统计量的口径一致）。xy 以 --fixture_bias 的概率取某个设施根刚体附近（高斯，σ = --fixture_sigma，落到投放区外就重抽，
          即截断高斯），否则在投放区里均匀取；朝向 = 原朝向先随机偏航、再绕随机水平轴倾斜（≤ --tilt_max_deg）；
          从高处向下打射线找到表面，物体放在表面上方（包围半径 + 1 厘米）。
       S2 其他技能终态：物体 o 在其他指令的训练片段最后一帧的位姿（只取 o 在该片段里移动过 ≥ 1 厘米的）。位姿表示在它当时
          接触的支撑设施的根刚体坐标系下（只接触桌面时用世界系；只接触别的自由物体、或悬空 / 被夹着时不用），换算到目标示教
          场景里同一设施的位置；再加抖动：位置各坐标 N(0, --s2_pos_sigma)，绕随机水平轴倾斜 N(0, --s2_tilt_sigma_deg)，
          再抬高 --s2_lift 避免一开始就穿透。
     然后物理放稳：在片段第一帧的状态上（先恢复该示教的设施摆放），只让这个物体动，其他自由度每步复原、速度清零，
     直到连续 50 步速度很小（至少 100 步，最多 --settle_max 步）。放稳后必须有支撑，且不接触机械臂或其他自由物体，
     没掉下桌面。支撑集 = 放稳后与它接触的刚体。
  3. 逐帧检查：片段每一帧取原状态，只把这个物体换成放稳后的位姿（速度 0），forward 一次。拒绝条件（主原因按此优先级）：
       机械臂接触    任何一帧接触机械臂（含夹爪）
       物体接触      任何一帧接触别的自由物体
       设施部件接触  任何一帧接触支撑集以外的刚体（如拉开的抽屉撞上它）
       支撑件移动    支撑集里的刚体在片段中位移 ≥ 1 毫米（如搁在抽屉上、抽屉被拉开）
       目标谓词      片段第一帧目标为真，或结束帧为假（与 A′ 相同：结束 = 片段后一帧；整条示教的片段为最后一帧）
  4. 物体位姿在整个片段里不变；没有任何东西与它有片段外的相互作用，所以其他原始量和动作都取原片段。
     变体存这一段每帧重新读出的 obj_pos、obj_quat（与 envs/libero/scene.py 的 read_state 同一套读法：根刚体 body_xpos、body_xquat→xyzw）。
只处理训练集片段（与 train_libero.py 相同的划分）。

输出 hdf5（与 augment_fixtures.py 同一种布局，load_variants 可以直接读）：/{任务}/{示教}/s{片段起点}/v{k}/{obj_pos, obj_quat}；
片段组属性：指令、起点、长度、结束帧、非目标物体；变体属性：物体、采样方式、支撑、来源（S2）、放稳后的位姿、高度、倾斜角。
统计存到同名的 _stats.json。
"""
import argparse
import json
import os
import time
from collections import Counter, defaultdict

import h5py
import numpy as np

from cerebel.config import ROOT, Config
from cerebel.data.libero_goal import load_segments, split_by_demo
from cerebel.demogen.objaug import (RAW_DIR, ZH, ObjectAugmenter, collect_sources, primary, segment_end,   # 核心在包里（G2 的物体增强 B 共用）；
                                    tilt_deg, wxyz_to_xyzw, xyzw_to_wxyz)   # noqa: F401  tests/test_augment_objects.py 仍从本脚本导入 RAW_DIR、两个四元数换算等
from cerebel.envs.libero import OBJECTS, LiberoGoalScene, instruction_specs, task_id_by_name
from cerebel.evaluation.diagnostics import unmoved_objects   # 非目标物体的数据规则（与 run_chain 的诊断相同）

OUT = ROOT / "data/cerebel/libero_goal_states_objaug.hdf5"
ON_RACK_Z = 1.10                                                    # 覆盖统计：酒瓶高于它且支撑是酒架 = 在酒架上（米）


def coverage(path, instructions_target="open the middle drawer of the cabinet"):
    """已生成文件的覆盖统计：按采样方式 × 物体的支撑分布；"打开中层抽屉"片段里酒瓶变体在酒架上的比例与倾斜分布。"""
    rows = []
    with h5py.File(path, "r") as f:
        for task in f:
            for demo in f[task]:
                for sname, g in f[task][demo].items():
                    for v in g.values():
                        a = dict(v.attrs)
                        rows.append(dict(instruction=g.attrs["instruction"], object=a["object"], sampler=a["sampler"],
                                         support=json.loads(a["support"]), z=float(a["height"]), tilt=float(a["tilt_deg"])))
    print(f"\n== 覆盖统计（{path}，共 {len(rows)} 个变体）")
    sup = defaultdict(Counter)
    for r in rows:
        fx = sorted({s.split(":")[0] for s in r["support"]})
        sup[(r["sampler"], r["object"])]["+".join(fx)] += 1
    for k in sorted(sup):
        print(f"  {k[0]} {k[1]:20s} 支撑：{dict(sup[k].most_common())}")
    bins = [0, 30, 50, 58, 62, 70, 90, 180]
    for smp in ("S1", "S2", "全部"):
        b = [r for r in rows if r["instruction"] == instructions_target and r["object"] == "wine_bottle_1"
             and (smp == "全部" or r["sampler"] == smp)]
        rack = [r for r in b if r["z"] > ON_RACK_Z and any(s.startswith("wine_rack_1") for s in r["support"])]
        hist = np.histogram([r["tilt"] for r in rack], bins=bins)[0].tolist()
        print(f"  打开中层抽屉 × 酒瓶 × {smp}：{len(b)} 个变体，在酒架上（支撑含酒架且高度 > {ON_RACK_Z} 米）{len(rack)} 个"
              f"（{len(rack) / max(len(b), 1):.0%}）；其倾斜角分布 {dict(zip([f'{a}~{c}°' for a, c in zip(bins[:-1], bins[1:])], hist))}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_object", type=int, default=2)            # 每个（片段, 非目标物体）几个变体
    ap.add_argument("--s2_frac", type=float, default=0.5)           # 用 S2 的概率
    ap.add_argument("--max_attempts", type=int, default=10)         # 每个变体同一种采样最多试几次
    ap.add_argument("--tilt_max_deg", type=float, default=90.0)     # S1：最大初始倾斜
    ap.add_argument("--fixture_bias", type=float, default=0.5)      # S1：取设施附近的概率
    ap.add_argument("--fixture_sigma", type=float, default=0.05)    # S1：设施附近的高斯 σ（米）
    ap.add_argument("--s2_pos_sigma", type=float, default=0.01)     # S2：位置抖动 σ（米）
    ap.add_argument("--s2_tilt_sigma_deg", type=float, default=10.0)   # S2：倾斜抖动 σ（度）
    ap.add_argument("--s2_lift", type=float, default=0.01)          # S2：抬高（米）
    ap.add_argument("--settle_max", type=int, default=3000)         # 放稳的最大物理步数
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_val_demos", type=int, default=2)           # 与 train_libero.py 相同的划分
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--tasks", default=None)                        # 只处理这些任务（逗号分隔），试跑用；S2 的来源仍用全部任务
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--coverage", default=None)                     # 只读：已生成文件的覆盖统计
    args = ap.parse_args()
    if args.coverage:
        coverage(args.coverage)
        return
    if os.path.exists(args.out):                                    # 不覆盖已有结果
        raise SystemExit(f"{args.out} 已存在，请换一个 --out 或先手动移走")
    stats_path = os.path.splitext(args.out)[0] + "_stats.json"

    cfg = Config()
    segments, instructions, _ = load_segments(cfg)
    train, _ = split_by_demo(segments, args.n_val_demos, args.split_seed)
    goal_of = {s["text"]: s["goal"] for s in instruction_specs()}
    unmoved = unmoved_objects(cfg, args.n_val_demos, args.split_seed)
    allpos = np.concatenate([s["obs"][:, :36].reshape(-1, len(OBJECTS), 9)[:, :, :3].reshape(-1, 3) for s in train])   # 72 维布局
    args.drop_lo, args.drop_hi = allpos[:, :2].min(0).tolist(), allpos[:, :2].max(0).tolist()
    print(f"S1 投放区（训练数据里物体出现过的 xy 范围）：x {args.drop_lo[0]:.3f}~{args.drop_hi[0]:.3f}，"
          f"y {args.drop_lo[1]:.3f}~{args.drop_hi[1]:.3f} 米", flush=True)
    t0 = time.time()
    sources, src_skipped = collect_sources(train, instructions, args)
    print("非目标物体（每条指令）：" + "；".join(f"{t[:28]}…{[v['object'] for v in unmoved[t].values()]}" for t in instructions))
    print("S2 来源（物体：可用终态数；按支撑）：" + "；".join(
        f"{o} {len(v)} {dict(Counter(s['fixture'] or s['support'] for s in v))}" for o, v in sources.items())
          + f"；跳过 {dict(src_skipped)}；{time.time() - t0:.0f}s", flush=True)
    work = [s for s in train if not args.tasks or s["task"] in set(args.tasks.split(","))]
    by_task = defaultdict(list)
    for s in work:
        by_task[s["task"]].append(s)
    tasks_all = sorted({s["task"] for s in segments})

    stats = defaultdict(lambda: {"slots": 0, "filled": 0, "attempts": 0, "accepted": 0, "reasons": Counter(),
                                 "flags": Counter(), "partners": Counter(), "support": Counter()})
    skipped, n_variants = [], []
    with h5py.File(args.out, "w") as out:
        out.attrs.update(source=cfg.states_path, n_val_demos=args.n_val_demos, split_seed=args.split_seed,
                         args=json.dumps(vars(args)), objects=json.dumps(OBJECTS), created=time.strftime("%Y-%m-%d %H:%M:%S"))
        for task, segs in by_task.items():
            aug = ObjectAugmenter(LiberoGoalScene(task_id_by_name(task)))
            with h5py.File(RAW_DIR / f"{task}_demo.hdf5", "r") as raw:
                for s in sorted(segs, key=lambda s: (int(s["demo"].split("_")[1]), s["start"])):
                    d = raw["data"][s["demo"]]
                    aug.scene.use_demo_fixtures(d.attrs["model_file"])
                    states = d["states"][()]
                    text, start, n = instructions[s["instr"]], s["start"], len(s["action"])
                    end = segment_end(start, n, len(states))
                    if not aug.goal_ok(states, start, end, goal_of[text]):   # 原片段本身不满足目标谓词：跳过
                        skipped.append(f"{task}/{s['demo']}@{start}")
                        continue
                    targets = [v["object"] for v in unmoved[text].values()]
                    g = out.require_group(f"{task}/{s['demo']}").create_group(f"s{start}")
                    g.attrs.update(instruction=text, start=start, length=n, end=end, non_target=json.dumps(targets))
                    k = 0
                    for o in targets:
                        cand = [x for x in sources.get(o, []) if x["instruction"] != text]   # 其他指令的终态
                        for slot in range(args.per_object):
                            rng = np.random.default_rng([args.seed, tasks_all.index(task), int(s["demo"].split("_")[1]),
                                                         start, OBJECTS.index(o), slot])
                            smp = "S2" if rng.random() < args.s2_frac else "S1"
                            st = stats[(text, o, smp)]
                            st["slots"] += 1
                            for _ in range(args.max_attempts):
                                st["attempts"] += 1
                                src = None
                                if smp == "S2":
                                    if not cand:
                                        st["reasons"]["no_source"] += 1
                                        break
                                    src = cand[rng.integers(len(cand))]
                                    pose, why = aug.sample_s2(rng, src, args)
                                else:
                                    pose, why = aug.sample_s1(rng, states[start], o, args)
                                if pose is None:
                                    st["reasons"][why] += 1
                                    continue
                                settled, why, _ = aug.settle(states[start], o, pose, args.settle_max)
                                if settled is None:
                                    st["reasons"][why] += 1
                                    continue
                                r = aug.check(states, start, n, end, o, settled, goal_of[text])
                                for reason, hit in r["flags"].items():
                                    st["flags"][reason] += hit
                                if not r["ok"]:
                                    st["reasons"][primary(r["flags"])] += 1
                                    for p in r["partners"]:
                                        st["partners"][p] += 1
                                    continue
                                oi = OBJECTS.index(o)
                                v = g.create_group(f"v{k}")
                                v.create_dataset("obj_pos", data=r["obj_pos"])
                                v.create_dataset("obj_quat", data=r["obj_quat"])
                                v.attrs.update(object=o, object_index=oi, sampler=smp, support=json.dumps(r["support"]),
                                               source=src["source"] if src else "", settled_pose=settled,
                                               height=float(r["obj_pos"][0, oi, 2]), tilt_deg=tilt_deg(r["obj_quat"][0, oi]))
                                k += 1
                                st["accepted"] += 1
                                st["filled"] += 1
                                st["support"]["+".join(sorted({x.split(":")[0] for x in r["support"]}))] += 1
                                break
                    g.attrs["n_variants"] = k
                    n_variants.append(k)
            aug.scene.close()
            print(f"  {task}：{len(segs)} 个片段，累计 {time.time() - t0:.0f}s", flush=True)

    # ---------------- 汇总 ----------------
    nv = np.array(n_variants)
    print(f"\n原片段本身不满足目标谓词、跳过：{len(skipped)} {skipped[:5]}")
    print(f"每个片段的变体数：平均 {nv.mean():.2f}，分布 {np.bincount(nv).tolist()}（下标 = 变体数）；共 {nv.sum()} 个变体")
    by_so = defaultdict(lambda: {"slots": 0, "filled": 0, "attempts": 0, "accepted": 0, "reasons": Counter(), "support": Counter()})
    for (text, o, smp), st in stats.items():
        b = by_so[(smp, o)]
        for key in ("slots", "filled", "attempts", "accepted"):
            b[key] += st[key]
        b["reasons"].update(st["reasons"])
        b["support"].update(st["support"])
    print("\n按采样方式 × 物体：变体填满 / 名额，接受 / 尝试；拒绝原因；最终支撑")
    for (smp, o), b in sorted(by_so.items()):
        print(f"  {smp} {o:20s} {b['filled']}/{b['slots']}，{b['accepted']}/{b['attempts']} = {b['accepted'] / max(b['attempts'], 1):.0%}；"
              + "，".join(f"{ZH[r]} {c}" for r, c in b["reasons"].most_common()) + f"；支撑 {dict(b['support'].most_common())}")
    with open(stats_path, "w") as fp:
        json.dump({"args": vars(args), "skipped": skipped, "variants_per_segment": np.bincount(nv).tolist(),
                   "total_variants": int(nv.sum()), "seconds": round(time.time() - t0),
                   "non_target": {t: [v["object"] for v in unmoved[t].values()] for t in instructions},
                   "sources": {o: len(v) for o, v in sources.items()}, "source_skipped": {f"{o}|{w}": c for (o, w), c in src_skipped.items()},
                   "by_sampler_object": {f"{s}|{o}": {k: (dict(v) if isinstance(v, Counter) else v) for k, v in b.items()} for (s, o), b in by_so.items()},
                   "per_instruction": {f"{t}|{o}|{s}": {k: (dict(v) if isinstance(v, Counter) else v) for k, v in st.items()}
                                       for (t, o, s), st in stats.items()}}, fp, ensure_ascii=False, indent=1)
    print(f"已保存 {args.out} 和 {stats_path}（{time.time() - t0:.0f}s）")
    coverage(args.out)


if __name__ == "__main__":
    main()

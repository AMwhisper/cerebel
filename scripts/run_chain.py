"""任务链评估：写死的上层把任务 3 拆成两条原子指令，中间层依次执行（cerebel.runtime 的事件接口）。

    python -u scripts/run_chain.py                                   # A：stalled 只报告（默认），50 回合
    python -u scripts/run_chain.py --preconditions                   # B：A + 上层每 20 步检查前置条件
    python -u scripts/run_chain.py --on_stall retry                  # 最早的一版：stalled 后重新下达一次
    python -u scripts/run_chain.py --episodes 5                      # 快速跑通
    python -u scripts/run_chain.py ... --compare_to <另一次的 results.json>   # 逐回合对照

任务 3 "open the top drawer and put the bowl inside" → 上层的计划（指令, 前置条件）：
    ("open the top drawer of the cabinet", 无)
    ("put the bowl in the top drawer of the cabinet", [['open', 'wooden_cabinet_1_top_region']])
  起点     任务 3 的官方 50 个初始状态（scene.init_states），设施按回合种子随机摆放（与 eval_libero.py 相同）。
  种子     回合种子 = --seed + 1000 × 3 + 回合号，与 eval_libero.py 里 #3"打开上层抽屉"的回合种子相同：
           同一回合的起始状态、设施摆放、扩散采样噪声都相同，阶段 1 在上层不干预时应与单独评估 #3 逐步相同（结果里核对）。
  事件     done（当前指令的完成谓词成立，谓词来自 instruction_specs）、stalled（StallDetector，默认值见
           scripts/calibrate_stall.py 的校准）、timeout（单条指令满 --max_steps 步；重新下达、被打断后回来都不重置）。
  stalled  --on_stall report（默认）：只记录并通知上层，上层不采取行动，阶段失败只由 timeout 判定；
           --on_stall retry：重新下达同一条指令一次，再次 stalled 判失败。
  前置条件 --preconditions：上层每 --tick_every 步检查一次当前计划步骤的前置条件（v0 用仿真谓词，即真值；以后换成视觉判断），
           不成立就插入"open the top drawer of the cabinet"，完成后回到原指令；每个回合最多插入 --max_inserts 次。
  成功     回合结束时用任务 3 的完整 BDDL 目标判断（只有 in(碗, 上层抽屉区域)，没有 open）。
评估方另外逐步记录（上层和中间层都看不到）：阶段 2 里上层抽屉 open 谓词由真变假（"抽屉被推回"）的时刻、
当时的拉开量、夹爪里有没有碗（robosuite 的 _check_grasp：两侧指垫都接触到碗）。
输出：整条链与各阶段的成功率，与单独评估 #3、#4 之积对比；失败的阶段、事件、步数；抽屉被推回的回合；插入的结局；
结果存成 JSON，视频每 --video_every 个回合录 1 个，失败的全部录下来。
"""
import argparse, json, os, time                                      # 标准库

import numpy as np                                                  # 数值计算
import torch                                                        # 策略推理
from eval_libero import load_policy                                 # 同目录：按 checkpoint 重建策略、载入 EMA 权重
from cerebel.data.libero_goal import COMPOSITE_TASK, SPLIT_INSTRUCTIONS
from cerebel.envs.libero_goal import OPEN_TOP_DRAWER, LiberoGoalScene, instruction_specs, task_id_by_name
from cerebel.envs.render import VideoRecorder
from cerebel.runtime import (MAX_INSTR_STEPS, STALL_DIST, STALL_WINDOW, TICK_EVERY, Cerebel, ScriptedPlanner,
                             StallDetector, run_episode)

OPEN, PUT = SPLIT_INSTRUCTIONS
PLAN = [(OPEN, None), (PUT, OPEN_TOP_DRAWER)]                       # 上层的计划：（指令, 前置条件）
RESTORE = [(OPEN_TOP_DRAWER, OPEN)]                                 # 前置条件不成立时插入的指令
HOLD = 10                                                           # 事件或上层命令发生时画面停留的帧数（0.5 秒）


def intervened(e):
    """这个回合上层是否改变过中间层的执行（重新下达、插入、回到原指令）。stalled 只报告不算。"""
    if "commands" in e:
        return any(c["mode"] != "new" or c["reason"] == "precondition" for c in e["commands"])
    return any(x["kind"] == "stalled" for x in e["events"])        # 旧格式（只有 retry 模式）：stalled 即重新下达


def episode_key(e):
    """逐回合对照用：结果、总步数、全部事件。"""
    return (e["success"], e["steps"], [(x["kind"], x["instruction"], x["step"], x["instr_step"]) for x in e["events"]])


def stage_stats(e, n_stages):
    """上层的记录 → 每个阶段 {reached, done, steps（从阶段开始到完成，含插入的指令）}。"""
    start = {t["stage"]: t["step"] for t in e["trace"] if t["what"] == "stage_start"}
    done = {t["stage"]: t["step"] for t in e["trace"] if t["what"] == "stage_done"}
    return [{"reached": i in start, "done": i in done, "steps": done[i] - start[i] if i in done else None}
            for i in range(n_stages)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/libero/names/ep0100.pt")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=MAX_INSTR_STEPS)     # 单条指令的步数上限
    ap.add_argument("--stall_window", type=int, default=STALL_WINDOW)     # W（步）
    ap.add_argument("--stall_dist", type=float, default=STALL_DIST)       # D（米）
    ap.add_argument("--on_stall", choices=("report", "retry"), default="report")
    ap.add_argument("--max_retries", type=int, default=1)                 # retry 模式下重新下达的次数
    ap.add_argument("--preconditions", action="store_true")               # 上层检查前置条件
    ap.add_argument("--tick_every", type=int, default=TICK_EVERY)         # 上层慢环的周期（步）
    ap.add_argument("--max_inserts", type=int, default=2)                 # 每个回合最多插入几次
    ap.add_argument("--video_every", type=int, default=10)                # 每 N 个回合录 1 个（失败的全部录）
    ap.add_argument("--focus", default="0,41")                            # 单独列出这些回合的结局
    ap.add_argument("--compare_to", default=None)                         # 另一次运行的 results.json，逐回合对照
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    policy, a, cfg, ck = load_policy(args.ckpt, dev)
    name = os.path.splitext(os.path.basename(args.ckpt))[0]
    tag = args.on_stall + ("_precond" if args.preconditions else "")
    out = args.out or os.path.join(os.path.dirname(args.ckpt), f"chain_{name}_n{args.episodes}_s{args.seed}_{tag}")
    if os.path.exists(os.path.join(out, "results.json")):           # 不覆盖已有结果
        raise SystemExit(f"{out} 里已有 results.json，请换一个 --out")
    os.makedirs(os.path.join(out, "videos"), exist_ok=True)

    specs = instruction_specs()
    texts = [s["text"] for s in specs]
    goal_of = {s["text"]: s["goal"] for s in specs}                  # 每条原子指令的完成谓词
    table = dict(zip(ck["instructions"], ck["instruction_embeddings"]))
    encode = lambda t: table[t]                                     # v0：查 checkpoint 里的 CLIP 向量表（按文本）
    name_emb = ck.get("name_embeddings")
    assert bool(getattr(a, "object_names", False)) == (name_emb is not None)

    scene = LiberoGoalScene(task_id_by_name(COMPOSITE_TASK))
    task = scene.task.language                                      # "open the top drawer and put the bowl inside"
    assert all(t in table for t, _ in PLAN), "checkpoint 的指令表里缺少任务链的指令"
    assert goal_of[OPEN] == OPEN_TOP_DRAWER                         # 插入的指令确实能恢复这个前置条件
    final_goal = scene.goal_predicates                              # 任务 3 的完整 BDDL 目标
    k_open = texts.index(OPEN)                                      # 3：eval_libero.py 里"打开上层抽屉"的编号
    max_total = 1000 - scene.settle_steps                           # LIBERO 环境 1000 步上限（含落稳的 10 步）

    def grasped():                                                  # 评估方的记录：夹爪两侧指垫是否都接触到碗
        e = scene.env.env
        return bool(e._check_grasp(gripper=e.robots[0].gripper, object_geoms=e.objects_dict["akita_black_bowl_1"]))

    print(f"checkpoint {args.ckpt}（epoch {ck['epoch'] + 1}），object_names={name_emb is not None}")
    print(f"任务：{task}；计划 {PLAN}；最终目标 {final_goal}")
    print(f"stalled：{args.on_stall}；前置条件：{'每 %d 步检查，最多插入 %d 次' % (args.tick_every, args.max_inserts) if args.preconditions else '不检查'}；"
          f"停滞检测 W={args.stall_window} 步、D={args.stall_dist * 100:g} 厘米；单条指令上限 {args.max_steps} 步；"
          f"{args.episodes} 回合，种子 {args.seed}；输出 {out}", flush=True)

    episodes, t_all = [], time.time()
    for ep in range(args.episodes):
        t0 = time.time()
        seed = args.seed + 1000 * k_open + ep
        init = scene.init_states[ep % len(scene.init_states)]
        state = scene.reset(init, seed=seed)                        # env.reset（设施按种子随机）→ 初始状态 → 10 步落稳
        mid = Cerebel(policy, cfg, encode=encode, is_done=lambda t: scene.check(goal_of[t]), name_emb=name_emb,
                      stall=StallDetector(window=args.stall_window, dist=args.stall_dist),
                      max_instr_steps=args.max_steps, device=dev)
        planner = ScriptedPlanner({task: PLAN}, on_stall=args.on_stall, max_retries=args.max_retries,
                                  check=scene.check if args.preconditions else None,   # 上层的感知：v0 用仿真谓词
                                  restore=RESTORE, max_inserts=args.max_inserts)
        rec = VideoRecorder(scene, cameras=("agentview", "robot0_eye_in_hand"))
        mon = {"event": "-", "upper": "-", "drawer_at_switch": None, "open": True, "pushbacks": [],
               "min_drawer": None, "checks": []}

        def on_step(ev, cmds):
            drawer = -100 * float(mid.state["fixture_qpos"][0])      # 上层抽屉拉开量（厘米）
            if ev is not None:
                mon["event"] = f"{ev.kind} @ {ev.step} ({ev.instruction[:24]}..., instr step {ev.instr_step})"
            new = [t for t in planner.trace if t["step"] == mid.step and t["what"] in ("stage_done", "precondition_false")]
            for t in new:
                if t["what"] == "stage_done" and t["stage"] == 0:
                    mon["drawer_at_switch"] = drawer
                if t["what"] == "precondition_false":               # 上层在慢环里发现前置条件不成立
                    mon["checks"].append({"step": mid.step, "drawer_cm": round(drawer, 2), "grasped": grasped(),
                                          "inserted": t["inserted"] is not None})
            if cmds:
                c = cmds[-1]
                mon["upper"] = (f"{c.kind} {c.mode} '{c.instruction[:24]}...' @ {mid.step}" if c.kind == "instruct"
                                else f"{c.kind} ({c.reason}) @ {mid.step}") + (f" [{c.reason}]" if c.reason == "precondition" else "")
            if planner.stage >= 1 and planner.stage < len(PLAN):    # 阶段 2（含插入的指令）：逐步监控抽屉
                is_open = scene.check(OPEN_TOP_DRAWER)
                if mon["open"] and not is_open:                     # open 由真变假：抽屉被推回
                    mon["pushbacks"].append({"step": mid.step, "drawer_cm": round(drawer, 2), "grasped": grasped(),
                                             "instruction": mid.instruction})
                mon["open"] = is_open
                if mon["min_drawer"] is None or drawer < mon["min_drawer"][0]:
                    mon["min_drawer"] = (round(drawer, 2), mid.step)
            tag_ = " [inserted]" if planner.inserted else (f" (retry {mid.retries})" if mid.retries else "")
            lines = [f"task: {task}",
                     f"stage {min(planner.stage, len(PLAN) - 1) + 1}/{len(PLAN)}: {mid.instruction}{tag_}",
                     f"step {mid.step}   instr step {mid.instr_step}/{args.max_steps}   top drawer {drawer:.1f} cm",
                     f"last event: {mon['event']}",
                     f"upper: {mon['upper']}"]
            hold = ev is not None or bool(cmds)
            for _ in range(HOLD if hold else 1):                    # 事件或上层命令：停留 0.5 秒并加红框
                rec.capture(lines, highlight=hold)

        r = run_episode(planner, mid, task, state, seed, scene.step, tick_every=args.tick_every,
                        max_total_steps=max_total, on_step=on_step)
        success = scene.check(final_goal)
        for _ in range(rec.fps):                                    # 结尾停留 1 秒
            rec.capture([f"task: {task}", f"{'SUCCESS' if success else 'FAIL'}: finish = {r['finish']}, {r['steps']} steps",
                         f"last event: {mon['event']}", f"upper: {mon['upper']}"], highlight=True)
        e = {"episode": ep, "seed": seed, "start": f"init_states[{ep % len(scene.init_states)}]",
             "success": bool(success), "finish": r["finish"], "steps": r["steps"], "events": r["events"],
             "commands": r["commands"], "trace": planner.trace,
             "drawer_at_switch_cm": None if mon["drawer_at_switch"] is None else round(mon["drawer_at_switch"], 2),
             "pushbacks": mon["pushbacks"], "precondition_checks_false": mon["checks"],
             "min_drawer_stage2": mon["min_drawer"],
             "end": {"top_drawer_cm": round(-100 * float(mid.state["fixture_qpos"][0]), 2),
                     "bowl_rel_top_region_cm": np.round(100 * (mid.state["obj_pos"][0] - mid.state["site_pos"][1]), 1).tolist(),
                     "bowl_grasped": grasped()}}
        e["stages"] = stage_stats(e, len(PLAN))
        if ep % args.video_every == 0 or not success:
            e["video"] = str(rec.save(os.path.join(out, "videos", f"chain_ep{ep:02d}_{'succ' if success else 'fail'}.mp4")))
        del rec
        episodes.append(e)
        ev_str = ", ".join(f"{x['kind']}@{x['step']}" for x in r["events"])
        ins = [c["step"] for c in r["commands"] if c["reason"] == "precondition"]
        print(f"ep {ep:2d}  {'成功' if success else '失败'}  {r['finish']:<13s} {r['steps']:3d} 步  [{ev_str}]"
              f"{'  插入@' + ','.join(map(str, ins)) if ins else ''}  {time.time() - t0:4.0f}s", flush=True)
    scene.close()

    # ---------------- 汇总 ----------------
    n = len(episodes)
    k = sum(e["success"] for e in episodes)
    p = k / n
    print(f"\n整条链成功率 {k}/{n} = {p:.1%} ± {np.sqrt(p * (1 - p) / n):.1%}（任务 3 完整 BDDL 目标）")
    stage_res = []
    for i, (t, pre) in enumerate(PLAN):
        reached = [e for e in episodes if e["stages"][i]["reached"]]
        done = [e for e in reached if e["stages"][i]["done"]]
        steps = [e["stages"][i]["steps"] for e in done]
        st = {"stage": i + 1, "instruction": t, "precondition": pre, "reached": len(reached), "done": len(done),
              "success_rate": len(done) / len(reached) if reached else None,
              "mean_steps": float(np.mean(steps)) if steps else None}
        stage_res.append(st)
        print(f"  阶段 {i + 1}  {len(done):2d}/{len(reached):<2d} = {st['success_rate'] or 0:6.1%}"
              f"  成功平均 {st['mean_steps'] or 0:5.1f} 步（从阶段开始到完成，含插入的指令）  {t}")

    fails = [e for e in episodes if not e["success"]]
    print(f"失败 {len(fails)} 回合：")
    for e in fails:
        last = e["events"][-1] if e["events"] else None
        where = f"阶段 {min(len([s for s in e['stages'] if s['done']]) + 1, len(PLAN))}"
        what = f"{last['kind']} 第 {last['step']} 步（{last['instruction'][:30]}…，该指令第 {last['instr_step']} 步）" if last else "-"
        print(f"  ep {e['episode']:2d}  {where}  {e['finish']:<15s} {what}  结束时：上层抽屉 {e['end']['top_drawer_cm']:.1f} 厘米，"
              f"碗 − 抽屉区域 {e['end']['bowl_rel_top_region_cm']} 厘米，碗在夹爪里 {e['end']['bowl_grasped']}")

    n_stalls = sum(x["kind"] == "stalled" for e in episodes for x in e["events"])
    stall_eps = [e["episode"] for e in episodes if any(x["kind"] == "stalled" for x in e["events"])]
    print(f"stalled 事件 {n_stalls} 次（{len(stall_eps)} 个回合：{stall_eps}），上层处理：{args.on_stall}")
    drawer = [e["drawer_at_switch_cm"] for e in episodes if e["drawer_at_switch_cm"] is not None]
    if drawer:
        print(f"交接时上层抽屉拉开 {np.mean(drawer):.1f} 厘米（{min(drawer):.1f} ~ {max(drawer):.1f}）")

    # 阶段 2 里抽屉被推回（评估方逐步记录的 open 谓词由真变假）
    pb = [e for e in episodes if e["pushbacks"]]
    print(f"\n阶段 2 里抽屉被推回（open 由真变假）：{len(pb)} 回合")
    for e in pb:
        f0 = e["pushbacks"][0]
        s2 = next(t["step"] for t in e["trace"] if t["what"] == "stage_start" and t["stage"] == 1)
        ins = [c for c in e["commands"] if c["reason"] == "precondition"]
        ins_desc = ""
        for c in ins:                                               # 每次插入的结局：插入的"打开抽屉"是否完成
            ev = next((x for x in e["events"] if x["step"] > c["step"] and x["kind"] != "stalled"), None)
            ins_desc += f"  插入@{c['step']}→{ev['kind'] + '@' + str(ev['step']) if ev else '?'}"
        print(f"  ep {e['episode']:2d}  首次第 {f0['step']} 步（阶段 2 第 {f0['step'] - s2} 步），拉开 {f0['drawer_cm']:.1f} 厘米，"
              f"碗在夹爪里 {'是' if f0['grasped'] else '否'}；共 {len(e['pushbacks'])} 次，阶段 2 最小 {e['min_drawer_stage2'][0]:.1f} 厘米"
              f"（第 {e['min_drawer_stage2'][1]} 步）{ins_desc}  → {'成功' if e['success'] else '失败（' + e['finish'] + '）'}")
    if args.preconditions:
        checks = [c for e in episodes for c in e["precondition_checks_false"]]
        n_ins = sum(c["inserted"] for c in checks)
        print(f"上层发现前置条件不成立 {len(checks)} 次（{len({e['episode'] for e in episodes if e['precondition_checks_false']})} 个回合），"
              f"插入 {n_ins} 次；其中碗在夹爪里 {sum(c['grasped'] for c in checks if c['inserted'])} 次")
    focus = [int(x) for x in args.focus.split(",")] if args.focus else []
    for e in episodes:
        if e["episode"] in focus:
            print(f"关注 ep {e['episode']}：{'成功' if e['success'] else '失败'}（{e['finish']}，{e['steps']} 步），"
                  f"事件 {[(x['kind'], x['step']) for x in e['events']]}，上层命令 "
                  f"{[(c['step'], c['kind'], c['mode'], c['reason']) for c in e['commands']]}，"
                  f"结束时抽屉 {e['end']['top_drawer_cm']:.1f} 厘米")

    # ---------------- 对照 ----------------
    compare = {}
    single = os.path.join(os.path.dirname(args.ckpt), f"eval_{name}_n50_s{args.seed}", "results.json")
    if os.path.exists(single):
        R = json.load(open(single))
        per = {x["text"]: x for x in R["per_instruction"]}
        p3, p4 = per[OPEN]["success_rate"], per[PUT]["success_rate"]
        # 阶段 1 上层没有干预（retry）的回合，应与单独评估 #3 同一种子的回合结果、步数完全相同
        single3 = {x["seed"]: x for x in per[OPEN]["episodes"]}
        same = diff = 0
        for e in episodes:
            end1 = e["stages"][0]["steps"] if e["stages"][0]["done"] else e["steps"]
            if any(c["mode"] == "retry" and c["step"] <= end1 for c in e["commands"]) or e["seed"] not in single3:
                continue
            mine = (e["stages"][0]["done"], end1)
            s3 = single3[e["seed"]]
            same += mine == (s3["success"], s3["steps"])
            diff += mine != (s3["success"], s3["steps"])
        compare["single"] = {"path": single, "p_open": p3, "p_put": p4, "product": p3 * p4,
                             "stage1_matches": same, "stage1_differs": diff}
        print(f"\n单独评估：#{k_open} {p3:.0%} × #{texts.index(PUT)} {p4:.0%} = {p3 * p4:.1%}；整条链 {p:.1%}")
        print(f"核对：阶段 1 上层未干预的回合与单独评估 #{k_open} 同种子回合一致 {same}，不一致 {diff}")
    if args.compare_to:
        ref = {e["episode"]: e for e in json.load(open(args.compare_to))["episodes"]}
        both = [e for e in episodes if e["episode"] in ref]
        eligible = [e for e in both if not intervened(e) and not intervened(ref[e["episode"]])]
        same_all = [e["episode"] for e in both if episode_key(e) == episode_key(ref[e["episode"]])]
        same_el = [e["episode"] for e in eligible if episode_key(e) == episode_key(ref[e["episode"]])]
        changed = [(e["episode"], ref[e["episode"]]["success"], e["success"]) for e in both if e["success"] != ref[e["episode"]]["success"]]
        compare["run"] = {"path": args.compare_to, "same_all": len(same_all), "n": len(both),
                          "eligible": len(eligible), "same_eligible": len(same_el),
                          "differs_eligible": [e["episode"] for e in eligible if e["episode"] not in same_el],
                          "success_changed": changed}
        print(f"与 {args.compare_to} 逐回合对照：全部 {len(same_all)}/{len(both)} 回合完全相同；"
              f"两边上层都未干预的 {len(eligible)} 回合中相同 {len(same_el)}，不同 {compare['run']['differs_eligible']}")
        print(f"  结局改变的回合（回合, 之前, 现在）：{changed}")
    print(f"总耗时 {time.time() - t_all:.0f}s")

    report = {"ckpt": os.path.abspath(args.ckpt), "epoch": ck["epoch"] + 1, "args": vars(args), "task": task,
              "plan": PLAN, "restore": RESTORE, "final_goal": final_goal, "success_rate": p, "successes": k, "n": n,
              "stderr": float(np.sqrt(p * (1 - p) / n)), "stages": stage_res,
              "stalls": {"events": n_stalls, "episodes": stall_eps}, "compare": compare, "episodes": episodes}
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"结果已保存到 {os.path.join(out, 'results.json')}")


if __name__ == "__main__":
    main()

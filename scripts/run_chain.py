"""任务链评估：写死的上层把任务 3 拆成两条原子指令，中间层依次执行（cerebel.runtime 的事件接口）。

    python -u scripts/run_chain.py                                   # 默认 runs/libero/names/ep0100.pt，50 回合
    python -u scripts/run_chain.py --episodes 5                      # 快速跑通
    python -u scripts/run_chain.py --ckpt runs/libero/base/ep0100.pt

任务 3 "open the top drawer and put the bowl inside" →
    ["open the top drawer of the cabinet", "put the bowl in the top drawer of the cabinet"]
  起点     任务 3 的官方 50 个初始状态（scene.init_states），设施按回合种子随机摆放（与 eval_libero.py 相同）。
  种子     回合种子 = --seed + 1000 × 3 + 回合号，与 eval_libero.py 里 #3"打开上层抽屉"的回合种子相同：
           同一回合的起始状态、设施摆放、扩散采样噪声都相同，所以阶段 1 在没有 stalled 时应与单独评估 #3 逐步相同
           （结果里核对）。
  事件     done（当前指令的完成谓词成立，谓词来自 instruction_specs）、stalled（StallDetector，默认值见
           scripts/calibrate_stall.py 的校准）、timeout（单条指令满 --max_steps 步，重新下达不重置）。
  交接     done → 丢弃剩下的动作块、切换指令、观测历史保留；stalled → 重新下达同一条指令一次，再次 stalled 判失败。
  成功     回合结束时用任务 3 的完整 BDDL 目标判断（只有 in(碗, 上层抽屉区域)，没有 open）。
输出：整条链的成功率；每个阶段的成功率与平均步数；失败的阶段、事件、步数；stalled 后重试成功的次数；
与单独评估 #3、#4 的成功率之积对比。结果存成 JSON，视频每 --video_every 个回合录 1 个，失败的全部录下来。
"""
import argparse, json, os, time                                      # 标准库

import numpy as np                                                  # 数值计算
import torch                                                        # 策略推理
from eval_libero import load_policy                                 # 同目录：按 checkpoint 重建策略、载入 EMA 权重
from cerebel.data.libero_goal import COMPOSITE_TASK, SPLIT_INSTRUCTIONS
from cerebel.envs.libero_goal import LiberoGoalScene, instruction_specs, task_id_by_name
from cerebel.envs.render import VideoRecorder
from cerebel.runtime import (MAX_INSTR_STEPS, STALL_DIST, STALL_WINDOW, Cerebel, ScriptedPlanner,
                             StallDetector, run_episode)

HOLD = 10                                                           # 事件发生时画面停留的帧数（0.5 秒）


def stage_summary(events, n_stages):
    """事件序列 → 每个阶段的结果 [{reached, done, steps, stalls, retry_success}] 和失败信息。"""
    stages = [{"reached": False, "done": False, "steps": None, "stalls": 0, "retry_success": False}
              for _ in range(n_stages)]
    i, failure = 0, None
    if events:
        stages[0]["reached"] = True
    for e in events:
        s = stages[i]
        if e["kind"] == "done":
            s.update(done=True, steps=e["instr_step"], retry_success=e["retries"] > 0)
            i += 1
            if i < n_stages:
                stages[i]["reached"] = True
        elif e["kind"] == "stalled":
            s["stalls"] += 1
    if events and events[-1]["kind"] != "done":
        e = events[-1]
        failure = {"stage": i + 1, "kind": e["kind"], "step": e["step"], "instr_step": e["instr_step"]}
    return stages, failure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/libero/names/ep0100.pt")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=MAX_INSTR_STEPS)     # 单条指令的步数上限
    ap.add_argument("--stall_window", type=int, default=STALL_WINDOW)     # W（步）
    ap.add_argument("--stall_dist", type=float, default=STALL_DIST)       # D（米）
    ap.add_argument("--max_retries", type=int, default=1)                 # stalled 后重新下达的次数
    ap.add_argument("--video_every", type=int, default=10)                # 每 N 个回合录 1 个（失败的全部录）
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    policy, a, cfg, ck = load_policy(args.ckpt, dev)
    name = os.path.splitext(os.path.basename(args.ckpt))[0]
    out = args.out or os.path.join(os.path.dirname(args.ckpt), f"chain_{name}_n{args.episodes}_s{args.seed}")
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
    plan = list(SPLIT_INSTRUCTIONS)
    assert all(t in table for t in plan), "checkpoint 的指令表里缺少任务链的指令"
    final_goal = scene.goal_predicates                              # 任务 3 的完整 BDDL 目标
    k_open = texts.index(plan[0])                                   # 3：eval_libero.py 里"打开上层抽屉"的编号
    max_total = 1000 - scene.settle_steps                           # LIBERO 环境 1000 步上限（含落稳的 10 步）
    assert len(plan) * args.max_steps <= max_total
    print(f"checkpoint {args.ckpt}（epoch {ck['epoch'] + 1}），object_names={name_emb is not None}")
    print(f"任务：{task}；上层指令表：{plan}；最终目标 {final_goal}")
    print(f"停滞检测 W={args.stall_window} 步、D={args.stall_dist * 100:g} 厘米；单条指令上限 {args.max_steps} 步；"
          f"stalled 后重试 {args.max_retries} 次；{args.episodes} 回合，种子 {args.seed}", flush=True)

    episodes, t_all = [], time.time()
    for ep in range(args.episodes):
        t0 = time.time()
        seed = args.seed + 1000 * k_open + ep
        init = scene.init_states[ep % len(scene.init_states)]
        state = scene.reset(init, seed=seed)                        # env.reset（设施按种子随机）→ 初始状态 → 10 步落稳
        mid = Cerebel(policy, cfg, encode=encode, is_done=lambda t: scene.check(goal_of[t]), name_emb=name_emb,
                      stall=StallDetector(window=args.stall_window, dist=args.stall_dist),
                      max_instr_steps=args.max_steps, device=dev)
        planner = ScriptedPlanner({task: plan}, max_retries=args.max_retries)
        rec = VideoRecorder(scene, cameras=("agentview", "robot0_eye_in_hand"))
        last = {"event": "-", "drawer_at_switch": None}

        def on_step(ev):                                            # 每一步之后：画面叠加 + 记录交接时刻的抽屉位置
            if ev is not None:
                last["event"] = f"{ev.kind} @ step {ev.step} (stage step {ev.instr_step})"
                if ev.kind == "done" and planner.stage == 0:
                    last["drawer_at_switch"] = float(-mid.state["fixture_qpos"][0])
            retry = f" (retry {mid.retries})" if mid.retries else ""
            lines = [f"task: {task}",
                     f"stage {planner.stage + 1}/{len(plan)}: {mid.instruction}{retry}",
                     f"step {mid.step}   stage step {mid.instr_step}/{args.max_steps}",
                     f"last event: {last['event']}"]
            for _ in range(HOLD if ev is not None else 1):          # 事件发生时停留 0.5 秒并加红框
                rec.capture(lines, highlight=ev is not None)

        r = run_episode(planner, mid, task, state, seed, scene.step, max_total_steps=max_total, on_step=on_step)
        success = scene.check(final_goal)
        stages, failure = stage_summary(r["events"], len(plan))
        rec_lines = [f"task: {task}", f"{'SUCCESS' if success else 'FAIL'}: finish = {r['finish']}, "
                     f"{r['steps']} steps", f"last event: {last['event']}"]
        for _ in range(rec.fps):                                    # 结尾停留 1 秒
            rec.capture(rec_lines, highlight=True)
        e = {"episode": ep, "seed": seed, "start": f"init_states[{ep % len(scene.init_states)}]",
             "success": bool(success), "finish": r["finish"], "steps": r["steps"], "events": r["events"],
             "stages": stages, "failure": failure, "drawer_at_switch_cm": None if last["drawer_at_switch"] is None
             else round(100 * last["drawer_at_switch"], 2),
             # 结束时的状态（分析失败用）：上层抽屉拉开量、碗相对上层抽屉区域标记点的位置、夹爪开合
             "end": {"top_drawer_cm": round(-100 * float(mid.state["fixture_qpos"][0]), 2),
                     "bowl_rel_top_region_cm": np.round(100 * (mid.state["obj_pos"][0] - mid.state["site_pos"][1]), 1).tolist(),
                     "gripper_cm": round(100 * float(mid.state["gripper_qpos"][0]), 2)}}
        if ep % args.video_every == 0 or not success:
            e["video"] = str(rec.save(os.path.join(out, "videos", f"chain_ep{ep:02d}_{'succ' if success else 'fail'}.mp4")))
        del rec
        episodes.append(e)
        ev_str = ", ".join(f"{x['kind']}@{x['step']}" for x in r["events"])
        print(f"ep {ep:2d}  {'成功' if success else '失败'}  {r['finish']:<13s} {r['steps']:3d} 步  [{ev_str}]  "
              f"{time.time() - t0:4.0f}s", flush=True)
    scene.close()

    # ---------------- 汇总 ----------------
    n = len(episodes)
    k = sum(e["success"] for e in episodes)
    p = k / n
    print(f"\n整条链成功率 {k}/{n} = {p:.1%} ± {np.sqrt(p * (1 - p) / n):.1%}（任务 3 完整 BDDL 目标）")
    stage_stats = []
    for i, t in enumerate(plan):
        reached = [e for e in episodes if e["stages"][i]["reached"]]
        done = [e for e in reached if e["stages"][i]["done"]]
        steps = [e["stages"][i]["steps"] for e in done]
        st = {"stage": i + 1, "instruction": t, "reached": len(reached), "done": len(done),
              "success_rate": len(done) / len(reached) if reached else None,
              "mean_steps": float(np.mean(steps)) if steps else None}
        stage_stats.append(st)
        print(f"  阶段 {i + 1}  {len(done):2d}/{len(reached):<2d} = {st['success_rate'] or 0:6.1%}"
              f"  成功平均 {st['mean_steps'] or 0:5.1f} 步  {t}")
    fails = [e for e in episodes if e["failure"]]
    print(f"失败 {len(fails)} 回合：")
    for e in fails:
        f = e["failure"]
        print(f"  ep {e['episode']:2d}  阶段 {f['stage']}  {f['kind']:<8s} 第 {f['step']} 步（该阶段第 {f['instr_step']} 步）"
              f"  结束时：上层抽屉 {e['end']['top_drawer_cm']:.1f} 厘米，碗 − 抽屉区域 {e['end']['bowl_rel_top_region_cm']} 厘米")
    stall_eps = [e for e in episodes if any(s["stalls"] for s in e["stages"])]
    n_stalls = sum(s["stalls"] for e in episodes for s in e["stages"])
    n_retry_ok = sum(s["retry_success"] for e in episodes for s in e["stages"])
    print(f"stalled 事件 {n_stalls} 次（{len(stall_eps)} 个回合），重新下达后该阶段完成 {n_retry_ok} 次")
    drawer = [e["drawer_at_switch_cm"] for e in episodes if e["drawer_at_switch_cm"] is not None]
    if drawer:
        print(f"交接时上层抽屉拉开 {np.mean(drawer):.1f} 厘米（{min(drawer):.1f} ~ {max(drawer):.1f}）")

    # 与单独评估对比：同目录下 eval_libero.py 的结果（每条指令 50 回合、种子相同）
    single = os.path.join(os.path.dirname(args.ckpt), f"eval_{name}_n50_s{args.seed}", "results.json")
    compare = None
    if os.path.exists(single):
        R = json.load(open(single))
        per = {x["text"]: x for x in R["per_instruction"]}
        p3, p4 = per[plan[0]]["success_rate"], per[plan[1]]["success_rate"]
        # 核对：阶段 1 没有 stalled 的回合，应与单独评估 #3 同一种子的回合结果、步数完全相同
        single3 = {x["seed"]: x for x in per[plan[0]]["episodes"]}
        same = diff = 0
        for e in episodes:
            if e["stages"][0]["stalls"] or e["seed"] not in single3:
                continue
            s3 = single3[e["seed"]]
            mine = (e["stages"][0]["done"], e["stages"][0]["steps"] if e["stages"][0]["done"] else args.max_steps)
            same += mine == (s3["success"], s3["steps"])
            diff += mine != (s3["success"], s3["steps"])
        compare = {"single_eval": single, "p_open": p3, "p_put": p4, "product": p3 * p4,
                   "stage1_matches_single": same, "stage1_differs_from_single": diff}
        print(f"单独评估：#{k_open} {p3:.0%} × #{texts.index(plan[1])} {p4:.0%} = {p3 * p4:.1%}；整条链 {p:.1%}")
        print(f"核对：阶段 1 无 stalled 的回合与单独评估 #{k_open} 同种子回合一致 {same}，不一致 {diff}")
    print(f"总耗时 {time.time() - t_all:.0f}s")

    report = {"ckpt": os.path.abspath(args.ckpt), "epoch": ck["epoch"] + 1, "args": vars(args), "task": task,
              "plan": plan, "final_goal": final_goal, "success_rate": p, "successes": k, "n": n,
              "stderr": float(np.sqrt(p * (1 - p) / n)), "stages": stage_stats,
              "stalls": {"events": n_stalls, "episodes": len(stall_eps), "retry_success": n_retry_ok},
              "compare_single": compare, "episodes": episodes}
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"结果已保存到 {os.path.join(out, 'results.json')}")


if __name__ == "__main__":
    main()

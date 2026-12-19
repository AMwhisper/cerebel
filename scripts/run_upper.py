"""大模型上层接入：上层看画面、收事件、选技能，中间层（Cerebel）执行，LIBERO-Goal 仿真。

    # 1) 管线核对（不联网）：ScriptedClient 的决定与 ScriptedPlanner 相同，结果应与 run_chain 逐回合相同
    python -u scripts/run_upper.py --client scripted --chain C1 --reposition --episodes 50 --video_every 10 \
        --compare_to runs/libero/names/chain_C1_ep0100_n50_s0_report_repo_hold10/results.json
    # 2) 接 GPT：先跑 5 回合，看费用和日志
    python -u scripts/run_upper.py --chain C1 --reposition --episodes 5
    # 3) 换一种说法描述目标
    python -u scripts/run_upper.py --chain C3 --reposition --episodes 5 --goal "Put the bottle away on the rack, then pull out the middle drawer."

与 run_chain.py 相同的部分：场景、起点（第一条指令所属任务的官方初始状态）、回合种子
（--seed + 1000 × 第一条指令的编号 + 回合号）、中间层的构造（停滞检测、done 消抖、起始区域与移位）。
不同的只有上层：LLMPlanner 不知道计划，只看到 --goal 的文字、技能库（checkpoint 会的全部原子指令）、事件和画面。
成功仍按仿真真值判断，与 run_chain 相同：C1~C4 = 结束时链里每条指令的完成谓词都成立；任务 3 = 完整 BDDL 目标。
另外统计"上层自己宣布的结局"（finish / cannot / budget / invalid / error）与真值的对照。
结束状态：每个回合的 end 里记下全部物体的位置与朝向（xyzw）、设施关节；另报"按状态的成功率"：
"put the wine bottle on the rack"以酒瓶高度 > HIGH_Z（1.10 米，c3_world.py 的分组）算完成，其余指令仍用完成谓词。
基准成功率（谓词）照旧是主指标。
提示词：--prompt v2（默认：推翻中间层信号时要明说，便于统计）/ v1（最初的版本；复现 2026-12-16 之前的上层结果要加 --prompt v1）。
  输出目录名只在 v2 时多一个 _promptv2（与旧目录一致）；脚本客户端不用提示词，目录名不带。
上层是任务完成的最终裁判（设计决定见 CLAUDE.md"上层（大模型）"一节开头）：汇总里把上层宣布完成的回合按两个标准分类
（两个标准都成功 / 只按状态成功 = 标准不一致 / 都失败 = 真看错），并统计上层推翻中间层信号的次数与理由（overrides）。

上层的画面：--cams 的相机（默认正面 agentview），--size 像素；每 --frame_every 步存一帧，每次调用送最近 --n_frames 帧，
最后一帧是调用时现渲染的。渲染只读仿真，不影响行为。仿真在等待回复时暂停（同步调用）。
API key 只从环境变量 OPENAI_API_KEY 读。价格（--price_in / --price_out，美元 / 百万 token）只用来估算费用，以官方价格为准。
"""
import argparse, collections, json, os, time                         # 标准库

import numpy as np                                                  # 数值计算
import torch                                                        # 策略推理
from eval_libero import load_policy                                 # 同目录：按 checkpoint 重建策略、载入 EMA 权重
from run_chain import CHAINS, REGIONS_PATH, episode_key             # 同目录：链的计划（只用来定场景和真值目标）、逐回合对照
from c3_world import HIGH_Z                                         # 同目录：酒瓶高于它算在酒架上
from cerebel.envs.libero import JOINTS, OBJECTS, LiberoGoalScene, instruction_specs
from cerebel.envs.render import VideoRecorder
from cerebel.control import LIBERO_OSC_ACTIONS, ControlAdapter
from cerebel.runtime import MAX_INSTR_STEPS, TICK_EVERY, Cerebel, Repositioner, StallDetector, run_episode
from cerebel.upper import LLMPlanner, OpenAIClient, ScriptedClient
from cerebel.upper.planner import SYSTEM_PROMPTS

DEFAULT_GOALS = {                                                   # 上层看到的目标文字（任务 3 用 LIBERO 自己的任务描述）
    "C1": "Open the middle drawer of the cabinet and turn on the stove.",
    "C2": "Turn on the stove and put the bowl on it.",
    "C3": "Put the wine bottle on the rack, then open the middle drawer of the cabinet.",
    "C4": "Turn on the stove, then open the middle drawer of the cabinet.",
}
HOLD = 10                                                           # 事件或上层决定时画面停留的帧数（0.5 秒）
FINISH_LABELS = {"both": "两个标准都成功", "state_only": "只按状态成功（标准不一致）", "neither": "都失败（真看错）",
                 "predicate_only": "只按谓词成功"}
OVERRIDE_LABELS = {"moved_on": "timeout / stalled 后改下别的技能", "finish_after": "timeout / stalled 后直接宣布完成",
                   "redo_done": "重新下达已报过 done 的技能"}
STATE_CHECKS = {                                                    # 按状态的完成判断：只替换这些指令的谓词（评估方用，上层看不到）
    "put the wine bottle on the rack": lambda st: float(st["obj_pos"][OBJECTS.index("wine_bottle_1")][2]) > HIGH_Z,
}


def finish_class(e):
    """上层宣布完成（upper_finish）的回合按两个标准（谓词、按状态）分类；其他结局返回 None。"""
    if e["finish"] != "upper_finish":
        return None
    return {(True, True): "both", (False, True): "state_only", (False, False): "neither",
            (True, False): "predicate_only"}[(e["success"], e["state_success"])]


def overrides(e):
    """上层推翻中间层信号的记录（评估方，只读上层的决定日志、调用日志和事件，不影响行为）：
      moved_on      timeout / stalled 之后改下别的技能（没有重试这一条）。包括"凭画面判断已完成"和"调换顺序"两种，
                    后者不一定是在判断完成；declared 区分它们（提示词 v2 要求推翻时明说）
      finish_after  timeout / stalled 之后直接宣布完成
      redo_done     重新下达本回合已经报过 done 的技能（不信之前的 done）
    declared = 理由里明说在推翻（含 "overrid"）。"""
    done_at = {}                                                    # 技能 → 第一次报 done 的步数
    for x in e["events"]:
        if x["kind"] == "done":
            done_at.setdefault(x["instruction"], x["step"])
    out = []
    for t in e["trace"]:
        trig = t.get("trigger")
        if t["what"] == "finish" and t.get("reason") == "upper_finish":
            trig = next((c["trigger"] for c in reversed(e["calls"]) if c["step"] == t["step"]), None)
        if t["what"] not in ("instruct", "finish") or trig is None:
            continue
        sig = next((x for x in e["events"] if x["step"] == t["step"] and x["kind"] == trig), None)
        why = t.get("reason") if t["what"] == "instruct" else t.get("why")
        kind = None
        if trig in ("timeout", "stalled") and sig is not None:
            if t["what"] == "finish":
                kind = "finish_after"
            elif t["instruction"] != sig["instruction"]:
                kind = "moved_on"
        if kind is None and t["what"] == "instruct" and done_at.get(t["instruction"], float("inf")) <= t["step"]:
            kind = "redo_done"
        if kind is not None:
            out.append({"kind": kind, "step": t["step"], "signal": trig, "skill": sig["instruction"] if sig else None,
                        "decision": t.get("instruction") or "finish", "reason": why,
                        "declared": "overrid" in (why or "").lower()})
    return out


class Eyes:
    """上层的眼睛：按需渲染画面，并每 every 步存一帧，保留最近 keep 帧。"""

    def __init__(self, scene, cams, size, every, keep=32):
        self.scene, self.cams, self.size, self.every = scene, cams, size, every
        self.buf = collections.deque(maxlen=keep)

    def render(self):
        imgs = [self.scene.render(c, self.size) for c in self.cams]   # Scene.render：已翻正
        return np.concatenate(imgs, axis=1)                         # 多个相机横向拼接

    def tick(self, step):
        if step % self.every == 0:
            self.buf.append(self.render())

    def recent(self, n):
        """最近 n 帧：缓存里的 n-1 帧 + 现在现渲染的 1 帧。"""
        old = list(self.buf)[-(n - 1):] if n > 1 else []
        return old + [self.render()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/libero/names/ep0100.pt")
    ap.add_argument("--chain", choices=tuple(CHAINS), default="C1")       # 决定场景、起点和真值目标；上层看不到计划
    ap.add_argument("--goal", default=None)                               # 上层看到的目标文字（默认见 DEFAULT_GOALS）
    ap.add_argument("--client", choices=("openai", "scripted"), default="openai")
    ap.add_argument("--model", default="gpt-6.3-astra")
    ap.add_argument("--effort", default=None)                             # 推理强度（模型支持时），如 low / medium / high
    ap.add_argument("--prompt", choices=tuple(SYSTEM_PROMPTS), default="v2")   # 上层的系统提示词版本（旧结果复现用 v1）
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--only", default=None)                               # 只跑这些回合号，逗号分隔，如 3,5,6（种子与完整运行相同）
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=MAX_INSTR_STEPS)     # 单条指令的步数上限
    ap.add_argument("--done_hold", type=int, default=10)                 # 与 run_chain 默认相同
    ap.add_argument("--reposition", action="store_true")
    ap.add_argument("--regions", default=str(REGIONS_PATH))
    ap.add_argument("--cams", default="agentview")                        # 上层的相机，逗号分隔，如 agentview,robot0_eye_in_hand
    ap.add_argument("--size", type=int, default=384)                      # 上层画面的边长（像素）
    ap.add_argument("--frame_every", type=int, default=10)                # 每几步存一帧（20 Hz 下 0.5 秒）
    ap.add_argument("--n_frames", type=int, default=4)                    # 每次调用送几帧
    ap.add_argument("--patrol_every", type=int, default=0)                # 巡检：每几次 on_tick（秒）问一次，0 = 不巡检
    ap.add_argument("--max_calls", type=int, default=20)                  # 每回合最多调用几次
    ap.add_argument("--max_instructions", type=int, default=8)            # 每回合最多下达几条指令
    ap.add_argument("--price_in", type=float, default=8.0)                # 美元 / 百万输入 token（估算用）
    ap.add_argument("--price_out", type=float, default=40.0)              # 美元 / 百万输出 token（估算用）
    ap.add_argument("--video_every", type=int, default=1)                 # 每 N 个回合录 1 个（失败的全部录）
    ap.add_argument("--compare_to", default=None)                         # run_chain 的 results.json，逐回合对照
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.client == "openai" and not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("请先设置环境变量 OPENAI_API_KEY（不要写进代码或提交）")
    # 输出目录：名字里写上所有会改变上层行为的设置（模型、推理强度、相机、移位、消抖、自定义目标），不同设置不会撞名
    name = os.path.splitext(os.path.basename(args.ckpt))[0]
    cam_tag = "" if args.cams == "agentview" else "_" + "+".join("wrist" if c == "robot0_eye_in_hand" else c
                                                                  for c in args.cams.split(","))
    tag = ((args.client if args.client == "scripted" else args.model) + (f"_{args.effort}" if args.effort else "")
           + (f"_prompt{args.prompt}" if args.client == "openai" and args.prompt != "v1" else "")
           + cam_tag + ("_repo" if args.reposition else "") + (f"_hold{args.done_hold}" if args.done_hold != 1 else "")
           + ("_goal" if args.goal else ""))
    ep_list = [int(x) for x in args.only.split(",")] if args.only else list(range(args.episodes))
    n_tag = f"only{'-'.join(map(str, ep_list))}" if args.only else f"n{args.episodes}"
    out = args.out or os.path.join(os.path.dirname(args.ckpt), f"upper_{args.chain}_{name}_{n_tag}_s{args.seed}_{tag}")
    if os.path.exists(os.path.join(out, "results.json")):           # 不覆盖已有结果；在加载模型和场景之前就检查
        raise SystemExit(f"{out} 里已有 results.json，请换一个 --out")

    policy, a, cfg, ck = load_policy(args.ckpt, dev)
    plan = [t for t, _ in CHAINS[args.chain]]
    specs = instruction_specs()
    texts = [s["text"] for s in specs]
    goal_of = {s["text"]: s["goal"] for s in specs}                  # 每条原子指令的完成谓词
    table = dict(zip(ck["instructions"], ck["instruction_embeddings"]))
    encode = lambda t: table[t]                                     # v0：查 checkpoint 里的 CLIP 向量表（按文本）
    name_emb = ck.get("name_embeddings")
    skills = [t for t in texts if t in table]                       # 技能库 = 中间层会的全部原子指令
    regions = json.load(open(args.regions))["instructions"]
    assert all(t in regions for t in skills), "起始区域文件里缺少技能库里的指令"

    k_first = texts.index(plan[0])                                  # 第一条指令的编号：决定场景、起点和种子
    scene = LiberoGoalScene(specs[k_first]["task_id"])
    if args.chain == "task3":
        final_goals, default_goal = [scene.goal_predicates], scene.task.language
    else:
        final_goals, default_goal = [goal_of[t] for t in plan], DEFAULT_GOALS[args.chain]
    goal = args.goal or default_goal
    sp = scene.control_spec                                         # 动作 1.0 对应多少米 / 弧度
    repositioner = Repositioner() if args.reposition else None
    adapter = ControlAdapter(LIBERO_OSC_ACTIONS, sp)                # 策略动作与移位的末端增量 → 环境控制命令
    max_total = 1000 - scene.settle_steps                           # LIBERO 环境 1000 步上限（含落稳的 10 步）
    client = OpenAIClient(args.model, args.effort) if args.client == "openai" else ScriptedClient(plan)
    cams = tuple(args.cams.split(","))

    os.makedirs(os.path.join(out, "videos"), exist_ok=True)
    print(f"checkpoint {args.ckpt}（epoch {ck['epoch'] + 1}）；上层 {client.name}；目标：{goal}")
    print(f"场景 {scene.task.name}；真值目标 {final_goals}；技能库 {len(skills)} 条；画面 {cams} {args.size}px，"
          f"每次 {args.n_frames} 帧（间隔 {args.frame_every} 步）；巡检 {args.patrol_every or '关'}；"
          f"移位 {'开' if repositioner else '关'}；done 消抖 {args.done_hold} 步；输出 {out}", flush=True)

    episodes, t_all = [], time.time()
    for ep in ep_list:
        t0 = time.time()
        seed = args.seed + 1000 * k_first + ep
        init = scene.init_states[ep % len(scene.init_states)]
        state = scene.reset(init, seed=seed)                        # 与 run_chain 相同的起点和设施摆放
        mid = Cerebel(policy, cfg, encode=encode, is_done=lambda t: scene.check(goal_of[t]), name_emb=name_emb,
                      stall=StallDetector(), max_instr_steps=args.max_steps, device=dev,
                      start_regions=regions, repositioner=repositioner, done_hold=args.done_hold)
        eyes = Eyes(scene, cams, args.size, args.frame_every)
        eyes.tick(0)                                                # 回合开始时的一帧
        planner = LLMPlanner(client, skills, perceive=eyes.recent, n_frames=args.n_frames, prompt=args.prompt,
                             patrol_every=args.patrol_every, max_calls=args.max_calls,
                             max_instructions=args.max_instructions)
        rec = VideoRecorder(scene, cameras=("agentview", "robot0_eye_in_hand"))
        shown = {"event": "-", "upper": "-", "n_trace": 0}

        def on_step(ev, cmds):
            eyes.tick(mid.step)
            if ev is not None:
                shown["event"] = f"{ev.kind} @ {ev.step}"
            new = planner.trace[shown["n_trace"]:]                  # 这一步里上层的新决定
            if new:
                t = new[-1]
                head = {"instruct": f"instruct ({t.get('mode')}) {t.get('instruction')}",
                        "finish": f"finish {t.get('reason')}"}.get(t["what"], t["what"])
                why = t.get("why") if t["what"] == "finish" else t.get("reason")
                shown["upper"] = (f"{head}: {why}" if why else head)[:110]
                shown["n_trace"] = len(planner.trace)
            lines = [f"goal: {goal}"[:110], f"skill: {mid.instruction}",
                     f"step {mid.step}   instr step {mid.instr_step}/{args.max_steps}",
                     f"last event: {shown['event']}", f"upper: {shown['upper']}"]
            for _ in range(HOLD if (ev is not None or new) else 1):
                rec.capture(lines, highlight=ev is not None or bool(new))

        r = run_episode(planner, mid, goal, state, seed, scene.step, adapter=adapter, tick_every=TICK_EVERY,
                        max_total_steps=max_total, on_step=on_step)
        success = all(scene.check(g) for g in final_goals)
        st = mid.state                                              # 结束状态（只读）
        state_preds = ([bool(STATE_CHECKS[t](st)) if t in STATE_CHECKS else bool(scene.check(goal_of[t])) for t in plan]
                       if args.chain != "task3" else [bool(success)])
        for _ in range(rec.fps):                                    # 结尾停留 1 秒
            rec.capture([f"goal: {goal}"[:110], f"{'SUCCESS' if success else 'FAIL'} (truth); upper: {r['finish']}",
                         f"{r['steps']} steps, {len(planner.calls)} calls"], highlight=True)
        tok_in = sum(c["usage"].get("input_tokens") or 0 for c in planner.calls)
        tok_out = sum(c["usage"].get("output_tokens") or 0 for c in planner.calls)
        tok_think = sum(c["usage"].get("reasoning_tokens") or 0 for c in planner.calls)
        e = {"episode": ep, "seed": seed, "start": f"init_states[{ep % len(scene.init_states)}]",
             "success": bool(success), "finish": r["finish"], "steps": r["steps"], "events": r["events"],
             "commands": r["commands"], "trace": planner.trace, "calls": planner.calls,
             "control": adapter.pop_stats(),                        # 适配层统计：命令数、超出 ±1 的命令数、最大绝对值
             "tokens": {"input": tok_in, "output": tok_out, "reasoning": tok_think},
             "cost_usd": round(tok_in / 1e6 * args.price_in + tok_out / 1e6 * args.price_out, 4),
             "state_success": all(state_preds),
             "end": {"predicates": [bool(scene.check(g)) for g in final_goals], "state_predicates": state_preds,
                     "eef_pos": np.round(st["eef_pos"], 4).tolist(), "objects": OBJECTS,
                     "obj_pos": np.round(st["obj_pos"], 4).tolist(), "obj_quat_xyzw": np.round(st["obj_quat"], 4).tolist(),
                     "joints": JOINTS, "fixture_qpos": np.round(st["fixture_qpos"], 4).tolist()},
             "seconds": round(time.time() - t0, 1)}
        e["finish_class"], e["overrides"] = finish_class(e), overrides(e)
        if not success or args.only or ep % args.video_every == 0:
            e["video"] = str(rec.save(os.path.join(out, "videos", f"ep{ep:02d}_{'succ' if success else 'fail'}.mp4")))
        episodes.append(e)
        instrs = [t["instruction"] for t in planner.trace if t["what"] == "instruct"]
        print(f"ep {ep:2d}  {'成功' if success else '失败'}{'' if e['state_success'] == success else '（按状态' + ('成功' if e['state_success'] else '失败') + '）'}"
              f"  上层结局 {r['finish']:<14s} {r['steps']:4d} 步  "
              f"调用 {len(planner.calls):2d} 次  ${e['cost_usd']:.3f}  {e['seconds']:.0f}s  指令 {instrs}", flush=True)

    n, k = len(episodes), sum(e["success"] for e in episodes)
    p = k / n
    print(f"\n整条任务（真值）：{k}/{n} = {p:.1%} ± {np.sqrt(p * (1 - p) / n):.1%}")
    ks = sum(e["state_success"] for e in episodes)
    print(f"按状态的成功率：{ks}/{n} = {ks / n:.1%}（"
          f"{'、'.join(STATE_CHECKS) + ' 按状态判断' if any(t in STATE_CHECKS for t in plan) else '与谓词相同'}，其余谓词不变）")
    claims = collections.Counter((e["finish"], e["success"]) for e in episodes)
    print("上层结局 × 真值：" + "；".join(f"{f} / {'成功' if s else '失败'}：{c}" for (f, s), c in sorted(claims.items())))
    claims3 = collections.Counter((e["finish"], e["success"], e["state_success"]) for e in episodes)
    print("上层结局 × 真值 × 按状态：" + "；".join(f"{f} / {'成功' if s else '失败'} / {'成功' if ss else '失败'}：{c}"
                                            for (f, s, ss), c in sorted(claims3.items())))
    fin = {c: [e["episode"] for e in episodes if e["finish_class"] == c] for c in FINISH_LABELS}
    print(f"上层宣布完成 {sum(map(len, fin.values()))} 次：" + "；".join(
        f"{FINISH_LABELS[c]} {len(v)}" + (f" {v}" if c != "both" and v else "") for c, v in fin.items() if v or c != "predicate_only"))
    ovr = [dict(o, episode=e["episode"]) for e in episodes for o in e["overrides"]]
    print(f"推翻中间层信号 {len(ovr)} 次（{len({o['episode'] for o in ovr})} 个回合）：" + "；".join(
        f"{OVERRIDE_LABELS[k]} {sum(o['kind'] == k for o in ovr)}" for k in OVERRIDE_LABELS)
          + f"；理由里明说推翻 {sum(o['declared'] for o in ovr)}")
    for o in ovr:
        print(f"  ep {o['episode']:2d} 第 {o['step']} 步 {o['signal']}（{o['skill']}）→ {o['decision']}"
              f"{'  [明说]' if o['declared'] else ''}：{o['reason']}")
    calls = [len(e["calls"]) for e in episodes]
    cost = sum(e["cost_usd"] for e in episodes)
    print(f"每回合调用 {np.mean(calls):.1f} 次（{min(calls)}~{max(calls)}）；token 输入 {sum(e['tokens']['input'] for e in episodes)}、"
          f"输出 {sum(e['tokens']['output'] for e in episodes)}（其中思考 {sum(e['tokens']['reasoning'] for e in episodes)}）；"
          f"估算 ${cost:.3f}（每回合 ${cost / n:.3f}）")
    applied = collections.Counter(c["usage"].get("effort_applied") for e in episodes for c in e["calls"])
    print(f"服务器回显的推理强度：{dict(applied)}")
    compare = None
    if args.compare_to:
        ref = {e["episode"]: e for e in json.load(open(args.compare_to))["episodes"]}
        both = [e for e in episodes if e["episode"] in ref]
        same = [e["episode"] for e in both if episode_key(e) == episode_key(ref[e["episode"]])]
        compare = {"path": args.compare_to, "n": len(both), "same": len(same),
                   "differs": [e["episode"] for e in both if e["episode"] not in same]}
        print(f"与 {args.compare_to} 逐回合对照（结局、步数、全部事件）：{len(same)}/{len(both)} 相同；不同 {compare['differs']}")
    print(f"总耗时 {time.time() - t_all:.0f}s")

    report = {"ckpt": os.path.abspath(args.ckpt), "epoch": ck["epoch"] + 1, "args": vars(args), "chain": args.chain,
              "goal": goal, "client": client.name, "skills": skills, "system_prompt": planner.system,
              "schema": planner.schema, "scene_task": scene.task.name, "final_goals": final_goals,
              "reference_plan": plan, "success_rate": p, "successes": k, "n": n,
              "state_success_rate": ks / n, "state_successes": ks,
              "upper_claims": {f"{f}|{s}": c for (f, s), c in claims.items()},
              "upper_claims_state": {f"{f}|{s}|{ss}": c for (f, s, ss), c in claims3.items()},
              "finish_classes": fin, "overrides": {k: sum(o["kind"] == k for o in ovr) for k in OVERRIDE_LABELS},
              "overrides_declared": sum(o["declared"] for o in ovr), "cost_usd": round(cost, 4),
              "compare": compare, "episodes": episodes}
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"结果已保存到 {os.path.join(out, 'results.json')}")
    scene.close()                                                   # 主动释放渲染上下文，避免退出时的 EGL 报错


if __name__ == "__main__":
    main()
"""交互模式：在终端输入自然语言目标，大模型上层指挥中间层在 LIBERO-Goal 里执行。

    python -u scripts/chat_upper.py                         # 默认中间层（A′ + 物体增强）、GPT-6.3 Astra、提示词 v2、实时窗口
    python -u scripts/chat_upper.py --no_show               # 不开窗口（比如通过 SSH 登录、没有显示器），只存视频
    python -u scripts/chat_upper.py --task_id 3 --init 7    # 用第 3 个任务的第 7 个官方初始状态作为起始场景

在终端里：
  直接输入目标（中文、英文都可以），回车执行；执行完可以接着输入下一个，场景状态会保留（抽屉开着就一直开着）。
  /reset [n]   重新开始：回到官方初始状态 n（不给 n 就沿用当前的，换一个种子）
  /state       打印仿真真值：11 条技能的完成谓词、设施关节（调试用，上层看不到）
  /help        帮助
  /quit        退出（Ctrl+D 也可以）
  执行中按 Ctrl+C：中断当前目标，场景停在中断时的状态，可以接着输入。

与 run_upper.py 的区别：
  - 没有固定的任务链，也不做真值评估；上层仍是 LLMPlanner（start / on_event / on_tick），中间层仍是 Cerebel。
  - 每个目标新建一个 LLMPlanner 和一个中间层实例（中间层的内部状态清空），仿真状态在目标之间延续。
  - 每个目标的第一条指令也检查起始区域、不在区域内就先移位（SessionCerebel）：机械臂停在上一个目标结束的地方，
    不像评估回合那样从初始姿态开始。
  - 目标文字后面附上本次会话之前的几个目标和上层的结局（--context），方便说"再开一次""换成另一个抽屉"之类的话。
  - LIBERO 默认 1000 步后必须 reset；这里把 horizon 调大（--horizon），方便连续下很多个目标。
    这与官方评估不同，只用于交互演示。
记录：runs/interactive/<时间>/session.jsonl 每个目标一行（目标、上层的决定、每次调用、费用）；videos/ 每个目标一段视频。
API key 只从环境变量 OPENAI_API_KEY 读。
"""
import argparse, json, os, select, sys, time                        # 标准库

import numpy as np                                                  # 数值计算
import torch                                                        # 策略推理
from eval_libero import load_policy                                 # 同目录：按 checkpoint 重建策略、载入 EMA 权重
from run_chain import REGIONS_PATH                                  # 同目录：起始区域文件
from run_upper import Eyes                                          # 同目录：上层的眼睛（渲染、缓存最近几帧）
from cerebel.envs.libero_goal import LiberoGoalScene, instruction_specs
from cerebel.envs.render import VideoRecorder
from cerebel.runtime import MAX_INSTR_STEPS, TICK_EVERY, Cerebel, Repositioner, StallDetector, run_episode
from cerebel.upper import LLMPlanner, OpenAIClient

HELP = """输入自然语言目标并回车，上层（GPT）会选择技能、指挥机械臂。命令：
  /reset [n]  回到官方初始状态 n（不给 n 就沿用当前的，换一个种子）
  /state      打印仿真真值（调试用，上层看不到）
  /help       显示这段帮助
  /quit       退出
执行中按 Ctrl+C 中断当前目标。"""


class SessionCerebel(Cerebel):
    """会话里的中间层：每个目标的第一条指令也检查起始区域，不在区域内就先移位。

    Cerebel 按"回合从初始状态开始"设计，回合的第一条指令不检查起始区域（runtime.set_instruction 里的 switching）。
    交互模式下每个目标接着上一个目标的结束状态做，机械臂可能停在任何地方（比如刚开完炉灶），
    第一条指令直接从这个没见过的姿态开始，策略容易走偏。这里把第一条指令也当作"切换"处理，逻辑与 runtime 里的切换完全相同。
    """

    def set_instruction(self, text, mode="new"):
        first = self.instruction is None and mode == "new"          # 这个目标的第一条指令
        super().set_instruction(text, mode)
        if first and self.start_regions is not None:
            chk = self.check_start(text)
            self.start_checks.append(chk)
            if chk["outside"] and self.repositioner is not None:
                r = self.start_regions[text]
                self.repositioning = self.repositioner.start(self.state, r["pos_mean"], r["quat_mean_xyzw"])


CJK_FONTS = ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",      # Ubuntu 的 fonts-noto-cjk
             "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
             "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",                  # fonts-wqy-microhei
             "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")


def ascii_text(s):
    """cv2.putText 只会画 ASCII：其余字符换成 ?（视频叠字和没有中文字体时用）。"""
    return s.encode("ascii", "replace").decode()


class Viewer:
    """实时窗口：正面 + 腕部相机，左上角叠加当前信息。没有显示器时自动关闭。

    OpenCV 的窗口只在调用 waitKey 时处理事件；程序停在 input() 等你输入时窗口不处理事件，
    桌面会弹出"未响应"。所以等待输入期间用 pump() 定时处理窗口事件（见 read_line）。
    中文：cv2.putText 画不了中文，找得到中文字体时用 PIL 画字，找不到就把非 ASCII 字符换成 ?。
    """

    def __init__(self, enabled, size):
        self.size, self.opened, self.font = size, False, None
        self.enabled = enabled and bool(os.environ.get("DISPLAY"))
        if enabled and not self.enabled:
            print("（没有检测到显示器，实时窗口关闭；视频照常保存）")
        if self.enabled:
            import cv2                                              # 只有开窗口时才需要
            self.cv2 = cv2
            try:
                from PIL import ImageFont
                path = next((f for f in CJK_FONTS if os.path.exists(f)), None)
                self.font = ImageFont.truetype(path, 16) if path else None
            except Exception:                                       # 没有 PIL 或字体读不了：退回 ASCII
                self.font = None

    def show(self, scene, lines):
        if not self.enabled:
            return
        cv2, sim = self.cv2, scene.env.env.sim                      # 每次重新取 sim：reset 会重建仿真
        imgs = [np.ascontiguousarray(sim.render(camera_name=c, width=self.size, height=self.size)[::-1])
                for c in ("agentview", "robot0_eye_in_hand")]
        rgb = np.concatenate(imgs, axis=1)
        if self.font is not None:                                   # PIL：能画中文，黑边白字
            from PIL import Image, ImageDraw
            pil = Image.fromarray(rgb)
            draw = ImageDraw.Draw(pil)
            for i, line in enumerate(lines):
                draw.text((8, 6 + 22 * i), line[:90], font=self.font, fill=(255, 255, 255),
                          stroke_width=2, stroke_fill=(0, 0, 0))
            img = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        else:                                                       # cv2：只画 ASCII
            img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            for i, line in enumerate(lines):
                y, t = 22 + 22 * i, ascii_text(line[:90])
                cv2.putText(img, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(img, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow("Cerebel", img)
        self.opened = True
        cv2.waitKey(1)

    def pump(self):
        """处理窗口事件（等待输入时定时调用）；发现你关掉了窗口就不再显示。"""
        if not (self.enabled and self.opened):
            return
        self.cv2.waitKey(1)
        if self.cv2.getWindowProperty("Cerebel", self.cv2.WND_PROP_VISIBLE) < 1:
            self.enabled = False
            print("\n（实时窗口已关闭，之后不再显示；视频照常保存）")

    def close(self):
        if self.enabled:
            self.cv2.destroyAllWindows()


def read_line(prompt, viewer):
    """读一行输入。开着窗口时不阻塞在 input() 上：每 50 毫秒看一次终端有没有输入，其间处理窗口事件。"""
    if not (viewer.enabled and viewer.opened):
        return input(prompt)
    print(prompt, end="", flush=True)
    while True:
        ready, _, _ = select.select([sys.stdin], [], [], 0.05)
        if ready:
            line = sys.stdin.readline()
            if line == "":                                          # Ctrl+D
                raise EOFError
            return line.rstrip("\n")
        viewer.pump()
        if not viewer.enabled:                                      # 窗口被关掉了：回到普通的 input()
            return input(prompt)


def short_line(t):
    """上层的一条决定 → 窗口和视频里的一行（英文；GPT 的理由本来就是英文）。"""
    if t["what"] == "instruct":
        return f"upper: instruct ({t.get('mode')}) {t['instruction']} - {t.get('reason', '')}"
    if t["what"] == "continue":
        return f"upper: continue - {t.get('reason', '')}"
    if t["what"] == "finish":
        return f"upper: finish ({t.get('reason')}) - {t.get('why', '')}"
    if t["what"] == "reposition":
        return f"mid: reposition -> {t.get('instruction')}"
    return f"upper: {t.get('what')}"


def compose_goal(text, history, k):
    """上层看到的目标：用户原话 + 本次会话之前 k 个目标及上层的结局（k = 0 时只有原话）。"""
    if not k or not history:
        return text
    prev = "; ".join(f'"{h["goal"]}" -> {h["finish"]}' for h in history[-k:])
    return (f"{text}\n(Earlier requests in this session, oldest first: {prev}. "
            f"The scene keeps its state between requests.)")


def trace_line(t):
    """上层的一条决定 → 终端里的一行。"""
    if t["what"] == "instruct":
        return f"  [上层] 下达：{t['instruction']}（{t.get('mode')}）— {t.get('reason', '')}"
    if t["what"] == "continue":
        return f"  [上层] 继续等待 — {t.get('reason', '')}"
    if t["what"] == "finish":
        return f"  [上层] 结束（{t.get('reason')}）— {t.get('why', '')}"
    if t["what"] == "reposition":
        return f"  [中间层] 先移到起始区域：{t.get('instruction')}"
    return f"  [上层] {t}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/libero/names_aug_objaug/ep0100.pt")   # 默认中间层：A′ + 物体增强
    ap.add_argument("--model", default="gpt-6.3-astra")
    ap.add_argument("--effort", default=None)                             # 推理强度；不给就用服务器默认（medium）
    ap.add_argument("--prompt", choices=("v1", "v2"), default="v2")       # 上层提示词版本（完成标准 B 之后默认 v2）
    ap.add_argument("--task_id", type=int, default=0)                     # 用哪个 LIBERO-Goal 任务的官方初始状态（场景布局都相同）
    ap.add_argument("--init", type=int, default=0)                        # 第几个官方初始状态
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=MAX_INSTR_STEPS)     # 单条技能的步数上限
    ap.add_argument("--max_goal_steps", type=int, default=1500)           # 单个目标最多执行多少步
    ap.add_argument("--horizon", type=int, default=100000)                # 仿真环境的步数上限（官方是 1000）
    ap.add_argument("--done_hold", type=int, default=10)
    ap.add_argument("--no_reposition", action="store_true")               # 默认开移位（上层会调换技能顺序）
    ap.add_argument("--regions", default=str(REGIONS_PATH))
    ap.add_argument("--cams", default="agentview")                        # 上层的相机，逗号分隔
    ap.add_argument("--size", type=int, default=384)                      # 上层画面的边长（像素）
    ap.add_argument("--frame_every", type=int, default=10)
    ap.add_argument("--n_frames", type=int, default=4)
    ap.add_argument("--context", type=int, default=5)                     # 目标里附上之前几个目标，0 = 不附
    ap.add_argument("--no_show", action="store_true")                     # 不开实时窗口
    ap.add_argument("--show_size", type=int, default=384)                 # 实时窗口每个相机的边长
    ap.add_argument("--price_in", type=float, default=8.0)                # 美元 / 百万输入 token（估算用）
    ap.add_argument("--price_out", type=float, default=40.0)              # 美元 / 百万输出 token（估算用）
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("请先设置环境变量 OPENAI_API_KEY（不要写进代码或提交）")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------- 中间层与场景（构造方式与 run_upper.py 相同）----------------
    policy, a, cfg, ck = load_policy(args.ckpt, dev)
    specs = instruction_specs()
    goal_of = {s["text"]: s["goal"] for s in specs}                  # 每条原子指令的完成谓词
    table = dict(zip(ck["instructions"], ck["instruction_embeddings"]))
    encode = lambda t: table[t]                                     # v0：查 checkpoint 里的 CLIP 向量表
    name_emb = ck.get("name_embeddings")
    skills = [s["text"] for s in specs if s["text"] in table]       # 技能库 = 中间层会的全部原子指令
    regions = json.load(open(args.regions))["instructions"]
    scene = LiberoGoalScene(args.task_id)
    ctrl = scene.env.env.robots[0].controller
    repositioner = None if args.no_reposition else Repositioner(pos_scale=float(ctrl.output_max[0]),
                                                                rot_scale=float(ctrl.output_max[3]))
    client = OpenAIClient(args.model, args.effort)
    cams = tuple(args.cams.split(","))
    viewer = Viewer(not args.no_show, args.show_size)

    out = args.out or os.path.join("runs", "interactive", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(os.path.join(out, "videos"), exist_ok=True)
    log_path = os.path.join(out, "session.jsonl")

    def reset(init_idx, seed):
        st = scene.reset(scene.init_states[init_idx % len(scene.init_states)], seed=seed)
        robo = scene.env.env                                        # robosuite 层的环境：step 时按它的 horizon 判断结束
        if hasattr(robo, "horizon"):
            robo.horizon = args.horizon                             # reset 不会改回 horizon，这里每次设一遍保险
        else:
            print("（警告：没找到 horizon 属性，累计 1000 步后需要 /reset）")
        return st

    session = {"init": args.init, "seed": args.seed, "n_resets": 0, "steps": 0, "cost": 0.0, "n_goals": 0}
    state = reset(session["init"], session["seed"])
    history = []                                                    # 本次会话的目标与结局（给 --context 用）
    print(f"\nCerebel 交互模式｜中间层 {args.ckpt}（epoch {ck['epoch'] + 1}）｜上层 {client.name}，提示词 {args.prompt}")
    print(f"场景：{scene.task.name} 的初始状态 {session['init']}｜技能库 {len(skills)} 条｜记录 {out}")
    print(HELP)

    while True:
        try:
            print()
            text = read_line("> ", viewer).strip()
        except EOFError:                                            # Ctrl+D
            break
        except KeyboardInterrupt:                                   # 在提示符处按 Ctrl+C：不退出
            print("\n（输入 /quit 退出）")
            continue
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/help":
            print(HELP)
            continue
        if text.startswith("/reset"):
            parts = text.split()
            if len(parts) > 1 and parts[1].isdigit():
                session["init"] = int(parts[1])
            session["n_resets"] += 1
            seed = args.seed + 1000 * session["n_resets"]           # 每次 reset 换一个种子（设施摆放随之变化）
            state = reset(session["init"], seed)
            session["steps"] = 0
            history.clear()
            print(f"已重置：初始状态 {session['init'] % len(scene.init_states)}，种子 {seed}；会话上下文已清空")
            continue
        if text == "/state":
            done = [t for t in skills if scene.check(goal_of[t])]
            fx = np.round(np.asarray(state["fixture_qpos"]), 3).tolist() if state is not None else None
            print("仿真真值（调试用，上层看不到）：")
            print(f"  已成立的技能谓词：{done if done else '无'}")
            print(f"  设施关节 [上抽屉, 中抽屉, 下抽屉, 旋钮]：{fx}")
            continue
        if text.startswith("/"):
            print("不认识的命令，输入 /help 查看")
            continue

        # ---------------- 执行一个目标 ----------------
        session["n_goals"] += 1
        k = session["n_goals"]
        goal = compose_goal(text, history, args.context)
        seed = args.seed * 1000 + k                                 # 每个目标一个种子（中间层扩散采样）
        mid = SessionCerebel(policy, cfg, encode=encode, is_done=lambda t: scene.check(goal_of[t]), name_emb=name_emb,
                      stall=StallDetector(), max_instr_steps=args.max_steps, device=dev,
                      start_regions=regions, repositioner=repositioner, done_hold=args.done_hold)
        eyes = Eyes(scene, cams, args.size, args.frame_every)
        eyes.tick(0)
        planner = LLMPlanner(client, skills, perceive=eyes.recent, n_frames=args.n_frames, prompt=args.prompt)
        rec = VideoRecorder(scene, cameras=("agentview", "robot0_eye_in_hand"))
        shown = {"n": 0, "upper": "-", "event": "-"}

        def flush_trace():                                          # 把上层还没打印的决定打印出来
            for t in planner.trace[shown["n"]:]:
                print(trace_line(t), flush=True)
                shown["upper"] = short_line(t)                      # 窗口和视频里用英文的一行
            shown["n"] = len(planner.trace)

        def on_step(ev, cmds):
            eyes.tick(mid.step)
            if ev is not None and ev.kind != "reposition":          # 先打印事件，再打印上层对它的回应
                print(f"  [中间层] {ev.kind}（第 {ev.step} 步，这条技能第 {ev.instr_step} 步）：{ev.instruction}", flush=True)
                shown["event"] = f"{ev.kind} @ {ev.step}"
            flush_trace()
            lines = [f"goal: {text}"[:90], f"skill: {mid.instruction}",
                     f"step {mid.step}   skill step {mid.instr_step}/{args.max_steps}",
                     f"event: {shown['event']}", shown["upper"][:90]]
            vid_goal = text if text.isascii() else f"goal #{k} (see session.jsonl)"   # 视频叠字只能画 ASCII
            rec.capture([ascii_text(l) for l in [f"goal: {vid_goal}"[:90]] + lines[1:]], highlight=ev is not None)
            viewer.show(scene, lines)

        t0 = time.time()
        print(f"  （执行中，Ctrl+C 中断）", flush=True)
        try:
            r = run_episode(planner, mid, goal, state, seed, scene.step, tick_every=TICK_EVERY,
                            max_total_steps=args.max_goal_steps, on_step=on_step)
            finish, steps = r["finish"], r["steps"]
        except KeyboardInterrupt:
            finish, steps = "interrupted", getattr(mid, "step", 0)
            print("\n  已中断，场景停在当前状态")
        flush_trace()
        viewer.show(scene, [f"goal: {text}"[:90], f"finished: {finish}", shown["upper"][:90],
                            "waiting for the next goal in the terminal"])                # 结束画面，等待输入时一直显示
        state = getattr(mid, "state", None) or state                # 下一个目标从这里接着做
        session["steps"] += steps
        why = next((t.get("why") for t in reversed(planner.trace) if t["what"] == "finish"), "")
        tok_in = sum(c["usage"].get("input_tokens") or 0 for c in planner.calls)
        tok_out = sum(c["usage"].get("output_tokens") or 0 for c in planner.calls)
        cost = tok_in / 1e6 * args.price_in + tok_out / 1e6 * args.price_out
        session["cost"] += cost
        video = str(rec.save(os.path.join(out, "videos", f"goal{k:02d}.mp4"))) if steps else None
        print(f"[结束] {finish}｜{steps} 步，{time.time() - t0:.0f} 秒｜调用 {len(planner.calls)} 次，"
              f"${cost:.3f}（本次会话 ${session['cost']:.3f}）" + (f"｜视频 {video}" if video else ""))
        history.append({"goal": text, "finish": finish})
        with open(log_path, "a") as f:                              # 每个目标一行，随时可以中途查看
            f.write(json.dumps({"time": time.strftime("%H:%M:%S"), "goal": text, "goal_sent": goal, "finish": finish,
                                "why": why, "steps": steps, "seed": seed, "trace": planner.trace,
                                "calls": planner.calls, "cost_usd": round(cost, 4), "video": video},
                               ensure_ascii=False) + "\n")

    viewer.close()
    scene.close()
    print(f"会话结束：{session['n_goals']} 个目标，估算 ${session['cost']:.3f}；记录在 {out}")


if __name__ == "__main__":
    main()
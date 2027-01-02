"""平时用的入口：用平常的话指挥机械臂。上层模型听懂了，一句一句指挥新的中间层去做。手在动的时候也能打字，一开口手先停。要联网叫模型，不想联网的用 chat_entry.py。

    python -u scripts/chat_model.py                    # 开实时窗口，录像；放完先退开的时候看一眼肘
    python -u scripts/chat_model.py --no_show          # 不开窗口（比如通过 SSH 登录、没有显示器）
    python -u scripts/chat_model.py --no_look          # 不看那一眼
    python -u scripts/chat_model.py --usd 30 --calls 2500      # 平时这本账累计到多少美元、多少次就停，默认 20 美元、1500 次；先到哪条算哪条
    python -u scripts/chat_model.py --lift "额度充好了"          # 只放开停住的账，不开场：鉴权失败、额度用完、模型名变了，查清以后用，后面写查清了什么
    python -u scripts/chat_model.py --fake             # 不联网，用假的上层走一遍，看看这一套通不通

随便说，中文英文都行，比如“把酒收到柜顶，然后碗搁灶上”。整句就是下面这几个词的不经过上层，当场管用：
  停（停下、停一下、停住、别动、先别动、等一下、等等、stop、wait）    取消    继续    重来    退出
别的话都交给上层：听到的那一刻手先停住，上层想两三秒，再说接着做、换一样，还是取消。上层问“放到哪儿”就接着回答它。
“重来”= 场景复位，起点不变，种子加 1000。Ctrl+D = 说“退出”。Ctrl+C：停、取消按过的等真的停下，最多再走几步，这一轮存好再走；还没回来的问题直接作废；再按一次硬断，这一轮不存。
连不上、次数用满、锁住了，程序会自己说。能做的只有 12 句，见 docs/gen2/upper_direct.md 第 3.1 节；怎么听话、有什么限制见 docs/runtime.md 和那一份专题。

API key 只由 openai 库从环境变量 OPENAI_API_KEY 读，不打印、不记。发出去的只有说的话、中间层回的话和仿真画面。一个目标大约叫 3～4 次、5～7 美分。
每发一次都记在平时这本账上（runs/interactive/till，--till 换一本），照官方单价估；累计到 1,500 次（--calls）或者 20 美元（--usd）就不再发，先到哪条算哪条；开场会说缺哪条、至少调到多少，两条都够了自己放开。封存的账（runs/gen2_upper、runs/gen2_upper_fix 里的）不许写，指到那里就不启动。
因为鉴权失败、额度用完、模型名变了停住的，查清以后用上面的 --lift 放开，不要 key；次数、钱到顶的它不管。模型名真的换了的，放开只够再叫一次，回来的还是新名字又会停：要接着用，就用 --till 另开一本账，次数和钱从零算。
录像的每一帧都留在内存里，两个相机一分钟约 450 MiB，到这一轮结束才写盘；玩得久就加 --no_video。
记录：runs/interactive/<时间>_model/：session.jsonl 每轮一行（听到的、回的、上层每次怎么问怎么答、下达的、报的事）；round<n>.npz 逐步的命令和手的位置；videos/ 每轮一段录像；memory/ 口令和卡片。
"""
import argparse
import json
import math
import os
import queue
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

from cerebel.config import ROOT
from cerebel.evaluation import upper_flow as uf
from cerebel.evaluation.entry_rig import Steps, drive, quit_first, teach
from cerebel.upper.director import AGAIN, QUIT, Director

CJK_FONTS = ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")
CAMS = ("agentview", "robot0_eye_in_hand")
THINK = 1.5                                                         # 假的上层想几秒
TILL, CALLS, USD = "runs/interactive/till", 1500, 20.0              # 平时用的那本账；累计几次、多少美元就停
SEALED = ("runs/gen2_upper", "runs/gen2_upper_fix")                 # 已经封存的，里面的账不许写
RENAMED = "名字要是真的换了，放开只够再叫一次；要接着用，就用 --till 另开一本账，次数和钱从零算"
CHECK = {uf.AUTH: "鉴权失败", uf.QUOTA: "额度用完", uf.MODEL_CHANGED: "模型名变了"}      # 要人查清的停因；别的两种是次数、钱到顶


def safe_till(path):
    """账放在哪。先解析成真路径，落在封存的目录里就不启动；里头的文件是软链接指过去的也算。
    挡两道：这个工作树里的那两个目录（连它们的软链接），和名字里有连着的 runs/gen2_upper、runs/gen2_upper_fix 的：从别的工作树起的、ROOT 换过的，也认得出来。"""
    path = Path(ROOT) / path                                        # 给的是绝对路径就用它自己
    for p in (path, path / "till.jsonl", path / "lock", *(path / f"slot{i:02d}" for i in range(uf.SLOTS))):
        real = p.resolve()
        for x in SEALED:
            home = (Path(ROOT) / x).resolve()
            if home == real or home in real.parents or Path(x).parts in zip(real.parts, real.parts[1:]):
                raise SystemExit(f"账指到了 {real}，{x} 已经封存，不许写：换一个 --till")
    return path


def raise_to(till, x):
    """照实际余量，两条停线要调哪条、至少调到多少，才够再叫一次最贵的；都够是空。"""
    short = till.short(x)
    return [f"次数用了 {x['calls']}，不够再叫一次：--calls 至少 {x['calls'] + 1}"] * (uf.CALLS_UP in short) + [f"钱用了约 {x['usd'] / 1e6:.2f} 美元，不够再叫一次最贵的：--usd 至少 {math.ceil((x['usd'] + x['worst']) / 1e4) / 100:.2f}"] * (uf.USD_UP in short)


def open_till(path, usd, calls=CALLS):
    """→ 账。只因为次数、钱到顶停住过，而这次的两条停线又都够用的，放开；别的原因停住的不动。还停着就说该怎么办。"""
    till = uf.Till(safe_till(path), calls=calls, usd=round(usd * 1e6))
    _, _, x = till.reopen("停线调高了")
    todo = [f"{CHECK[s]}：查清以后用 --lift 为什么 放开" for s in x["stops"] if s in CHECK] + raise_to(till, x)
    print(f"账上用了 {x['calls']} 次，约 {x['usd'] / 1e6:.2f} 美元；累计到 {till.calls:,} 次或者 {usd:g} 美元就停（{till.folder}）" + (f"；已经停住了：{x['stops']}，不会再叫模型。{'；'.join(todo)}" if x["stops"] else ""), flush=True)
    return till


def lift_till(path, why, usd, calls=CALLS):
    """--lift：人查清以后，只放开账，不开场。why：查清了什么，记在账上。只因为次数、钱停住的不归它管。"""
    if not why.strip():
        raise SystemExit("--lift 后面要写查清了什么，不许空着")
    path = safe_till(path)
    if not (path / "till.jsonl").exists():
        raise SystemExit(f"{path} 里没有账，什么都没有写")
    till = uf.Till(path, calls=calls, usd=round(usd * 1e6))
    was, done, x = till.reopen(why.strip(), by_hand=True)
    if done:
        print(f"放开了：原来停在 {was['stops']}，现在 {x['stops'] or '没有停着'}（{till.folder}）" + "".join(f"。{s}" for s in [RENAMED] * (uf.MODEL_CHANGED in was["stops"]) + raise_to(till, x)), flush=True)
    elif was["stops"]:
        raise SystemExit(f"停在 {was['stops']}，只是次数、钱到顶，--lift 不管，什么都没有写。" + ("；".join(raise_to(till, x)) or "照这次的停线已经够了，照常开场就会自己放开"))
    else:
        print(f"账没有停着，什么都没有写（{till.folder}）", flush=True)


class Printer:
    """印字另开一条线，照先后排队印：终端卡住的时候，说话的、走路的都不用等它。write：往哪儿印。"""

    def __init__(self, write=None):
        self.write, self.line = write or (lambda text: print(text, flush=True)), queue.SimpleQueue()
        self.t = threading.Thread(target=self._go, daemon=True)
        self.t.start()

    def __call__(self, text):
        self.line.put(text)

    def _go(self):
        for text in iter(self.line.get, None):
            self.write(text)

    def close(self, wait=2.0):
        """收工：等它印完，最多等 wait 秒。"""
        self.line.put(None)
        self.t.join(wait)


class Viewer:
    """实时窗口：正面和腕部相机，叠几行字。没有显示器、没有中文字体都照样能用。关掉窗口不影响继续做。照 chat_entry.py。"""

    def __init__(self, enabled, size):
        self.size, self.opened, self.enabled, self.font = size, False, enabled and bool(os.environ.get("DISPLAY")), None
        if enabled and not self.enabled:
            print("（没有检测到显示器，不开窗口）", flush=True)
        if self.enabled:
            import cv2
            from PIL import ImageFont
            path = next((f for f in CJK_FONTS if os.path.exists(f)), None)
            self.cv2, self.font = cv2, ImageFont.truetype(path, 16) if path else None

    def show(self, scene, lines):
        if not self.enabled:
            return
        if self.opened and self.cv2.getWindowProperty("Cerebel", self.cv2.WND_PROP_VISIBLE) < 1:
            self.enabled = False
            print("（窗口关了，之后不再显示）", flush=True)
            return
        from PIL import Image, ImageDraw
        pil = Image.fromarray(np.concatenate([scene.render(c, self.size) for c in CAMS], axis=1))
        draw = ImageDraw.Draw(pil)
        for i, line in enumerate(lines):
            draw.text((8, 6 + 22 * i), line if self.font else line.encode("ascii", "replace").decode(), font=self.font, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        self.cv2.imshow("Cerebel", self.cv2.cvtColor(np.asarray(pil), self.cv2.COLOR_RGB2BGR))
        self.cv2.waitKey(1)
        self.opened = True

    def close(self):
        if self.enabled and self.opened:
            self.cv2.destroyAllWindows()


def reader(up, lines):
    """读字的线程：控制词当场按，别的话先让手停住，再交给上层。"""
    line = ""
    for line in lines:
        if line.strip():
            up.hear(line.rstrip("\n"))
    if up.understand(line) != "quit":
        up.hear(QUIT)                                               # Ctrl+D，或者输入关了


class Stub:
    """--fake：假的上层，只会照最简单的意思答，看这一套通不通用的。"""

    def ask(self, system, history, text, images, schema, tag):
        time.sleep(THINK)
        can = schema["properties"]["say"]["enum"]
        want = "继续" if "继续" in can else "放到炉子" if "放到炉子" in can else "拿起碗，放到炉子" if "拿起碗，放到炉子" in can and "手退开了" not in text else ""
        a = {"say": want, "state": "working" if want else "done", "asks": "nothing", "to_person": "（假的上层）" + (want or "碗在炉子上了")}
        return uf.Answer(json.dumps(a, ensure_ascii=False), None, THINK, 0.0, ())


def session(scene, kit, outlet, lines, out, *, init=0, seed=0, look=False, hz=20.0, viewer=None, video=True, info=None, horizon=100_000, catch=True, write=None):
    """一轮接一轮，直到退出。lines：人打的字，一行一行给。scene：真场景，这里包上报肘的那层。write：往哪儿印，不给就印到屏幕。→ 走了几轮。"""
    put = Printer(write)
    try:
        return _session(put, scene, kit, outlet, lines, out, init, seed, look, hz, viewer, video, info, horizon, catch)
    finally:
        put.close()


def _session(put, scene, kit, outlet, lines, out, init, seed, look, hz, viewer, video, info, horizon, catch):
    sc, root, desk, last = uf.SoftSlack(scene), teach(out / "memory"), uf.Phone(outlet, "demo"), {"text": ""}

    def show(r):
        """中间层回的一句 → 屏幕上一行。"""
        last["text"] = r["text"]
        put(f"[{r['step']:>5} 步] {r['text']}")

    def voice(r):
        last["text"] = f"{r['who']}：{r['text']}"
        put(f"[{r['step']:>5} 步] {r['who']}说：{r['text']}")
    up, n, marks = None, 0, (0, 0, 0, 0, 0)                         # marks：听到的、回的、问的、说给人的、按停的，写到第几条了
    while True:
        s = seed + 1000 * n
        n += 1
        state = sc.reset(scene.init_states[init % len(scene.init_states)], seed=s)
        rig, fit = uf.assemble(kit, sc, root, lambda t: sc.check(kit.goals[t]), state, look=look)
        frames = uf.Frames(sc)
        if up is None:                                              # 只有一个，一直用到退出：没轮到的话不丢
            up = Director(rig.words, uf.SAID, desk, frames, out=show, voice=voice)
            if catch:
                signal.signal(signal.SIGINT, quit_first(up))
        uf.one_lock(rig, up)                                        # 每一轮的中间层都是新的，交出去以前接好
        if n == 1:
            threading.Thread(target=reader, args=(up, lines), daemon=True).start()
        up.look, up.frames = lambda r=rig: uf.look_of(r), frames
        desk.drop()                                                 # 上一轮还没回来的问题不等了
        frames.tick(0)
        steps, rec, due = Steps(rig, state), None, [time.monotonic()]
        if video:
            from cerebel.envs.render import VideoRecorder
            rec = VideoRecorder(sc, cameras=CAMS)
        put(f"\n——第 {n} 轮：初始状态 {init % len(scene.init_states)}，种子 {s}；放完先退开{'，看一眼肘' if fit['got'] == uf.elbow_flow.LOOK else '：照现在的走法'}" + (f"（要看，可是{uf.WHY[fit['why']]}）" if fit["why"] else "") + "。说吧——")

        def on_step(k, now):
            steps.add(now)
            frames.tick(k)
            if rec is not None:
                w = rig.mid.ex.where()
                rec.capture([f"round {n}  step {k}", f"doing: {(w['doing'] or '-').encode('ascii', 'replace').decode()}  {rig.mid.mode}"])
            if viewer is not None:
                viewer.show(sc, [f"第 {n} 轮  第 {k} 步" + ("  上层在想" if up.out_q is not None else ""), last["text"]])
            due[0] = max(due[0] + 1 / hz, time.monotonic())
            time.sleep(max(0.0, due[0] - time.monotonic()))

        r = drive(rig, up, sc, state, s, on_step=on_step, max_steps=horizon - 20)
        old, marks = marks, (*up.so_far(), len(up.asks), len(up.voiced), len(up.halts))
        some = {k: v[a:b] for k, v, a, b in zip(("heard", "told", "asks", "voiced", "halts"), (up.heard, up.told, up.asks, up.voiced, up.halts), old, marks)}
        row = {"round": n, "seed": s, "init": init, "fit": fit, **some, **{k: r[k] for k in ("commands", "events", "layer", "issued", "steps", "finish", "lock", "lifts", "start_checks")}, "slack_failed": sc.slack_failed, "hz": hz, **{k: (info or {}).get(k) for k in ("git_commit", "git_dirty", "ckpt_sha256", "ema")}}
        steps.save(out / f"round{n}.npz")
        with open(out / "session.jsonl", "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if rec is not None and r["steps"]:
            rec.save(str(out / "videos" / f"round{n}.mp4"))
        if r["finish"] != AGAIN:
            return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task_id", type=int, default=None)            # 用哪个任务的官方初始状态（布局都相同），默认和打字的入口同一个
    ap.add_argument("--init", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--look", action="store_true")                  # 现在默认就看，留着不报错
    ap.add_argument("--no_look", action="store_true")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--hz", type=float, default=20.0)
    ap.add_argument("--horizon", type=int, default=100_000)         # 仿真的步数上限（官方是 1,000 步，走到会报错）
    ap.add_argument("--no_show", action="store_true")
    ap.add_argument("--no_video", action="store_true")
    ap.add_argument("--show_size", type=int, default=384)
    ap.add_argument("--till", default=TILL)
    ap.add_argument("--usd", type=float, default=USD)
    ap.add_argument("--calls", type=int, default=CALLS)
    ap.add_argument("--lift", default=None, metavar="为什么")       # 只放开账，不开场
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import cerebel
    if Path(cerebel.__file__).resolve().parents[2] != Path(__file__).resolve().parents[1]:
        raise SystemExit("导入的 cerebel 不是这个工作树里的：先设 PYTHONPATH=这里的 src")
    if a.lift is not None:                                          # 空着的也要走到这里去拒，不许当成开场
        return lift_till(a.till, a.lift, a.usd, a.calls)
    if not a.fake and not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("请先设置环境变量 OPENAI_API_KEY（不要写进代码或提交），或者加 --fake 不联网走一遍")
    till = None if a.fake else open_till(a.till, a.usd, a.calls)    # 账不对就不启动，什么都还没有建
    out = Path(a.out or f"runs/interactive/{time.strftime('%Y%m%d_%H%M%S')}_model")
    if (out / "session.jsonl").exists():
        raise SystemExit(f"{out} 里已经有记录，不覆盖")
    out.mkdir(parents=True, exist_ok=True)
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import batch
    from cerebel.evaluation.pickwait_design import SCENE
    outlet = Stub() if a.fake else uf.Outlet(till, "demo")
    kit, specs, info = batch.rig()
    scene = LiberoGoalScene(specs[SCENE if a.task_id is None else a.task_id]["task_id"], horizon=a.horizon)
    viewer = Viewer(not a.no_show, a.show_size)
    try:
        session(scene, kit, outlet, sys.stdin, out, init=a.init, seed=a.seed, look=not a.no_look, hz=a.hz, viewer=viewer, video=not a.no_video, info=info, horizon=a.horizon)
    except KeyboardInterrupt:
        print("\n硬断了，这一轮没有存", flush=True)
    viewer.close()
    scene.close()
    if till is not None:
        x = till.told()
        print(f"账上一共发了 {x['calls']} 次，估 {x['usd'] / 1e6:.2f} 美元" + (f"；停住了：{x['stops']}" if x["stops"] else ""), flush=True)
    print(f"结束，记录在 {out}", flush=True)


if __name__ == "__main__":
    main()

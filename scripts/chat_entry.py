"""新入口：在终端里打字，机械臂听着做；手在动的时候也能打字，随时能停。不联网，不调用大模型，不读 API key。

    python -u scripts/chat_entry.py                    # 开实时窗口，录像
    python -u scripts/chat_entry.py --no_show          # 不开窗口（比如通过 SSH 登录、没有显示器）
    python -u scripts/chat_entry.py --init 7           # 用第 7 个官方初始状态作为起点

听得懂的话（行首行尾的空白和标点不管）：
  停（停下、停一下、停住）    取消    继续    换成…（后面接地方名或者下面的短句）    重来    退出
  备餐                        拿起碗，问你放哪儿，放好，打开炉子
  炉子、柜顶、盘子            它问放哪儿的时候回答；没问就先说，它记着
  拿起碗；放到炉子、放到柜顶、放到盘子；只放到炉子、只放到柜顶、只放到盘子；打开炉子；打开中层抽屉；打开上层抽屉；
  把碗放进上层抽屉；把酒瓶放到柜顶；把酒瓶放到酒架；把盘子推到炉子前；把奶酪放进碗里
停、取消不排队，马上按；别的话一步处理一句。"重来"= 场景复位，起点不变，种子加 1000。Ctrl+D = 说"退出"，排队，轮到才走。
Ctrl+C 不排队：前面没轮到的话作废，后来的话不接，停、取消按过的等真的停下，最多再走 3 步，这一轮存好再走；再按一次 Ctrl+C 硬断，这一轮不存。
怎么听话、有什么限制见 docs/runtime.md。装配在 evaluation/entry_rig.py，传话在 upper/relay.py。

录像的每一帧都留在内存里，两个相机一分钟约 450 MiB，到这一轮结束才写盘；玩得久就加 --no_video。

记录：runs/interactive/<时间>_entry/：session.jsonl 每轮一行（听到的、回的、下达的、报的事）；round<n>.npz 逐步的命令和手的位置；videos/ 每轮一段录像；memory/ 口令和卡片。
"""
import argparse
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

from cerebel.envs.libero import LiberoGoalScene
from cerebel.envs.render import VideoRecorder
from cerebel.evaluation import batch
from cerebel.evaluation.entry_rig import Steps, assemble, drive, quit_first, teach
from cerebel.evaluation.pickwait_design import SCENE
from cerebel.upper.relay import AGAIN, QUIT, Relay

CJK_FONTS = ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")
CAMS = ("agentview", "robot0_eye_in_hand")


class Viewer:
    """实时窗口：正面和腕部相机，叠几行字。没有显示器、没有中文字体都照样能用。关掉窗口不影响继续做。"""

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


def reader(relay):
    """读字的线程：停、取消当场按，别的排队。"""
    line = ""
    for line in sys.stdin:
        if line.strip():
            relay.say(line.rstrip("\n"))
    if relay.words.parse(line)[0] != "quit":
        relay.say(QUIT)                                             # Ctrl+D，或者输入关了


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task_id", type=int, default=None)            # 用哪个任务的官方初始状态（布局都相同），默认和实验同一个
    ap.add_argument("--init", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hz", type=float, default=20.0)               # 最快每秒几步；不然手做完了，人还没打完字
    ap.add_argument("--horizon", type=int, default=100000)          # 仿真的步数上限（官方是 1,000 步，走到会报错）
    ap.add_argument("--no_show", action="store_true")
    ap.add_argument("--no_video", action="store_true")
    ap.add_argument("--show_size", type=int, default=384)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or f"runs/interactive/{time.strftime('%Y%m%d_%H%M%S')}_entry")
    if (out / "session.jsonl").exists():
        raise SystemExit(f"{out} 里已经有记录，不覆盖")
    out.mkdir(parents=True, exist_ok=True)
    kit, specs, info = batch.rig()
    scene = LiberoGoalScene(specs[SCENE if a.task_id is None else a.task_id]["task_id"], horizon=a.horizon)
    root, viewer = teach(out / "memory"), Viewer(not a.no_show, a.show_size)
    last = {"text": ""}

    def show(r):
        """一条回话 → 屏幕上一行。"""
        last["text"] = r["text"]
        print(f"[{r['step']:>5} 步] {r['text']}", flush=True)

    relay, n, marks = None, 0, (0, 0)                               # marks：听到的、回的，写到第几条了（复位那会儿说的也不丢）
    try:
        while True:
            seed = a.seed + 1000 * n                                # 第一轮就是给的种子，每重来一次加 1000
            n += 1
            state = scene.reset(scene.init_states[a.init % len(scene.init_states)], seed=seed)
            rig = assemble(kit, scene, root, lambda s: scene.check(kit.goals[s]))
            if relay is None:                                       # 传话的只有一个，一直用到退出：票号不重，没轮到的话不丢
                relay = Relay(rig.words, out=show)
                signal.signal(signal.SIGINT, quit_first(relay))
                threading.Thread(target=reader, args=(relay,), daemon=True).start()
            steps, rec, due = Steps(rig, state), None if a.no_video else VideoRecorder(scene, cameras=CAMS), [time.monotonic()]
            print(f"\n——第 {n} 轮：初始状态 {a.init % len(scene.init_states)}，种子 {seed}。说吧（比如“备餐”）——", flush=True)

            def on_step(k, now):
                steps.add(now)
                lines = [f"第 {n} 轮  第 {k} 步", last["text"]]
                if rec is not None:
                    w = rig.mid.ex.where()
                    rec.capture([f"round {n}  step {k}", f"doing: {(w['doing'] or '-').encode('ascii', 'replace').decode()}  {rig.mid.mode}"])
                viewer.show(scene, lines)
                due[0] = max(due[0] + 1 / a.hz, time.monotonic())
                time.sleep(max(0.0, due[0] - time.monotonic()))

            r = drive(rig, relay, scene, state, seed, on_step=on_step)
            (i, j), marks = marks, relay.so_far()
            row = {"round": n, "seed": seed, "init": a.init, "heard": relay.heard[i: marks[0]], "told": relay.told[j: marks[1]], **{k: r[k] for k in ("commands", "events", "layer", "issued", "steps", "finish", "lock", "lifts")}, "git_commit": info["git_commit"], "git_dirty": info["git_dirty"], "ckpt_sha256": info["ckpt_sha256"], "ema": info["ema"], "hz": a.hz}
            steps.save(out / f"round{n}.npz")
            with open(out / "session.jsonl", "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if rec is not None and r["steps"]:
                rec.save(str(out / "videos" / f"round{n}.mp4"))
            if r["finish"] != AGAIN:
                break
    except KeyboardInterrupt:
        print("\n硬断了，这一轮没有存", flush=True)
    viewer.close()
    scene.close()
    print(f"结束，记录在 {out}", flush=True)


if __name__ == "__main__":
    main()

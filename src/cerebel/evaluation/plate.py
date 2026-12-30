"""看图认盘子（V）的接线：照旧记录把画面重画出来，一帧一帧喂给眼睛的进程，把它报的和裁判要用的存成一局一个文件；另有当场拍要用的真跑（设计见 docs/gen2/plate.md 第 4 节和登记）。只摆、只画，不推进物理；真跑只有当场拍那一批。没有任何入口用它。

    stage = Stage(); stage.open(t)                  # 复位，照旧记录摆设施
    shot = stage.shoot(n)                           # 第 n 帧：摆、刷新、拍、读真盘子在哪
    link = Link(finder, log)                        # 另起一个眼睛的进程
    arrays = watch(stage, link, t)                  # 一整局先画完放在内存里，再一帧一帧喂
    live(scene, kit, specs, t)                      # 当年的程序、当年的种子
真盘子、真轮廓只留在这个进程里；送给眼睛的只有图、深度、标定、名字，圈好档的第 0 帧另送一次真轮廓。送过哪几样都记进每一局。
"""
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter

import numpy as np

from cerebel.evaluation import plate_design as pd
from cerebel.perception.place import get, put

LAYERS = ("plate_1", "akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "cabinet", "stove", "rack", "robot", "table", "other")      # 圈落在谁身上，分这几样数
PLATE = LAYERS.index(pd.THING)


def digest(a):
    """数组的摘要：sha256 的前 16 位；类型、形状也算进去。"""
    a = np.ascontiguousarray(a)
    return hashlib.sha256(f"{a.dtype.str}{a.shape}".encode() + a.tobytes()).hexdigest()[:16]


def staged(flat, cell, n, at, back=None):
    """第 n 帧该摆成的整份仿真状态。at：盘子的七个数、六个速度在里面从哪起；back：放回时那七个数。拿走 = 往下挪 DEEP 米。"""
    f, (q, v) = np.array(flat[n]), at
    if cell == pd.NONE or cell == pd.GONE and pd.AWAY <= n < pd.BACK:
        f[q + 2] -= pd.DEEP
    elif cell == pd.GONE and n >= pd.BACK:
        f[q:q + 7], f[v:v + 6] = back, 0.0
    return f


def edges(mask):
    """外框，按像素的边算：[最左列, 最上行, 最右列 + 1, 最下行 + 1]；没有像素是空值。"""
    r, c = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    return np.array([c[0], r[0], c[-1] + 1, r[-1] + 1], float) if len(r) else np.full(4, np.nan)


def overlap(a, b):
    """两个框的交并比，双精度；有一个没有就是 0。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return 0.0
    w = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0).prod()
    return float(w / ((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - w))


def junk(seed, shape):
    """乱码：一张彩色、一张深度。"""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (*shape, 3), np.uint8), rng.uniform(0.3, 3.0, shape).astype(np.float32)


class Stage:
    """一个场景反复用；每一局先复位。"""

    def __init__(self, substeps=False):
        from cerebel.envs.libero import LiberoGoalScene
        self.scene, self.cam = LiberoGoalScene(pd.TASK, substeps=substeps), None      # 真跑的时候照当年开着子步记录

    def open(self, t):
        from cerebel.envs.libero.camera import Camera
        with np.load(t["source"]) as z:
            self.flat, self.meta = z["flat"], json.loads(str(z["meta"]))
            self.fixtures = {b: (p, q) for b, p, q in zip(z["fixture_names"].tolist(), z["fixture_pos"], z["fixture_quat"])}
        self.cell = t["cell"]
        if self.cam is not None:
            self.cam.close()
        self.scene.reset(seed=self.meta["seed"], settle=0)
        self.scene.set_fixture_placement(self.fixtures)
        ph = self.scene.physics
        self.roots = [ph.object_root_body(o) for o in self.scene.state_spec.objects]
        self.free = [ph._free_joint(o) for o in self.scene.state_spec.objects]
        i = self.scene.state_spec.objects.index(pd.THING)
        self.at = 1 + self.free[i][0], 1 + ph.mj_model.nq + self.free[i][1]      # 整份状态 = 时间、位置、速度
        self.back = None
        if t.get("plate"):
            with np.load(t["plate"]) as z:
                self.back = z["flat"][0][self.at[0]:self.at[0] + 7]
        self.cam = Camera(self.scene, pd.CAMERA, pd.SIZE)
        self.layer = self.layers()

    def layers(self):
        """几何体编号 → 是 LAYERS 里的第几样；最后一格给没有几何体的。"""
        ph, m = self.scene.physics, self.scene.physics.mj_model
        fixed = {b: next(k for k in ("cabinet", "stove", "rack") if k in b) for b in ph.fixture_roots().values()}
        said = {**dict(zip(self.roots, self.scene.state_spec.objects)), **fixed, "table": "table"}

        def one(g):
            b = ph.model.body_id2name(int(m.body_rootid[m.geom_bodyid[g]])) or ""
            return said.get(b, "robot" if b.startswith(("robot0", "gripper0", "mount0")) else "other")
        return np.array([LAYERS.index(one(g)) for g in range(m.ngeom)] + [LAYERS.index("other")], np.int8)

    def put(self, n):
        """摆第 n 帧、刷新 → (摆回去读出来的整份状态, 四样东西的世界位置)。"""
        ph = self.scene.physics
        ph.set_flat_state(staged(self.flat, self.cell, n, self.at, self.back))
        return ph.flat_state(), np.array([ph.data.body_xpos[ph.model.body_name2id(b)] for b in self.roots])

    def placed(self):
        """设施现在摆在哪，次序照旧记录。"""
        now = self.scene.fixture_placement()
        return np.array([now[b][0] for b in self.fixtures]), np.array([now[b][1] for b in self.fixtures])

    def table(self):
        """桌面多高，从模型读：看得见的那块桌板的上面。"""
        ph = self.scene.physics
        g = ph.model.geom_name2id("table_visual")
        return float(ph.data.geom_xpos[g][2] + ph.mj_model.geom_size[g][2])

    def snap(self):
        """不摆，只拍现在的：图、深度、每个像素是谁。"""
        rgb, depth, ids = self.cam.shoot()
        return {"rgb": rgb, "depth": depth, "who": self.layer[ids]}

    def shoot(self, n):
        flat, things = self.put(n)
        return self.snap() | {"flat": flat, "things": things}

    def close(self):
        if self.cam is not None:
            self.cam.close()
        self.scene.close()


class Link:
    """眼睛的进程：走管道，一次只送一帧，等它报了再送下一帧。log：它的标准错误写到哪。"""

    def __init__(self, finder, log):
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", PYTHONNOUSERSITE="1")
        self.proc = subprocess.Popen([sys.executable, "-u", "-m", "cerebel.perception.look", "--find", finder or "none"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env)
        self.hello, _ = get(self.proc.stdout)
        self.finder = finder

    def ask(self, head, **arrays):
        self.told[" ".join([head["do"], *sorted({*head, *arrays} - {"do"})])] += 1
        put(self.proc.stdin, head, **arrays)
        return get(self.proc.stdout)

    def begin(self, pos, mat, fovy, size):
        self.told = Counter()                                       # 这一局送过哪几样，各几次
        self.ask({"do": "begin", "names": list(pd.NAMES), "target": pd.TARGET, "fovy": fovy, "size": size}, pos=pos, mat=mat)

    def see(self, rgb, depth, outline=None):
        row, got = self.ask({"do": "see"}, rgb=rgb, depth=depth, **({} if outline is None else {"outline": outline}))
        return row, np.unpackbits(got["mask"], count=depth.size).reshape(depth.shape).astype(bool)

    def rest(self):
        """一局看完：它的进程里有没有不该有的模块，显卡最多用了多少。"""
        return self.ask({"do": "rest"})[0]

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait(60):
            raise RuntimeError(f"眼睛的进程退出码 {self.proc.returncode}")


FLOATS, INTS, BOOLS = ("pos", "score", "area", "big", "spot", "box", "box_score", "sec"), ("n", "of", "why", "count", "big_of"), ("fresh", "looked", "found")


def watch(stage, link, t):
    """看一局 → (要存的数组, 要写进 meta 的, 整张图或者 None)。"""
    stage.open(t)
    pose = stage.cam.pose()
    shots = []
    for n in range(len(stage.flat)):
        shots.append(stage.shoot(n))
        if any(not np.array_equal(a, b) for a, b in zip(pose, stage.cam.pose())):
            raise RuntimeError("固定的相机动了")
    fixed = stage.placed()
    cut = t.get("cut")
    if cut is not None:                                             # 没有偷看：从这一帧起，送给眼睛的换成乱码
        cut = stage.meta["walk"]["changed"] + 1 if cut == "c" else cut
        for n in range(cut, len(shots)):
            shots[n]["rgb"], shots[n]["depth"] = junk([pd.JUNK, pd.THREE.index(t["cell"]) if t["cell"] in pd.THREE else 3, n], shots[n]["depth"].shape)
    link.begin(*pose, pd.SIZE)
    rows, rings = [], []
    for n, s in enumerate(shots):
        row, ring = link.see(s["rgb"], s["depth"], s["who"] == PLATE if n == 0 and t["tier"] == pd.TRUE else None)
        if row["n"] != n:
            raise RuntimeError(f"送的是第 {n} 帧，报的是第 {row['n']} 帧")
        rows.append(row)
        rings.append(ring)
    last = link.rest()
    truth, none = [s["who"] == PLATE for s in shots], np.full(len(LAYERS), np.nan)
    arrays = {k: np.array([r[k] for r in rows], float) for k in FLOATS} | {k: np.array([r[k] for r in rows], np.int32) for k in INTS} | {k: np.array([r[k] for r in rows], bool) for k in BOOLS} | {
        "ring": np.packbits(rings, axis=None).reshape(len(rows), -1), "inside": np.concatenate([s["depth"][m] for s, m in zip(shots, rings)]), "inside_n": np.array([m.sum() for m in rings], np.int32),
        "cam_pos": pose[0], "cam_mat": pose[1], "cam_fovy": np.array(pose[2]), "rgb_sha": np.array([digest(s["rgb"]) for s in shots]), "depth_sha": np.array([digest(s["depth"]) for s in shots]),
        "truth": np.packbits(truth, axis=None).reshape(len(rows), -1), "plate": np.array([s["things"][stage.scene.state_spec.objects.index(pd.THING)] for s in shots]), "things": np.array([s["things"] for s in shots]),
        "flat": np.array([s["flat"] for s in shots]), "fixture_pos": fixed[0], "fixture_quat": fixed[1], "ring_on": np.array([np.bincount(s["who"][m], minlength=len(LAYERS)) for s, m in zip(shots, rings)], np.int32),
        "box_on": np.array([[overlap(r["box"], edges(s["who"] == k)) for k in range(len(LAYERS))] if r["found"] else none for s, r in zip(shots, rows)])}
    told = {"changed": stage.meta["walk"]["changed"], "table": stage.table(), "fixtures": list(stage.fixtures), "sent": dict(link.told), "eye": link.hello, "last": last, "every": {r["n"]: r["every"] for r in rows if r["looked"]}, "cut": cut, "layers": list(LAYERS)}
    whole = {"rgb": np.array([s["rgb"] for s in shots]), "depth": np.array([s["depth"] for s in shots]), "truth": arrays["truth"]} if t["tier"] == pd.NAME and t["part"] in pd.PARTS and t["episode"] in pd.WHOLE[t["cell"]] else None
    return arrays, told, whole


# ======================================================================
# 当场拍：当年的程序、当年的种子
# ======================================================================
class Halted(Exception):
    pass


class Halt:
    """包在最外面：做完第 at 步就停在那儿，不再接着走。"""

    def __init__(self, scene, at):
        self.halt_scene, self.halt_at, self.halt_n = scene, at, 0

    def __getattr__(self, name):
        if name.startswith("halt_"):
            raise AttributeError(name)
        return getattr(self.halt_scene, name)

    def step(self, cmd):
        state = self.halt_scene.step(cmd)
        self.halt_n += 1
        if self.halt_n == self.halt_at:
            raise Halted
        return state


def live(stage, kit, specs, t):
    """真跑一局 → (要存的数组, 要写进 meta 的)。t["stop"]：None = 整跑；不然停在换目标那一步 + 几步。here、moved 是 N 的边走边对，slide 是 P 的更新，都照当年入口的写法起。"""
    from cerebel.envs.libero.camera import Camera
    from cerebel.evaluation import again as ag
    from cerebel.evaluation import again_design as gd
    from cerebel.evaluation import align_design as ad
    from cerebel.evaluation import walk as wk
    from cerebel.evaluation.pause import PauseLog
    scene, k, e = stage.scene, pd.INSTR, t["episode"]
    if stage.cam is not None:
        stage.cam.close()
        stage.cam = None
    if t["cell"] == pd.SLIDE:
        j = gd.task(k, e, gd.AGAIN, ad.GOAL, 0)
        sc, go = ag.place(scene, j, specs[k]["goal"], ag.vector(gd.source(j))), ag.run
    else:
        j = ad.task(ad.GOAL if t["cell"] == pd.MOVED else ad.HERE, gd.WALK, k, e)
        sc, go = wk.place(scene, j, specs[k]["goal"]), wk.run
    with np.load(t["source"]) as z:
        old = json.loads(str(z["meta"]))
    stop = None if t["stop"] is None else old["walk"]["changed"] + t["stop"]
    log, ph = PauseLog(sc), scene.physics
    told = {"stop_at": stop, "seed": j["seed"], "changed": old["walk"]["changed"], "same_task": all(old[a] == j[a] for a in ("seed", "start", "instr", "episode", "way", "layout", "scene"))}
    try:
        r, _ = go(sc if stop is None else Halt(sc, stop), kit, j, specs[k]["text"], [s["goal"] for s in specs], scene.init_states[j["start"]], None, log)
    except Halted:
        ph = scene.physics
        flat = ph.flat_state()
        ph.forward()                                                # 刷新一次，当场拍
        i = scene.state_spec.objects.index(pd.THING)
        stage.roots, stage.cam = [ph.object_root_body(o) for o in scene.state_spec.objects], Camera(scene, pd.CAMERA, pd.SIZE)
        stage.layer = stage.layers()
        s = stage.snap()
        return {"flat": flat, "after": ph.flat_state(), "rgb": s["rgb"], "depth": s["depth"], "truth": np.packbits(s["who"] == PLATE), "plate": np.array(ph.data.body_xpos[ph.model.body_name2id(stage.roots[i])])}, told
    if stop is not None:
        raise RuntimeError(f"没有走到第 {stop} 步")
    return {"flat": log.arrays({})["flat"]}, told | {"changed_now": r["walk"]["changed"]}


if __name__ == "__main__":
    from cerebel.evaluation import plate_synth
    plate_synth.main()

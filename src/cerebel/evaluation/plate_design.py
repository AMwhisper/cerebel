"""看图认盘子（V）：设计稿（docs/gen2/plate.md 前半）和登记里写死的数、各批清单，都是跑批这边用的。只用标准库。核对那边另有一份，从设计原文、登记和旧记录里推，见 plate_stats.py。

五格：here 原位、moved 开局就挪、slide 拿起才滑，none 没有盘子、gone 拿走又放回（后两格都是照 here 的旧记录，另动盘子）
两档：name 名字档（主判）、true 圈好档（第 0 帧给一次真轮廓，只作对照）。开发时名字档分 gdino、owl 两份
几批（PARTS，一批一个清单）：
  dev    三格各 20 局 × 三份，没有盘子 20 局 × 两份，220；只用来定 FINDER
  name   正式名字档，359，单进程，计时
  true   正式圈好档，359；none、gone  各 40，只有名字档
  peek   没有偷看：6 局，从某一帧起换成乱码重跑（登记里补的第 5 条）
  live   当场拍：6 局用当年的程序真跑，每局整跑一遍，另停三次
唯一的键是相对输出根目录的完整路径。
"""
DOC, DESIGN_SHA256, DESIGN_BYTES = "docs/gen2/plate.md", "8f055491d30a7c72c55f14d852330e9767bd30c4d24f7d2c9fba3fb863276e56", 16639
OUT, N, P = "runs/gen2_plate", "runs/gen2_walk", "runs/gen2_again"
SEALS = {"runs/gen2_again_seal_walk.sha256": (3616, "4a837a2787b42029099c4bf32eebf18caafaab10ad8fba6e88feafdf3a0503b0"),      # 旧记录的封存清单：几个文件，清单自己的
         "runs/gen2_late_seal_again.sha256": (7491, "0096c089a86beedf460336ce5db4814903c7aeff076978d3bc336b587e5c7d3f")}
HERE, MOVED, SLIDE, NONE, GONE = "here", "moved", "slide", "none", "gone"
THREE = (HERE, MOVED, SLIDE)
NAME, TRUE = "name", "true"
FINDERS = ("gdino", "owl")
FINDER = "gdino"                                                     # 名字档正式用哪一个认名字的：照登记 h 从开发里定，单独提交一次
NAMES, TARGET = ("black bowl", "cream cheese", "wine bottle", "plate", "stove", "cabinet", "wine rack"), "plate"
THING, TASK, CAMERA, SIZE = "plate_1", 8, "agentview", 512
DEEP, AWAY, BACK = 5.0, 5, 25                                       # 拿走 = 往下挪几米；第几帧拿走；第几帧放回
DEV = (*range(10), *range(50, 60))
MAIN = tuple(e for e in range(150) if e % 50 >= 10)
LOST = {(MOVED, 80)}                                                # 当年没有拿起碗
IDS = {NONE: tuple(range(10, 50)), GONE: tuple(range(60, 100))}
WHOLE = {HERE: range(10, 14), MOVED: range(10, 14), SLIDE: range(10, 14), NONE: range(10, 14), GONE: range(60, 64)}      # 存整张图的
STARTS, INSTR = 50, 9                                               # 起点有几个；当年那句是第几条（碗放盘子）
PARTS = ("dev", "name", "true", "none", "gone")
DIR = {"dev": "dev", "name": "main", "true": "main", "none": "none", "gone": "gone", "peek": "peek", "live": "live"}
MOST_JOBS = {"name": 1}                                             # 别的最多 4 个
JOBS, FULL_DISK = 4, 20e9
LIVE, STOPS = (10, 11), (-20, 0, 5)                                 # 当场拍的编号；停在第 c + 几步
JUNK = 20271230                                                     # 乱码的种子
PEEK = ((HERE, NAME, 10, "c"), (MOVED, NAME, 10, "c"), (SLIDE, NAME, 10, "c"), (GONE, NAME, 60, BACK), (NONE, NAME, 10, 20), (SLIDE, TRUE, 11, "c"))      # 从哪一帧起换；c = 第 c + 1 帧起
CARRY = ((HERE, MOVED), (0, 5, 50, 55), (0, 3, 6, 9, 12))           # 拿着走的 40 帧：哪几格、哪几号、第 c + 几步
WEIGHTS = {                                                         # 三份权重：版本，每个文件的 SHA-256。2026-12-30 下的，不带身份信息；以后断网跑，每次开跑以前重算
    "gdino": ("12bdfa3120f3e7ec7b434d90674b3396eccf88eb", {
        "config.json": "eda416dae6f49419ff831b1c190ec430a060b19aae688dbaf2425a075b650608", "model.safetensors": "5548f844c928c4b6f411fa8cbcc2bfa8dbbba437cb1d513975519f93c2a9ed21",
        "preprocessor_config.json": "8454179ba95e2ad22947835aad7b45862a601fc0055ab88bf1ee70892d3aea60", "special_tokens_map.json": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
        "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66", "tokenizer_config.json": "d40ab645b68211910b9170d22433d43186a6ec8ee6fd10ba170524b25bf4fb56",
        "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"}),
    "owl": ("cfd3195ba4ea9592eec887ded089f4c08eff231d", {
        "added_tokens.json": "e5dc0da35d20111e8ff3fdfc03682beca23d5f94ed74331bce81786b2636a24f", "config.json": "ba9df8c25a4b8461887dd0a93d9252c9cd84697fe8d49a9d8794ce409af9acb2",
        "merges.txt": "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a", "model.safetensors": "e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7",
        "preprocessor_config.json": "cf3e396635b797ee1a464e1b2836e98748f8edac19e89aaa2c93b55ac15b0064", "special_tokens_map.json": "d6e2b9cf664efbad2d22998b8d3da986abcbeed3e0825ad33605c9401f9cf73e",
        "tokenizer_config.json": "b55cda6198e152ded427c8a9b3faf1cccf27a7fa080697a62f6ff143f511f44f", "vocab.json": "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349"}),
    "sam": ("ee5bba1d82bb8749febdf90f45e84b687142ba03", {
        "config.json": "97ff9f65b76d107acda4247885f0a5555d0048850ae3c5f97183df289aaecde9", "model.safetensors": "0a4067b11ce1e23d5229203f11c718a823060d15a4b23fa2372a7d4b77cbbc60",
        "preprocessor_config.json": "6ebf229ee259368ce4a8d4f2fe893a72b053023710853e257253939e601f583d", "processor_config.json": "f8a68e865cfad115c1c2763f3d93eca7b1c622da06da2a9273eb437fb2389b6d",
        "video_preprocessor_config.json": "9fccfe5f464ec38c2f236d0e6a68e95511c80c22132fc2fa4b9f7b65f24fad95"}),
}


def source(cell, e):
    """照哪一份旧记录画。"""
    if cell == SLIDE:
        return f"{P}/main/steps/carry00_again_i09_ep{e:03d}.npz"
    return f"{N}/walk/steps/{'goal' if cell == MOVED else 'here'}_walk_i09_ep{e:03d}.npz"


def task(part, cell, tier, e):
    """finder：名字档用哪一个；开发的档名就是它。"""
    finder = None if tier == TRUE else tier if part == "dev" else FINDER
    return {"part": part, "cell": cell, "tier": tier, "finder": finder, "episode": e, "source": source(cell, e), "plate": source(MOVED, e) if cell == GONE else None, "file": f"steps/{cell}_{tier}_ep{e:03d}.npz"}


def tasks(part):
    if part == "dev":
        return [task(part, c, t, e) for c in THREE for t in (*FINDERS, TRUE) for e in DEV] + [task(part, NONE, t, e) for t in FINDERS for e in DEV]
    if part in (NAME, TRUE):
        return [task(part, c, part, e) for c in THREE for e in MAIN if (c, e) not in LOST]
    if part in IDS:
        return [task(part, part, NAME, e) for e in IDS[part]]
    if part == "peek":
        return [task(part, c, t, e) | {"cut": k} for c, t, e, k in PEEK]
    if part == "live":
        return [{"part": part, "cell": c, "episode": e, "source": source(c, e), "stop": k, "file": f"steps/{c}_live_ep{e:03d}{'' if k is None else f'_stop{i}'}.npz"} for c in THREE for e in LIVE for i, k in enumerate((None, *STOPS))]
    raise KeyError(part)


def path(t):
    return f"{DIR[t['part']]}/{t['file']}"


def scenes():
    """要摆的不同的画面：(格, 编号)，不分档；开发、正式都在里面。"""
    return list(dict.fromkeys((t["cell"], t["episode"]) for part in PARTS for t in tasks(part)))


if __name__ == "__main__":
    n = {p: len(tasks(p)) for p in (*PARTS, "peek", "live")}
    keys = {path(t) for p in n for t in tasks(p)}
    assert n == {"dev": 220, "name": 359, "true": 359, "none": 40, "gone": 40, "peek": 6, "live": 24} and len(keys) == sum(n.values()), n
    print(n, "不同的画面", len(scenes()), "局")

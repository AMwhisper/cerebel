"""照眼睛走（W）：设计稿（docs/gen2/see.md 前半）和登记里写死的数、各批清单，都是跑批这边用的。只用标准库。核对那边另有一份，从设计原文、登记和旧记录里推，见 see_stats.py。

三格：here 原位、moved 开局就挪 5 厘米、slide 拿起才滑开 5 厘米。只有“碗放盘子”那一句（#9）
七支（ARMS）：谁的中间层，盘子听谁的，钟慢几毫秒
  truth 真值          P 的 Follow，看真值；“放好了”用同一条规则乙
  see   看图          P 的 Follow，看眼睛
  twice 补偿只算两次  N 的 Walk，看真值
  late  再晚两步      同 see，每张晚 100 毫秒送到
  fed   喂真值        同 truth，可镜像、眼睛都开着，只拿来核对
几批：main 1,600；gone 半路没了 40；none 一开始就没有 10；check 核对用的 40；time 单进程计时 10
唯一的键是相对输出根目录的完整路径。
"""
from cerebel.evaluation import align_design as ad

DOC, DESIGN_SHA256, DESIGN_BYTES = "docs/gen2/see.md", "f57c95e244abbcd8948da0fcf924ff51026c2e344951ea10031f5c0133748e1a", 17395
OUT, N, P = "runs/gen2_see", "runs/gen2_walk", "runs/gen2_again"
SEALS = {"runs/gen2_again_seal_walk.sha256": (3616, "4a837a2787b42029099c4bf32eebf18caafaab10ad8fba6e88feafdf3a0503b0"),      # 旧记录的封存清单：几个文件，清单自己的
         "runs/gen2_late_seal_again.sha256": (7491, "0096c089a86beedf460336ce5db4814903c7aeff076978d3bc336b587e5c7d3f")}
HERE, MOVED, SLIDE = CELLS = ("here", "moved", "slide")
TRUTH, SEE, TWICE, LATE, FED = ARMS = ("truth", "see", "twice", "late", "fed")
EYED, BY_EYE = (SEE, LATE, FED), (SEE, LATE)                        # 开着镜像、眼睛的；盘子真听眼睛的
MAIN, GONE, NONE, CHECK, TIME = BATCHES = ("main", "gone", "none", "check", "time")
INSTR, IDS, FIRST = 9, range(200, 400), range(200, 210)             # 哪一句；正式的编号；先跑的、核对用的
SLOW = 100                                                          # 再晚两步：每张晚几毫秒送到
Z = 0.9023145976636141                                              # 老地方的高度、朝向（xyzw）：示教第 0 帧的平均，去掉 demo_32、demo_38，48 条；核对那边另读数据重算
Q = (-1.0137770013842859e-05, 2.0046027444209358e-05, 0.7071066675959597, 0.707106894420299)
NEAR, HOLD, LOST = 0.030, 12, 10                                    # 规则乙：水平差不到几米；连着几步；连着几份“不在了”就停
STAY, LIMIT = 20, 300                                               # 报完停住几步；最多几个任务步
UNDER = (0.05, 0.0, 0.0026)                                         # 藏盘子的地方，桌子底下的地上，朝向不变（怎么试的见专题）
WHOLE = (200, 201)                                                  # 三格看图的，整张彩色也存
JUNK = 20271231                                                     # 核对第 5 条的乱码
JOBS = {"eye": 4, "blind": 14}                                      # 看图的、看真值的，最多几个进程
FULL_DISK, HOURS = 15e9, 3.0


def task(batch, cell, arm, e):
    """seed、start、layout、way 照 N、P；slide、after、vector 照 P：滑的向量从 N 同编号开局就挪那一局读。"""
    t = ad.task(ad.GOAL if cell == MOVED else ad.HERE, "walk" if arm == TWICE else "again", INSTR, e)
    return t | {"batch": batch, "cell": cell, "arm": arm, "slide": ad.GOAL if cell == SLIDE else None, "after": 0 if cell == SLIDE else None, "vector": f"{N}/walk/steps/goal_walk_i09_ep{e:03d}.npz" if cell == SLIDE else None,
                "slow": SLOW if arm == LATE else 0, "file": f"steps/{cell}_{arm}_ep{e:03d}.npz"}


def tasks(batch):
    if batch == MAIN:
        return [task(batch, c, w, e) for c in CELLS for w in (TRUTH, SEE) for e in IDS] + [task(batch, SLIDE, w, e) for w in (TWICE, LATE) for e in IDS]
    if batch in (GONE, NONE, TIME):
        return [task(batch, HERE, SEE, e) for e in (range(200, 240) if batch == GONE else FIRST)]
    if batch == CHECK:
        return [task(batch, c, FED, e) for c in CELLS for e in FIRST] + [task(batch, SLIDE, TWICE, e) for e in range(10)]
    raise KeyError(batch)


def path(t):
    return f"{t['batch']}/{t['file']}"


def early(t):
    """正式的里面先跑的那 30 局。"""
    return t["batch"] == MAIN and t["arm"] == TRUTH and t["episode"] in FIRST


if __name__ == "__main__":
    n = {b: len(tasks(b)) for b in BATCHES}
    keys = {path(t) for b in BATCHES for t in tasks(b)}
    assert n == {MAIN: 1600, GONE: 40, NONE: 10, CHECK: 40, TIME: 10} and len(keys) == 1700 and sum(early(t) for t in tasks(MAIN)) == 30, n
    print(n, "一共", len(keys))

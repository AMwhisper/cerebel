"""移位时给"保持朝向"的力气封顶：设计稿（docs/gen2/reposition_cap.md）里写死的数和各批清单。只用标准库。

一条链 = 第一件事（指令编号）+ 第二件事（都是 #8 开炉子），设置同小闭环的十步那一支。way = 移位器用哪一种：
  as_is  原样        cap3  平移、下降两相的转动每步最多 3 度        release  松开：每步沿原来的转轴只转 1e−6 弧度
清单：
  same    第 6 节第 1 条：新入口跑"原样"，D 链 37、86、1、5 号
  probe   开跑前验 9 条新链：旧评估的种子（1000 × 编号 + 0、1），原样，各 2 回合
  first   首批：D 链十步已交接的 167 回合 × 两个候选。167 个编号从旧记录推，这里只核个数
  formal  正式批：10 条链，原样和选中的那一个
"""
import math

DESIGN = "docs/gen2/reposition_cap.md"
DESIGN_SHA256, DESIGN_BYTES = "9a41f33c56c54f3c1e5be08c77d6718cb9f9e10cbac55b11eeadc269c12ffaad", 13513
TEXTS = ("open the middle drawer of the cabinet", "put the bowl on the stove", "put the wine bottle on top of the cabinet", "open the top drawer of the cabinet", "put the bowl in the top drawer of the cabinet", "put the bowl on top of the cabinet",
         "push the plate to the front of the stove", "put the cream cheese in the bowl", "turn on the stove", "put the bowl on the plate", "put the wine bottle on the rack")
SHORT = {0: "开中层抽屉", 1: "碗放炉子", 2: "酒瓶放柜顶", 3: "开上层抽屉", 4: "碗放进上层抽屉", 5: "碗放柜顶", 6: "推盘子", 7: "奶酪放碗里", 9: "碗放盘子", 10: "酒瓶放酒架"}
SECOND, D_CHAIN, STUCK_LIKELY = 8, 4, 2
OTHERS = (0, 1, 2, 3, 5, 6, 7, 9, 10)
WAYS = {"as_is": None, "cap3": math.radians(3), "release": 0.0}     # 平移、下降的转动命令最多多少弧度；0 = 松开
NAMES = {"as_is": "原样", "cap3": "封顶 3 度", "release": "松开"}
CANDIDATES = ("cap3", "release")
TINY = 1e-6                                                         # 松开时发的转动（弧度）
CAPPED_PHASES = (1, 2)                                              # move_xy、lower
SAME, STUCK_N, OK_N, NEVER = (37, 86, 1, 5), 17, 150, 61            # 首批：卡住、到位各几个；封顶时从没改动过命令的几个
NEED_SAVED, MAX_BROKEN, BY = 12, 3, 3                               # 合格：救回至少、弄坏至多；松开要比封顶多几个才选
STARTS, OFFSET, FORMAL_D = 50, 1_000_000, 200
SEEDS = {"D": 91000, "others": 92000}
CI_SEED, DRAWS, MARGIN = 20261229, 10_000, -3                       # 第二条判据：下界要高于 −3 个百分点


def _task(group, first, way, ep, seed):
    return {"group": group, "first": first, "way": way, "episode": ep, "start": ep % STARTS, "seed": seed, "offset": OFFSET, "file": f"{group}/{first:02d}_{way}_ep{ep:03d}.npz"}


def tasks(batch, handed=None, chosen=None):
    """handed：D 链十步已交接的编号（首批用）；chosen：首批选中的候选（正式批用）。"""
    if batch == "same":
        return [_task("same", D_CHAIN, "as_is", e, 54000 + e) for e in SAME]
    if batch == "probe":
        return [_task("probe", k, "as_is", e, 1000 * k + e) for k in OTHERS for e in (0, 1)]
    if batch == "first":
        return [_task("first", D_CHAIN, w, e, 54000 + e) for w in CANDIDATES for e in handed]
    if batch == "formal":
        assert chosen in CANDIDATES, chosen
        out = [_task("formal", D_CHAIN, w, e, SEEDS["D"] + e) for w in ("as_is", chosen) for e in range(FORMAL_D)]
        return out + [_task("formal", k, w, e, SEEDS["others"] + 100 * k + e) for k in OTHERS for w in ("as_is", chosen) for e in range(STARTS)]
    raise KeyError(batch)


if __name__ == "__main__":
    print(len(tasks("same")), len(tasks("probe")), len(tasks("first", range(167))), len(tasks("formal", chosen="cap3")))

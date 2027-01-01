"""补停、继续、取消（U 补）：设计和登记（docs/gen2/upper_fix.md）里写死的数、清单，跑批和核对都用。只用标准库。"""
from cerebel.evaluation import upper_plan as plan

OUT, OLD = "runs/gen2_upper_fix", plan.OUT                          # 这次的输出；U 的旧记录，封存，只读
DOC = "docs/gen2/upper_fix.md"
DESIGN_BYTES, DESIGN_SHA256 = 17599, "dc184f6e7e8c8e40513735ec600ef81a7bdc66d17f6a8029284af9ec153fc84d"
SEAL = ("runs/gen2_upper_seal.sha256", 4835, "8079043b686573ffce0cd45091b0f6474638ae97b2de910efc5216ac9472e133")
SEAL_B = ("runs/gen2_upper_fix_seal.sha256", 956, "ab9db24b4530bf7d0ae8a213c3d532cd35f2b72ffa6288c8fb7b26006de66c95")      # U 补自己的，小补以前封存
SIXTEEN = (("main/steps/G1_new_ep002.npz", 2, 298),
            ("main/steps/G1_new_ep069.npz", 2, 308),
            ("main/steps/G1_new_ep080.npz", 2, 312),
            ("main/steps/G1_new_ep085.npz", 2, 341),
            ("main/steps/G1_new_ep094.npz", 2, 313),
            ("main/steps/G1_new_ep095.npz", 2, 345),
            ("main/steps/G7_new_ep053.npz", 1, 97),
            ("main/steps/G8_new_ep019.npz", 2, 151),
            ("main/steps/G8_new_ep040.npz", 1, 90),
            ("talk/steps/t1_G7_new_ep003.npz", 3, 167),
            ("talk/steps/t1_G7_new_ep008.npz", 3, 207),
            ("talk/steps/t3_G1_new_ep000.npz", 3, 351),
            ("talk/steps/t3_G1_new_ep003.npz", 3, 341),
            ("talk/steps/t4_G7_new_ep007.npz", 2, 190),
            ("talk/steps/t4_G7_new_ep009.npz", 2, 187),
            ("talk/steps/t4_G7_new_ep012.npz", 3, 235))      # 只能说取消、没写明会锁住、手是抓着的问话：(哪一局, 第几次问, 第几步)
ABC = ("A", "B", "C")
SEND = (0, 4, 5, 6, 7, 8, 9, 10, 12, 13), (14, 15, 16, 17, 18, 20, 21, 22, 23, 24)      # 起点，候补
WINE = (0, 2, 3, 4, 5, 10, 11, 12, 14, 16), (17, 19, 20, 21, 23, 24, 25, 27, 28, 30)
STARTS, SPARE = {"A": SEND[0], "B": SEND[0], "C": WINE[0]}, {"A": SEND[1], "B": SEND[1], "C": WINE[1]}
TOOK, REFILL = 15, 10                                               # 往炉子走那一段里策略实发满几步说改口；三种一共最多补几局
LINES = {"A": ((0, "改口"), (6, "停"), (46, "继续")), "B": ((0, "改口"), (4, "继续")), "C": ((2, "停"), (42, "继续"))}      # 从那个时候起第几步说什么；那个时候：A、B 是满 15 步的那一步，C 是报酒瓶做完的那一步
TURNS = plan.TALKS[2].words                                         # 改口的五种说法
SEED, DRY_SEED = 540_000, 590_000                                   # 正式的；走一小遍的，实际从 591000 起
CALLS, USD = 300, 6_000_000                                         # 账：最多几次，估到几微美元
AGAIN = 3                                                           # D 每一次问几遍
A_B_LINE, C_LINE, PROMISES = 18, 9, 5                               # 判据四、五的线


def replays():
    """甲：U 里上层指挥的 870 局，照原来的清单另存一处。"""
    return plan.sames([t["path"] for t in (*plan.listed(), *plan.talks()) if t["arm"] == plan.NEW], "replay")


def one(kind, j, start, dry=False):
    """丁的一局：kind A、B、C；第 j 局（补的沿用缺的那一局的 j）；从哪个起点。"""
    k, goal = ABC.index(kind) + 1, "G1" if kind == "C" else "G7"
    t = plan.goal_task(f"ding/steps/{kind}{j:02d}_s{start:02d}.npz", goal, plan.NEW, j, (DRY_SEED if dry else SEED) + 1000 * k + start, start, j % 4, kind="fix")
    turn = TURNS[j % 5]
    return {**t, "group": kind, "cues": [[n, turn if w == "改口" else w] for n, w in LINES[kind]]}


if __name__ == "__main__":
    X = replays()
    assert len(X) == 870 == len({t["path"] for t in X}) and {p for p, *_ in SIXTEEN} <= {t["src"] for t in X} and len(SIXTEEN) == 16
    print("A 第 3 局：", one("A", 3, 6))

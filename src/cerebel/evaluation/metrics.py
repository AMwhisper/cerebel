"""评估指标：按状态的成功（与 LIBERO 谓词成功率并列的第二指标）、上层宣布完成的分类、推翻中间层信号的统计。
由 scripts/run_upper.py、scripts/c3_world.py 移来。按状态的规则只用于评估、不进入系统，定义写死（见 CLAUDE.md）。
"""
from cerebel.envs.libero.specs import OBJECTS

HIGH_Z = 1.10                                                       # 米：酒瓶高于它算在酒架上（c3_world.py 的分组）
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

"""上层的模型客户端：统一成 decide(system, history, message, schema) → (原始回答文本, usage)。

    system   系统提示（技能库、事件含义、回答规则）
    history  之前的对话 [{"role": "user" / "assistant", "text": ...}]：只有文字，以前的画面不重复发送
    message  这一次 {"text": ..., "images": [H×W×3 uint8 RGB, ...]}
    schema   回答必须满足的 JSON schema（结构化输出）
    usage    {"input_tokens", "output_tokens"（含思考过程）, "reasoning_tokens"（其中的思考 token）,
              "effort_applied"（服务器回显的推理强度）}，拿不到的字段为 None；客户端不报告时为空字典

OpenAIClient    OpenAI Responses API。模型名默认 gpt-6.3-astra（2026-12 查到的 API 名字，以官方文档为准）。
                v0 把画面当作几张图片发送（input_image）；原生视频输入（input_video_reference 等字段）
                等核对过官方文档再加。API key 只从环境变量 OPENAI_API_KEY 读，不写进代码、不提交。
                网络错误由 openai 库按 max_retries 自动重试，仍失败就抛出，上层会以 upper_error 结束回合。
ScriptedClient  不联网：按一张固定计划回答，决定与 ScriptedPlanner（stalled 只报告）完全相同，
                用来验证"上层换成 LLMPlanner"这条管线本身不改变任何结果。
ReplayClient    不联网：按给定的回答逐条返回（元素是异常时抛出），自检用。
"""
import base64
import json
import re


def encode_jpeg(img, quality=90):
    """RGB 图像 → data URL（JPEG，比 PNG 小得多）。"""
    import cv2                                                      # 用到时才导入，自检不需要它
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok, "JPEG 编码失败"
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


class OpenAIClient:
    def __init__(self, model="gpt-6.3-astra", reasoning_effort=None, max_retries=3, timeout=120.0, jpeg_quality=90):
        from openai import OpenAI                                   # pip install openai；key 由库从 OPENAI_API_KEY 读取
        self.client = OpenAI(max_retries=max_retries, timeout=timeout)
        self.model, self.effort, self.quality = model, reasoning_effort, jpeg_quality
        self.name = f"openai:{model}" + (f":{reasoning_effort}" if reasoning_effort else "")

    def decide(self, system, history, message, schema):
        items = [{"role": h["role"], "content": h["text"]} for h in history]       # 以前的轮次：纯文字
        content = [{"type": "input_text", "text": message["text"]}]
        content += [{"type": "input_image", "image_url": encode_jpeg(im, self.quality)} for im in message["images"]]
        items.append({"role": "user", "content": content})
        kw = dict(model=self.model, instructions=system, input=items,
                  text={"format": {"type": "json_schema", "name": "upper_decision", "schema": schema, "strict": True}})
        if self.effort:
            kw["reasoning"] = {"effort": self.effort}
        r = self.client.responses.create(**kw)
        u = getattr(r, "usage", None)
        usage = {}
        if u is not None:
            details = getattr(u, "output_tokens_details", None)                    # 输出里有多少是思考过程
            usage = {"input_tokens": getattr(u, "input_tokens", None),
                     "output_tokens": getattr(u, "output_tokens", None),            # 含思考过程
                     "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details is not None else None}
        rs = getattr(r, "reasoning", None)                                          # 服务器回显的推理设置
        usage["effort_applied"] = getattr(rs, "effort", None) if rs is not None else None
        return r.output_text, usage


class ScriptedClient:
    """按固定计划回答：start → 第 1 条；done → 下一条（没有了就 finish）；stalled / patrol → continue；timeout → cannot。

    从消息文字里的 "Trigger: ..." 一行得知触发原因（LLMPlanner 的消息总有这一行）。
    """
    name = "scripted"

    def __init__(self, plan):
        self.plan, self.i = list(plan), 0

    def decide(self, system, history, message, schema):
        trigger = re.search(r"^Trigger: (\w+)", message["text"], re.M).group(1)
        if trigger == "start":
            self.i = 0
            ans = ("instruct", self.plan[0], "first step of the plan")
        elif trigger == "done":
            self.i += 1
            ans = (("finish", "", "plan complete") if self.i >= len(self.plan)
                   else ("instruct", self.plan[self.i], "next step of the plan"))
        elif trigger in ("stalled", "patrol"):
            ans = ("continue", "", "report only")
        else:                                                       # timeout：与 ScriptedPlanner 一样结束回合
            ans = ("cannot", "", "skill timed out")
        return json.dumps(dict(zip(("decision", "instruction", "reason"), ans))), {}


class ReplayClient:
    """按给定的原始回答逐条返回；元素是异常实例时抛出它（模拟 API 出错）。"""
    name = "replay"

    def __init__(self, replies):
        self.replies = list(replies)

    def decide(self, system, history, message, schema):
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r, {}
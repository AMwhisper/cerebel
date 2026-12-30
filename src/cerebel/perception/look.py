"""眼睛里看图的一半（设计见 docs/gen2/plate.md 第 4 节和登记 d）：两个认名字的（Grounding DINO、OWLv2）、跟住它的 SAM 2.1，都是现成的权重，不训练。用 torch、transformers。

    python -m cerebel.perception.look --find gdino|owl|none     # 从标准输入收，往标准输出报（place.serve）；none = 圈好档，不载入认名字的模型
只收图、深度、标定、名字；圈好档的第 0 帧另收一次真轮廓。权重只从本机的缓存里读（local_files_only），不联网；要先下好，见 scripts/gen2_plate.py fetch。
几个数都是登记里写死的，照各自网页例子里的，不调。
"""
import argparse
import os
import sys

WEIGHTS = {                                                         # 仓库、版本；只要这几种文件
    "gdino": ("IDEA-Research/grounding-dino-base", "12bdfa3120f3e7ec7b434d90674b3396eccf88eb"),
    "owl": ("google/owlv2-base-patch16-ensemble", "cfd3195ba4ea9592eec887ded089f4c08eff231d"),
    "sam": ("facebook/sam2.1-hiera-small", "ee5bba1d82bb8749febdf90f45e84b687142ba03"),
}
FILES = ("*.safetensors", "*.json", "*.txt")
BOX, WORD, SURE = 0.4, 0.3, 0.1                                     # Grounding DINO 的框、字，OWLv2 的分：都要严格大于
BARRED = ("libero", "robosuite", "mujoco", "cerebel.envs", "cerebel.data", "cerebel.evaluation")      # 眼睛的进程里不许有


def barred():
    """这个进程里载入了哪些不该有的。"""
    return sorted(m for m in sys.modules if any(m == b or m.startswith(b + ".") for b in BARRED))


def load(cls, which, **kw):
    repo, version = WEIGHTS[which]
    return cls.from_pretrained(repo, revision=version, local_files_only=True, token=False, **kw)


def best(every, target):
    """全部的框里，名字正好是 target 的、分最高的 → (框或者 None, 分, 全部的框)；一样高的取先出来的。"""
    mine = [x for x in every if x[0] == target]
    top = max(mine, key=lambda x: x[1], default=None)
    return (None, float("nan"), every) if top is None else (top[2], top[1], every)


class Dino:
    """七个名字小写、各跟一个句点、空格隔开，一句话一起问；认成的字正好等于要找的名字才算。"""

    def __init__(self, device):
        import torch
        from transformers import AutoProcessor, GroundingDinoForObjectDetection
        self.device, self.processor = device, load(AutoProcessor, "gdino", use_fast=False)
        self.model = load(GroundingDinoForObjectDetection, "gdino", dtype=torch.float32, use_safetensors=True).to(device).eval()

    def __call__(self, rgb, names, target):
        inputs = self.processor(images=rgb, text=" ".join(f"{n.lower()}." for n in names), return_tensors="pt").to(self.device)
        got = self.processor.post_process_grounded_object_detection(self.model(**inputs), inputs.input_ids, threshold=BOX, text_threshold=WORD, target_sizes=[rgb.shape[:2]])[0]
        return best([[t, float(s), b] for t, s, b in zip(got["text_labels"], got["scores"].tolist(), got["boxes"].tolist())], target)


class Owl:
    """七个名字各当一条问；每个框归给分最高的那条。"""

    def __init__(self, device):
        import torch
        from transformers import AutoProcessor, Owlv2ForObjectDetection
        self.device, self.processor = device, load(AutoProcessor, "owl", use_fast=False)
        self.model = load(Owlv2ForObjectDetection, "owl", dtype=torch.float32, use_safetensors=True).to(device).eval()

    def __call__(self, rgb, names, target):
        inputs = self.processor(images=rgb, text=[list(names)], return_tensors="pt").to(self.device)
        got = self.processor.post_process_grounded_object_detection(self.model(**inputs), threshold=SURE, target_sizes=[rgb.shape[:2]], text_labels=[list(names)])[0]
        return best([[t, float(s), b] for t, s, b in zip(got["text_labels"], got["scores"].tolist(), got["boxes"].tolist())], target)


class Sam:
    """SAM 2.1（small）流着喂：每个会话自己从第 0 帧数起，先给提示，再喂这一帧。模型和会话都在显卡上，bfloat16。"""

    def __init__(self, device):
        import torch
        from transformers import Sam2VideoModel, Sam2VideoProcessor
        self.device, self.dtype = device, torch.bfloat16
        self.processor = load(Sam2VideoProcessor, "sam")
        self.model = load(Sam2VideoModel, "sam", dtype=self.dtype, use_safetensors=True).to(device).eval()
        self.session = self.hint = None

    def start(self, box=None, outline=None):
        self.session = self.processor.init_video_session(inference_device=self.device, dtype=self.dtype)
        self.hint = {"input_boxes": [[[float(v) for v in box]]]} if outline is None else {"input_masks": outline}

    def follow(self, rgb):
        """→ (圈：还原到原图大小以后大于 0 的像素, 存在分数)。会话头一帧的分在 conditioning 那一份里，以后的在另一份里。"""
        hint, self.hint = self.hint, None
        size = tuple(rgb.shape[:2])
        inputs = self.processor(images=rgb, device=self.device, return_tensors="pt")
        if hint is not None:
            self.processor.add_inputs_to_inference_session(self.session, frame_idx=0, obj_ids=1, original_size=size, **hint)
        out = self.model(inference_session=self.session, frame=inputs.pixel_values[0])
        kept = self.session.output_dict_per_obj[0]["non_cond_frame_outputs" if hint is None else "cond_frame_outputs"][out.frame_idx]
        whole = self.processor.post_process_masks([out.pred_masks], original_sizes=[size], binarize=False)[0]
        return (whole[0, 0] > 0).cpu().numpy(), float(kept["object_score_logits"].item())


FINDERS = {"gdino": Dino, "owl": Owl}


def main(find):
    out = os.fdopen(os.dup(1), "wb")                                # 报数用原来的标准输出；别的库往标准输出写的字都改道到标准错误
    os.dup2(2, 1)
    os.environ |= {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}      # 要在载入 transformers 以前
    import torch
    import transformers

    from cerebel.perception.place import Eye, put, serve
    torch.set_grad_enabled(False)
    device = torch.device("cuda")
    eye = Eye(Sam(device), FINDERS[find](device) if find != "none" else None, sync=torch.cuda.synchronize)
    here = {"pid": os.getpid(), "find": find, "torch": torch.__version__, "transformers": transformers.__version__, "device": torch.cuda.get_device_name(device),
            "dtypes": [str(eye.tracker.model.dtype)] + ([str(eye.finder.model.dtype)] if eye.finder else []), "processors": [type(eye.tracker.processor.image_processor).__name__] + ([type(eye.finder.processor.image_processor).__name__] if eye.finder else [])}
    put(out, here | {"barred": barred()})
    with torch.inference_mode():
        serve(eye, sys.stdin.buffer, out, lambda: {"barred": barred(), "memory": torch.cuda.max_memory_allocated(device)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--find", choices=[*FINDERS, "none"])
    a = p.parse_args()
    if a.find:
        main(a.find)
    else:                                                           # 自检：不载入模型
        x = [["plate", 0.5, [0, 0, 1, 1]], ["plate stove", 0.9, [1, 1, 2, 2]], ["plate", 0.7, [2, 2, 3, 3]]]
        assert best(x, "plate")[:2] == ([2, 2, 3, 3], 0.7) and best(x, "stove")[0] is None and best([], "plate")[2] == [] and not barred()
        print("挑框、不该载入的：自检通过（不载入模型）")

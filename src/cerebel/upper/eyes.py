"""上层的眼睛：通过 Scene.render 按需渲染画面，并定时存帧，调用大模型时送最近几帧。由 scripts/run_upper.py 移来。"""
import collections

import numpy as np


class Eyes:
    """上层的眼睛：按需渲染画面，并每 every 步存一帧，保留最近 keep 帧。"""

    def __init__(self, scene, cams, size, every, keep=32):
        self.scene, self.cams, self.size, self.every = scene, cams, size, every
        self.buf = collections.deque(maxlen=keep)

    def render(self):
        imgs = [self.scene.render(c, self.size) for c in self.cams]   # Scene.render：已翻正
        return np.concatenate(imgs, axis=1)                         # 多个相机横向拼接

    def tick(self, step):
        if step % self.every == 0:
            self.buf.append(self.render())

    def recent(self, n):
        """最近 n 帧：缓存里的 n-1 帧 + 现在现渲染的 1 帧。"""
        old = list(self.buf)[-(n - 1):] if n > 1 else []
        return old + [self.render()]

"""仿真可视化：把场景画面录成视频，并在画面上叠加文字（当前指令、步数、关键状态、是否完成）。

离屏渲染，不需要打开窗口，回放示教和策略评估都能用。录下来的视频可以反复看、慢放、发给别人。

    rec = VideoRecorder(scene, cameras=("agentview", "robot0_eye_in_hand"))
    rec.capture(["open the top drawer", "step 12", "goal: False"])   # 每一步调用一次
    rec.save("outputs/videos/xxx.mp4")
"""
from pathlib import Path

import cv2
import imageio
import numpy as np


class VideoRecorder:
    def __init__(self, scene, cameras=("agentview",), size=256, fps=20):
        self.scene = scene                                         # 每次渲染时再取 sim：scene.reset() 会重建仿真
        self.cameras, self.size, self.fps = cameras, size, fps   # LIBERO 控制频率 20 Hz，fps=20 即实时速度
        self.frames = []

    def _render(self, camera):
        img = self.scene.env.env.sim.render(camera_name=camera, width=self.size, height=self.size)
        return np.ascontiguousarray(img[::-1])                    # MuJoCo 离屏渲染的图是上下颠倒的

    def capture(self, lines=(), highlight=False):
        """抓一帧：多个相机横向拼接，左上角叠加文字。highlight=True 时加红框，用来标记关键时刻（如切分点）。"""
        img = np.concatenate([self._render(c) for c in self.cameras], axis=1)
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.45
        for i, text in enumerate(lines):
            y = 18 + 18 * i
            # 不用"粗黑字描边 + 细白字"：Hershey 字体的字符间距随线宽变化，长句里两层会越错越开、出现重影。
            # 改为在文字后面压暗一条背景，白字在任何画面上都看得清。
            (w, h), base = cv2.getTextSize(text, font, scale, 1)
            y0, y1, x1 = max(0, y - h - 3), min(img.shape[0], y + base + 2), min(img.shape[1], 6 + w + 3)
            img[y0:y1, 3:x1] = (img[y0:y1, 3:x1] * 0.35).astype(np.uint8)
            cv2.putText(img, text, (6, y), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
        if highlight:
            cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (255, 0, 0), 4)
        self.frames.append(img)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(path, self.frames, fps=self.fps, macro_block_size=1)
        return path

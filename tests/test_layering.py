"""分层检查：核心模块不依赖仿真环境、训练数据和传输层（结构重构的约定，见 CLAUDE.md）。

    python tests/test_layering.py
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_layering.py

每个模块在一个新的 Python 进程里单独导入，再看 sys.modules 里多了哪些不该有的模块：
  cerebel.protocols、cerebel.control  只依赖 numpy / typing：连 torch 都不该载入
  cerebel.runtime、cerebel.upper、cerebel.obs  可以用 torch，但不能载入 LIBERO、robosuite、MuJoCo、h5py、rclpy，
                     也不能载入训练数据集模块（cerebel.data.*）和环境实现（cerebel.envs.*）
"""
import json
import subprocess
import sys

ENV_AND_DATA = ("libero", "robosuite", "mujoco", "h5py", "rclpy", "cerebel.data", "cerebel.envs")
RULES = {
    "cerebel.protocols": ENV_AND_DATA + ("torch", "scipy"),
    "cerebel.control": ENV_AND_DATA + ("torch", "scipy"),
    "cerebel.runtime": ENV_AND_DATA,
    "cerebel.upper": ENV_AND_DATA + ("openai", "cv2"),   # openai、cv2 只在真正调用模型时才导入
    "cerebel.obs.libero_goal": ENV_AND_DATA,
}


def loaded_after_import(module):
    """在新进程里导入 module，返回之后 sys.modules 里的全部模块名。"""
    code = f"import sys, json, {module}; print(json.dumps(sorted(sys.modules)))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def test_layering():
    for module, forbidden in RULES.items():
        mods = loaded_after_import(module)
        bad = sorted({m for m in mods for f in forbidden if m == f or m.startswith(f + ".")})
        assert not bad, f"导入 {module} 时载入了不该依赖的模块：{bad}"


if __name__ == "__main__":
    test_layering()
    print("分层检查通过：" + "；".join(f"{m} 不载入 {'、'.join(f)}" for m, f in RULES.items()))

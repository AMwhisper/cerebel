# 环境、依赖锁定与重建

## 环境

- conda 环境 `cerebel`（Python 3.10.22，Ubuntu，RTX 4090，驱动 580）。不要用 `lerobot`、`fetch`、`py3.8` 等其他环境。
- 代码是可编辑安装的包：`pip install -e .`（`pyproject.toml` 指向 `src/`）。修改代码后无需重新安装。
- 包内模块用 `python -m cerebel.<模块>` 运行；导入写 `from cerebel.xxx import ...`。
- 可忽略的输出：`robosuite WARNING: No private macro file found`、`Local assets not found. Downloading...`。
- 第一次导入 LIBERO 可能在终端询问数据集路径，直接回车即可。
- 输出重定向到文件时用 `python -u`，否则日志被缓冲。
- pytest 直接跑即可（`python -m pytest tests/`）。以前要加 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`：终端自动 source 了 ROS Humble，
  PYTHONPATH 里 launch_testing 的 pytest 插件缺 `lark`，pytest 启动失败。现在 `~/.bashrc` 不自动 source ROS
  （2026-12-19 确认；需要 ROS 时在终端里手动 source），新开的终端激活 cerebel 后 PYTHONPATH 为空，不再需要这个变量
  （不加它跑 pytest，55 项通过）。
  旧写法仍然可用；在 source 过 ROS 的终端里仍要加。下文命令里的 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` 保持原样。
- cerebel 环境设了 `PYTHONNOUSERSITE=1`（`conda env config vars set PYTHONNOUSERSITE=1 -n cerebel`，激活时生效）：
  看不到 `~/.local` 里的用户级包。
- **版本已锁定**（2026-12-19）：`environment.yml`（`conda env export --no-builds`，去掉 prefix 行）与 `requirements.lock.txt`
  （`PYTHONNOUSERSITE=1 pip freeze --all`）是同一组 179 个 pip 包，都去掉了 cerebel 自己、lerobot、opencv-python-headless；
  pip、wheel 由 conda 装。`pyproject.toml` 的依赖只写宽松的下限（核心 + 可选的 libero / train / upper / pusht / dev），精确版本以锁文件为准。
- opencv：opencv-python-headless 只有 lerobot 声明依赖（pipdeptree 查过），cerebel 不用 lerobot；robosuite、hf_libero 依赖 opencv-python。
  两个包往同一个 `cv2/` 目录写文件，所以锁文件只留 opencv-python（5.1.0.95）。现在的 `cerebel` 环境里 lerobot 和 headless 还在，没有动。
- torch 2.10.0 来自 PyPI：Linux 版自带 CUDA 12.8（依赖 15 个 nvidia-* 包），不需要 download.pytorch.org 的源；
  要别的 CUDA 版本时换成 `--index-url https://download.pytorch.org/whl/cuXXX`，那是另一份构建，不保证逐位相同。
- `~/.local` 里有用户级的包（mcap、mcap-ros2-support、zstandard，给 ROS 用的）；环境设了 `PYTHONNOUSERSITE=1`，激活后看不到它们。锁文件不含它们，cerebel 也不用。
- `CEREBEL_ROOT`：设了（非空）就用它作项目根目录 `config.ROOT`，否则是 `src/` 的上一级（默认不变，`tests/test_config.py`）。
  只影响由 `config.ROOT` 推出的路径；很多脚本的默认参数是相对当前目录的 `data/...`、`runs/...`，脚本仍要在项目根目录运行。
- 静态检查：`python -m ruff check .`（`pyproject.toml` 里规则只选 F，即 pyflakes：未定义的名字、没用到的导入 / 变量等；
  排除 third_party、runs、data、tests/reference）。不用 `ruff format`，不改代码风格。

**按锁文件重建环境**（不做 Docker）
```bash
conda env create -n cerebel -f environment.yml      # Python 3.10.22 + 全部 pip 包（版本与 requirements.lock.txt 相同）
conda env config vars set PYTHONNOUSERSITE=1 -n cerebel   # 不让 ~/.local 里的用户级包混进来（重新激活后生效）
conda activate cerebel
pip install -e . --no-deps                          # 只装 cerebel 自己，不让 pip 改依赖
# 不用 conda 时：Python 3.10 环境里 pip install -r requirements.lock.txt && pip install -e . --no-deps
```
重建后核对（新环境的 python 记为 `$PY`；不激活环境直接用 `$PY` 时，conda 的环境变量不生效，要自己设 `PYTHONNOUSERSITE=1`）：
```bash
$PY -m pip freeze --all      # 去掉 cerebel、pip、wheel 后应与 requirements.lock.txt 逐行相同（包名的 - / _ 写法可能不同）
$PY -m pip check             # 无报错
$PY -m cerebel.runtime && $PY -m cerebel.upper && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $PY -m pytest tests/
PYTHON=$PY scripts/refactor/run_golden.sh runs/refactor_golden/<名字> && PYTHON=$PY scripts/refactor/check_golden.sh runs/refactor_golden/ref runs/refactor_golden/<名字>
PYTHON=$PY scripts/refactor/train_smoke.sh runs/refactor_golden/train_<名字> && $PY scripts/refactor/train_trace_diff.py runs/refactor_golden/train_ref runs/refactor_golden/train_<名字>
```
- 2026-12-19 按上面的步骤新建 `cerebel_rebuild`（`PYTHONNOUSERSITE=1`）：freeze 与锁文件逐行相同，`pip check` 通过；
  pytest 55 项、自检、脚本导入、ruff 都通过；摘要 10 组与 `ref` 逐步相同、训练冒烟与 `train_ref` 逐位相同
  （参考是重构前的代码在原环境里录的）。说明库版本相同时，换一个新建的环境结果不变。核对完已删除这个环境。
- LIBERO 的资源在 `~/.cache/libero/assets`，新环境第一次导入时找到已有的就不再下载。


"""config.ROOT：默认是项目根目录；设了 CEREBEL_ROOT 时用它（每种情况在新进程里导入）。

    python tests/test_config.py
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_config.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def paths(root=None):
    """在新进程里导入 cerebel.config，返回 ROOT、REGIONS_PATH、Config().states_path。"""
    env = {k: v for k, v in os.environ.items() if k != "CEREBEL_ROOT"}
    if root is not None:
        env["CEREBEL_ROOT"] = root
    code = ("import json; from cerebel.config import ROOT, REGIONS_PATH, Config; "
            "print(json.dumps([str(ROOT), str(REGIONS_PATH), Config().states_path]))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env).stdout
    return json.loads(out.strip().splitlines()[-1])


def test_default_root():
    for root in (None, ""):                                         # 没设、设成空字符串：都用项目根目录
        r, regions, states = paths(root)
        assert Path(r) == REPO
        assert Path(regions) == REPO / "data/cerebel/start_regions.json"
        assert Path(states) == REPO / "data/cerebel/libero_goal_states.hdf5"


def test_env_root(tmp_path):
    r, regions, states = paths(str(tmp_path))
    assert Path(r) == tmp_path.resolve()
    assert Path(regions) == tmp_path.resolve() / "data/cerebel/start_regions.json"
    assert Path(states) == tmp_path.resolve() / "data/cerebel/libero_goal_states.hdf5"


if __name__ == "__main__":
    import tempfile
    test_default_root()
    with tempfile.TemporaryDirectory() as d:
        test_env_root(Path(d))
    print("config 检查通过：默认 ROOT =", REPO, "；CEREBEL_ROOT 可以覆盖")

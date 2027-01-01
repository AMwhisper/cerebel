"""碗也靠看第二版（Y2）用的一个小办法：把一个现成的模块另外载入一份，只换掉写死的几处。大家在用的那一份一个字不碰，第二版也不用把整份代码抄一遍。只用标准库。

    Y2 = own(pair_design, OUT="runs/gen2_pair2", START=900, ……)       # 载入以后换名字
    S = own(pair_synth, lines=(("from … import pair_run as yr", "from … import R as yr"),))      # 载入以前换几行字：那个模块一载入就用到的，只能这样换
"""
import importlib.util
import sys
from pathlib import Path


def own(mod, lines=(), **swap):
    """→ 另外载入的那一份。swap 里的名字必须是那个模块本来就有的，lines 里的字必须正好出现一次，免得写错了、其实没换上。"""
    text = Path(mod.__file__).read_text()
    for a, b in lines:
        if text.count(a) != 1:
            raise ValueError(f"{mod.__name__} 里“{a}”出现了 {text.count(a)} 次")
        text = text.replace(a, b)
    name = f"{mod.__name__}__y2"
    spec = importlib.util.spec_from_file_location(name, mod.__file__)
    out = importlib.util.module_from_spec(spec)
    sys.modules[name] = out                                         # 分进程的时候照名字找得到
    exec(compile(text, mod.__file__, "exec"), vars(out))
    lack = [k for k in swap if k not in vars(out)]
    if lack:
        raise NameError(f"{mod.__name__} 里没有 {lack}")
    vars(out).update(swap)
    return out


if __name__ == "__main__":
    import json
    two = own(json, lines=(("def loads(", "def reads("),), dumps=len)
    assert two is not json and two.dumps([1, 2]) == 2 and json.dumps([1]) == "[1]" and two.reads("[3]") == [3] and not hasattr(two, "loads") and json.loads("[3]") == [3]
    for kw, error in (({"nothing": 1}, NameError), ({"lines": (("没有这一行", ""),)}, ValueError)):
        try:
            own(json, **kw)
        except error as e:
            print("写错了会报：", e)
        else:
            raise AssertionError(kw)
    print("另载一份、只换该换的：自检通过")

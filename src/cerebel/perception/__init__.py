"""快感知的第一小块（V，设计见 docs/gen2/plate.md）：从画面里按名字找一样东西、跟住它，报它在哪。只量，现在没有任何入口用它。

    place.py  和模型无关的一半：换算、有效、什么时候找、手上的数、管道怎么传，只用 numpy
    look.py   看图的一半：两个认名字的、SAM 2.1，另起一个进程跑（python -m cerebel.perception.look）
不载入 LIBERO、MuJoCo、cerebel.envs、cerebel.data、cerebel.evaluation，也不载入中间层和上层。
"""

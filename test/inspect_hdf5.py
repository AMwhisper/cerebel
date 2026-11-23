import sys                                                    # 读取命令行参数
import h5py                                                   # 读取 HDF5 文件

path = sys.argv[1]                                            # 第一个命令行参数是文件路径
with h5py.File(path, "r") as f:                               # 以只读方式打开文件
    demos = list(f["data"].keys())                            # data 下面每个键是一条示教
    print(f"示教条数：{len(demos)}，前几个：{demos[:3]}")        # 打印示教数量和名字
    print("\ndata 的属性：")                                   # data 组上附带的元信息
    for k, v in f["data"].attrs.items():                      # 遍历属性
        print(f"  {k}: {str(v)[:200]}")                        # 打印属性名和内容，太长的截断
    d = f["data"][demos[0]]                                   # 取第一条示教
    print(f"\n{demos[0]} 里的内容：")                           # 下面打印它的结构
    d.visititems(lambda name, obj: print(f"  {name}: {getattr(obj, 'shape', '')}"))  # 递归打印所有子项的名字和形状
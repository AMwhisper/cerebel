"""固定相机拍一张：彩色、深度、谁在最前面，和相机的标定（设计见 docs/gen2/plate.md 第 4 节、登记 c 和补的第 1、2 条）。只读仿真：不 forward、不推进物理，调用的人先刷新好；默认没有入口用它。

    cam = Camera(scene)                             # scene.reset 会重建仿真，每次复位以后重开一个；复位以前先 close
    rgb, depth, ids = cam.shoot()                   # 都翻正了：uint8、float32（米，沿相机前方）、每个像素最前面的几何体编号（−1 = 没有）
    cam.of(ids, "plate_1")                          # 哪些像素属于这样东西的刚体
两块画布，共用 robosuite 的 GL 环境：
  彩色    robosuite 自己那块，4 倍多重采样，和 scene.render 逐像素相同
  深度、编号  另开一块，不开多重采样：开着的时候深度取自第一个取样点，偏 0.375 行，桌面上差 0.4～0.6 毫米
深度用画彩色的办法画，编号用画编号的办法画，两遍都不画标记点（site）：robosuite 藏标记点是把透明度取负，彩色里看不见，画编号的那一遍照样会画，连深度也写。透明度小于 1 的在画彩色的那一遍里不写深度，所以酒架上那块几乎全透明的板不在深度里。
每次画以前要重新绑定缓冲，画完还给 robosuite，不然它会读到旧图。robosuite 自带的读编号在 NumPy 2 上溢出，这里自己读。
"""
import numpy as np


class Camera:
    def __init__(self, scene, name="agentview", size=512):
        import mujoco
        self.mj, self.scene, self.name, self.size = mujoco, scene, name, size
        scene.render(name, size)                                    # 先让 robosuite 把自己的画布撑到这么大：撑大是重建一块，重建以后再开我们的
        ph = scene.physics
        self.model, self.data, self.theirs = ph.mj_model, ph.mj_data, ph.sim._render_context_offscreen
        self.id = ph.model.camera_name2id(name)
        self.ours = self.canvas(samples=0)
        self.view = mujoco.MjvCamera()
        self.view.type, self.view.fixedcamid = mujoco.mjtCamera.mjCAMERA_FIXED, self.id
        self.stuff = mujoco.MjvScene(self.model, maxgeom=2000)
        near, far = (float(x) * float(self.model.stat.extent) for x in (self.model.vis.map.znear, self.model.vis.map.zfar))
        self.near, self.far = near, far
        self.bind(self.theirs.con)

    def canvas(self, samples):
        """另开一块画布；开的时候要改的三个画图参数，开完就改回去。"""
        q, g = self.model.vis.quality, self.model.vis.global_
        was = int(q.offsamples), int(g.offwidth), int(g.offheight)
        try:
            q.offsamples, g.offwidth, g.offheight = samples, self.size, self.size
            con = self.mj.MjrContext(self.model, self.mj.mjtFontScale.mjFONTSCALE_150)
        finally:
            q.offsamples, g.offwidth, g.offheight = was
        if con.offSamples != samples:
            raise RuntimeError(f"多重采样要 {samples}，给了 {con.offSamples}")
        return con

    def bind(self, con):
        self.mj.mjr_setBuffer(self.mj.mjtFramebuffer.mjFB_OFFSCREEN, con)

    def close(self):
        self.ours.free()
        self.bind(self.theirs.con)
        self.theirs = self.model = self.data = None                 # 不留着旧仿真的东西

    def look(self):
        """画什么：看得见的几何体照 robosuite 的分组。"""
        opt = self.mj.MjvOption()
        opt.geomgroup[:] = self.theirs.vopt.geomgroup
        return opt

    def draw(self, ids, sites=False):
        """在自己那块画布上画一遍 → (原始像素, 0～1 的深度)，都翻正了。ids：用画编号的办法；sites：画上标记点（只给反证用）。"""
        mj, opt, flags = self.mj, self.look(), self.stuff.flags
        if not sites:
            opt.sitegroup[:] = 0
        mj.mjv_updateScene(self.model, self.data, opt, None, self.view, mj.mjtCatBit.mjCAT_ALL, self.stuff)
        if self.stuff.ngeom >= self.stuff.maxgeom:
            raise RuntimeError("画面里的东西放不下")
        flags[mj.mjtRndFlag.mjRND_SEGMENT] = flags[mj.mjtRndFlag.mjRND_IDCOLOR] = int(ids)
        box, raw, depth = mj.MjrRect(0, 0, self.size, self.size), np.empty((self.size, self.size, 3), np.uint8), np.empty((self.size, self.size), np.float32)
        self.bind(self.ours)
        mj.mjr_render(box, self.stuff, self.ours)
        mj.mjr_readPixels(raw, depth, box, self.ours)
        self.bind(self.theirs.con)
        return raw[::-1], depth[::-1]

    def metres(self, depth):
        """0～1 的深度 → 沿相机前方的米数，双精度算完定成 float32。"""
        return (self.near / (1 - depth.astype(np.float64) * (1 - self.near / self.far))).astype(np.float32)

    def names(self, raw):
        """画编号的像素 → 几何体编号，−1 = 没有几何体。"""
        k = raw.astype(np.int64) @ np.array([1, 256, 65536])
        table = np.full(self.stuff.ngeom + 1, -1, np.int32)
        for g in self.stuff.geoms[:self.stuff.ngeom]:
            if g.segid >= 0 and g.objtype == self.mj.mjtObj.mjOBJ_GEOM:
                table[g.segid + 1] = g.objid
        if k.max() >= len(table):
            raise RuntimeError("读到了没有的编号")
        return table[k]

    def shoot(self):
        rgb = self.scene.render(self.name, self.size)
        return rgb, self.metres(self.draw(ids=False)[1]), self.names(self.draw(ids=True)[0])

    def pose(self):
        """标定，从刷新以后的位姿读 → (位置, 朝向 3×3（列 = 右、上、后）, 竖直视角，度)。"""
        return np.array(self.data.cam_xpos[self.id]), np.array(self.data.cam_xmat[self.id]).reshape(3, 3), float(self.model.cam_fovy[self.id])

    def of(self, ids, body):
        """属于哪个根刚体的像素。body：根刚体名。"""
        m = self.model
        want = self.scene.physics.model.body_name2id(body)
        mine = np.append(m.body_rootid[m.geom_bodyid] == want, False)      # 最后一格给 −1
        return mine[ids]


if __name__ == "__main__":
    from cerebel.envs.libero import LiberoGoalScene
    scene = LiberoGoalScene(8)
    scene.reset(seed=0, settle=0)
    flat = scene.physics.flat_state()
    cam = Camera(scene)
    a, b, plain = cam.shoot(), cam.shoot(), scene.render("agentview", 512)
    plate = cam.of(a[2], scene.physics.object_root_body("plate_1"))
    assert all(np.array_equal(x, y) for x, y in zip(a, b)) and np.array_equal(a[0], plain) and np.array_equal(flat, scene.physics.flat_state()) and int(cam.model.vis.quality.offsamples) == 4
    assert a[0].shape == (512, 512, 3) and a[1].dtype == np.float32 and 2000 < plate.sum() < 20000 and 0.5 < a[1][plate].min() < a[1][plate].max() < 2.0
    assert np.array_equal(cam.metres(cam.draw(ids=True)[1])[plate], a[1][plate])
    cam.close()
    scene.reset(seed=1, settle=0)                                   # 复位重建以后，关了的不碍事
    cam = Camera(scene)
    assert cam.shoot()[1].min() > 0.3
    cam.close()
    scene.close()
    print(f"相机自检通过：同一状态连拍两张逐像素相同，彩色和 scene.render 相同，仿真状态没动；盘子 {int(plate.sum())} 个像素")

"""扁平参数向量上的优化器。

设计取舍：
    模型各层自己攒梯度、自己实现 update_w，没有统一的“参数 ↔ 梯度”配对。
    这里改成在 get_w / get_grad 返回的一维向量上做整体更新，好处是：
        1. 优化器状态只有一份（m / v / t），不需要改任何层的 update_w；
        2. 全局梯度范数裁剪可以一次算完，这是按层裁剪做不到的；
        3. 换优化器只改一处，新增优化器不用碰模型代码。

    代价是每步要把全部参数拼接、散开各一次。玩具规模（数百万参数）无所谓，
    将来参数量上去了再改成持久 buffer。

依赖的对象只需要四个方法（鸭子类型，不 import 具体模型类）：

    model.get_w()     -> (n,)  全部参数
    model.get_grad()  -> (n,)  全部梯度，**顺序必须和 get_w 严格一致**
    model.set_w(w)    -> None  写回参数
    model.zero_grad() -> None  清空梯度缓存
"""

import numpy as np


class Adam:
    """Adam（Adaptive Moment Estimation）。

        m ← β1·m + (1-β1)·g          一阶矩：梯度 EMA，相当于动量
        v ← β2·v + (1-β2)·g²         二阶矩：梯度平方 EMA
        m̂ = m / (1-β1^t)             偏差修正（状态从 0 起跑，前期偏小）
        v̂ = v / (1-β2^t)
        w ← w - lr · m̂ / (√v̂ + ε)

    和“动态学习率”（warmup / cosine，全局随时间变化）不是一回事：
    Adam 是**每个参数、每一时刻**各有一个自适应步长，两者可以叠加使用。

    用法：
        opt = Adam(model, lr=1e-3)
        ...  forward / backward ...
        opt.step()          # 内部会顺带 zero_grad()

    注意：
        * `lr` 是“典型步长”，和 SGD 的 lr 不是一个量级，通常小 1~2 个数量级；
        * `clip` 是全局 L2 范数上限，放在这里而不是 backward 中间，避免对
          不同层做不均匀的缩放；
        * 状态（m/v）不进入 get_w/set_w，需要断点续训时用 state_dict()。
    """

    def __init__(self, model, lr: float = 1e-3, betas=(0.9, 0.999),
                 eps: float = 1e-8, clip: float or None = 5.0):
        """
        :param model: 提供 get_w / get_grad / set_w / zero_grad 的对象
        :param lr: 典型步长
        :param betas: (β1, β2)
        :param eps: 分母保护项
        :param clip: 全局梯度范数上限；None 表示不裁剪。
                     默认 5.0 而不是常用的 1.0，是因为模型 backward 里已经逐层
                     裁过一次，这里的阈值只是防爆炸的保险，调太低等于二次压缩。
        """
        self.model = model
        self.lr = float(lr)
        self.b1, self.b2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.clip = clip

        n = model.get_w().size
        self.m = np.zeros(n)  # 一阶矩
        self.v = np.zeros(n)  # 二阶矩
        self.t = 0  # 已经走了多少步（偏差修正用）

        self.last_grad_norm = 0.0  # 诊断用：最近一次裁剪前的全局梯度范数

    @property
    def n_params(self) -> int:
        return self.m.size

    def step(self, lr: float or None = None):
        """
        走一步。必须在梯度已经累积完成之后调用，调用后梯度自动清零。

        :param lr: 为 None 时用 self.lr；传入则覆盖并记住（后续步骤继续用它）
        """
        if lr is not None:
            self.lr = float(lr)

        g = np.asarray(self.model.get_grad(), dtype=np.float64)
        if g.size != self.m.size:
            raise ValueError(
                f"梯度长度 {g.size} 与优化器状态长度 {self.m.size} 不一致；"
                f"检查 get_grad() 是否与 get_w() 严格同序同长。"
            )

        gnorm = float(np.linalg.norm(g))
        if not np.isfinite(gnorm):
            raise FloatingPointError("梯度出现 NaN/Inf，训练已发散")
        self.last_grad_norm = gnorm
        if self.clip is not None and gnorm > self.clip:
            g = g * (self.clip / (gnorm + 1e-12))

        self.t += 1
        # 尽量原地更新：参数向量有几百万元素，每步多分配一个临时数组
        # 就是几十 MB 的内存流量，这里把临时数组控制在 3 个。
        self.m *= self.b1
        self.m += (1.0 - self.b1) * g
        self.v *= self.b2
        self.v += (1.0 - self.b2) * (g * g)

        denom = np.sqrt(self.v / (1.0 - self.b2 ** self.t))  # √v̂
        denom += self.eps

        update = self.m / (1.0 - self.b1 ** self.t)  # m̂
        update /= denom
        update *= self.lr

        w = self.model.get_w()
        w -= update
        self.model.set_w(w)
        self.model.zero_grad()

    def state_dict(self) -> dict:
        """断点续训用：参数本身走 model.get_w()，这里只存优化器状态。"""
        return {"t": self.t, "lr": self.lr, "m": self.m.copy(), "v": self.v.copy()}

    def load_state_dict(self, state: dict):
        m = np.array(state["m"], dtype=np.float64)
        v = np.array(state["v"], dtype=np.float64)
        if m.size != self.m.size or v.size != self.v.size:
            raise ValueError(f"优化器状态长度不匹配：{m.size} != {self.m.size}")
        self.m, self.v = m, v
        self.t = int(state["t"])
        self.lr = float(state["lr"])

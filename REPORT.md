# CaP-Analyzer

## 1. Introduction

随着 GPT Astra 等 coding agent 的发展，开始有越来越多的工作使用 coding agent 写程序来操作机械臂。相比于神经网络，这些操作机器人的控制程序更加易于进行分析，使得得以确保动作的安全。于是，本项目对此类程序进行静态分析，尝试计算出机械臂的操作空间范围。By far 这应该是第一个尝试用静态量化分析来分析机械臂控制代码的项目。

具体而言，我们面向一类简化的 Code as Policies（CaP）机器人控制程序：程序包含算术运算、分支循环、未知的布尔反馈 `feedback(...)`、连续区间传感器输入 `sensor(lo, hi)` 以及末端移动指令 `move_eef(target)`。给定程序与机器人模型，工具在执行前，计算一张三维 voxel grid，覆盖整条机械臂可能经过的所有空间。

分析器通过标准前向抽象解释的方式，构造了一个特殊的抽象，并在提炼出来的程序的 CFG 上进行流敏感的量化分析，来得到最终的分析结果。

这里面一个难点在于如何在抽象域中进行 Inverse Kinematics (IK)，即通过移动末端的指令 `move_eef(target)` 来获取每一个关节的位置。这需要抽象在表达能力足够强的同时，又能够支持诸如合并之类的操作。

下面，通过常识，我们知道在这样的程序中：

- 不涉及指针
- 活跃变量较少，故先做活跃变量分析
- if 分支的条件形式较简单，故条件压缩可以较粗糙

## 2. Method

### 2.1 Polynomial Abstract Field

由于机械臂关节角 $q[0,\dots,k]$ 间，以及和末端的目标之间，存在各种复杂的关系，故普通的区间抽象，或者八边形抽象，或者凸包抽象，都无法简单表达这些关系。

于是，参考 Taylor Models and Other Validated Functional Inclusion Methods (2003)，我们首先对程序做活跃变量分析（实际上，可以想象到这些程序的活跃变量很难很多），然后再将程序中的活跃变量、机械臂关节角 $q$ 和当前目标 $g$ 统一表示为区域 $(P,I,e)$

$$
x \in \{P(u) + \epsilon \mid |u_j|\le 1,\, |\epsilon|\le e,\, u_j^2=1\;(j\in I)\}
$$

其中，$P$ 为次数 $\le 5$ 的多项式，$I\subseteq [\dim(u)]$，$e$ 为标量：

- $u$ 的维度 $\le$ 机械臂 DOF 的维度。
- $I$ 为维度集合，使得一些维度能够表达离散的不连续值。

下面给出如此区域的 toy example：

![](figures/toy_domain.png)

### 2.2 Operations

在如上抽象域上，控制流分析涉及以下基本操作：

- 基本运算：
  - 多项式加减直接按系数相加减。
  - 乘法超出次数上限的高次项可以直接吸收到余项 $e$ 中。需要注意 $u_j^2=1\;(j\in I)$ 的项可以直接降次。

- 连续不确定输入：
  - 遇到不确定的 `y = sensor(lo, hi)` 时，若 $u$ 的维度未达上限，新增一维连续共享参数 $u_{\text{new}} \in [-1, 1]$，令

    $$
    P_y(u, u_{\text{new}}) = \frac{\text{lo} + \text{hi}}{2} + \frac{\text{hi} - \text{lo}}{2}\,u_{\text{new}},\qquad e_y = 0
    $$

    其他已有变量对该维系数为 $0$；若维度已满，则取中点并将半宽 $\frac{\text{hi} - \text{lo}}{2}$ 直接并入余项 $e$。

- Join：
  - 两个分支 $P^{(1)}(u), P^{(2)}(u)$ 汇合时，引入一个新的共享参数 $u_{\text{new}}$，将所有活跃变量、关节角和目标统一写为

    $$
    P(u, u_{\text{new}}) = \frac{P^{(1)}(u) + P^{(2)}(u)}{2} + \frac{P^{(1)}(u) - P^{(2)}(u)}{2}\,u_{\text{new}}
    $$

    其端点 $u_{\text{new}}^2=1$ 分别对应两条分支。当多条分支合并的时候，取连续区间 $u_{\text{new}} \in [-1, 1]$。
  - 当 $u$ 的维度已达上限时，直接取中点多项式 $P(u) = \frac{P^{(1)}(u) + P^{(2)}(u)}{2}$，将半差 $\frac{P^{(1)}(u) - P^{(2)}(u)}{2}$ 的上界直接并入余项 $e$ 中；维度足够时，乘上 $u_{\text{new}}$ 后超次的高次项也同样并入 $e$。

- 活跃变量：
  - 程序变量不再活跃后从抽象状态中移除，同时回收去掉变量后在所有多项式中系数都为 0 的参数维度 $u_j$。

- 变窄：
  - 由于 if 分支条件较简单，且求解显然较难，故对于可达的分支：
    - 在条件能唯一确定某个离散分量 $u_j=1$ 或者 $u_j=-1$ 时，代入多项式并同步收窄。
    - 否则对于如 $a\in[l,r]$，将其看作一个新变量 `a_1 = sensor(l, r)`。

- 加宽：
  - 前若干次到达暂缓加宽，以保留有界循环精度；之后将仍在扩张的边界外推至程序中最大的 constant。

### 2.3 Abstract IK

机械臂的末端位姿 $f(q)$ 是关节角 $q$ 的非线性函数，直接反解 $f^{-1}(g)$ 既不唯一也难以解析求解。实践中，此类控制程序往往使用 Differential IK 将一次 `move_eef(target)` 拆成固定步数的小步迭代：在剩余 $k$ 步时，用当前 Jacobian 矩阵 $J(q) = \frac{\partial f}{\partial q}$ 做局部线性近似，按剩余误差计算 $\Delta p = \frac{g - f(q)}{k}$，再通过伪逆求最小范数的关节增量，得到：

$$
q \leftarrow q + J(q)^+\Delta p
$$

于是难点来到了如何在如上的抽象域中支持这样的操作：

- 转化为线性方程：
  - 求最小范数关节增量 $\Delta q = J(q)^+\Delta p$ 等价于带等式约束的优化问题 $\min_{\Delta q}\frac{1}{2}\|\Delta q\|_2^2\;\text{s.t.}\; J\Delta q = \Delta p$，引入拉格朗日乘子 $\lambda$ 后化为线性方程 $A X = b$：

    $$
    \begin{pmatrix} I & K^\top \\ K & 0 \end{pmatrix}\begin{pmatrix} \Delta q \\ \lambda \end{pmatrix} = \begin{pmatrix} 0 \\ \tilde{\Delta p} \end{pmatrix}
    $$

    其中 $K, \tilde{\Delta p}$ 为按中心 Jacobian 奇异值缩放后的 Jacobian 与末端误差。此处分块矩阵中每个元素都是关于 $u$ 的多项式。

- 迭代构造近似逆与候选解：
  - 注意分块矩阵 $\begin{pmatrix} I & K^\top \\ K & 0 \end{pmatrix}$ 的逆只依赖于 $G = K K^\top$ 的逆：

    $$
    \begin{pmatrix} I & K^\top \\ K & 0 \end{pmatrix}^{-1} = \begin{pmatrix} I - K^\top G^{-1} K & K^\top G^{-1} \\ G^{-1} K & -G^{-1} \end{pmatrix}
    $$

  - 为避免多项式矩阵直接求逆，先忽略余项 $e$，在多项式算术上对 $G$ 做 Newton-Schulz 迭代：

    $$
    Y_{t+1} = Y_t + Y_t(I - G Y_t),\qquad Y_0 = \frac{I}{\|G\|_2}
    $$

    由于 $I - G Y_{t+1} = (I - G Y_t)^2$，误差每步平方收敛（至多迭代 16 步）。将所得 $Y \approx G^{-1}$ 代回上述公式即得近似逆矩阵 $C$，再经一次残差修正得到解：

    $$
    \hat{X}_0 = C b,\qquad \hat{X} = \hat{X}_0 + C(b - A\hat{X}_0)
    $$

- 计算误差：
  - 上面得到的是近似解，为了确保分析的可靠性，我们需要严格界定误差：对真实方程 $A X = b$ 左乘 $C$ 并记偏差 $\delta = X - \hat{X}$、残差矩阵 $E = I - C A$，有 $(I - E)\delta = C(b - A\hat{X})$。在含全部参数与余项的整个抽象区域上取逐元素上界矩阵 $M \ge |E|$（$M$ 为常数矩阵）。由 Neumann 级数 $|(I - E)^{-1}| = |\sum_{t=0}^\infty E^t| \le \sum_{t=0}^\infty M^t = (I - M)^{-1}$，可得真解偏差的严格上界：

    $$
    |X - \hat{X}| \le (I - M)^{-1}\,|C(A\hat{X} - b)|
    $$

  - 同时由 $G^{-1}$ 的上界验证整个区域上 $J(q)$ 的最小奇异值未触发原控制器的伪逆奇异值截断。

### 2.4 计算空间覆盖

计算机械臂空间的覆盖：

- 对每一步得到的抽象关节角，通过 FK 即可计算所有 link 的凸包。
- 相邻两步之间按关节角线性插值 $q(s) = (1 - s)q^{(t)} + s q^{(t+1)}\;(s \in [0, 1])$ 时，连杆上的点沿圆弧运动、可能凸出两端包围盒之外。由一维线性插值误差界，曲线 $p(s)$ 偏离两端连线的距离不超过 $\frac{1}{8}\max_{s \in [0, 1]} |p''(s)|$，即需要算出机械臂关节的角速度上界。
- 沿机械臂，第 $i$ 段刚体的角速度上界为 $\sum_{j \le i} |\Delta q_j|$，到末端最大臂长 $w_i$ 处的向心加速度上界为 $w_i\left(\sum_{j \le i}|\Delta q_j|\right)^2$。逐段累加后将两端包围盒并集向外扩张：

  $$
  m = \frac{1}{8} \sum_i w_i \left(\sum_{j \le i} |\Delta q_j|\right)^2
  $$

  即可保守覆盖相邻两步间的整段连续运动。最后将所有可达移动的包围盒合并，得到三维 voxel grid。

## 3. Evaluation

我们在 7-DOF Franka Panda 与 9-DOF RoboPanoptes 上测试了三个样例（voxel 分辨率 2.5 cm）。以下为渲染结果（点击预览图播放视频）：

[![retry](renders/grasp_retry/retry.jpg)](renders/grasp_retry/retry.mp4)

[![parcel](renders/parcel/parcel.jpg)](renders/parcel/parcel.mp4)

[![pick](renders/pick/pick.jpg)](renders/pick/pick.mp4)

空间占用体积（静态分析结果 / 具体采样结果）：

- [`retry`](showcase/retry.cap)：
  - Franka (7-DOF)：`0.166 m³` / `0.133 m³`
  - RoboPanoptes (9-DOF)：`0.037 m³` / `0.024 m³`
- [`parcel`](showcase/parcel.cap)：
  - Franka (7-DOF)：`0.165 m³` / `0.161 m³`
  - RoboPanoptes (9-DOF)：`0.047 m³` / `0.038 m³`
- [`pick`](showcase/pick.cap)（含连续区间输入 `sensor(-0.025, 0.025)`）：
  - Franka (7-DOF)：`0.119 m³` / `0.117 m³`
  - RoboPanoptes (9-DOF)：`0.021 m³` / `0.021 m³`

## 4. 代码结构

```
cap_ana: 核心分析代码
showcase: 包含 3 个 demo cases
demos: 用来渲染 demo
figures: 报告插图
renders: 视频结果
```

`cap_ana` 中的模块包括：

| 模块 | 职责 |
| --- | --- |
| [`cap_ana/poly.py`](cap_ana/poly.py) | 多项式与区间余项算术 |
| [`cap_ana/state.py`](cap_ana/state.py) | 抽象状态和各种 operations |
| [`cap_ana/ik.py`](cap_ana/ik.py) | Abstract IK 相关内容 |
| [`cap_ana/robot.py`](cap_ana/robot.py) | MuJoCo 机械臂模型和控制器 |
| [`cap_ana/cfg.py`](cap_ana/cfg.py) | CFG 表示，活跃变量分析与表达式求值 |
| [`cap_ana/analyzer.py`](cap_ana/analyzer.py) | 工作队列主求解器 |

## 5. Limitation

- 在机械臂 DOF 较高时，长链汇合场景中多项式乘法仍较耗时，一个 improvement 是对多项式乘法尝试进行加速和优化。
- 当前不支持函数调用，无法支持过程间分析。一个 improvement 是继续将其改进，使得其能支持过程间分析。
- 当区域跨度过大导致 Neumann 认证条件不成立，或区域逼近奇异位形触发伪逆截断时，分析器无法处理。一个 improvement 是找到一些更好的处理误差和 Neumann 余项的办法。

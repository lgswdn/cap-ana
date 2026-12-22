# CaP-Analyzer

## 1. Introduction

With the rise of coding agents such as GPT Astra, an increasing number of works use coding agents to write programs that directly control robotic arms. Compared to neural networks, explicit robot control programs are much easier to analyze, making it possible to verify motion safety before execution. This project performs static analysis on such programs to compute the reachable workspace of a robotic arm. As far as we know, this is the first project to apply static quantitative program analysis to robotic arm control code.

Specifically, we target a simplified subset of Code as Policies (CaP) robot control programs containing arithmetic operations, branches and loops, unknown boolean feedback `feedback(...)`, continuous interval sensor inputs `sensor(lo, hi)`, and end-effector motion commands `move_eef(target)`. Given a program and a robot model, the tool computes a 3D voxel grid before execution that conservatively covers all space the entire arm can pass through.

The analyzer follows standard forward abstract interpretation: it constructs a tailored abstract domain and performs flow-sensitive quantitative analysis over the program's control-flow graph (CFG) to obtain the final workspace bound.

A central challenge is performing Inverse Kinematics (IK) directly in the abstract domain—determining every joint angle from an end-effector command `move_eef(target)`. This requires an abstract domain expressive enough to capture nonlinear kinematic dependencies while still supporting control-flow operations such as join.

By domain common sense, control programs of this kind satisfy several structural properties:

- No pointers or heap aliasing.
- Few live variables, so liveness analysis can be run up front to keep state size small.
- Simple `if` branch conditions, so condition narrowing can stay lightweight.

## 2. Method

### 2.1 Polynomial Abstract Domain

Because joint angles $q[0, \dots, k]$ exhibit complex nonlinear dependencies both among themselves and with the end-effector target, standard interval, octagon, or convex hull abstractions cannot accurately represent these relationships.

Following Taylor Models and Other Validated Functional Inclusion Methods (2003), we first run liveness analysis on the program (as noted above, the number of live variables is small), and then jointly represent all live program variables, robot joint angles $q$, and current target $g$ in a unified domain $(P, I, e)$:

$$
x \in \{P(u) + \epsilon \mid |u_j| \le 1,\, |\epsilon| \le e,\, u_j^2 = 1\;(j \in I)\}
$$

where $P$ is a polynomial of degree $\le 5$, $I \subseteq [\dim(u)]$, and $e$ is a scalar remainder bound:

- The dimension of $u$ is at most the robot's DOF.
- $I$ is the set of discrete parameter dimensions, allowing selected dimensions to represent discontinuous branch values.

A toy example of this domain is shown below:

![](figures/toy_domain.png)

### 2.2 Operations

Control-flow analysis over this abstract domain consists of the following operations:

- Arithmetic:
  - Polynomial addition and subtraction add or subtract matching coefficients directly, while summing the remainder bounds.
  - Multiplication absorbs any term exceeding the degree limit into the remainder $e$. For discrete dimensions $j \in I$, the identity $u_j^2 = 1$ reduces squared factors immediately without increasing degree.

- Continuous uncertain input:
  - Upon `y = sensor(lo, hi)`, if $\dim(u)$ has not reached its cap, we allocate a new continuous shared parameter $u_{\text{new}} \in [-1, 1]$ and set

    $$
    P_y(u, u_{\text{new}}) = \frac{\text{lo} + \text{hi}}{2} + \frac{\text{hi} - \text{lo}}{2}\,u_{\text{new}},\qquad e_y = 0
    $$

    with zero coefficient for $u_{\text{new}}$ in all other existing variables. If $\dim(u)$ is already at the cap, we take the midpoint and absorb the half-width $\frac{\text{hi} - \text{lo}}{2}$ directly into $e$.

- Join:
  - When two branches $P^{(1)}(u)$ and $P^{(2)}(u)$ merge, we introduce a new shared parameter $u_{\text{new}}$ and represent every live variable, joint angle, and target uniformly as

    $$
    P(u, u_{\text{new}}) = \frac{P^{(1)}(u) + P^{(2)}(u)}{2} + \frac{P^{(1)}(u) - P^{(2)}(u)}{2}\,u_{\text{new}}
    $$

    where the discrete endpoints $u_{\text{new}}^2 = 1$ correspond to the two branches. When more than two branches are merged, $u_{\text{new}}$ takes the continuous interval $[-1, 1]$.
  - When $\dim(u)$ is already at its cap, we keep the midpoint polynomial $P(u) = \frac{P^{(1)}(u) + P^{(2)}(u)}{2}$ and absorb an upper bound on the half-difference $\frac{P^{(1)}(u) - P^{(2)}(u)}{2}$ into $e$. When a new dimension is allocated, any term whose degree exceeds the cap after multiplying by $u_{\text{new}}$ is likewise absorbed into $e$.

- Liveness:
  - Once a program variable is no longer live, it is removed from the abstract state, and any parameter dimension $u_j$ whose coefficients become zero across all remaining polynomials is reclaimed.

- Narrowing:
  - Since branch conditions are simple while exact polynomial constraint solving is hard, reachable branches are handled in two cases:
    - When the condition uniquely pins a discrete component $u_j = 1$ or $u_j = -1$, we substitute that value into all polynomials to narrow every correlated variable simultaneously.
    - Otherwise, for a narrowed interval such as $a \in [l, r]$, we treat it as a fresh continuous sensor variable `a_1 = sensor(l, r)`.

- Widening:
  - Widening is delayed for the first few iterations at loop back-edges to preserve precision on short bounded loops; afterward, any still-expanding bound is extrapolated to the largest constant appearing in the program.

### 2.3 Abstract IK

The end-effector pose $f(q)$ is a nonlinear function of the joint angles $q$, so directly inverting $f^{-1}(g)$ is neither unique nor analytically tractable. In practice, such control programs use differential IK to split each `move_eef(target)` into a fixed number of small steps: with $k$ steps remaining, the controller linearizes locally via the Jacobian $J(q) = \frac{\partial f}{\partial q}$, computes the step error $\Delta p = \frac{g - f(q)}{k}$, and takes the minimum-norm joint increment via the pseudoinverse:

$$
q \leftarrow q + J(q)^+\Delta p
$$

The key challenge is supporting this update over our abstract domain:

- Reformulation as a linear system:
  - Finding the minimum-norm increment $\Delta q = J(q)^+\Delta p$ is equivalent to the equality-constrained quadratic program $\min_{\Delta q}\frac{1}{2}\|\Delta q\|_2^2\;\text{s.t.}\; J\Delta q = \Delta p$. Introducing Lagrange multipliers $\lambda$ yields the block linear system $A X = b$:

    $$
    \begin{pmatrix} I & K^\top \\ K & 0 \end{pmatrix}\begin{pmatrix} \Delta q \\ \lambda \end{pmatrix} = \begin{pmatrix} 0 \\ \tilde{\Delta p} \end{pmatrix}
    $$

    where $K$ and $\tilde{\Delta p}$ are the Jacobian and end-effector error scaled by the singular values of the center Jacobian. Every entry of this block matrix is a polynomial in $u$.

- Constructing the approximate inverse and candidate solution:
  - The inverse of the block matrix $\begin{pmatrix} I & K^\top \\ K & 0 \end{pmatrix}$ depends only on the inverse of the small matrix $G = K K^\top$:

    $$
    \begin{pmatrix} I & K^\top \\ K & 0 \end{pmatrix}^{-1} = \begin{pmatrix} I - K^\top G^{-1} K & K^\top G^{-1} \\ G^{-1} K & -G^{-1} \end{pmatrix}
    $$

  - To avoid inverting a polynomial matrix directly, we temporarily drop the remainder $e$ and run Newton-Schulz iterations on $G$ in polynomial arithmetic:

    $$
    Y_{t+1} = Y_t + Y_t(I - G Y_t),\qquad Y_0 = \frac{I}{\|G\|_2}
    $$

    Because $I - G Y_{t+1} = (I - G Y_t)^2$, the error converges quadratically (at most 16 iterations). Substituting the resulting $Y \approx G^{-1}$ back into the block-inverse formula yields an approximate inverse $C$, and one step of residual refinement produces the candidate solution:

    $$
    \hat{X}_0 = C b,\qquad \hat{X} = \hat{X}_0 + C(b - A\hat{X}_0)
    $$

- Error certification:
  - Because $\hat{X}$ is only approximate, ensuring soundness requires a strict error bound. Multiplying the true equation $A X = b$ on the left by $C$, with error $\delta = X - \hat{X}$ and residual matrix $E = I - C A$, gives $(I - E)\delta = C(b - A\hat{X})$. Taking an elementwise constant upper-bound matrix $M \ge |E|$ over the entire abstract region (including all parameters and remainders), the Neumann series $|(I - E)^{-1}| = |\sum_{t=0}^\infty E^t| \le \sum_{t=0}^\infty M^t = (I - M)^{-1}$ yields a strict bound on the deviation from the true solution:

    $$
    |X - \hat{X}| \le (I - M)^{-1}\,|C(A\hat{X} - b)|
    $$

  - Meanwhile, the bound on $G^{-1}$ verifies that the minimum singular value of $J(q)$ across the entire region stays above the controller's pseudoinverse truncation threshold.

### 2.4 Swept Volume Computation

Computing the spatial coverage of the robotic arm proceeds as follows:

- At each step, polynomial forward kinematics (FK) on the abstract joint angles produces convex-hull bounding boxes for every link.
- When linearly interpolating joint angles between two adjacent steps, $q(s) = (1 - s)q^{(t)} + s q^{(t+1)}\;(s \in [0, 1])$, points on rigid links move along circular arcs and can bulge outside the union of the endpoint bounding boxes. By the 1D linear-interpolation error bound, a curve $p(s)$ deviates from the chord between its endpoints by at most $\frac{1}{8}\max_{s \in [0, 1]} |p''(s)|$, which reduces to bounding the angular velocity along the kinematic chain.
- Along the arm, the $i$-th rigid body has angular velocity bounded by $\sum_{j \le i} |\Delta q_j|$, so at maximum lever arm $w_i$ its centripetal acceleration is bounded by $w_i\left(\sum_{j \le i}|\Delta q_j|\right)^2$. Summing over the chain and inflating the union of the endpoint boxes by

  $$
  m = \frac{1}{8} \sum_i w_i \left(\sum_{j \le i} |\Delta q_j|\right)^2
  $$

  conservatively covers the entire continuous motion between adjacent steps. Merging the boxes across all reachable moves yields the final 3D voxel grid.

## 3. Evaluation

We evaluate three examples on a 7-DOF Franka Panda and a 9-DOF RoboPanoptes (2.5 cm voxel resolution). Rendered results are shown below (click each preview image to play the video):

[![retry](renders/grasp_retry/retry.jpg)](renders/grasp_retry/retry.mp4)

[![parcel](renders/parcel/parcel.jpg)](renders/parcel/parcel.mp4)

[![pick](renders/pick/pick.jpg)](renders/pick/pick.mp4)

Occupied workspace volume (static analysis / concrete sampling):

- [`retry`](showcase/retry.cap):
  - Franka (7-DOF): `0.166 m³` / `0.133 m³`
  - RoboPanoptes (9-DOF): `0.037 m³` / `0.024 m³`
- [`parcel`](showcase/parcel.cap):
  - Franka (7-DOF): `0.165 m³` / `0.161 m³`
  - RoboPanoptes (9-DOF): `0.047 m³` / `0.038 m³`
- [`pick`](showcase/pick.cap) (with continuous interval input `sensor(-0.025, 0.025)`):
  - Franka (7-DOF): `0.119 m³` / `0.117 m³`
  - RoboPanoptes (9-DOF): `0.021 m³` / `0.021 m³`

## 4. Code Structure

```
cap_ana: core static analyzer
showcase: 3 demo cases
demos: demo rendering scripts
figures: report illustrations
renders: rendered videos and previews
```

The modules under `cap_ana` are:

| Module | Responsibility |
| --- | --- |
| [`cap_ana/poly.py`](cap_ana/poly.py) | Polynomial and interval-remainder arithmetic |
| [`cap_ana/state.py`](cap_ana/state.py) | Abstract state and domain operations |
| [`cap_ana/ik.py`](cap_ana/ik.py) | Abstract differential IK and Neumann certification |
| [`cap_ana/robot.py`](cap_ana/robot.py) | MuJoCo robot model and controller |
| [`cap_ana/cfg.py`](cap_ana/cfg.py) | CFG construction, liveness analysis, and expression evaluation |
| [`cap_ana/analyzer.py`](cap_ana/analyzer.py) | Worklist fixed-point solver |

## 5. Limitations

- For higher-DOF arms with long chains of branch merges, polynomial multiplication remains relatively expensive; a natural improvement is accelerating and optimizing polynomial multiplication.
- Function calls and interprocedural analysis are not yet supported; extending the analyzer to support interprocedural analysis is a direct next step.
- When an abstract region spans too wide a range for the Neumann certification condition to hold, or approaches a singular configuration that triggers pseudoinverse truncation, the analyzer reports unknown; finding tighter ways to manage errors and Neumann remainders is a worthwhile improvement.

---
title: "Finite elements with an a priori error theory against physics-informed neural networks: relative error against solve time on one CPU, for Poisson in 1D and 2D and Allen-Cahn in 1D"
slug: pinn-vs-finite-elements
status: not-reproduced
domain: scientific computing (numerical solution of partial differential equations)
problem: "approximate the solutions of the 1D and 2D Poisson equations and the 1D Allen-Cahn equation, judged on the relative l2 error at fixed evaluation points against the wall-clock solve time on the same CPU"
sources:
  - doi:10.1093/imamat/hxae011 (Grossmann, Komorowska, Latz, Schönlieb, IMA J. Appl. Math. 89(1), 143-174, 2024; the version cited)
  - arXiv:2302.04107 (the same study, v1, 2023)
  - https://github.com/TamaraGrossmann/FEM-vs-PINNs (commit f295ec6: code and evaluation grids)
  - doi:10.1016/j.jcp.2024.113656 (Urbán, Stefanou, Pons, J. Comput. Phys. 523, 2025: the strong PINN recipe)
  - doi:10.1038/s42256-024-00897-5 (McGreivy and Hakim, Nature Machine Intelligence 6, 2024: comparison at equal accuracy)
data:
  name: "Simulated: manufactured analytic solutions (Poisson) and a Fourier spectral reference (Allen-Cahn), generated in code; the source's evaluation grids and Allen-Cahn reference fetched for a cross-check (four files, listed under Reproduction, Data)"
  url: https://raw.githubusercontent.com/TamaraGrossmann/FEM-vs-PINNs/f295ec6bb4b746e0029bff5b5f512fb949603256/Eval_Points/1D_Allen-Cahn/eval_solution_mat.json
  licence: "generated data need none; the source repository has no licence file (all rights reserved by default), so its four files are read locally for the cross-check and never committed or redistributed"
  sha256: a1716df61794fbb0d8244d921bab57a6e366013975cc0dbae0cad720a6405c74
score_claimed: 7/14
score_verified: 11/14
rubric: 0.2.0
updated: 2026-12-17
---

# Finite elements with an a priori error theory against physics-informed neural networks: relative error against solve time on one CPU, for Poisson in 1D and 2D and Allen-Cahn in 1D

## At a glance

- **Verdict**: not-reproduced (simplification by the BASE gate)
- **Score**: verified 11/14; claimed 7/14; rubric 0.2.0
- **Deciding choice**: the FEM candidate fixed before the run is the h-refined P1 and P2 ladders; flips BASE from 0 to 2 if elements of degree 3 to 6 counted (tested by rerun), where the post hoc timed check gives L(P2, P-1D) = 2.55 and the judge's reading A totals 13/14.
- **Regime**: 1D and 2D Poisson and 1D Allen-Cahn on one CPU (Ryzen 7 7700, 8 single-thread workers); the main run took 3,003 s and the ablations ran on a rented CPU pod.
- **Main failure**: C4 on P-1D: a tuned float64 PINN reaches 5.0e-13 at 27 s, below the 5.4e-11 round-off floor of the planned FEM ladders; the other four pairs are dominated by at least 1.22 decades.
- **Checks**: script lint 0 errors (2026-12-20); judge 2026-12-17 (final rescore)

## In one paragraph

Grossmann et al. (2024) solved Poisson in 1D, 2D and 3D, Allen-Cahn and a Schrödinger equation with piecewise-linear
finite elements (FEM) and with vanilla physics-informed neural networks (PINNs), and report that "physics-informed
neural networks have not been able to outperform the finite element method" in solution time and accuracy; read from
their figures, the smallest gap in training time over a finite element solve at least as accurate is 3.75, 2.45 and
4.70 orders of magnitude for 1D Poisson, 2D Poisson and Allen-Cahn. The elegant solution is the classical one: a
Galerkin discretisation whose unknowns are nodal values fixed by one sparse solve, whose only design choice is the
mesh size, and whose a priori theory predicts that the error falls fourfold each time the mesh is halved. The
reproduction reruns the 1D and 2D Poisson problems and Allen-Cahn with both methods on one CPU, extends the finite
element ladder to coarse meshes so that every PINN is compared at
equal accuracy, replaces the source's finite element reference for Allen-Cahn with a spectral one, and adds a tuned
strong PINN (exact boundary conditions, Fourier or periodic input features, float64, Adam then BFGS, after Urbán et
al. 2025). The key claim is that every PINN state, vanilla or strong, is dominated: some finite element run is at
least as accurate and at least twice as fast. The lesson to be confirmed: for a forward problem in low dimension with a
known PDE, a discretisation with an error theory is the baseline an ML solver has to beat at equal accuracy, and a
published timing ratio deserves a reading of its timing code first. Outcome (2026-12-17, the local main run and the
ablations on a CPU pod): not reproduced. Every PINN state that the planned P1 and P2 ladders can match is slower by 1.2
decades or more, and a tuned float64 PINN on 1D Poisson reaches $5\times10^{-13}$, below the $5.4\times10^{-11}$
round-off floor of those h-refined ladders; elements of degree 5 and 6 reach below it in about 1.4 ms, which makes
every PINN state dominated again (pod FEM times against desktop PINN states; a post-hoc sensitivity that leaves the
verdict as set). Final verified score 11/14, verdict simplification by the BASE gate.

## The problem

- **Prediction**: an approximation $u_h$ of the solution $u$ of a given PDE from the equation, its domain, boundary
  and initial data alone (a forward problem, one solve, no observations of $u$). All quantities are dimensionless;
  times are wall-clock seconds.
- **The three problems** (the source's Sec. 4.1, 4.2 and 5, Eq. 4.1 to 4.3 and 5.1; the code confirms each sign):
  - **P-1D**: $u''(x) = (4x^3 - 6x)\,e^{-x^2}$ on $(0, 1)$, $u(0) = 0$, $u(1) = e^{-1}$; solution $u(x) = x\,e^{-x^2}$.
  - **P-2D**: $\Delta u = f$ on $\Omega = (0,1)^2$ with
    $f(x,y) = 2\big(x^4(3y-2) + x^3(4-6y) + x^2(6y^3 - 12y^2 + 9y - 2) - 6x(y-1)^2 y + (y-1)^2 y\big)$,
    $u(x, 0) = 0$ and $\partial_n u = 0$ on $x = 0$, $x = 1$ and $y = 1$; solution $u = x^2(x-1)^2\,y\,(y-1)^2$.
  - **AC** (Allen-Cahn): $\partial_t u = \varepsilon\,\partial_{xx} u - \tfrac{2}{\varepsilon}\,u(1-u)(1-2u)$ for
    $x \in [0, 1]$ with periodic boundary conditions and $t \in [0, T]$, $T = 0.05$, $\varepsilon = 0.01$,
    $u(0, x) = \tfrac12 + \tfrac14\sin(2\pi x) + \tfrac14\sin(16\pi x)$. No closed form. The phases $u \approx 0$ and
    $u \approx 1$ are stable, $u = \tfrac12$ is unstable with growth rate $1/\varepsilon = 100$, and the interfaces
    have width of order $\varepsilon$.
- **Judged metric**: each solve yields an error $e$ and a time $t$.
  - Error on a fixed set of evaluation points $X = \{x_1, \dots, x_{\lvert X\rvert}\}$, the source's sets (Sec. 4.1.3,
    5.0.3 and the repository files):
    $$e = \frac{\lVert u_h(X) - u(X)\rVert_2}{\lVert u(X)\rVert_2},$$
    with $\lvert X\rvert = 512$ Latin-hypercube points for P-1D and $\lvert X\rvert = 1000$ for P-2D. For AC, the mean
    over the source's 100 output times $t_k$ of the relative error on the $7994$ points $X = \{j/7993\}_{j=0}^{7993}$:
    $$e = \frac{1}{100}\sum_{k=1}^{100}\frac{\lVert u_h(t_k, X) - u_{\mathrm{ref}}(t_k, X)\rVert_2}{\lVert u_{\mathrm{ref}}(t_k, X)\rVert_2}, \qquad t_k = \frac{\lfloor \mathrm{linspace}(1, 1500, 100)_k \rfloor}{30000}.$$
  - Solve time $t$: wall-clock seconds on one CPU core, from the problem data to the discrete solution. FEM: mesh,
    basis, assembly, boundary conditions and solves (every time step for AC). PINN: network construction and
    initialisation, collocation sampling and every optimisation step. Evaluation at $X$ is timed apart (proxy metric).
  - The two are combined at equal or better accuracy, McGreivy and Hakim's Rule 1 ("make comparisons at either equal
    accuracy or equal runtime"). Over the FEM runs $i$ with errors $e^F_i$ and times $t^F_i$, the FEM time to reach
    error $e$ is
    $$T_F(e) = \min\{\, t^F_i : e^F_i \le e \,\},$$
    and a PINN state with error $e$ reached after time $t$ has the dominance ratio $D = t / T_F(e)$. $\log_{10} D > 0$
    means that some FEM run is at least as accurate and faster; $\log_{10} D = 3$ means a thousand times faster at
    equal or better accuracy. When $e$ lies below every FEM error, $T_F$ is undefined and the PINN state counts as
    undominated.
  - Proxy metrics, reported beside it: evaluation time at $X$, the continuous $L^2$ error by quadrature, the PINN
    training loss.
- **Data**: entirely simulated. The truth for P-1D and P-2D is the manufactured analytic solution. The truth for AC is a
  Fourier pseudo-spectral solution with exponential time differencing (ETDRK4), a method from a different family than
  both arms, so the reference favours neither; the source used FEM on a fine mesh, which favours FEM. The source's
  evaluation grids and its FEM reference for AC are fetched for fidelity and for a cross-check.
- **Constraints**: one CPU with 8 cores; every solve gets one core and eight solves run at once; Python 3.12 and
  pip-installable packages; the main comparison within about one hour; no GPU (the source trained its PINNs on a
  Quadro P6000 GPU, whose numbers enter as fixed references).

## The elegant solution

**Weak form and Galerkin system.** For P-2D, find $u \in V = \{v \in H^1(\Omega) : v = 0 \text{ on } y = 0\}$ with
$$\int_\Omega \nabla u \cdot \nabla v \,dx = -\int_\Omega f\,v \,dx \qquad \text{for all } v \in V,$$
where the zero Neumann conditions are natural (they need no term); P-1D is the same with the Dirichlet data lifted
(the source's Eq. 2.4). $V_h \subset V$ holds the continuous piecewise-linear functions (P1) on a uniform mesh of size
$h = 1/n$: $n$ intervals in 1D, $n \times n$ squares each cut into two triangles along the same diagonal in 2D (as
FEniCS `UnitSquareMesh`). With hat functions $\varphi_i$, the Galerkin conditions give one sparse symmetric positive
definite system
$$K a = b, \qquad K_{ij} = \int_\Omega \nabla\varphi_i\cdot\nabla\varphi_j\,dx, \qquad b_i = -\int_\Omega f_h\,\varphi_i\,dx,$$
with $f_h$ the P1 interpolant of $f$ (the source's `Expression(..., degree=1)`), and $u_h = \sum_j a_j \varphi_j$.
The unknowns $a_j$ are the values of $u_h$ at the nodes.

**Theory it rests on.**
- Céa's lemma: $u_h$ is the best approximation of $u$ in $V_h$ in the energy norm, so
  $\lVert \nabla(u - u_h)\rVert_{L^2} \le C h\,\lvert u\rvert_{H^2}$.
- The Aubin-Nitsche duality argument: when the dual problem is $H^2$-regular,
  $\lVert u - u_h\rVert_{L^2} \le C h^2 \lvert u\rvert_{H^2}$, order 2; with degree-$k$ Lagrange elements the order is
  $k + 1$. Interpolating $f$ in P1 adds an $O(h^2)$ term. (Braess 2007, Chapter II; Brenner and Scott 2008; the source
  cites Braess and Iserles 2008, Theorem 9.3.)
- Cost: $N = (n+1)^d$ unknowns; the 1D system is tridiagonal and solves in $O(N)$; in 2D a direct sparse solve or
  conjugate gradients with algebraic multigrid runs in about $O(N)$ to $O(N^{1.5})$. With $e \propto h^2 = N^{-2/d}$,
  the time to reach error $e$ scales as $e^{-d/2}$ above a fixed overhead: halving the error target costs a factor
  $2^{1/2}$ in 1D and 2 in 2D.
- Allen-Cahn, method of lines (source Sec. 2.1 and 5.0.1): P1 in space with periodic hat functions, consistent mass
  matrix $M$ and stiffness $K$; the reaction $G(U)_i = \int g(u_h)\varphi_i\,dx$ with $g(u) = u(1-u)(1-2u)$ integrated
  exactly by three-point Gauss-Legendre on each element. Implicit Euler, as in the source's code,
  $$M\,\frac{U^{m+1} - U^m}{\delta t} + \varepsilon K U^{m+1} + \frac{2}{\varepsilon}\,G(U^{m+1}) = 0,$$
  solved by Newton's method at each step; or BDF2,
  $M(3U^{m+1} - 4U^m + U^{m-1})/(2\delta t) + \varepsilon K U^{m+1} + \tfrac{2}{\varepsilon} G(U^{m+1}) = 0$, started
  with one implicit Euler step. Error $O(h^2 + \delta t)$ and $O(h^2 + \delta t^2)$ for a smooth solution whose
  interfaces the mesh resolves (Feng and Prohl 2003 for Allen-Cahn finite elements; Thomée 2006 for backward
  difference time stepping).

**Assumptions** (checked by the diagnostics under Protocol):
1. Regularity: $u \in H^2$. P-1D and P-2D are smooth by construction; in P-2D the Dirichlet and Neumann parts meet at
   $(0,0)$ and $(1,0)$ at an interior angle of $\pi/2$, where the dual problem stays $H^2$-regular.
2. Uniform, hence quasi-uniform, meshes.
3. Exact linear algebra: direct solves, or conjugate gradients to a relative residual of $10^{-12}$.
4. AC: the mesh resolves the interfaces ($h$ below their width, about $0.007$ to $0.03$) and the time stepping is
   implicit, hence stable for the stiff diffusion.
5. The meshes used for rates lie in the asymptotic range (successive error ratios near $2^{k+1}$).

**Parameters**: none is fitted. The unknowns are nodal values of $u$, in the units of $u$, determined by one linear
solve (a Newton solve per time step for AC). The design choices are the mesh size $n$, the time step $\delta t$ for AC
and, in the extended ladder, the element degree. The a priori rate also gives a blind way to choose $n$: two coarse
solves, a Richardson estimate of the error constant, then the mesh that meets the target (ablation A6).

## Baselines

The FEM arms are the method; the PINN arms are the alternatives.

| Arm | What it is | Why it is here |
|---|---|---|
| F1, source FEM | P1 on the source's meshes: P-1D $n \in \{64, 128, \dots, 4096\}$; P-2D $n \in \{100, 200, \dots, 1000\}$; AC implicit Euler, $\delta t = 10^{-3}$, $n \in \{32, 128, 512, 2048\}$ | fidelity to the source's FEM (C1, C2, C5) |
| F2, theory-guided FEM | P1 extended to coarse and fine meshes (P-1D $n = 4$ to $16384$ by factors of 2; P-2D $n \in \{4, 8, 16, 32, 64\}$); P2 elements (P-1D $n = 4$ to $1024$, P-2D $n = 4$ to $512$, by factors of 2); AC P1 with BDF2 and $\delta t = 10^{-3}\cdot 32/n$, $n = 16$ to $4096$ by factors of 2 | lets FEM match a PINN's accuracy at its cheapest mesh, and reach accuracies below P1's memory limit; the FEM frontier $T_F$ uses F1 and F2 together |
| P0, vanilla PINN (source recipe) | the source's networks, optimisers, sample sizes and float32, re-implemented in PyTorch (details below) | fidelity to the source's PINN level (C3, C5) and the source's own claim (C4) |
| P2, strong PINN (tuned) | exact boundary conditions, Fourier or periodic input features, float64, Adam then BFGS or L-BFGS, an optional square-root loss; 16 configurations and 28 runs per problem (below) | the strongest PINN recipe found; the key claim stands or falls against it (C4) |
| Fixed references | the source's GPU training times and errors, read from Fig. 2a, 4a, 8a (Screen) | the hardware the source chose for the PINNs |

**P0, the source's recipe** (Sec. 4.1.2, 4.2.2, 5.0.2 and the repository's `PINN_codes`):
- Fully connected tanh networks, Flax default initialisation (truncated-normal LeCun weights, zero biases; Glorot
  uniform for the last AC layer), float32, inputs unscaled.
- P-1D: architectures [40,1], [20,20,1], [40,40,1] and [20,20,20,1] (the figure's best errors come from two and three
  hidden layers); loss $\frac1{N_f}\sum_i (u_\theta''(x_i) - f(x_i))^2 + u_\theta(0)^2 + (u_\theta(1) - e^{-1})^2$ with
  $N_f = 256$; Adam, learning rate $10^{-4}$, 15,000 steps; then L-BFGS on a new sample of 256.
- P-2D: architectures [20,20,1], [60,60,1] and [60,60,60,1] (the best 2D errors in Fig. 4a come from 60-node
  networks); loss: mean squared residual on $N_f = 2000$ points plus the mean squared $u(x_g, 0)$,
  $\partial_x u(0, y_g)$, $\partial_x u(1, y_g)$ and $\partial_y u(x_g, 1)$ over $N_g = 250$ Latin-hypercube points
  $(x_g, y_g)$, as in the code; Adam, learning rate $10^{-3}$, 20,000 steps; then L-BFGS on 1000 + 25 points.
- Collocation points: one Latin-hypercube sample per run for Adam, as the published code does in effect (Screen, code
  reading 1); the per-epoch resampling that Sec. 3.1 describes is ablation A10.
- L-BFGS: PyTorch `LBFGS`, history 50, strong Wolfe line search, at most 50,000 iterations, `tolerance_grad` $10^{-8}$
  (tfp's default) and `tolerance_change` equal to float32 machine epsilon, the counterpart of the
  `f_relative_tolerance` the source passed; tfp's Hager-Zhang line search is a documented difference; each run records
  its stopping reason and iteration count.
- Seeds 1, 2, 3 with different initial weights (the source's 10 repeats shared one initialisation, Screen).
- Wall-clock caps: 120 s (P-1D), 480 s (P-2D); a capped run is flagged and still scored.
- AC with the source's recipe ([20,20,20,1], Adam at learning rate $10^{-4}$: 7000 steps on the initial-condition
  loss, 50,000 on the full loss with weight 1000 on it, 20,000 + 250 + 500 points, then L-BFGS) costs about an hour per
  run on one core: ablation A11.

**P2, the strong recipe.** Each element comes from the PINN literature: hard boundary constraints (Lagaris, Likas and
Fotiadis 1998; Sukumar and Srivastava 2022), random Fourier features (Tancik et al. 2020; Wang, Wang and Perdikaris
2021), exactly periodic input features (Dong and Ni 2021), and the optimiser, loss transform, network size and
resampling schedule of Urbán, Stefanou and Pons (2025), who report that "compact networks (typically comprising 2 or 3
layers of 20-30 neurons) achieve accuracies comparable to finite difference schemes employing thousands of grid
points" and a relative error of $2.2\times10^{-6}$ on an Allen-Cahn benchmark.
- Network: tanh, Glorot uniform weights and zero biases (Keras's default), float64.
- Phase 1: Adam with $(\beta_1, \beta_2) = (0.99, 0.999)$ and $\epsilon_{\mathrm{Adam}} = 10^{-20}$, initial learning
  rate $\eta_0$ decayed by 0.98 every 1000 steps (Urbán et al.'s code, `Examples/AC/AC_hparams.py`), $n_A$ steps,
  Latin-hypercube collocation points resampled every 500 steps.
- Phase 2: a quasi-Newton optimiser on the loss $J$ or on $\sqrt{J}$ (their $\mathcal{J}_{1/2}$): BFGS with a dense
  inverse Hessian $H$ updated in place, in $O(d_\theta^2)$ for $d_\theta$ network parameters, by
  $H \leftarrow H - \rho\,(H y s^\top + s y^\top H) + \rho\,(1 + \rho\, y^\top H y)\, s s^\top$, $\rho = 1/(y^\top s)$,
  with step $s$ and gradient change $y$, as in Urbán et al.'s `modified_optimize.py` (BSD-3), with
  `scipy.optimize.line_search` (strong Wolfe), for networks with at most 8,000 parameters, else L-BFGS; or PyTorch's
  L-BFGS (history 50, strong Wolfe); optionally resampled every 500 iterations, carrying $H$ or the L-BFGS history
  across samples; it runs until the cap or until the line search fails. SciPy's `minimize(method='BFGS')` costs
  $O(d_\theta^3)$ per iteration (0.87 s at 2,000 parameters and 26 s at 7,600 on one thread), so P2 uses the update above.
- Problem-specific inputs and outputs:
  - P-1D: features $x$, or $[\cos 2\pi Bx, \sin 2\pi Bx]$ with $B \in \mathbb{R}^{16}$, $B_j \sim \mathcal{N}(0, \sigma^2)$;
    output $u = x e^{-1} + x(1-x)\,N_\theta$, so both boundary values hold exactly.
  - P-2D: (a) features $(x, y)$, output $u = y\,N_\theta$ (exact Dirichlet), Neumann terms in the loss with weight
    $w_N$; (b) the same with 32 random Fourier frequencies $B \in \mathbb{R}^{32\times 2}$, $B_{jk} \sim \mathcal{N}(0, \sigma^2)$
    (64 input features); (c) exact boundary features $\cos(k\pi x)$, $k = 0..K_f$, and
    $\sin\big((2l+1)\pi y/2\big)$, $l = 0..K_f$, with output $u = \sin(\pi y/2)\,N_\theta$: every one of the four boundary
    conditions holds exactly (each $x$-feature has zero slope at $x = 0$ and $x = 1$; each $y$-feature and
    $\sin(\pi y/2)$ have zero slope at $y = 1$), and the loss is the residual alone.
  - AC: time scaled to $\tau = t/T$; features $\tau$, $\cos 2\pi kx$, $\sin 2\pi kx$ for $k = 1..K_f$ (exactly periodic;
    the initial condition holds the mode $k = 8$); residual written in $\tau$,
    $\partial_\tau u - \varepsilon T\,\partial_{xx}u + \tfrac{2T}{\varepsilon}\,g(u)$; initial condition soft with
    weight $\lambda$ on 512 points, or hard, $u = u_0(x) + \tau N_\theta$.
- Search space:

| Knob | Values |
|---|---|
| width, hidden layers | {20, 30, 40}, {2, 3, 4} |
| $\eta_0$, $n_A$ | {1e-3, 5e-3}, {1000, 5000} |
| quasi-Newton, loss, phase-2 resampling | {BFGS, L-BFGS}, {$J$, $\sqrt J$}, {none, every 500 iterations} |
| P-1D inputs, $N_f$ | {$x$; Fourier $\sigma = 1$; Fourier $\sigma = 3$}, {256, 1024} |
| P-2D inputs and output, $w_N$, $N_f$ | {(a); (b) $\sigma = 1$; (b) $\sigma = 3$; (c) $K_f = 4$; (c) $K_f = 8$}, {1, 100}, {1000, 4000}; 200 points per Neumann edge |
| AC $K_f$, initial condition, $N_f$ | {8, 16}, {soft $\lambda = 100$; soft $\lambda = 1000$; hard}, {4000, 8000} |

- Configuration 1 (the literature default, after Urbán et al.'s Table 4 and `AC_hparams.py`): width 30, 3 hidden
  layers, $\eta_0 = 5\times10^{-3}$, $n_A = 5000$, BFGS on $J$, resampling every 500 iterations in both phases; P-1D
  inputs $x$, $N_f = 1024$; P-2D (a) with $w_N = 1$, $N_f = 4000$; AC $K_f = 8$, soft $\lambda = 100$, $N_f = 8000$.
- Tuning budget, per problem, by successive halving: stage 1 runs configuration 1 and 15 further configurations drawn
  uniformly without replacement from the rest of the grid (seed 2026), one seed each, at a quarter of the cap; stage 2
  reruns the 4 configurations with the lowest stage-1 test error over their checkpoints with seeds 1, 2 and 3 at the
  full cap. Caps: 120 s (P-1D), 300 s (P-2D), 450 s (AC). Every run of both stages is scored.
- Selection by test error is oracle selection, and the time charged to a PINN state is that run's time alone, without
  the search: both favour the PINN, so they make the key claim harder to pass. The configuration a practitioner would
  pick, by the lowest final training loss, is reported beside it.
- Anytime scoring: each run records $(t, e)$ at checkpoints, at elapsed solve times of $0.25 \cdot 2^k$ s and at the
  end of each phase, with the clock paused while $e$ is computed. A run that would have been better stopped early
  gets credit for it.

The PINN arms receive far more tuning effort than FEM, whose only choices are the mesh ladder and the element degree.
That is deliberate: the claim under test is that the classical method dominates even a well-tuned PINN.

## Why it is elegant

Claimed-pass scorecard, scored by the independent judge (batch A, candidate A4: 9/12, 75 %, elegant) from the sources
alone, re-checked here against the rubric's anchors and gates. Changes: BASE lowered from 2 to 0, since the rubric's
anchor for 0 names a weak or untuned baseline and the source's PINNs are vanilla with a heuristic learning rate, and in
a claimed pass BASE 0 for want of a strong baseline makes the verdict unverified; UNC changed from N/A to 0, since the
rubric reserves N/A for problems with no uncertainty to report and a discretisation error is one; the BASE evidence made
exact with figure readings; four red flags added from the code reading.

### Scorecard: P1 finite elements with an a priori error theory  (pass: claimed)

| Code | Score | Evidence |
|---|---|---|
| GOAL | 1 | The Galerkin conditions of the weak form are solved (Sec. 2.1, Eq. 2.4 and 2.5): $u_h$ is the energy-norm projection of $u$ (Céa), and the $L^2$ error is bounded through the duality argument; the judged metric is the relative $\ell^2$ error at evaluation points (Sec. 3.1). The source states neither link. The PINN optimises the residual mean squared error (Eq. 2.6), also a proxy |
| THEORY | 1 | "extensive theoretical foundations for the convergence for large classes of PDEs" (Sec. 3.1), with references for FEM and for Allen-Cahn; the study never fits the convergence order on its meshes. Its own figures fall at order 2 (pixel readings of Fig. 2a and 4a: slopes 2.02 and 2.0, Screen), an unstated check that scores as absent |
| PARAMS | 2 | The unknowns are nodal values fixed by one sparse solve, "$Ba = b$" (Sec. 2.1); the design choices are the mesh size (and $\delta t$ for Allen-Cahn). For contrast, the PINNs reach [120,120,120,120,120,1] in 2D and [500,500,500,500,500,500,1] for Allen-Cahn (Sec. 4.2.2, 5.0.2) |
| READ | 2 | Each unknown is the value of $u$ at a node; the a priori estimate says the $L^2$ error falls fourfold when $h$ halves, so an expert predicts how the output moves with the mesh before running it |
| BASE | 0 | FEM dominates the vanilla PINNs in all three problems: at equal or better accuracy the PINNs train 3.75 (P-1D), 2.45 (P-2D) and 4.70 (AC) orders of magnitude slower at least (pixel readings of Fig. 2a, 4a, 8a; text: "two to three", "one to three", "five to six orders of magnitude", Sec. 4.1.3, 4.2.3, 5.0.3), far beyond timing noise. Weak baseline: the PINNs are vanilla ("we focus on vanilla PINNs", Sec. 1.2), the learning rate "heuristically chosen" (Sec. 3.1), float32, while later recipes reach much lower errors with small networks (Urbán et al. 2025: $2.2\times10^{-6}$ on an Allen-Cahn benchmark). The rubric scores a weak or untuned baseline 0 (red flag 1) |
| COST | 1 | FEM solves take milliseconds to seconds (Fig. 2a, 4a, 8a) on analytic data, but the code needs "FEniCS based on dolfin version 2019.1.0" (repository README), which pip does not provide on Windows, and the repository has no licence file and no pinned environment; the PINN side ran on a GPU |
| UNC | 0 | Point solutions: the FEM error is measured against known solutions and never estimated (no a posteriori estimate, no Richardson extrapolation); "a finely meshed finite element solution can therefore guarantee accuracy up to a small error" (Sec. 3.1) comes without a computed bound |

Score: 7 / 14 (50 %). Verdict: unverified (claimed pass; BASE is 0 for want of a strong baseline). Flags: none.
Red flags: (1) weak baseline, as above; sets BASE to 0. (2) Circular reference for Allen-Cahn: "we use FEM on a very fine
mesh to compute a very accurate reference solution" (Sec. 3.1); it favours FEM, and the case replaces it with a
spectral reference. (3) Timing code: in the Allen-Cahn FEM script the solve time is one run divided by 10 and the
evaluation time one time slice divided by 100 (Screen, code reading 3), which favours FEM on Allen-Cahn by an order of
magnitude if that script produced Fig. 8; the collocation points are sampled once per run, contrary to Sec. 3.1; the
ten repeats share their initial weights. (4) Elegance by omission in FEM's favour: forward, low-dimensional, smooth
problems on a square or an interval; the source notes that PINNs "were good at the transition into higher
dimensions" (Sec. 7). Two asymmetries favour the PINN: the GPU for training (Sec. 3.1), and a 2D ladder whose coarsest
mesh is more accurate than every PINN, which overstates FEM's time at equal accuracy (Rule 1 of McGreivy and Hakim).
Open checks: C1 slopes (THEORY), C4 against the strong arm P2 and the A3 and A5 arms (BASE), Richardson effectivity
(UNC), the project's one command (COST).

For contrast, P2 on the same rubric: GOAL 1 (residual mean squared error, evaluated on the error), THEORY 1 (the PDE's
strong form sits in the loss; convergence results for PINNs, such as Shin, Darbon and Karniadakis 2020, rest on
assumptions nobody checks here), PARAMS 0 (thousands of weights without meaning, plus about ten hyperparameters),
READ 0, UNC 0 (without the true solution, the training loss bounds no error).

### Verified pass (independent judge, 2026-12-17)

The independent judge's verified pass on this case's code and results, inserted as written: its scorecard, contrast
row, red flags and closing lines. Its spot-check found 14 of 14 numbers of the write-up equal to `results/`; that list
and its weighing of the floor and the post-hoc check stay in the judge's report. Five phrases are reworded to the
repository's writing rules (listed at the end of this subsection). The judge's headings sit one level down; the three
"Case owner's notes" are the only added text.

#### Scorecard: finite elements with an a priori error theory, P1/P2 on uniform meshes (case `pinn-vs-finite-elements`)  (pass: claimed and verified)

I judged this independently: the case's plan, code and runs are another agent's work. I read only: the README, `results/` (metrics.json, fem_runs.csv, pinn_runs.csv, pinn_states.csv, ablations_local.json, env.json) and `src/` (score, report, fem_poisson, tasks, timing, train, search, posthoc, problems) and tests/test_fem.py. I ran nothing.

Status is `not-reproduced`. The timed ablations (A0 to A5, A7, A8, A10, A11), C5c and the timed post-hoc check are pending on the pod and are marked so. Where the plan fixes a verified rule (THEORY, UNC, COST, BASE diagnostics) I applied it. Elsewhere I used the rubric's anchors.

| Code | Claimed | Verified | Evidence for the verified score |
|---|---|---|---|
| GOAL | 1 | **1** | The method solves the Galerkin conditions (energy-norm projection by Céa's lemma). The judged metric is the relative l2 error at fixed points against solve time, and FEM is scored on it directly. It is a proxy with an argued link, scored on the real metric, so 1. |
| THEORY | 1 | **1** | The orders match the cited theory. C1a gives 2.001 [1.993, 2.008] (metrics.json, claims.C1a). P2 successive orders are 2.99 to 3.02 on P-1D up to n=512 and 2.86 to 3.06 on P-2D up to n=256. The Allen-Cahn BDF2 slope is 1.996 [1.991, 2.001]. Richardson ratios sit at 3.9 to 4.1 and 7.4 to 8.4. The pre-set 2-rule needs C1b to match, and as run it does not (1.88 [1.61, 2.16]). The converged 1.999 comes from an interrupted rerun that is not in `results/`. The round-off floor falsifies the "exact linear algebra" assumption at the accuracy where the comparison is lost, and the floor's cause is stated without a measurement. I take the lower score. |
| PARAMS | 2 | **2** | Nothing is fitted. The unknowns are nodal values of u, fixed by one solve. Design choices: n, δt, degree, solver. Runs are deterministic (FEM time repeats within a few percent, errors identical). The count is 5 to 1.0e6 unknowns in 2D. On P-1D at about 1e-11, P2 FEM needs 2049 unknowns against 901 PINN weights, so FEM is not leaner there. This is a note and does not change the 2. |
| READ | 2 | **2** | An expert predicts the output's movement: error falls 4x (P1) or 8x (P2) per halving of h. Measured ratios are 3.9 to 4.1 and 7.4 to 8.4, and A6 picks the mesh blind for 96 to 100 % of targets. The prediction stops at the floor (ratio 1.09 at P-1D P2, n=1024 to 2048). |
| BASE | 0 | **0 (gate: simplification)** | Pre-set rule: C4 is contradicted on (P2, P-1D). L is -inf: 9 of 269 P2 states lie below every FEM error (5.41e-11 at n=2048). Best state: 3.3e-12 at 16 s; 5.0e-13 at 27 s on seed 2 (pinn_runs.csv). The other four pairs are dominated: P2 P-2D L=2.42, P2 AC 1.22, P0 P-1D 2.54, P0 P-2D 2.43. The 0 now rests on a real loss against a strong, tuned arm, where the claimed 0 rested on the source's weak PINNs. |
| COST | 1 | **2** | Pre-set rule: the main comparison is one command, and uv.lock plus .python-version pin the environment. It took 3,003 s in the README against 2,997 s in `metrics.json` (`env.wall_seconds`, "base total"), under an hour on an 8-core desktop. The reproduction needs no paid API. Caveat: the committed code is not the code that produced `fem_runs.csv` (see red flag 1). The ablations need a pod. |
| UNC | 0 | **2** | Pre-set rule: Richardson effectivities of every asymptotic pair lie in [0.97, 1.19] (P-1D P1 1.01 to 1.03, P2 1.13 to 1.14, AC BDF2 1.002 to 1.016). The "asymptotic" flag is set from true-error ratios. Pairs excluded at the floor or stall read 1.34 (P-1D P2 n=1024) and 8.29 (P-2D P2 n=256). A6 checks the estimator out of sample by blind mesh choice. |

**Claimed:** 7/14 (50 %), unverified.
**Verified:** 10/14 (71 %). The total falls in the elegant band, but the BASE gate sets the verdict to **simplification**. Flags: none from GOAL.

#### Contrast row: strong PINN P2 (verified)

| Code | Score | Evidence |
|---|---|---|
| GOAL | 1 | Residual loss (or its square root), evaluated on the judged error. The final loss does not bound the error: P0 P-2D has loss 1.5e-6 with e = 0.022 to 0.080. |
| THEORY | 1 | Problem structure in the architecture (hard boundary conditions, periodic features), no checked convergence result. |
| PARAMS | 0 | 901 to 6,281 weights without meaning, plus about 10 searched hyperparameters. |
| READ | 0 | Black box. |
| BASE | 0 | Loses to FEM at equal accuracy on P-2D (L=2.42) and AC (L=1.22), and on P-1D above the floor (≥2.54). It wins only below 5.4e-11 on P-1D. By the literal gate this reads "simplification", which fits a method with more machinery poorly. |
| COST | 1 | Public code, but a search of 16 configurations and 28 runs per problem, hours of compute overall. |
| UNC | 0 | Point outputs. |

Score 3/14 (21 %): not elegant.

#### Red flags found

1. **The shipped code differs from the code that made the FEM table.** fem_poisson.py now uses classical Ruge-Stuben AMG with a residual check and a direct fallback. `fem_runs.csv` was made with smoothed-aggregation AMG, which stalled at P-2D P1 n=900 (114 s, e=4.4e-5) and P2 n=512 (157 s, e=7.7e-7). The as-run C1b of 1.88 cannot be regenerated from the committed code. These rows lengthen FEM's times and the other FEM runs dominate them, so C4 is unchanged. COST and the C1b row are affected.
2. **The floor's cause is stated without a measurement.** The README attributes the 5.4e-11 floor to cond(K) ~ n² and round-off. No condition number, residual or mitigation (iterative refinement, scaled or hierarchical basis) is in `results/`. The order of magnitude is plausible: ε·cond ≈ 1e-10. [INFERENCE]
3. **The post-hoc evidence cannot be traced.** The P3 to P6 numbers come from untimed one-off calls on a loaded machine. A rescue run chosen after the result, and in favour of the judged method, carries forking-path risk.
4. **Timing asymmetry.** FEM time is the median of at least 5 warm repeats. PINN time is one run, with setup included. The arms ran at different load periods (the README says so). A factor 2 moves log10 D by 0.3, against margins of at least 1.22 decades, so the asymmetry is small. A0 is pending.
5. **The strong arm is capped.** Every P-2D and AC P2 stage-2 run has `capped=True`, and stage 1 favoured n_A=1000. The P-2D and AC dominance numbers are therefore lower bounds on PINN quality, and A2/A5 are pending. This leaves the BASE=0 on P-1D intact and weakens any BASE=2 claim.
6. **Weaker P0 than the source.** P0 on P-2D reaches 0.040 (best single run 0.017) against the source's 4.7e-3 (about 8.5 times worse). C3b passes only because its band is one decade wide.
7. **BASE baseline set.** The only strong alternative run is a PINN. A spectral collocation arm is absent on the smooth analytic P-1D, and would likely lower BASE further. This is an omission in the baseline set. Oracle selection by test error and the uncharged search both favour the PINN, and the practitioner's pick (lowest final loss) selects the same configuration 12. So the P-1D contradiction is not a cherry-pick.

Leakage, splits and feature construction were checked and found clean. Evaluation points are fixed, the references are independent (analytic, or spectral ETDRK4 with self-checks of 2.8e-16 and 4.8e-14), and the tests are meaningful (patch tests, order tests, quadratic Newton convergence).

Case owner's note on red flag 1: resolved by the pod's FEM rerun. Part `fem` of `pod/run_on_pod.sh` reran every FEM
ladder with the committed code (classical AMG with a residual check on every solve and the direct fallback, P2
quadrature of order 6, pinned by `test_p1d_p2_quadrature_is_the_main_runs`) on the pod's hardware. Its table is now
`results/fem_runs.csv`; the main run's desktop table, which the judge read under that name, is kept as
`results/fem_runs_main_desktop.csv`. The two tables agree on every error to the six printed digits except the two
stalled rows (P-2D P1 $n = 900$: $1.91\times10^{-5}$; P2 $n = 512$: $1.23\times10^{-8}$). From the pod's table C1b
reads 1.999 [1.997, 2.001], and C4 keeps its five readings on the desktop's FEM times and, mixing machines, on the
pod's (Results; `results/metrics_pod_fem.json`, `podfem`).

Case owner's note on red flag 2 and the weakest evidence: measured since this pass (`floor`,
`results/floor_condition.json`; Results, Verdict). The floor comes from round-off in the assembled stiffness matrix and
load, inside the bound $\kappa(K)\,\varepsilon_{\mathrm{mach}}$ ($2.0\times10^{-9}$ at $n = 2048$, 37 times the floor);
iterative refinement with exact residuals removes the linear solve's share and leaves $4.4\times10^{-11}$. The pod's
ladder gives the same floor, $5.41382\times10^{-11}$, on Linux and an AMD EPYC.

Case owner's note, evidence added since this pass (for the judge; the scores above stay as the judge set them):
- THEORY: both conditions the judge names for 2 are now in `results/`: the converged C1b (1.999 from the committed
  code's ladder) and the measured round-off bound against the floor. The P2 orders on P-2D now run 2.86 to 3.12 up to
  $n = 512$.
- UNC: with $n = 512$ solved, the P-2D P2 pair at $n = 256$ joins the asymptotic range (error ratio 8.69) with
  effectivity 1.13; every asymptotic pair lies in [1.00, 1.19].
- COST: the committed code regenerates the FEM table (red flag 1); the pod ran the FEM ladders in 464 s.
- BASE, the judge's sensitivity: the timed `posthoc` file exists. With P3 to P6 in the frontier,
  $L$(P2, P-1D) reads 2.55, dominated, with no state left below FEM (desktop PINN states against pod FEM times). A2
  leaves P-2D and AC dominated with no crossing after 40 and 60 min, A3's four optimisers all read dominated there,
  and A5 ran on P-1D alone (its best, $4.0\times10^{-14}$, lies above P6's $3.0\times10^{-15}$).
- Red flags 4 and 5: A0 puts the PINN run-to-run spread at 0.02 decades (median) and A2 tests the capped arm (Results,
  Ablations on the pod).

#### Verdict, weakest criterion, settling check

- **Verdict:** simplification. The FEM scores 10/14 (71 %), an elegant total, and the BASE gate overrides it. The simple P1/P2 form loses on P-1D below 5.4e-11 and dominates elsewhere by at least 1.2 decades (at least 2.4 on Poisson).
- **Weakest evidence:** THEORY. The 2 hangs on an interrupted rerun missing from `results/`, and the floor's cause is untested.
- **Settling check:** on the pod, rerun the FEM ladders with the committed code and a residual check on every solve (C1b), and measure cond(K)·ε against the 5.4e-11 floor. Run `posthoc` to produce `results/posthoc_high_degree.json`.

Open checks, in order: (1) the timed `posthoc` file; (2) the converged C1b with the committed code; (3) cond(K)·ε against the floor; (4) A2/A5 on P-2D and AC (the capped strong arm); (5) a spectral collocation arm on P-1D for BASE.

Reworded for the writing rules, meaning unchanged: the scorecard's opening sentence ("the case's plan, code and runs
are another agent's work"), one phrase of contrastive negation each in the THEORY row and the heading of red flag 2
("stated without a measurement"), a self-correction left in red flag 1 ("stalled at P-2D P1 n=900") and the list of
absent problems after the red flags ("checked and found clean").

#### Final rescore after the pod results (independent judge, 2026-12-17)

The judge's final pass, after the pod's FEM rerun, the floor measurement, the timed post-hoc check and the pod
ablations, inserted as written apart from two sentences reworded to the writing rules (listed at the end) and the
spot-check list, given here as the judge's own summary of its 14 items. The final verified score, 11/14, is the one in
the front matter.

##### Scorecard: finite elements with an a priori error theory, P1/P2 on uniform meshes, case `pinn-vs-finite-elements` (pass: claimed, previous verified, final verified)

Read only; I ran nothing. I compared the owner's notes with `results/` (`metrics_pod_fem.json`, `floor_condition.json`, `posthoc_high_degree.json`, `ablations_pod.json`, `fem_runs.csv`, `fem_runs_main_desktop.csv`, `pod_parts.csv`, `pod_machine.txt`) and with `floor.py`, `report.py` and `score.py`. The pre-set rules govern, with the rubric's tightened UNC and COST anchors applied, and the alternative readings are kept apart below.

| Code | Claimed | Previous verified | Final verified | Evidence for the final score |
|---|---|---|---|---|
| GOAL | 1 | 1 | **1** | Unchanged. The Galerkin projection is a proxy with an argued link (Céa, duality), scored on the judged relative l2 error. |
| THEORY | 1 | 1 | **2** | The pre-set rule needs C1a and C1b to match and the AC BDF2 slope in [1.8, 2.2]. C1a is 2.0008 [1.993, 2.008] and C1b is 1.9993 [1.9975, 2.0011] from the committed code's ladder (`metrics_pod_fem.json`, `error_claims`). The AC slope is 1.996 [1.991, 2.001]. P2 orders are 2.86 to 3.06 on P-1D up to n=512 and on P-2D up to n=256, and 3.12 at 256 to 512 (`theory.p2_elements`). The pod's FEM ladder reproduces `fem_runs_main_desktop.csv` except for the two stalled rows. Pod rows: P-2D P1 n=900 is 1.91301e-5 in 17.5 s (desktop 4.38e-5 in 114.7 s); P2 n=512 is 1.23036e-8 (desktop 7.71e-7). The floor measurement (`floor_condition.json`) gives cond_2(K) = 1.4e5, 5.7e5, 2.3e6 and 9.1e6 at n = 256, 512, 1024 and 2048, so cond·eps is 2.0e-9 at n=2048, 37 times above the 5.41e-11 floor. Refinement against exact residuals leaves 4.39e-11 at n=2048. Quadrature order 6, 7, 8, 10 moves the n=2048 error between 3.7e-11 and 3.8e-10. The floor is round-off in the assembled system, inside the bound. |
| PARAMS | 2 | 2 | **2** | Unchanged. Nothing is fitted, runs are deterministic, and the pod and desktop errors agree to six digits. On P-1D at about 1e-11, FEM needs 2049 unknowns against 901 PINN weights. P6 at n=16 needs 97 unknowns for 1.3e-13. |
| READ | 2 | 2 | **2** | Unchanged. The measured error ratios (3.9 to 4.1 for P1, 7.4 to 8.7 for P2) match the prediction. A6 picks the mesh blind for 96 to 100 % of targets. The prediction stops at the floor. |
| BASE | 0 | 0 (gate) | **0 (gate)** | The pre-set rule holds: a contradiction on any pair gives 0. C4 on (P2, P-1D) is -inf, with 9 of 269 states below the 5.41e-11 floor (best 3.3e-12 at 16 s, 5.0e-13 at 27 s). The other four pairs are dominated: 2.42, 1.22, 2.54 and 2.43 (1.47 on AC and 2.56 on P0 P-1D against the pod's FEM times). A3 confirms it: BFGS reaches 5.5e-13 and self-scaled Broyden 4.5e-11, both -inf. A5 on P-1D reaches 4.0e-14, also -inf. A2 (40 and 60 min) shows no crossing: P-2D L=2.42 and AC L=1.47. A4 shows float32 removes the P-1D contradiction. The timed post-hoc file (below) removes the contradiction only for the post-hoc family. |
| COST | 1 | 2 | **2** | The pre-set rule (one command, under an hour on an 8-core CPU) holds. `metrics.json` `env.wall_seconds` gives 2,997 s (the README says 3,003 s) on the Ryzen 7 7700 with 8 single-thread workers. `uv.lock` pins the environment. The pod's `fem` part took 464 s. The committed code regenerates the FEM table (red flag 1 resolved). The 2 is conditional: the time comes from an 8-core desktop that other jobs also used, and the case has no 4-thread run (see alternative B). |
| UNC | 0 | 2 | **2** | The pre-set check: Richardson effectivity within [0.8, 1.25] on every asymptotic pair (`report.py` lines 118 and 127). The asymptotic flag requires the error ratio within 10 % of 2^p. The asymptotic range in `metrics_pod_fem.json` gives P-1D P1 1.01 to 1.03, P-1D P2 1.13 to 1.14, P-2D P1 1.00 to 1.19, P-2D P2 1.11 to 1.14 (now including n=256 at 1.134 and ratio 8.69) and AC BDF2 1.005 to 1.016. The check ran and passes the tolerance fixed before the run. |

**Totals.** Claimed 7/14 (50 %), verdict unverified. Previous verified 10/14 (71 %). **Final verified 11/14 (79 %), verdict: simplification**, because the BASE gate overrides the total. The band is elegant at its top edge. Flags: none from GOAL.

##### Verification of the Lead's evidence (14 spot-checks, all match the files)

Summary of the judge's list: C1b and its interval; the two corrected pod rows against the desktop file; the floor at
$n = 1024$ and 2048 on both machines; $\mathrm{cond}_2$ and cond·eps at the four meshes (ratio 37.2 at $n = 2048$);
the refined errors and the order-3 extrapolation; the quadrature sensitivity at $n = 1024$ and 2048; the post-hoc P4
to P6 errors and times; $L$(P2, P-1D) = 2.551 with P3 to P6 and the 9 undominated states dropping to 0; A5's best and
A0's spreads; A2's errors, $L$ values and slopes; A11's C5c, end errors and $L$(AC, P0); A1's $L$ values; the pod's
part times (14,727 s, which is 245.5 min against the README's 246 min); and the pod-times C4 readings and C5b. All 14
match. The 2.30 USD cost is not in any results file. I cannot check it.

##### Red flags after this round

Resolved:
- Flag 1: the pod rerun with the committed code matches the desktop table except the two stalled rows.
- Flag 3: the timed post-hoc file exists. Times are medians of repeats with the direct solver.
- Flag 2, in part: the round-off bound and the refinement result are measured. The floor's value stays a matter of rounding, as the README itself says.
- Flag 5, in part: A2 shows no crossing, and the P-2D stage 2 curve is flat after Adam.
- Flag 4: A0 puts the PINN spread at 0.02 decades. The FEM repeat spread is 0.19 decades (median) and 0.83 (max), ten times the PINN's, but the median of repeats is the time used and the margins are at least 1.22 decades.

Still open or new:
- Flag 6: P0 on P-2D is about 8.5 times worse than the source (0.040 against 4.7e-3). A11's P0 on AC ends at 0.60 after the 1 h cap, so it is nearly untrained.
- New: C5c = 5.27 compares that 1 h run with a FEM run at error 0.12. It tests the source's claimed ratio alone; the gap at equal accuracy lies outside it.
- New: several ratios mix desktop PINN states with pod FEM times (C4 on pod times, C5b 3.74, C6 1.65). The owner flags it and gives a worst-case shift of 0.3 decades.
- New: the pod ran at a load average of 8 to 21 on 16 vCPU, so its times are upper bounds.
- Open: A8 (3D Poisson, ε = 0.001) is pending after a bug fix. Elegance by omission, in FEM's favour (forward, low-dimensional, smooth problems), stays flagged until it runs.
- The strong PINN arm is capped. The A2 AC slope of -0.34 is falling, with L = 1.47.
- The only strong alternative to FEM is a PINN. A spectral collocation arm on P-1D is absent.

##### How the post-hoc check and the floor weigh under the pre-set rule

- **BASE** stays 0. The plan fixed the family (h-refined P1/P2 plus the one-level extension) before any run, and C4 is contradicted there. The post-hoc P3 to P6 check is outside the plan and was chosen after the result. It is now timed and traceable: L = 2.55, and the P5 and P6 results are about 1.3 ms against 16 to 120 s for the 9 states. The pre-set rule reads it as sensitivity and gives it no weight.
- **THEORY** rises to 2 under the pre-set rule on two grounds. C1b now matches on the committed code. The floor is located inside the round-off bound and shown to be a rounding effect, which leaves the Galerkin theory intact.

##### Alternative readings (stated separately; the pre-set rule governs)

- **A, extended family counts.** Judge P1 to P6 on uniform meshes as the candidate. BASE becomes 2: P-1D L = 2.55 and P-2D and AC are dominated by at least 1.22 decades. The total is 13/14 (93 %), exemplary. It needs the family fixed before the run, and it uses more machinery than P1/P2. P6 at n=32 still needs fewer unknowns than the 901-weight PINN.
- **B, strict anchors.** THEORY 1: the floor's value is not predicted (the bound is 37 times loose, the value moves 10 times with quadrature order, no extended-precision assembly). UNC 1: the n=1024 P-1D P2 pair reads 1.34, outside the tolerance (the asymptotic range is selected from true error ratios, which a practitioner lacks). COST 1: there is no 4-thread run, and about 6.7 core-hours (2,997 s × 8 workers) gives about 100 minutes on 4 workers, assuming full pool use. BASE 0. The total is 8/14 (57 %), simplification.

Readings A and B stay on record as alternatives; by Axel's standing decision the pre-set rule sets the score (11/14).

##### Verdict, weakest criterion, settling check

- **Verdict:** simplification (BASE gate, pre-set rule), with a total of 11/14 (79 %), elegant band. The planned P1/P2 FEM loses below 5.4e-11 on P-1D and dominates elsewhere by at least 1.2 decades. The contrast row P2 stays 3/14 (21 %) under the same final evidence (GOAL 1, THEORY 1, PARAMS 0, READ 0, BASE 0, COST 1, UNC 0).
- **Weakest evidence:** COST. The 2 rests on a loaded 8-core desktop time and no run exists at the rubric's 4-thread stand-in.
- **Settling check:** run `run --part base` on a pod limited to 4 threads (`taskset` plus the thread variables) and record the wall time. Under an hour keeps COST 2.

Reworded for the writing rules, meaning unchanged: one phrase of contrastive negation each in the new C5c red flag
("It tests the source's claimed ratio alone; the gap at equal accuracy lies outside it") and in the THEORY line of the
weighing section ("a rounding effect, which leaves the Galerkin theory intact"). The spot-check list is condensed into
its summary paragraph, which keeps every checked item and the note on the cost.

## Results

Local main run of 2026-12-17 (`run --part base`: 50 min on 8 single-thread workers under the CPU lock, on a machine
that other jobs also used; Reproduction, Commands run). The tolerances were fixed before any model ran. Every number
below comes from `results/metrics.json` unless stated. The FEM ladders were rerun with the committed code on a rented
16-vCPU pod (`results/fem_runs.csv`; the main run's desktop table is `results/fem_runs_main_desktop.csv`); the claims
are read again from that table in `results/metrics_pod_fem.json`, on two timing bases: the desktop's FEM times (one
machine for both arms) and the pod's. The ablations other than A6 and A9 ran on the same pod
(`results/ablations_pod.json`); A8 ran on a third pod after two bug fixes.

**Claims.**
- **C1, convergence order of FEM** (THEORY): P1 converges at order 2 in $L^2$ on the source's ladders, P-1D
  $n = 64$ to $4096$ and P-2D $n = 100$ to $1000$ (the theory cited in Sec. 3.1; the source's figures give 2.02 and
  2.0 when read).
- **C2, FEM error levels**: F1 reproduces the source's FEM errors at its meshes: P-1D $1.6\times10^{-4}$ ($n = 64$) and
  $3.6\times10^{-8}$ ($n = 4096$), Fig. 2a; P-2D $1.5\times10^{-3}$ ($n = 100$) and $1.5\times10^{-5}$ ($n = 1000$),
  Fig. 4a; AC with $\delta t = 10^{-3}$: 0.118, 0.018, 0.0085 and 0.0077 for $n = 32, 128, 512, 2048$, Fig. 8a.
  These numbers depend on the discretisation alone, so they test the FEM rebuild independently of hardware.
- **C3, vanilla PINN level**: P0's best architecture, by its error averaged over seeds, reaches about $2\times10^{-6}$
  for P-1D (Fig. 2a) and $4.7\times10^{-3}$ for P-2D (Fig. 4a). If P0 misses, C4 and C5 compare FEM with a weaker
  vanilla PINN than the source's, and the write-up says so.
- **C4, key claim, dominance**: "In all the examples that we have studied, the FEM solutions were faster at the same or
  at a higher accuracy" (Sec. 7), tested here on one CPU for both methods and extended to the strong arm: every PINN
  state (every run, every checkpoint) of P2 on P-1D, P-2D and AC, and of P0 on P-1D and P-2D, is dominated by a FEM
  run of F1 or F2 by a factor of at least 2.
- **C5, size of the gap, source protocol**: the smallest ratio over the vanilla architectures, against the source's
  meshes only: P-1D "two to three orders of magnitude" (Sec. 4.1.3), 3.75 when read from Fig. 2a; P-2D "one to three"
  (Sec. 4.2.3), 2.45 from Fig. 4a; AC "five to six" (Sec. 5.0.3), 4.70 from Fig. 8a, or 3.70 if the plotted FEM times
  are one tenth of a run (Screen).
- **C6, evaluation time in 2D**: evaluating a trained PINN is "two to three orders of magnitude faster than the
  interpolation of FEM on a new mesh" (Sec. 4.2.3); 2.6 orders when read from Fig. 4b. Sec. 7 says this was shown in
  3D only; the claim depends on the interpolation code, which the source suspects ("possibly due to an inefficient
  interpolation code", Sec. 4.2.3).

**Statistics and how runs are combined.**
- C1: the least-squares slope of $\log_{10} e$ on $\log_{10} h$ over the listed meshes, with its 95 % confidence
  interval.
- C2: $e$ at each listed mesh; a row matches when every listed value lies within a factor 2 of the figure value (the
  figure readings carry about $\pm 10$ %; the load quadrature and the triangle diagonal may differ from FEniCS's).
- C3: the minimum over the P0 architectures of the mean over seeds of the end-of-training $e$ (the source plots
  per-architecture means over 10 runs); the best single run is reported beside it.
- C4: for problem $p$ and arm $a$,
  $$L(p, a) = \min_{j \in a}\ \min_{k}\ \log_{10}\frac{t_{jk}}{T_F(e_{jk})},$$
  over the runs $j$ of the arm and their checkpoints $k$, with $T_F$ over all FEM runs of F1 and F2 on that problem;
  $L = -\infty$ when some $e_{jk}$ lies below every FEM error. Each problem is judged alone; the claim needs all five
  pairs.
- C5: $L_{\mathrm{src}}(p) = \min_c \log_{10}\big(\bar t_c / T_{F1}(\bar e_c)\big)$ over the P0 architectures $c$, with
  $\bar t_c$ and $\bar e_c$ the means over seeds of the end-of-training time and error (the source averaged its runs
  per architecture) and $T_{F1}$ restricted to the source's meshes, as in its figures.
- C6: $\log_{10}$ of the median FEM evaluation time over the F1 meshes divided by the median P0 evaluation time over
  runs, at the 1000 P-2D points; each evaluation time is the median of 10 calls after one warm-up call.

**Uncertainty.**
- C4 takes the minimum over 28 P2 runs and 12 (P-1D) or 9 (P-2D) P0 runs per problem, each with 10 to 15
  checkpoints: the luckiest PINN state decides. The statistic is conservative for FEM, so it needs no resampling
  interval.
- Timing noise: each FEM time is the median of at least 5 repeats of the whole solve (repeats continue until 1 s of
  total time, at most 20; solves over 10 s get 3); ablation A0 reruns 3 PINN configurations per problem to measure the
  run-to-run spread of PINN times. The margin 0.3 (a factor 2) is set now; the spread is expected near 0.05 to 0.1 in
  $\log_{10}$ and is reported.
- C1: the slope's 95 % interval. Seeds: the minimum, median and maximum of $e$ over seeds for every PINN configuration.
- Room for the effect: the source's figures put the gap at 2.45 to 4.70 orders; the 0.3 margin leaves more than two
  orders for the PINN to gain from better training before C4 changes. The plausible threat is a P2 frontier that keeps
  falling with training time, which A2 measures.

**Reading of C4**, per problem and arm: **dominated** when $L \ge 0.3$; **tie zone** when $-0.3 < L < 0.3$;
**contradicted** when $L \le -0.3$, or when a PINN state lies below every FEM error after the extension below (some
PINN state reaches an accuracy at least twice as fast as every FEM run at least as accurate). Before reading C4 on a
problem where a P2 state lies below F2's best error, F2 is extended by one mesh level (P2 elements at $n = 2048$ for
P-1D and $n = 1024$ for P-2D; AC BDF2 at $n = 8192$; set now). The verified BASE follows from C4 over P2 and the A3
and A5 arms (Diagnostics): dominated on all three problems gives 2, a tie zone on any problem without a contradiction
gives 1, a contradiction on any problem gives 0 and the gate ("simplification").

| Claim | Metric | Source's claim | Reproduced | Tolerance (match when) | Match |
|---|---|---|---|---|---|
| C1a | P1 $L^2$ order, P-1D, $n$ 64 to 4096 | 2 (theory, Sec. 3.1); 2.02 (Fig. 2a, read) | 2.001, 95 % interval [1.993, 2.008] | slope in [1.9, 2.1] | yes |
| C1b | P1 $L^2$ order, P-2D, $n$ 100 to 1000 | 2 (theory); 2.0 (Fig. 4a, read) | 1.999 [1.997, 2.001] from the committed code's ladder on the pod ($n = 900$ solved to $10^{-12}$ by classical AMG, $e = 1.91\times10^{-5}$); 1.88 [1.61, 2.16] in the main run, whose $n = 900$ solve stalled (smoothed-aggregation AMG, relative residual $6\times10^{-8}$ after 1000 iterations, $e = 4.4\times10^{-5}$) | slope in [1.9, 2.1] | yes with the committed code; no as run |
| C2a | $e$ of F1, P-1D, $n$ = 64 and 4096 | 1.6e-4 and 3.6e-8 (Fig. 2a) | 1.58e-4 and 3.80e-8 (ratios 0.99 and 1.06) | each within a factor 2 | yes |
| C2b | $e$ of F1, P-2D, $n$ = 100 and 1000 | 1.5e-3 and 1.5e-5 (Fig. 4a) | 1.55e-3 and 1.56e-5 (1.03 and 1.04) | each within a factor 2 | yes |
| C2c | $e$ of F1, AC, $n$ = 32, 128, 512, 2048 | 0.118, 0.018, 0.0085, 0.0077 (Fig. 8a) | 0.117, 0.0181, 0.0087, 0.0081 (0.99, 1.01, 1.03, 1.06) | each within a factor 2 | yes |
| C3a | best architecture-mean $e$ of P0, P-1D | about 2e-6 (Fig. 2a) | 5.1e-6 ([40,1], mean of 3 seeds); best single run 1.1e-6 | 2e-7 to 2e-5 | yes |
| C3b | best architecture-mean $e$ of P0, P-2D | 4.7e-3 (Fig. 4a) | 0.040 ([20,20,1]); best single run 0.017; the 60-node networks reach the 480 s cap inside Adam (means 0.21 and 0.23) | 4.7e-4 to 4.7e-2 | yes |
| C4 (key) | $L(p, a)$ for P2 on P-1D, P-2D, AC and P0 on P-1D, P-2D | FEM "faster at the same or at a higher accuracy" in every example (Sec. 7) | P2: P-1D $-\infty$ (9 of 269 states lie below every FEM error), P-2D 2.42, AC 1.22; P0: P-1D 2.54, P-2D 2.43. Unchanged with the corrected FEM rows; against the pod's FEM times (desktop PINN states, mixed machines): $-\infty$, 2.42, 1.47, 2.56, 2.43 | $L \ge 0.3$ for all five pairs | no: contradicted on (P2, P-1D) |
| C5a | $L_{\mathrm{src}}$, P-1D | 2 to 3 (Sec. 4.1.3); 3.75 (Fig. 2a, read) | 4.56 ([40,1]: 39 s for 5.1e-6 against F1 at $n = 512$ in 1.1 ms) | 2.75 to 4.75 | yes |
| C5b | $L_{\mathrm{src}}$, P-2D | 1 to 3 (Sec. 4.2.3); 2.45 (Fig. 4a, read) | 3.46 ([20,20,1]: 315 s for 0.040 against F1 at $n = 100$ in 0.108 s); 3.74 against the pod's FEM times (mixed machines) | 1.45 to 3.45 | no (0.01 above the band) |
| C5c | $L_{\mathrm{src}}$, AC, P0 [20,20,20,1] (ablation A11) | 5 to 6 (Sec. 5.0.3); 4.70 (Fig. 8a, read); 3.70 with the FEM time of a whole run | 5.27 (A11 on the pod: 3 seeds stopped by the 1 h cap at end errors 0.596 to 0.601, nearly untrained, against implicit Euler at $n = 32$, $e = 0.12$, both on the pod); a test of the source's ratio alone, with the gap at equal accuracy outside it | 3.70 to 5.70 | yes |
| C6 | $\log_{10}$ FEM over PINN evaluation time, P-2D, 1000 points | 2 to 3 (Sec. 4.2.3); 2.6 (Fig. 4b, read) | 1.96 (FEM point evaluation with element search 0.25 s, median over the F1 meshes; P0 network 2.7 ms); 1.65 with the pod's FEM evaluation times (mixed machines) | 1.6 to 3.6 | yes |

The C5 bands are the figure values plus or minus one order of magnitude: the hardware (one CPU core for both methods,
against a GPU for the PINNs and FEniCS on a 12-core Xeon) and the software (PyTorch and scikit-fem against JAX and
FEniCS) change absolute times by factors that nobody can bound tighter before the run.

Verdict rule: `reproduced` when C1a, C1b, C2a to C2c, C3a, C3b, C5a and C5b match and C4 reads dominated on all five
pairs; `partly-reproduced` when no C4 pair is contradicted and some target misses or some pair sits in the tie zone;
`not-reproduced` when C4 is contradicted on any pair. C5c and C6 are secondary: they bear on the source's magnitudes
and on the Lessons.

### Verdict: not-reproduced

The pre-set rule gives `not-reproduced`: C4, the key claim, is contradicted on one of its five pairs, the strong PINN
on P-1D. C5b misses by 0.01 above its band; C1b missed in the main run on one stalled linear solve and matches on the
committed code's ladder (1.999); C5c matches (5.27), a test of the source's ratio alone, since the P0 network ends
nearly untrained and meets a FEM run at $e = 0.12$. On the pod's FEM times against the desktop's PINN states (mixed
machines) the five C4 readings, and with them the verdict, stay the same.

What the contradiction on P-1D means. P2 configuration 12 of the search (tanh, 3 hidden layers of 20, input $x$, hard
boundary values $u = xe^{-1} + x(1-x)N_\theta$, 1000 Adam steps, then BFGS on $\sqrt{J}$ with 256 points resampled
every 500 iterations, float64) reaches $3.3\times10^{-12}$ at 16 s and $5.0\times10^{-13}$ at 27 s; its best errors on
the three stage-2 seeds are 0.5 to $1.2\times10^{-12}$, and its stage-1 run reached $7.2\times10^{-13}$. The best error
of any planned FEM run is $5.4\times10^{-11}$ (P2 elements at $n = 2048$, the pre-set extension; $5.9\times10^{-11}$ at
$n = 1024$). The ratio of successive P2 errors is 8 up to $n = 512$, then 7.5 and 1.09: an h-refined ladder of P1 or
P2 elements in double precision stops there. Below that floor the PINN states have no FEM partner at equal accuracy;
at every accuracy the ladder reaches, FEM is faster: every P2 state on P-1D above the floor is dominated by at least
2.54 decades (a factor 350), and every state of the four other pairs by at least 1.22 decades (a factor 17).

The floor's cause, measured after the verified pass (`floor`, `results/floor_condition.json`, outside the plan; 5 s on
2 threads, loaded machine): round-off in the assembled stiffness matrix $K$ and load. On the condensed P2 system,
$\kappa_2(K)$ grows as $n^2$ ($1.4\times10^5$ at $n = 256$, $2.3\times10^6$ at $n = 1024$, $9.1\times10^6$ at
$n = 2048$), so the round-off bound $\kappa_2(K)\,\varepsilon_{\mathrm{mach}}$ reads $3.1\times10^{-11}$,
$5.0\times10^{-10}$ and $2.0\times10^{-9}$. The error meets the order-3 line up to $n = 1024$ ($5.9\times10^{-11}$
against $5.5\times10^{-11}$ extrapolated from $n = 256$) and stops at $n = 2048$ ($5.4\times10^{-11}$ against
$6.9\times10^{-12}$), 37 times below the bound, where the bound first exceeds the discretisation error by more than a
decade. Iterative refinement with residuals computed exactly in rational arithmetic solves the stored system to
float64 precision and leaves $4.4\times10^{-11}$, so the linear solve's share is small. Changing only the quadrature
order (6, 7, 8, 10), which rounds the same integrals differently, moves the error by 0.23 % at most up to $n = 512$,
and by factors 1.9 at $n = 1024$ and 10 at $n = 2048$ ($3.7\times10^{-11}$ to $3.8\times10^{-10}$). The floor's value
is therefore a matter of rounding, and every value measured lies above the PINN's $3.3\times10^{-12}$, so the
contradiction holds under each quadrature order tested. The pod's rerun of the ladder (Linux, AMD EPYC 4564P) gives
the same floor to six digits: $5.41382\times10^{-11}$ at $n = 2048$ and $5.87697\times10^{-11}$ at $n = 1024$.

Sensitivity, post hoc and outside the plan (the verdict stays as set): elements of higher degree on the same uniform
meshes move the floor below the PINN. Timed on the pod like the ladders (`posthoc`,
`results/posthoc_high_degree.json`): P4 at $n = 64$ gives $1.6\times10^{-12}$ in 1.24 ms, P5 at $n = 32$
$2.3\times10^{-13}$ in 1.30 ms (161 unknowns), P6 at $n = 16$ $1.3\times10^{-13}$ in 1.43 ms (97 unknowns) and P6 at
$n = 32$ $3.0\times10^{-15}$ in 1.44 ms, where double precision stops (P6 at $n = 64$: $6.0\times10^{-15}$). The
earlier single calls on the desktop (0.20 s and 1.1 s) carried first-call overhead. With P3 to P6 in the frontier,
$L$(P2, P-1D) reads 2.55, dominated, with no state left below FEM; the 9 states below the P2 floor (16 to 120 s) sit
at $\log_{10} D \ge 4.0$. These are the desktop's PINN states against the pod's FEM times; a factor 2 between the
machines moves $\log_{10} D$ by 0.3. A higher-degree FEM removes the contradiction. A5's best PINN on P-1D
($4.0\times10^{-14}$, pod) also lies above P6's $3.0\times10^{-15}$: since every state comes at 0.25 s or later and
P6 at $n = 32$ meets any error above $3.0\times10^{-15}$ in 1.44 ms, each A5 state reads $\log_{10} D \ge 2.2$ against
that frontier.

### C4 per problem and arm

$L$ is the minimum over all states of $\log_{10}(t / T_F(e))$; each finite minimum sits at the first checkpoint
(0.25 s), where the network is still near its initialisation and the coarsest FEM run dominates it. The last column
restricts the states to errors of $10^{-2}$ or less.

| Pair | $L$ | Reading | States | Below every FEM error | $\log_{10} D$: min, median, max over the other states | $L$ over states with $e \le 10^{-2}$ |
|---|---|---|---|---|---|---|
| P2, P-1D | $-\infty$ | contradicted | 269 | 9 | 2.54, 3.74, 5.07 | 3.12 (138 states) |
| P2, P-2D | 2.42 | dominated | 332 | 0 | 2.42, 3.93, 5.11 | 3.75 (35 states) |
| P2, AC | 1.22 | dominated | 326 | 0 | 1.22, 2.72, 3.92 | 2.60 (5 states) |
| P0, P-1D | 2.54 | dominated | 121 | 0 | 2.54, 4.02, 5.04 | 3.72 (56 states) |
| P0, P-2D | 2.43 | dominated | 117 | 0 | 2.43, 4.23, 5.63 | no state reaches $10^{-2}$ |

With the committed code's FEM table (`podfem`, `results/metrics_pod_fem.json`): on the desktop's FEM times, the two
corrected rows (P-2D P1 $n = 900$ and P2 $n = 512$, at their pod times) change no value above, since a cheaper FEM run
meets every error a PINN state reaches. On the pod's FEM times the readings stay the same: $L$ is $-\infty$ (9 states
below FEM), 2.42, 1.47, 2.56 and 2.43, the AC value rising because BDF2 runs 2 to 3.4 times faster on the pod. These
compare desktop PINN states with pod FEM times (mixed machines; the pod's times are upper bounds under its load); the
pod's own PINN runs (Ablations on the pod) give the same readings on one machine.

Best states of each arm against FEM (`results/pinn_runs.csv`, `results/fem_runs_main_desktop.csv`):

| Problem | P0 best | P2 best | FEM at a comparable error |
|---|---|---|---|
| P-1D | $1.1\times10^{-6}$ at 45 s | $5.0\times10^{-13}$ at 27 s | P2 $n = 128$: $2.9\times10^{-8}$ in 1.0 ms; floor $5.4\times10^{-11}$ in 5.5 ms |
| P-2D | 0.017 at 316 s | $1.3\times10^{-3}$ at 301 s | P1 $n = 100$: $1.55\times10^{-3}$ in 0.108 s; P2 $n = 256$: $1.1\times10^{-7}$ in 18 s |
| AC | end error 0.596 at 3600 s (A11, pod) | $7.6\times10^{-4}$ at 451 s | BDF2 $n = 512$: $7.2\times10^{-4}$ in 1.1 s; $n = 4096$: $1.1\times10^{-5}$ in 51 s |

The search picked, by the best checkpoint error: P-1D configuration 12 (above); P-2D configuration 4 (40 by 2,
exact boundary features with $K_f = 4$, $w_N = 100$, L-BFGS on $\sqrt J$, 5000 Adam steps; best errors 1.6 to
$3.7\times10^{-3}$ over seeds); AC configuration 7 (20 by 2, $K_f = 16$, hard initial condition, L-BFGS on $\sqrt J$,
8000 points; 0.76 to $1.5\times10^{-3}$). The practitioner's pick by the lowest final training loss is the same
configuration on P-1D and AC, and configuration 6 on P-2D ($L = 2.46$). Figures: `results/fig_p1d.png`,
`results/fig_p2d.png`, `results/fig_ac.png` (every FEM run and PINN state on the $(t, e)$ plane, with the FEM frontier).

![P-1D: FEM runs, the FEM frontier and every PINN state](results/fig_p1d.png)

### Checks for the verified scorecard (outcomes)

- THEORY: C1a matches (2.001); C1b matches on the committed code's ladder (1.999 [1.997, 2.001]; 1.88 in the main
  run, one stalled solve); the BDF2 ladder for AC falls at order 1.996 [1.991, 2.001] over $n = 256$ to 4096, inside
  [1.8, 2.2]. P2 elements give successive orders 2.99 to 3.02 on P-1D (up to $n = 512$, then round-off) and 2.86 to
  3.12 on P-2D (up to $n = 512$ with the committed code). The pre-set rule reads THEORY 1 on the main run's table and
  2 on the committed code's. The P-1D P2 floor comes from round-off in the assembled system, inside
  $\kappa_2(K)\,\varepsilon_{\mathrm{mach}}$ (Verdict; `results/floor_condition.json`).
- UNC: 2. Richardson effectivities on every pair in the asymptotic range lie in [0.8, 1.25]: P-1D P1 1.01 to 1.03,
  P-1D P2 1.13 to 1.14, P-2D P1 1.00 to 1.19, P-2D P2 1.11 to 1.14, AC BDF2 1.005 to 1.016
  (`results/metrics.json`, key `diagnostics.richardson`). On the committed code's table the P-2D P2 pair at
  $n = 256$ joins the asymptotic range at 1.13 (`results/metrics_pod_fem.json`, key `richardson`).
- COST: the main comparison is one command and took 3,003 s (50 min) on 8 cores: under the hour.
- BASE: 0, from the contradiction on P-1D; A3 and A5 confirm it (A3's BFGS and self-scaled Broyden arms and A5's
  search also go below the P2 floor).

### Ablations run locally (post-processing of the main run)

- A6, blind FEM (Richardson from $n_0$ and $2n_0$, then the predicted mesh): the predicted mesh met its target for
  96 % (P-1D), 100 % (P-2D) and 98 % (AC) of the PINN states' errors. Over the targets met, $L_{\mathrm{blind}}$ is
  2.23 (P-1D), 1.93 (P-2D) and 0.17 (AC, tie zone): on AC the two pilot solves ($n = 32$ and 64, 0.18 s together)
  cost about as much as the PINN's first checkpoint at 0.26 s, whose error is above 1. Targets below the P1 floor
  (P-1D) and the 2 % missed on AC make the unrestricted $L_{\mathrm{blind}}$ $-\infty$.
- A9, AC against the source's FEM reference: FEM errors change by up to $2.7\times10^{-4}$ (the source's reference
  carries an error near $2.7\times10^{-4}$, so BDF2 at $n = 4096$ reads $2.6\times10^{-4}$ against it and
  $1.1\times10^{-5}$ against the spectral one); $L$(AC, P2) stays 1.22.

### Ablations on the pod

`pod/run_on_pod.sh` on a 16-vCPU pod (AMD EPYC 4564P, Linux), 246 min, 2.30 USD (pod runner's figure);
`results/ablations_pod.json`, part times and load averages in `results/pod_parts.csv` (Reproduction, Commands run).
Each ablation's PINN runs are scored against the pod's own FEM ladder, so both arms share the pod's hardware; the
post-hoc row compares desktop PINN states with pod FEM times. Pod times are upper bounds under load averages of about
8 to 23 on 16 vCPU (0.7 to 6.9 on the third pod, which ran A8).

| Ablation | Result | Reading |
|---|---|---|
| A0, timing noise | 9 configurations run twice: spread of the Adam step rate 0.02 decades (median), 0.05 (max); FEM, ratio of slowest to fastest repeat 0.19 decades (median), 0.83 (max; the time used is the median of the repeats) | far below the 1.22-decade margin |
| A1, one core | best P2 configuration with 8 threads, alone: $L$ P-1D $-\infty$ (best $4.5\times10^{-13}$), P-2D 2.47, AC 1.47 against FEM with 8 threads; 2.42 and 1.47 against one-core FEM | readings unchanged |
| A2, cap | best P2 configuration alone, 8 threads, caps 20, 40, 60 min: P-1D stops at 110 s ($4.5\times10^{-13}$, $L = -\infty$); P-2D $1.37\times10^{-3}$ after 40 min, flat after Adam (slope of $\log e$ on $\log t$ 0.00 against FEM's frontier $-1.15$), $L = 2.42$; AC $4.6\times10^{-5}$ after 60 min (slope $-0.34$ against $-1.21$), $L = 1.47$ | no crossing on any problem |
| A3, optimiser | 2 seeds each, main caps; best $e$ and $L$: P-1D Adam $1.7\times10^{-5}$ (2.54), L-BFGS $2.0\times10^{-8}$ (2.54), BFGS $5.5\times10^{-13}$ ($-\infty$), self-scaled Broyden $4.5\times10^{-11}$ ($-\infty$); P-2D Adam $6.0\times10^{-3}$, L-BFGS $1.2\times10^{-3}$, BFGS 0.17, Broyden 0.15 ($L$ 2.42 to 2.43); AC Adam 0.15, L-BFGS $6.7\times10^{-4}$, BFGS $7.4\times10^{-5}$, Broyden $7.8\times10^{-5}$ ($L$ 1.48 to 1.52) | dominated on P-2D and AC for every optimiser; on P-1D the dense quasi-Newton updates go below the P2 floor |
| A4, design | best of 2 seeds: P-1D float32 $5.7\times10^{-8}$ ($L = 2.54$), no hard constraints $9.5\times10^{-13}$ ($-\infty$); P-2D float32, no features, no hard constraints: $6.3\times10^{-4}$ to $6.3\times10^{-3}$ ($L$ 2.43 to 2.44); AC float32 $1.7\times10^{-4}$ (1.46), no hard initial condition 0.024 (1.56), no periodic features 0.23 (1.19) | dominated except where float64 BFGS reaches the floor; float32 removes the P-1D contradiction |
| A5, search | triggered on P-1D only, the one problem with $L(p, \mathrm{P2}) < 1$: 48 further configurations at a quarter cap, then the top 4 with 3 seeds; best $4.0\times10^{-14}$, $L = -\infty$ | confirms the contradiction; above P6's floor (Verdict) |
| A7, solvers | P1-only frontier: $-\infty$, 2.42, 1.47, 2.56, 2.43; on the 2D ladder direct, CG + Jacobi and CG + classical AMG agree on $e$ to 6 digits or better; at $n = 1000$ they take 57 s, 116 s and 43 s | readings unchanged |
| A10, source artefacts | P0 on P-1D with points resampled every epoch: architecture means $5.1\times10^{-6}$ to $1.2\times10^{-5}$, $L = 2.56$, $L_{\mathrm{src}}$ 3.96 (4.56 with the fixed sample of the main run); the source's AC FEM loop (the last run divided by 10) divides every FEM time by 10 by construction; the source's JAX script was left out | resampling lowers $L_{\mathrm{src}}$ on P-1D by 0.6 decades; the timing loop moves the AC ratio by one decade |
| A11, vanilla AC | P0 [20,20,20,1], full schedule, 3 seeds at 1 h: end errors 0.596 to 0.601; C5c 5.27, $L$(AC, P0) 1.46 | C5c matches; the network ends nearly untrained and meets implicit Euler at $n = 32$ ($e = 0.12$), so the value tests the source's ratio alone |
| A8, FEM's home ground | first run: failed after 21 s, the spectral reference at $N_s = 8192$ exceeded the 7993-point evaluation grid in `spectral.to_grid`; fixed (padding to a multiple of the grid) with a test for any $N_s$ (self-check against $N_s = 4096$: $8.9\times10^{-14}$). Second run: past the reference, 13 of 16 FEM tasks done, then a worker was killed (`BrokenProcessPool`): evaluating the 3D solution at its 1000 points, scikit-fem's tetrahedron finder misses about 1 % of the points among their 10 nearest cells and then tests every point against every cell, 48 kB per cell, about 75 GB at $n = 64$; fixed by locating one point per call (peak 1.4 kB per cell, about 2.3 GB at $n = 64$) with a test; the pod's container limit, recorded on the third run, is 32 GB. Third run (all 16 FEM and 9 PINN tasks): AC with $\varepsilon = 0.001$, BDF2 from 0.70 ($n = 16$, 11 ms) to $4.1\times10^{-5}$ ($n = 16384$, 257 s); P2 configuration 1 with $K_f = 16$ and 32 (soft initial condition, 8000 points), 3 seeds at 600 s: best errors 0.66 to 0.72, $L = 1.46$, the best met by BDF2 at $n = 32$ (0.36 in 16 ms). 3D Poisson: P1 from 0.34 ($n = 4$) to $1.7\times10^{-3}$ ($n = 64$, 8.3 s with classical AMG); P2 configuration 1 with hard zero boundary values and 4000 points, 3 seeds at 600 s: best errors $7.3\times10^{-2}$ to $7.6\times10^{-2}$, $L = 2.15$, the best met by P1 at $n = 16$ (0.027 in 0.11 s) | dominated on both; at these sizes the gap holds in 3D and with the sharper interface |
| Post-hoc P3 to P6 | Verdict, Sensitivity | $L$(P2, P-1D) 2.55 with P3 to P6 in the frontier (desktop PINN states, pod FEM times) |

## Reproduction

Status: not-reproduced (2026-12-17), from the local main run; the FEM ladders with the committed code and the
ablations other than A6 and A9 ran on a rented CPU pod (`pod/run_on_pod.sh`), A8 on a third pod after two bug fixes.
The plan below ran as written apart from the
choices listed under "Plan changes" and "Limits and open checks". Code in `src/pinn_vs_finite_elements/`: `fetch`,
`problems` (equations, solutions, evaluation points, judged error), `fem_poisson` (scikit-fem P1 to P6), `fem_ac`
(periodic P1, implicit Euler and BDF2, Newton), `spectral` (ETDRK4 reference), `pinn` (features, output transforms,
networks with Taylor-mode derivatives, losses), `optim` (in-place BFGS and self-scaled Broyden updates), `train`
(Adam, quasi-Newton phase, caps, checkpoints), `search` (ladders, P0 recipe, P2 grid), `tasks` (the worker pool),
`score` and `report` (statistics, tables, figures), `run`, `ablations`, `posthoc`, `floor` (the P-1D P2 floor's
cause), `podfem` (the claims read again from the pod's FEM table).

### Commands run

Hardware and software: AMD Ryzen 7 7700 (8 cores, 8 logical processors), 31 GB of RAM, Windows 11
(10.0.26200), CPU only; Python 3.12.4, numpy 2.5.5, scipy 1.18.1, scikit-fem 12.0.2, pyamg 5.4.1, torch 2.16.0+cpu,
matplotlib 3.11.2, all pinned in `uv.lock` (`results/env.json`). Every timed solve ran in a pool of 8 single-thread
workers (BLAS and torch threads set to 1).

| Command (from this folder) | Wall time | Result |
|---|---|---|
| `uv sync` | 65 s (first sync, torch CPU wheel downloaded) | environment from `uv.lock` |
| `uv run python -m pinn_vs_finite_elements.fetch` | 1 s (files already present) | four sha256 equal to the Data table |
| `uv run pytest` | 39 s on 2 threads, loaded machine (upper bound) | 26 passed; 27 after the quadrature test of the verified pass; 33 after the `to_grid` tests of the pod run; 34 after the 3D evaluation test (38 s) |
| `uv run python -m pinn_vs_finite_elements.run --smoke --workers 4` | about 1 min | pipeline check into `data/cache/smoke/` |
| `ELEGANT_ML_CPU_LOCK=held flock <lock> uv run python -m pinn_vs_finite_elements.run --part base --workers 8` | 3,003 s (50 min) for the command once the lock was free (14 min wait); `env.wall_seconds` records 2,997 s, measured before the scoring and figures | `results/` |
| `uv run python -m pinn_vs_finite_elements.ablations --only A6,A9 --workers 1` | 4 s | `results/ablations_local.json` |
| `SMOKE=1 WORKERS=2 bash pod/run_on_pod.sh` (logic check of the pod script, parts sync to fem, smoke base, A11, A2) | 116 s, then 0 s on the second pass (every part skipped) | status files, archive |
| `OMP_NUM_THREADS=2 uv run python -m pinn_vs_finite_elements.floor` (after the verified pass) | 5 s, loaded machine (upper bound) | `results/floor_condition.json` |
| `OMP_NUM_THREADS=2 uv run python -m pinn_vs_finite_elements.podfem` (after the pod run; solves the two corrected rows again for their nodal values) | 150 s, loaded machine (upper bound) | `results/metrics_pod_fem.json` |

Per part of the main run (`results/metrics.json`, key `env.wall_seconds`): reference 20 s, FEM ladders 528 s, P0
and P2 stage 1 together 1,082 s, P2 stage 2 1,363 s, F2 extension 0.2 s.

On the pod (`bash pod/run_on_pod.sh`, 246 min in all; 2.30 USD as reported by the Lead's pod runner, a figure kept
outside `results/`): AMD EPYC 4564P with 16 vCPU allotted (the container reports 32 logical CPUs), 124 GB of RAM,
Linux 6.8, Python 3.12.3 and the same package versions from `uv.lock` (`uv sync --frozen`;
`results/env_part_fem.json`, `results/pod_machine.txt`). Parts in order, with the wall time and the 1-minute load
average when each ended (`results/pod_parts.csv`):

| Part | Command | Wall time | Load at the end |
|---|---|---|---|
| sync, fetch, ref | `uv sync --frozen`; `fetch`; `run --part ref` | 7 s, 3 s, 17 s | 21.6, 21.3, 22.8 |
| fem | `run --part fem --workers 8` | 464 s | 10.0 |
| A3 | `ablations --tag pod --only A3 --workers 8` | 778 s | 9.9 |
| A5 | `--only A5 --workers 8` | 317 s | 10.5 |
| A0, A4, A10 | `--only A0,A4,A10 --workers 8` | 1,559 s (A0 769 s, A4 762 s, A10 26 s) | 10.6 |
| A1 | `--only A1 --workers 1` (8 threads) | 1,464 s | 8.7 |
| A7 | `--only A7 --workers 8` | 361 s | 7.7 |
| posthoc | `posthoc` (8 workers) | 5 s | 7.8 |
| A11 | `--only A11 --workers 8` | 3,612 s | 17.1 |
| A8 | `--only A8 --workers 8` | failed after 21 s (exit 1, `spectral.to_grid`) | 15.0 |
| A2 | `--only A2 --workers 1` (8 threads) | 6,119 s | 13.9 |

A second pod (AMD EPYC 9575F, 16 vCPU; 10.6 min, 0.099 USD by the pod runner) ran
`ONLY="sync fetch ref fem A8" bash pod/run_on_pod.sh`: sync 67 s, fetch 5 s, ref 16 s, fem 402 s, then A8 stopped
after 67 s (a worker killed in the 3D evaluation; Ablations on the pod), at load averages of 46 to 58 on the host.
Its archive is kept in `data/pod/`; its FEM ladder repeats the first pod's errors and adds no result.

A third pod (AMD EPYC 4564P, 16 vCPU, container memory limit 32 GB; 34.6 min, 0.323 USD by the pod runner) ran the
same line with `WORKERS=8` after the evaluation fix: sync 6 s, fetch 3 s, ref 16 s, fem 385 s (the FEM table again
equal to `results/fem_runs.csv` on all 59 rows), A8 1,634 s, at 1-minute load averages of 0.7 to 2.0 (6.9 over
5 minutes during A8; `results/pod_parts_a8.csv`, `results/pod_machine_a8.txt`). A8 is merged into
`results/ablations_pod.json`, its environment under `env_A8`.

The load averages exceed what the case's own jobs account for (A11 ran three single-thread jobs at a load of 17), so
they count other work on the host; the pod's times are upper bounds under that load, and the two machines' times
enter a ratio together only where Results marks it as mixed.

Machine load. The base run held the CPU lock, which kept out the other cases' long runs; their tests and smoke runs
could still run, and the load was not sampled during the base run. A sample taken at 13:00 during the (later
interrupted) FEM rerun read 100 % total CPU with 33 to 57 Python processes on the machine. Every time in this case is
therefore a loaded-machine time, an upper bound for both arms. FEM and PINN tasks shared one pool, the FEM ladders
first (10:11 to 10:20) and the PINN runs after (10:20 to 11:00), so the two arms may have met different loads; a
slowdown of either arm by a factor 2 moves $\log_{10} D$ by 0.3, and the margins of the dominated pairs (1.22 decades
or more, 2.4 or more on Poisson) dwarf that. The P-1D contradiction is an accuracy floor, which load cannot move.

### Data

The truths are generated in code. Four files of the source repository, pinned to commit
`f295ec6bb4b746e0029bff5b5f512fb949603256` (2024-03-15), give the source's evaluation sets and its Allen-Cahn
reference. URL pattern:
`https://raw.githubusercontent.com/TamaraGrossmann/FEM-vs-PINNs/f295ec6bb4b746e0029bff5b5f512fb949603256/Eval_Points/<path>`.

| File in `data/` | `<path>` | Bytes | sha256 | Use |
|---|---|---|---|---|
| `1D_Poisson_eval-points.json` | `1D_Poisson_eval-points.json` | 11,402 | `2c294aa563f820ba8efaf171285fb53fa02c92c636b8cfab9cb1a86cba21749d` | P-1D points $X$ (512) |
| `2D_Poisson_eval-points.json` | `2D_Poisson_eval-points.json` | 42,536 | `beba44ffe9431dd4f75ab4b35d67d7afcca2df63841e6b1cdd9a70ed01779083` | P-2D points $X$ (1000) |
| `1D_Allen-Cahn__eval_coordinates.json` | `1D_Allen-Cahn/eval_coordinates.json` | 179,953 | `ff9e6155223a85968ddc5d584849e02250b3d446593b71596f90c1dbc72a6e6a` | AC grid (checked against the formulas above) |
| `1D_Allen-Cahn__eval_solution_mat.json` | `1D_Allen-Cahn/eval_solution_mat.json` | 16,470,652 | `a1716df61794fbb0d8244d921bab57a6e366013975cc0dbae0cad720a6405c74` | the source's FEM reference (A9, reference cross-check) |

- The repository has no licence file. The files are numeric grids and a numerical solution; the fetch script reads
  them into the ignored `data/` folder and nothing derived from them beyond summary numbers is committed. Without them
  the run regenerates the point sets with the same design (seeded `scipy.stats.qmc.LatinHypercube`, 512 and 1000
  points; the AC grid from its formula) and skips A9; errors then change by sampling noise only.
- Reading: the 1D file is a $512 \times 1$ list; the 2D file is a plain list of 1000 pairs (both 2D scripts index it
  as `['mesh_coord']['0']`, an older format); the coordinates file holds `mesh_coord` and `dt_coord`; the solution
  file is a $100 \times 7994$ array.
- The AC reference, generated: Fourier pseudo-spectral on $N_s = 2048$ points of $[0, 1)$, ETDRK4 (Kassam and Trefethen
  2005; coefficients by contour integrals with 32 points) with $\delta t = 1/1{,}200{,}000$, so that every output time
  $t_k$ is a step boundary (60,000 steps); values at $X$ by zero-padded inverse FFT onto the 7993-point periodic grid
  (the Nyquist mode dropped), with $x = 1$ copied from $x = 0$. Self-check: against $N_s = 1024$ and against $2\delta t$,
  relative differences below $10^{-9}$; if not, $N_s$ doubles or $\delta t$ halves before any scoring.
- Cross-check of references: the mean over the 100 times of the relative $\ell^2$ difference between the spectral
  reference and the source's FEM reference is expected below $10^{-3}$ (the source's reference uses implicit Euler
  with $\delta t = 3.3\times10^{-5}$; the smallest FEM error in Fig. 8a is 0.0077). A larger value stops the scoring
  until the PDE's constants are rechecked.

### Screen (run before any model, 2026-12-16)

A throwaway session (deleted afterwards) downloaded both versions of the paper and the four files, checked their
hashes, read the repository's code, checked the manufactured solutions symbolically and digitised Figures 2, 4 and 8.
No FEM solve and no PINN training ran.

- **Versions**: arXiv holds only v1 (2023-02-08). The journal version (received 2023-01-31, revised 2024-04-12,
  open access under CC BY 4.0, PMC11197852) makes the same quantitative statements in Sections 4.1, 4.2 and 5; it adds
  the hardware (two machines with 12-core Intel Xeon E5-2643 v3 CPUs at 3.40 GHz and a Quadro P6000 GPU), FEniCS
  2019.1.0, and calls the Allen-Cahn scheme implicit Euler in Sec. 5.0.1 while Sec. 3.1 keeps "semi-implicit" (v1:
  semi-implicit); the code settles it (code reading 7). Neither version has a table of results: every source number in
  this case is read from Figures 2a, 4a, 4b and 8a.
- **Repository** at commit f295ec6: GitHub reports no licence; the FEM scripts need FEniCS (dolfin 2019.1.0), the
  PINN scripts JAX, Flax, Optax, TensorFlow Probability and pyDOE (all pip-installable on Windows for Python 3.12 as of
  this screen, with API drift since 2022 likely); the README says "written in Pytorch using the jax library".
- **The four files**: sizes and hashes as above, identical from the branch head and the pinned commit. P-1D: 512
  points in (0.0015, 0.9990), one in each of 512 strata (a Latin hypercube). P-2D: 1000 points, one per stratum in
  each coordinate. AC: $x_j = j/7993$, $j = 0..7993$, and $t_k = \lfloor\mathrm{linspace}(1, 1500, 100)_k\rfloor/30000$
  (first $3.3\times10^{-5}$, last 0.05), both matching the formulas exactly. The reference lies in
  $[8.1\times10^{-5}, 0.99992]$, is periodic to $2\times10^{-15}$, and its first row is within $6.2\times10^{-4}$ (max
  absolute) of $u_0$. Crossings of $u = 1/2$: 16 at $t = 3.3\times10^{-5}$, 12 at 0.005, 8 at 0.025, 4 at 0.05; the
  steepest slope at $t = 0.05$ is 35, an interface scale of about 0.03.
- **Manufactured solutions**, checked with sympy: both right-hand sides and all six boundary conditions hold.
  $\lVert u\rVert_{L^2} = 0.340$ for P-1D and $0.00389$ for P-2D (maximum $0.00926$), so P-2D's relative errors divide
  by a small norm.
- **Code reading** (whether these scripts produced the figures is an inference):
  1. Sampling: pyDOE's `lhs` is called inside the `jax.jit`-compiled training step, so it runs once, at tracing; each
     run trains on one fixed sample (256 points in 1D, 2000 + 250 in 2D, 20,000 + 250 + 500 for AC), while Sec. 3.1
     says the points "are newly sampled for each epoch".
  2. Seeds: each of the 10 repeats starts from `PRNGKey(17)`, so all share their initial weights and differ only in
     the collocation sample and in timing.
  3. AC FEM timing: `time_solving` is reset inside the repeat loop and the last run's time is divided by 10
     (`tot_solve = (time_solving) / av_iter_sol`), and the evaluation timer is reset inside the loop over the 100 time
     slices and divided by 100. The solve loop also writes one HDF5 file per time step inside the timed region. The 1D
     and 2D FEM timing loops accumulate correctly.
  4. Precision: JAX's default float32 for the PINNs; FEniCS in float64.
  5. PINN training times include JIT compilation and a host synchronisation at every step (`loss_val.item()`).
  6. L-BFGS (TensorFlow Probability): at most 50,000 iterations, 50 correction pairs, on a new sample of 256 (1D),
     1000 + 25 (2D) or 20,000 + 250 + 500 (AC) points.
  7. AC FEM: the weak form evaluates the nonlinearity at the new time level and is solved by Newton: fully implicit
     Euler.
- **Figure readings** (400 dpi renders of the journal PDF, axes calibrated on the tick labels, about $\pm 0.03$
  decade):
  - Fig. 2a, P-1D: FEM errors from $1.6\times10^{-4}$ ($n = 64$, $1.7\times10^{-3}$ s) to $3.6\times10^{-8}$
    ($n = 4096$, $6.5\times10^{-3}$ s), a slope of 2.02 per halving of $h$; every FEM solve takes 1.4 to 6.5 ms. PINN
    errors from about $2\times10^{-6}$ to 0.40 (the [1,1] network), training 8 to 20 s. Ratios at equal or better
    accuracy: 3.75 to 4.1 orders.
  - Fig. 4a, P-2D: FEM from $1.5\times10^{-3}$ ($n = 100$, 0.09 s) to $1.5\times10^{-5}$ ($n = 1000$, 21 s), slope
    2.0. PINN errors from $4.7\times10^{-3}$ to 0.11, training 26 to 185 s; every PINN is less accurate than the
    coarsest FEM mesh, so the ratios, 2.45 to 3.3 orders, are taken against $n = 100$.
  - Fig. 4b: PINN evaluation 0.07 to 0.26 s (median about 0.1 s); FEM interpolation 36 to 42 s at every mesh; 2.6
    orders.
  - Fig. 8a, AC: FEM errors 0.118 ($n = 32$, $6.0\times10^{-3}$ s), 0.018 ($n = 128$, $7.0\times10^{-3}$ s), 0.0085
    ($n = 512$, 0.011 s), 0.0077 ($n = 2048$, 0.024 s); the floor near 0.008 is the error of implicit Euler with
    $\delta t = 10^{-3}$. PINN errors from 0.040 (3,300 s) to 0.61 (300 s); the 500-node networks took 11,000 to 18,000
    s. Ratios 4.70 to 6.4 orders; the smallest is a 20-node network at 300 s against $n = 32$; it becomes 3.70 if the
    plotted FEM times are one tenth of a run.
  - The text's ranges ("two to three", "one to three", "five to six orders of magnitude") summarise the same figures;
    the 1D figure gives 3.75 to 4.1.
- **Internal tension**: Sec. 4.2.3 reports PINN evaluation two to three orders faster than FEM interpolation in 2D;
  Sec. 7 says "we were only able to show this in the 3D Poisson test".
- **Independent review, 2026-12-17**: an in-memory P1 rebuild with the source's load gave $e$ = 1.58e-4 and 3.8e-8
  (P-1D, $n$ = 64 and 4096), 1.55e-3 (P-2D, $n$ = 100) and 0.116, 0.018, 0.0084, 0.0079 (AC against the source's
  reference), a BDF2 AC slope of 2.0 over $n$ = 256 to 4096, Richardson effectivities 1.00 to 1.03 and a
  spectral-to-source reference difference of 2.7e-4 (5.1e-4 at worst); every value lies inside the tolerances set
  above, which stay unchanged.

### Protocol

**Timing harness.**
- A pool of $W = 8$ worker processes (spawn start), each with `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and
  `OPENBLAS_NUM_THREADS` set to 1, `torch.set_num_threads(1)` and `torch.set_num_interop_threads(1)`; one untimed
  warm-up per worker (a tiny FEM solve and one PINN step).
- FEM and PINN tasks share the pool, so both are timed under the same load: the reference and the FEM ladders first,
  then P0 and P2 stage 1, then P2 stage 2.
- Clock: `time.perf_counter` around each solve; PINN checkpoint scoring is excluded from the clock.
- `results/env.json` records the CPU model, core count, OS, Python and library versions.

**E0, reference.** The spectral AC reference, its self-check and the cross-check against the source's reference
(Data).

**E1, FEM ladders.** F1 and F2 on each problem, every solve timed by repeats (Uncertainty above).
- P-1D and P-2D with scikit-fem: `MeshLine` and `MeshTri.init_tensor`, `ElementLineP1`/`P2` and `ElementTriP1`/`P2`,
  the Laplacian and mass forms, Dirichlet conditions by condensation. P1 load $b = -M f_h$ with $f_h$ the nodal
  interpolant (the source's treatment); P2 load by quadrature of order 6.
- Solvers, fixed now: sparse direct (`scipy.sparse.linalg.spsolve`) up to 250,000 unknowns; above that, conjugate
  gradients preconditioned by smoothed-aggregation algebraic multigrid (pyamg) to a relative residual of $10^{-12}$.
- AC with numpy and scipy: periodic P1 matrices assembled by hand, the reaction by three-point Gauss-Legendre, Newton
  to a relative residual of $10^{-10}$ (at most 20 iterations), sparse LU of the periodic tridiagonal Jacobian; FEM
  values at the output times by linear interpolation between time levels and at $X$ by P1 interpolation, as in the
  source's script. The initial value is the nodal interpolant of $u_0$, as the source's `interpolate(u_0, V)`.
- FEM evaluation at $X$ (C6): scikit-fem's point probes (`CellBasis.probes`, element search included) for P-1D and
  P-2D; `numpy.interp` with periodic wrap for AC.

**E2, P0** as specified under Baselines: P-1D 4 architectures and P-2D 3 architectures, seeds 1 to 3, checkpoints
recorded.

**E3, P2 search**: stage 1 then stage 2 per problem, checkpoints recorded; per run the configuration, seed, final
training loss, phase times, number of iterations, stopping reason and whether the cap bound.

**Scoring.** $e$ at every FEM solve and every PINN checkpoint; the statistics C1 to C6 as defined under Results; one
figure per problem with every FEM run and PINN state on the $(e, t)$ plane, the frontiers drawn; per-arm tables with
the minimum, median and maximum of $\log_{10} D$.

**Diagnostics for the verified scorecard** (thresholds fixed now):
- THEORY: THEORY scores 2 when C1a and C1b match and the slope of F2's AC ladder over $n = 256$ to $4096$ lies in
  [1.8, 2.2]. The P2-element slopes (expected 3) are reported.
- UNC: Richardson estimates on each pair of successive meshes of a ladder,
  $$\hat e_h = \frac{2^p}{2^p - 1}\,\frac{\lVert u_h(X) - u_{h/2}(X)\rVert_2}{\lVert u_{h/2}(X)\rVert_2},$$
  with $p$ the theoretical order (2 for P1, 3 for P2, 2 for the AC ladder whose $h$ and $\delta t$ halve together);
  effectivity $\theta = \hat e_h / e_h$. UNC 2 when
  $\theta \in [0.8, 1.25]$ on every pair in the asymptotic range (consecutive error ratios within 10 % of $2^p$) of
  P-1D, P-2D and AC; 1 when computed and outside on some pair.
- COST: `uv run python -m pinn_vs_finite_elements.run` completes the main comparison in under an hour on an 8-core
  CPU: COST 2.
- BASE: from C4 against the F1 + F2 frontier, over P2 and the A3 and A5 arms run at the main caps, the smallest $L$
  deciding; A1 and A2 change the hardware or the budget and are reported beside it, as is A7's P1-only frontier. GOAL
  stays 1; PARAMS and READ stay 2.

### Ablations: one per competing explanation of "FEM dominates PINNs"

Each ablation reports $L(p, a)$ for the named arm, against the full FEM frontier unless it says otherwise.

| # | Explanation | Arm | Time |
|---|---|---|---|
| A0 | Timing noise makes the ratios unreliable | 3 P2 configurations per problem rerun twice; FEM repeat spreads; the run-to-run spread in $\log_{10} t$ | 10 min |
| A1 | One core starves the PINN | the best P2 configuration per problem with 8 threads, run alone; FEM with 8 threads (pyamg and BLAS); the source's GPU times as fixed references | 15 min |
| A2 | The cap stops the PINN too early | the best P2 configuration per problem, 8 threads, caps of 20 min (P-1D), 40 min (P-2D) and 60 min (AC); the slope of its $\log e$ against $\log t$ compared with FEM's, and the crossing point if the slopes allow one | 2 h |
| A3 | The optimiser holds the PINN back | the best P2 configuration with Adam only, Adam + L-BFGS, Adam + BFGS, and Adam + self-scaled Broyden (Urbán et al., Eq. 13 to 23, re-implemented on numpy) with the same $O(d_\theta^2)$ updates, 2 seeds each at the main caps | 20 min |
| A4 | The PINN design choices matter more than the method class | the best P2 configuration without its Fourier or periodic features, without its hard constraints, and in float32, 2 seeds each | 15 min |
| A5 | The search was too small | 48 random configurations and a 4 x 3 stage 2 on each problem where $L(p, \mathrm{P2}) < 1$ in the main run (set now); optional elsewhere | 1 h per problem |
| A6 | FEM wins only because the true solution picks its mesh | blind FEM: to reach a target $e^\ast$, solve on $n_0$ and $2n_0$ ($n_0 = 8$, 8 and 32), estimate the error constant by Richardson, solve on the smallest ladder mesh predicted to meet $e^\ast$; time = all three solves; $e^\ast$ set to each PINN state's error; reports $L_{\mathrm{blind}}$ and the share of targets met | 2 min |
| A7 | The FEM numbers depend on solver and element choices | P1 only against P1 + P2 frontiers; direct, CG + incomplete LU (the source's solver) and CG + AMG on the 2D ladder | 5 min |
| A8 | The problems are FEM's home ground | AC with $\varepsilon = 0.001$ (Sec. 5.0.3: vanilla PINNs failed there; reference $N_s = 8192$; F2 to $n = 16384$; P2 with $K_f \in \{16, 32\}$, 3 seeds at 600 s); the source's 3D Poisson ($u = \sin\pi x\sin\pi y\sin\pi z$, Sec. 4.3, where PINNs matched FEM's accuracy; P1 with $n$ up to 64 and AMG; P2 with hard constraints, 3 seeds at 600 s) | 30 min |
| A9 | The reference favours one side | AC scored against the source's FEM reference; changes in every $e$ and in $L$ | 1 min |
| A10 | The source's implementation artefacts shape its ratios | P0 on P-1D with the collocation points resampled every epoch; the AC FEM timed with the source's loop (last run divided by 10); optional: the source's 1D PINN script run unchanged on CPU in a separate dependency group (JAX, Flax, Optax, TensorFlow Probability, pyDOE), skipped if it fails on current APIs | 10 to 30 min |
| A11 | The vanilla PINN on AC at the source's scale | P0 [20,20,20,1] on AC with the full schedule (7000 + 50,000 Adam steps at learning rate $10^{-4}$, then L-BFGS), 3 seeds at a 1 h cap, run in parallel; gives C5c and $L(\mathrm{AC}, \mathrm{P0})$; the 100- and 500-node results stay fixed references from Fig. 8a | 1 h |

Reading: the "PINNs lose" reading of C4 stands if A1 to A5 leave $L(p, \mathrm{P2}) \ge 0.3$ on every problem; A6 tells
whether FEM keeps its lead without the oracle; A8 shows where the gap narrows, with dimension and sharper interfaces as
the two directions the source names; A9 and A10 size the effect of the source's reference and timing choices on its
published ratios.

### Tests (pytest, before the full run; 26 passed in 37 s)

The test problems are chosen apart from the benchmark problems, so the tests do not tune either arm to them.
- FEM P1, 1D: a linear solution with $f = 0$ is reproduced to $10^{-12}$ (patch test); for $u = \sin\pi x$ the
  fitted $L^2$ order over $n = 16$ to $256$ lies in [1.95, 2.05]; P2 elements give an order in [2.9, 3.1].
- FEM P1, 2D: the patch test with $u = 1 + 2x + 3y$ and Dirichlet data on the whole boundary; for
  $u = \cos(\pi x)\sin(\pi y/2)$, which satisfies P-2D's boundary conditions, the order over $n = 8$ to $64$ lies in
  [1.9, 2.1].
- AC FEM: with the reaction removed, $u = e^{-4\pi^2\varepsilon t}\sin 2\pi x$ is recovered with order 1 in $\delta t$
  for implicit Euler at $n = 1024$ and order 2 in $h$ for BDF2 with $\delta t \propto h$; two well-separated logistic
  fronts $u = 1/\big(1 + e^{\mp\sqrt2\,(x - x_0)/\varepsilon}\big)$ (an exact stationary profile on the line) stay
  within $10^{-3}$ of themselves to $T$ at $n = 1024$; Newton's residuals fall quadratically.
- Spectral reference: the heat-equation solution above to $10^{-12}$; the stationary fronts to $10^{-8}$; the
  self-convergence of the Data section. Added after the pod run (A8's failure): a band-limited function is evaluated
  exactly, to $10^{-12}$, on the grid $j/M$ from $N_s$ samples for $N_s$ below, equal to and above $M$, odd and even
  ($M = 101$; and $N_s = 8192$ on the 7993-point grid).
- FEM point evaluation in 3D, added after the second pod run (A8's worker kill): a linear function is evaluated
  exactly, to $10^{-12}$, at the 1000 points on the $n = 16$ tetrahedral mesh, with a traced memory peak below 100 MB
  (the all-cells fallback took 1.35 GB there).
- FEM quadrature, added with the verified pass: P2 elements use the main run's quadrature order 6, which the P-1D P2
  floor depends on.
- PINN machinery: the autograd Laplacian of $\sin x\cos 2y$ matches the analytic one to $10^{-12}$ in float64; the
  hard-constraint outputs meet their boundary conditions to $10^{-14}$ (P-1D both ends, P-2D $u(x,0) = 0$ and the
  three zero slopes for the exact features), the periodic features give $u(t, 0) = u(t, 1)$ exactly, and the hard
  initial condition gives $u(0, x) = u_0(x)$; a P2 network on $u'' = -\pi^2\sin\pi x$, $u(0) = u(1) = 0$ (width 20,
  2 hidden layers, 1000 Adam steps, then BFGS, seed 0, at most 20 s) reaches a relative error below $10^{-4}$; the
  in-place $O(d_\theta^2)$ BFGS update equals SciPy's on a random 50-variable quadratic to $10^{-12}$; the Latin-hypercube
  sampler puts one point in each stratum.
- Statistic: a FEM ladder $\{(10^{-2}, 10^{-3}\,\mathrm{s}), (10^{-4}, 10^{-2}\,\mathrm{s})\}$ and a PINN state
  $(5\times10^{-3}, 10\,\mathrm{s})$ give $\log_{10} D = 3$; a PINN state at $10^{-5}$ gives $L = -\infty$; the
  Richardson effectivity is 1 on synthetic errors $e_h = C h^2$.
- Timing harness: a solve that sleeps 50 ms is timed within 5 ms.
- Data (skipped when `data/` is absent): the four hashes; the 1D and 2D sets are Latin hypercubes of 512 and 1000
  points; the AC grids equal the formulas; the first row of the source's reference lies within $10^{-3}$ of $u_0$.

### Project and commands

A uv project in this folder (Python 3.12), package `pinn_vs_finite_elements`. Dependencies, versions read on PyPI on
2026-12-16, each with a Windows wheel for CPython 3.12 (or pure Python): numpy 2.5.5, scipy 1.18.1, scikit-fem 12.0.2
(pure Python, BSD-3), pyamg 5.4.1, torch 2.15.0 (the Windows wheel on PyPI is the CPU build, 127 MB), matplotlib
3.11.2; dev: pytest 9.2.0, sympy 1.14.0 (test checks). Optional group `source` for A10 (jax 0.12.1, jaxlib 0.12.1,
flax 0.12.12, optax 0.2.9, tensorflow-probability 0.25.0, pyDOE 1.8.0). `uv lock` settles the combination. Suggested
modules: `fetch`, `problems` (equations, solutions, grids), `fem_poisson` (scikit-fem), `fem_ac`, `spectral` (ETDRK4),
`pinn` (networks, features, outputs, losses), `train` (Adam, BFGS, L-BFGS, self-scaled Broyden, caps, checkpoints),
`search`, `pool` (workers and timing), `score` (dominance, slopes, Richardson), `run`, `ablations`, `figures`.

```bash
uv sync
uv run python -m pinn_vs_finite_elements.fetch                     # four files into data/, sha256 checked
uv run python -m pinn_vs_finite_elements.run --workers 8           # E0 to E3 (--part base), writes results/
uv run python -m pinn_vs_finite_elements.run --part score          # rescore from data/cache/ without rerunning
uv run python -m pinn_vs_finite_elements.ablations --only A6,A9    # post-processing ablations; A0 to A11 by name
uv run python -m pinn_vs_finite_elements.posthoc                   # P3 to P6 elements on P-1D (outside the plan)
uv run python -m pinn_vs_finite_elements.floor                     # cause of the P-1D P2 error floor (outside the plan)
uv run pytest
bash pod/run_on_pod.sh                                             # the timed ablations on a Linux CPU pod
```

As built: the module list above, with `tasks` for the worker pool, `report` for the tables and figures, `optim` for
the quasi-Newton updates and `posthoc`; the optional `source` dependency group was left out (A10's optional part).
The pod script needs, beside the code, `results/metrics.json` and `data/cache/base/{p0,stage1,stage2}.pkl`; it writes
`out/` (a log and a status file per part, with the load average) and the archive `<slug>_out.tgz` of `out/` and
`results/`.

### Compute budget

CPU only, 8 cores, one core per solve, estimates before any run (the PINN rows are bounded by their caps):

| Step | Estimate |
|---|---|
| Worker start and warm-up | 1 min wall |
| AC spectral reference and its self-check | 1 core-min |
| FEM ladders F1 and F2 with repeats (P-1D 13 P1 and 9 P2 meshes, P-2D 15 and 8, AC 13 runs) | about 15 core-min (BDF2 at $n = 4096$: about 1 min per solve, three repeats) |
| P0: P-1D 12 runs at 120 s at most; P-2D 9 runs at 480 s at most | 96 core-min at most |
| P2 stage 1: 16 runs per problem at 30, 75 and 112 s | 58 core-min at most |
| P2 stage 2: 12 runs per problem at 120, 300 and 450 s | 174 core-min at most |
| Checkpoint scoring (outside the clocks; AC checkpoints cover 799,400 points) | 5 core-min |
| Main comparison | about 350 core-min at most, about 50 to 60 min of wall time on 8 workers |
| Ablations A0 to A4 and A6 to A11 (A5 conditional) | about 5 to 6 h |

Memory: BFGS keeps a dense inverse Hessian, up to about 7,600 parameters (460 MB) per worker, updated in place with a
few vectors of scratch (SciPy's BFGS adds about 2 GB of $d_\theta \times d_\theta$ temporaries per worker at that size); the 2D
meshes reach $10^6$ unknowns; the peak is expected near 8 GB over 8 workers, so a 16 GB machine should run with
`--workers 4` (per-solve times unchanged, twice the wall time).

### Risks

- **Implementation-dependent times.** Absolute times move with the language, library and hardware: scikit-fem's
  Python overhead sets the floor of small FEM solves (milliseconds), and PyTorch's eager overhead the cost of small
  PINN steps. C4's factor-2 margin and C5's one-order bands absorb most of it; a C5 miss alone leaves C4 standing.
- **PINN strength.** Caps, 16 configurations and three seeds bound the strong arm. Anytime scoring, oracle selection
  and the uncharged search lean toward the PINN; A2 (10 times the budget) and A5 (a larger search) test the rest.
- **FEM accuracy floor in 2D.** P1 at $n = 1000$ reaches about $1.5\times10^{-5}$; P2 elements carry the frontier
  lower. A P2 PINN state below F2's best error is undominated by construction; the pre-set extension by one mesh level
  runs first, and a remaining gap is recorded as a contradiction.
- **Reference.** The spectral reference must pass its self-check; the cross-check against the source's reference
  catches a wrong constant in the PDE.
- **Fidelity of P0.** PyTorch's L-BFGS uses a strong Wolfe line search where TensorFlow Probability uses Hager-Zhang;
  initial weights differ per seed; the architecture subset may miss the source's best network (C3 then tells).
- **Figure readings.** Every source number is read from a plot (about $\pm 0.03$ decade); the C2 factor 2 and the C5
  one-order bands include that.
- **Concurrency.** Eight solves at once share memory bandwidth and turbo frequency; FEM and PINN tasks share the pool,
  and A1 measures a solve alone.
- **Windows.** Spawned workers, thread settings by environment variable, no core pinning; the OS scheduler places the
  workers.
- **Licence.** The source repository has no licence; only the four data files are fetched, kept out of git, and the
  run works without them.

### Plan changes after independent review (before any run)

Review of 2026-12-17, 17 findings. Every change precedes any run; every tolerance stays as set.
- Finding 1 (blocker): P2's BFGS uses the $O(d_\theta^2)$ inverse-Hessian update of Urbán et al.'s `modified_optimize.py`,
  applied in place, with `scipy.optimize.line_search`; SciPy's `minimize(method='BFGS')` leaves the plan for its
  $O(d_\theta^3)$ update. The grid's {BFGS, L-BFGS} choice stays in the Phase 2 text. A3 uses the same updates; a test checks
  the update against SciPy's; the memory note follows the in-place update (checked on 50 and 7,600 variables with
  three BLAS rank-one updates: in place, $10^{-15}$ from SciPy's formula, 0.27 s at 7,600 with default BLAS threads).
- Finding 2 (major): claimed BASE 0 for a weak or untuned baseline; claimed score 7/14 (50 %); verdict unverified.
- Finding 3 (major): C4 reading symmetric in timing noise: tie zone $-0.3 < L < 0.3$; contradicted at $L \le -0.3$ or
  below every FEM error after the one-level extension.
- Finding 4 (major): the verdict rule follows the five-pair key claim; a contradiction on any pair gives
  `not-reproduced`.
- Finding 5: the verified BASE reads C4 over P2 and the A3 and A5 arms at the main caps, the smallest $L$ deciding;
  A1, A2 and A7's P1-only frontier are reported beside it; A3 runs at the main caps; the Reading of C4 and the open
  checks follow.
- Finding 6: Adam $(\beta_1, \beta_2) = (0.99, 0.999)$ and $\epsilon_{\mathrm{Adam}} = 10^{-20}$ from Urbán et al.'s
  `AC_hparams.py`; configuration 1 cites Table 4 and that file. The subscript keeps Adam's constant apart from the
  Allen-Cahn $\varepsilon$ (the stricter reading, in line with finding 15).
- Finding 7: C3 is the best architecture mean over seeds, with the best single run beside it; the C3 claim and table
  rows follow.
- Finding 8: P0's L-BFGS stops on `tolerance_grad` $10^{-8}$ and `tolerance_change` at float32 machine epsilon; each
  run records its stopping reason and iteration count.
- Finding 9: FEM ladders about 15 core-min; main comparison about 350 core-min, 50 to 60 min of wall time.
- Finding 10: the index row in `cases/README.md` and the inventory row: applied by the Lead.
- Finding 11: the AC FEM initial value is the nodal interpolant of $u_0$.
- Finding 12: the implicit Euler order-1 test runs at $n = 1024$.
- Finding 13: P0's AC recipe and A11 state Adam's learning rate, $10^{-4}$.
- Finding 14: P-2D (b) has 32 random frequencies (64 inputs); stage 1 draws 15 further configurations without
  replacement from the rest of the grid (the stricter reading: configuration 1 runs once); stage 2 ranks by the test
  error over each run's checkpoints.
- Finding 15: the evaluation point count is $\lvert X\rvert$, the Fourier count $K_f$, the A6 target $e^\ast$.
- Finding 16: the Screen records Sec. 3.1's "semi-implicit" beside Sec. 5.0.1's implicit Euler.
- Finding 17: the review's in-memory FEM rebuild is recorded in the Screen.
- Lead, 2026-12-17, before any run: the overloaded $N$ is renamed where two meanings met: P0's 1D collocation count
  $N_f$ (as in P2), the spectral reference's point count $N_s$, the network parameter count $d_\theta$ and the normal
  law $\mathcal{N}$; $N$ keeps the FEM unknown count.
- Implementation, 2026-12-17, before the timed run (smoke runs and tests only so far):
  - P0's L-BFGS: PyTorch's `tolerance_change` is an absolute threshold, the source's `f_relative_tolerance` a relative
    one; the run sets `tolerance_change` to float32 epsilon times the current loss, refreshed every 25 iterations.
  - A7: SciPy has no symmetric ILU(0), and its ILUTP preconditioner left CG unconverged after 20,000 iterations at
    $n = 200$ (relative error 0.64, checked before the run); the A7 solver set is direct, CG + Jacobi and CG + AMG.
  - Definitions the plan left open: stage 1 runs seed 1; "the best P2 configuration" of A0 to A4 and A2 is the stage-2
    configuration with the lowest median over seeds of its best checkpoint error; A4's variants are inputs $x$ (P-1D),
    (a) (P-2D) or raw $(\tau, x)$ with periodic boundary terms in the loss (AC), every condition in the loss with
    weight $w_N$ (P-1D and P-2D: weight 1 and $w_N$; AC: soft initial condition, $\lambda = 100$), and float32; a
    variant equal to the best configuration is skipped; the P-2D Neumann term is $w_N$ times the mean over the 600
    Neumann points.
  - PINN derivatives: $u$, its first derivatives and the needed second derivatives are propagated exactly through the
    tanh layers in one forward pass (Taylor mode), checked against PyTorch's double backward to $10^{-12}$; this
    removes the nested backward passes of autograd, which favours the PINN (the gain was left unmeasured).
  - The spectral heat-equation test runs with 1,500 steps: the linear part is exact for any $\delta t$, and 60,000
    products of $e^{\delta t L}$ round off near $1.5\times10^{-12}$.
  - torch 2.16.0 (the CPU index resolved it), in place of the 2.15.0 read on PyPI.

## Lessons

From the local main run and the ablations on the pod:
- The finite element side behaves as its theory says, so it can be planned blind: the source's FEM errors reproduce
  within 6 % at every listed mesh (C2), the fitted orders are 2.00 (P1), 3.0 (P2) and 2.00 (BDF2 with $\delta t$
  proportional to $h$), Richardson estimates land within 0 to 19 % of the true errors, and two coarse solves plus the
  a priori rate picked a mesh that met the target for 96 to 100 % of the PINN errors (A6).
- At equal accuracy on one CPU core, every PINN state that the planned FEM ladder can match is slower by 1.2 decades
  or more (2.4 or more on the Poisson problems; 2.6 to 3.75 over the states with errors of $10^{-2}$ or less). The
  strong recipe (float64, BFGS on $\sqrt J$, exact boundary conditions and features) improved the PINN's accuracy and
  left the time gap: on P-2D its best error, $1.3\times10^{-3}$ after 300 s, is what P1 at $n = 100$ gives in 0.11 s;
  on Allen-Cahn its $7.6\times10^{-4}$ after 451 s is what BDF2 at $n = 512$ gives in 1.1 s. More budget leaves the
  gap: 40 min on 8 threads stop P-2D at $1.4\times10^{-3}$, flat after Adam, and 60 min take Allen-Cahn to
  $4.6\times10^{-5}$ while the FEM frontier falls 3.5 times faster in $\log e$ per $\log t$ (A2); 8 threads, four
  optimisers and the design switches leave every P-2D and Allen-Cahn reading dominated (A1, A3, A4).
- "At the same or a higher accuracy" breaks at the bottom of the accuracy scale: a 901-parameter float64 PINN reached
  $5\times10^{-13}$ on P-1D in 27 s, below the $5.4\times10^{-11}$ round-off floor of h-refined P1 and P2 elements in
  double precision. Elements of degree 5 and 6 reach $10^{-13}$ to $3\times10^{-15}$ with 100 to 200 unknowns in
  about 1.4 ms, and with them in the frontier every PINN state is dominated again ($L = 2.55$, pod FEM times against
  desktop PINN states), so the floor belongs to the element family the plan fixed: a comparison at equal accuracy
  needs a FEM family whose accuracy range covers the PINN's; a P1-only ladder, as in the source, stops higher still
  ($2.4\times10^{-9}$ at $n = 16384$ here). Precision decides the PINN's side of it: in float32, the source's
  precision, the same configuration stops at $5.7\times10^{-8}$ (A4).
- The source's gaps hold and widen on a CPU: with its vanilla networks against P1 on its meshes, the gaps are 4.56
  decades (P-1D) and 3.46 (P-2D), against 3.75 and 2.45 read from its GPU figures. On Allen-Cahn the vanilla
  [20,20,20,1] network with the source's schedule ends nearly untrained, at errors near 0.6, after an hour on one core
  (A11); against the coarsest implicit Euler run ($e = 0.12$) that gives 5.27 decades, against 4.70 read from
  Fig. 8a, a check of the source's ratio alone.
- The PINN's evaluation-speed advantage in 2D shrinks with a faster interpolation: scikit-fem's point probes (element
  search included) take 0.25 s at 1000 points, where the source's Fig. 4b shows 36 to 42 s; the network's 2.7 ms keeps
  a lead of 1.96 decades (1.65 with the pod's FEM evaluation times, mixed machines).
- One unchecked linear solve moved a claim: smoothed-aggregation AMG stalled at one 2D mesh (relative residual
  $6\times10^{-8}$ after 1000 iterations), and that point alone pulled the fitted order from 2.00 to 1.88; classical
  AMG solved the same matrix to $10^{-12}$ in about 10 iterations, and the committed code's ladder, which checks the
  residual of every solve, gives 1.999. A residual check on every timed solve belongs in a FEM ladder.
- From the source, kept: a timing ratio needs equal accuracy (in 2D the source's coarsest mesh beat every PINN), and
  reading the code moved a headline ratio by an order of magnitude (the Allen-Cahn FEM loop reports one run divided by
  ten; the collocation points are sampled once under `jax.jit`, and resampling every epoch lowers the P-1D gap by
  0.6 decades, A10).
- For P1 elements with a solver linear in the unknowns, the time to reach error $e$ grows as $e^{-d/2}$, so dimension
  is the axis along which PINNs could turn the comparison. In 3D at $n \le 64$ it has not turned yet: P1 reaches
  $1.7\times10^{-3}$ in 8.3 s, where the PINN of configuration 1 stops near $7\times10^{-2}$ after 600 s (A8, $L = 2.15$);
  a sharper Allen-Cahn interface ($\varepsilon = 0.001$) leaves the PINN at errors near 0.7, where BDF2 reaches
  $4.1\times10^{-5}$ ($L = 1.46$).
- Problem features that call for the classical solver: a forward problem with a known PDE, dimension 3 or below, a
  simple geometry, a smooth or moderately sharp solution, an accuracy target between about $10^{-2}$ and $10^{-10}$
  for low-order elements (below that, higher degree), and a single solve. The pattern should lose ground in high
  dimension, in inverse problems with scattered data, and in many-query settings where a trained surrogate amortises
  its training.

## Limits and open checks

- CPU only: the GPU enters through the source's published times; a GPU arm would change the PINN times, by an amount
  the source's own figures bound from above.
- The case covers P-1D, P-2D and Allen-Cahn with $\varepsilon = 0.01$ in the main comparison; 3D Poisson and Allen-Cahn
  with $\varepsilon = 0.001$ enter through A8; the Schrödinger problems are out of scope.
- Neural operators (Fourier neural operators, DeepONets) and other learned solvers answer a many-query question that
  this single-solve comparison leaves open; the source names them for future work (Sec. 7).
- Spectral and higher-order methods: a spectral method serves as the Allen-Cahn reference and P2 elements join the
  FEM frontier; P3 to P6 enter only through the post-hoc check on P-1D; adaptive meshes are left out.
- A8 (Allen-Cahn with $\varepsilon = 0.001$ and 3D Poisson) took three pod runs: the first failed in the spectral
  reference ($N_s = 8192$ above the 7993-point grid in `spectral.to_grid`; fixed, `test_to_grid_any_ns`), the second
  in the 3D point evaluation (scikit-fem's all-cells fallback, about 75 GB at $n = 64$ against the pod's 32 GB; fixed,
  `test_3d_evaluation_exact_and_bounded`), the third ran in 27 min. Its PINN arm is configuration 1 at a 600 s cap,
  untuned for these two problems, so its errors are upper bounds on what a tuned PINN reaches there; the 3D ladder
  stops at $n = 64$ as planned, where the source's went to 128.
- Machine load: every local time is a loaded-machine upper bound (Reproduction, Commands run); the pod's times are
  upper bounds as well, under the host's load (1-minute load averages of about 8 to 23 on 16 vCPU; 0.7 to 6.9 on the
  third pod, which ran A8). Ratios that mix desktop PINN states with pod FEM times (C4 and C5b on the pod's times, C6
  at 1.65, the post-hoc $L$ of 2.55) are marked as mixed wherever they appear; a factor 2 between the machines moves
  $\log_{10} D$ by 0.3.
- C5c compares a nearly untrained 1 h P0 run (end errors near 0.6) with a FEM run at $e = 0.12$: it tests the
  source's ratio, and the gap at equal accuracy on Allen-Cahn rests on C4's P2 pair.
- Linear solvers: smoothed-aggregation AMG stalled on P-2D at $n = 900$ (P1, $e = 4.4\times10^{-5}$ in 115 s) and
  $n = 512$ (P2, $e = 7.7\times10^{-7}$, above the $1.1\times10^{-7}$ at $n = 256$, in 157 s). Both rows stay as run in
  the main run's table (`results/fem_runs_main_desktop.csv`) and in `metrics.json`; a cheaper and more accurate run
  dominates each, so $T_F$ and C4 are unchanged, and C1b moved. After the main run the code switched to classical
  (Ruge-Stuben) AMG with a residual check and a direct fallback (classical AMG also stalls on P2 in 2D, at
  $9.7\times10^{-11}$ after 1000 iterations, and the direct solver finishes those solves); the pod's rerun with that
  code is the FEM table now (`results/fem_runs.csv`, `results/metrics_pod_fem.json`).
- The caps shaped the strong arm: every P-2D and Allen-Cahn run of stage 1 reached its quarter cap (75 s, 112 s), the
  runs with 5000 Adam steps mostly inside Adam, so stage 1 favoured $n_A = 1000$, the value of every stage-2
  configuration on those problems; A2 (pod) ran the best configurations with caps of 20, 40 and 60 min (P-1D, P-2D,
  AC) and found no crossing. P0's 60-node networks on P-2D reach the 480 s cap inside their 20,000 Adam steps, and
  P0's L-BFGS on P-1D stops on its relative tolerance after 44 to 64 s.
- PyTorch's L-BFGS skips curvature pairs with $y^\top s \le 10^{-10}$ (a hard-coded threshold), which can stall it at
  tiny losses; this limit belongs to the L-BFGS arm of the grid and to P0, while the BFGS arm uses its own update.
- A10's optional run of the source's own JAX script was left out (no JAX dependency group); A7 uses CG with a Jacobi
  preconditioner in place of CG with ILU (Plan changes).
- Code changed after the main run, for the pod only: the AMG switch above; elements of degree 3 to 6 in 1D
  (`posthoc`); A0 measures the run-to-run spread between its two reruns on the pod's hardware; a FEM-only run writes
  its own table beside the main one on the pod (copied to `results/fem_runs.csv` after the pod run); the
  environment record adds the load average; A1 and A2 take their thread count from `PINN_ALONE_THREADS` (8 by
  default, as planned). The post-hoc edit raised the P2 quadrature order from 6 to 8 for a few hours; order 6, the
  main run's, is back and pinned by a test, since the P-1D P2 floor moves with it (Verdict), and the pod ran order 6
  (its P-1D P2 errors equal the main run's). `discretise_and_solve` takes a solver callable and a quadrature order for
  `floor`. After the pod runs: `spectral.to_grid` handles any $N_s$ (A8); `evaluate` locates 3D points one per call
  (A8; the 1D and 2D path, which C6 times, is unchanged); `podfem` reads the claims again from the pod's table; the pod
  script records the container's memory limit.
- Causal training and adaptive loss weights for Allen-Cahn PINNs (Wang, Sankaran and Perdikaris) are outside P2's
  grid; the periodic features, hard initial condition and BFGS cover the recipe of Urbán et al.
- The four source files carry no licence; the run regenerates equivalent point sets without them.
- The two checks named here as the most likely to change the reading ran on the pod and left it as it was: the timed
  post-hoc P3 to P6 check dominates the 9 states below the P2 floor by 4 decades or more (pod FEM times against
  desktop PINN states), and A2 finds no crossing on P-2D or Allen-Cahn; A8 reads dominated in 3D and on the sharper
  Allen-Cahn interface. Open: a spectral collocation arm on the smooth P-1D (the verified pass's fifth open check),
  which would add a classical competitor to BASE; a tuned PINN search in 3D, where dimension could still turn the
  comparison at larger sizes; and the final rescore's settling check for COST, `run --part base` on a pod limited to 4
  threads, whose wall time decides whether COST keeps its 2 (the judge's arithmetic gives about 100 min).

## Sources

1. Grossmann, T. G., Komorowska, U. J., Latz, J., Schönlieb, C.-B. (2024). Can physics-informed neural networks beat
   the finite element method? IMA Journal of Applied Mathematics 89(1), 143-174,
   [doi:10.1093/imamat/hxae011](https://doi.org/10.1093/imamat/hxae011), open access (CC BY 4.0),
   [PMC11197852](https://pmc.ncbi.nlm.nih.gov/articles/PMC11197852). Taken: the problems (Eq. 4.1 to 4.3, 5.1), the
   FEM and PINN settings (Sections 4.1.1, 4.1.2, 4.2.1, 4.2.2, 5.0.1, 5.0.2), the hardware and timing protocol
   (Sec. 3.1), the claims (Sec. 4.1.3, 4.2.3, 5.0.3, 7) and the digitised Figures 2a, 4a, 4b and 8a.
2. The same study, [arXiv:2302.04107](https://arxiv.org/abs/2302.04107) v1 (2023): compared with the journal version
   (same claims; the Allen-Cahn scheme called semi-implicit).
3. Grossmann, T. G. et al., [FEM-vs-PINNs repository](https://github.com/TamaraGrossmann/FEM-vs-PINNs), commit
   f295ec6 (2024-03-15), no licence file. Taken: the four evaluation files, the FEM and PINN scripts read for the
   timing loops, sampling, seeds, precision and optimiser settings.
4. Urbán, J. F., Stefanou, P., Pons, J. A. (2025). Unveiling the optimization process of physics informed neural
   networks: how accurate and competitive can PINNs be? Journal of Computational Physics 523, 113656,
   [doi:10.1016/j.jcp.2024.113656](https://doi.org/10.1016/j.jcp.2024.113656),
   [arXiv:2405.04230](https://arxiv.org/abs/2405.04230); code
   [jorgeurban/self_scaled_algorithms_pinns](https://github.com/jorgeurban/self_scaled_algorithms_pinns) (BSD-3).
   Taken: BFGS and self-scaled Broyden with the $O(d_\theta^2)$ inverse-Hessian update of `modified_optimize.py`, the
   $\sqrt{J}$ loss, network size, the Adam settings and schedule of `Examples/AC/AC_hparams.py`, resampling every 500
   iterations, the compact-network claim (abstract), the Allen-Cahn error of $2.2\times10^{-6}$ (Section 5).
5. McGreivy, N., Hakim, A. (2024). Weak baselines and reporting biases lead to overoptimism in machine learning for
   fluid-related partial differential equations. Nature Machine Intelligence 6, 1256-1269,
   [doi:10.1038/s42256-024-00897-5](https://doi.org/10.1038/s42256-024-00897-5),
   [arXiv:2407.07218](https://arxiv.org/abs/2407.07218). Taken: Rule 1 (equal accuracy or equal runtime) and Rule 2
   (an efficient numerical method); 79 % (60/76) of the reviewed articles compare with a weak baseline.
6. Raissi, M., Perdikaris, P., Karniadakis, G. E. (2019). Physics-informed neural networks. Journal of Computational
   Physics 378, 686-707, [doi:10.1016/j.jcp.2018.10.045](https://doi.org/10.1016/j.jcp.2018.10.045). The vanilla PINN.
7. Tancik, M. et al. (2020). Fourier features let networks learn high frequency functions in low dimensional domains.
   NeurIPS 2020, [arXiv:2006.10739](https://arxiv.org/abs/2006.10739). Random Fourier features.
8. Wang, S., Wang, H., Perdikaris, P. (2021). On the eigenvector bias of Fourier feature networks. Computer Methods in
   Applied Mechanics and Engineering 384, 113938,
   [doi:10.1016/j.cma.2021.113938](https://doi.org/10.1016/j.cma.2021.113938). Fourier features in PINNs.
9. Lagaris, I. E., Likas, A., Fotiadis, D. I. (1998). Artificial neural networks for solving ordinary and partial
   differential equations. IEEE Transactions on Neural Networks 9(5), 987-1000,
   [doi:10.1109/72.712178](https://doi.org/10.1109/72.712178). Outputs that satisfy boundary conditions exactly.
10. Sukumar, N., Srivastava, A. (2022). Exact imposition of boundary conditions with distance functions in
    physics-informed deep neural networks. Computer Methods in Applied Mechanics and Engineering 389, 114333,
    [doi:10.1016/j.cma.2021.114333](https://doi.org/10.1016/j.cma.2021.114333).
11. Dong, S., Ni, N. (2021). A method for representing periodic functions and enforcing exactly periodic boundary
    conditions with deep neural networks. Journal of Computational Physics 435, 110242,
    [doi:10.1016/j.jcp.2021.110242](https://doi.org/10.1016/j.jcp.2021.110242).
12. Braess, D. (2007). Finite Elements: Theory, Fast Solvers, and Applications in Solid Mechanics, 3rd edition,
    Cambridge University Press. Chapter II: Céa's lemma and $L^2$ error bounds by duality (cited by source 1).
13. Brenner, S. C., Scott, L. R. (2008). The Mathematical Theory of Finite Element Methods, 3rd edition, Springer.
    $L^2$ estimates by the duality argument.
14. Feng, X., Prohl, A. (2003). Numerical analysis of the Allen-Cahn equation and approximation for mean curvature
    flows. Numerische Mathematik 94, 33-65,
    [doi:10.1007/s00211-002-0413-1](https://doi.org/10.1007/s00211-002-0413-1). Error analysis of Allen-Cahn finite
    elements.
15. Thomée, V. (2006). Galerkin Finite Element Methods for Parabolic Problems, 2nd edition, Springer. Backward
    difference time stepping for semi-discrete parabolic problems.
16. Kassam, A.-K., Trefethen, L. N. (2005). Fourth-order time-stepping for stiff PDEs. SIAM Journal on Scientific
    Computing 26(4), 1214-1233, [doi:10.1137/S1064827502410633](https://doi.org/10.1137/S1064827502410633). ETDRK4 and
    its contour-integral coefficients.
17. Roache, P. J. (1994). Perspective: a method for uniform reporting of grid refinement studies. Journal of Fluids
    Engineering 116(3), 405-413, [doi:10.1115/1.2910291](https://doi.org/10.1115/1.2910291). Richardson-based error
    estimates.
18. Gustafsson, T., McBain, G. D. (2020). scikit-fem: a Python package for finite element assembly. Journal of Open
    Source Software 5(52), 2369, [doi:10.21105/joss.02369](https://doi.org/10.21105/joss.02369); version 12.0.2 on
    PyPI.
19. Bell, N., Olson, L. N., Schroder, J. (2022). PyAMG: algebraic multigrid solvers in Python. Journal of Open Source
    Software 7(72), 4142, [doi:10.21105/joss.04142](https://doi.org/10.21105/joss.04142); version 5.4.1 on PyPI.
20. Virtanen, P. et al. (2020). SciPy 1.0. Nature Methods 17, 261-272,
    [doi:10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2); `line_search` (strong Wolfe), the BFGS
    update as a test reference, sparse solvers, Latin hypercube sampling; version 1.18.1 on PyPI.
21. Paszke, A. et al. (2019). PyTorch: an imperative style, high-performance deep learning library. NeurIPS 2019,
    [arXiv:1912.01703](https://arxiv.org/abs/1912.01703); version 2.15.0 on PyPI.
22. Liu, D. C., Nocedal, J. (1989). On the limited memory BFGS method for large scale optimization. Mathematical
    Programming 45, 503-528, [doi:10.1007/BF01589116](https://doi.org/10.1007/BF01589116).
23. Kingma, D. P., Ba, J. (2015). Adam: a method for stochastic optimization. ICLR 2015,
    [arXiv:1412.6980](https://arxiv.org/abs/1412.6980).
24. Stein, M. (1987). Large sample properties of simulations using Latin hypercube sampling. Technometrics 29(2),
    143-151, [doi:10.1080/00401706.1987.10488205](https://doi.org/10.1080/00401706.1987.10488205). The source's
    sampling design.
25. Shin, Y., Darbon, J., Karniadakis, G. E. (2020). On the convergence of physics informed neural networks for linear
    second-order elliptic and parabolic type PDEs, [arXiv:2004.01806](https://arxiv.org/abs/2004.01806). Convergence
    theory for PINNs, cited for the contrast scorecard.

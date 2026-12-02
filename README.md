# Non-Linear Dynamics for a Network of QIF Neurons

Numerical and analytical study of the **exact firing-rate equations** of a large, all-to-all coupled network of heterogeneous **quadratic integrate-and-fire (QIF) neurons** (Montbrió, Pazó & Roxin, 2015 — [Ref. 1](#reference)). The network's macroscopic state is described by just two variables, the population **firing rate** $`r`$ and the **mean membrane potential** $`v`$, which makes the full machinery of dynamical systems (equilibria, saddle-node bifurcations, phase portraits, forced oscillations) directly applicable.

The project covers three situations, each in its own notebook:

| Notebook | System | Drive |
|---|---|---|
| [`QIF_2D_ConstantCurrent.ipynb`](QIF_2D_ConstantCurrent.ipynb) | 2D $`(r, v)`$ | constant current $`I`$ |
| [`QIF_3D_DynamicCurrent.ipynb`](QIF_3D_DynamicCurrent.ipynb) | 3D $`(r, v, I)`$ | rectangular pulse or switched-on sinusoid |
| [`QIF_4D_PeriodicCurrent.ipynb`](QIF_4D_PeriodicCurrent.ipynb) | 4D $`(r, v, I, \varphi)`$ | periodic current $`I_0 \sin(\omega t)`$ as an autonomous system |

## Contents

- [The model](#the-model)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Notebooks](#notebooks)
- [Module reference](#module-reference)
- [Numerical notes and limitations](#numerical-notes-and-limitations)
- [Reference](#reference)
- [Author](#author)

## The model

For a network of QIF neurons whose excitabilities $`\eta`$ follow a Lorentzian distribution, the exact macroscopic dynamics (Eq. 12 of Ref. 1) with membrane time constant $`\tau = 1`$ is

```math
\begin{aligned}
\dot{r} &= \frac{\Delta}{\pi} + 2\,r\,v \\
\dot{v} &= v^{2} + \overline{\eta} + J\,r - \pi^{2} r^{2} + I(t)
\end{aligned}
```

| Symbol | Meaning |
|---|---|
| $`r`$ | population firing rate |
| $`v`$ | mean membrane potential |
| $`\Delta`$ | half-width of the Lorentzian distribution of excitabilities (network heterogeneity) |
| $`\overline{\eta}`$ | centre of that distribution (mean external drive) |
| $`J`$ | mean synaptic coupling ($`J > 0`$ excitatory, $`J < 0`$ inhibitory) |
| $`I(t)`$ | external current |

### Normalization

Rescaling $`r' = r/\sqrt{\Delta}`$, $`v' = v/\sqrt{\Delta}`$, $`t' = \sqrt{\Delta}\,t`$ and

```math
\eta' = \frac{\overline{\eta}}{\Delta}, \qquad J' = \frac{J}{\sqrt{\Delta}}, \qquad I' = \frac{I}{\Delta}
```

removes $`\Delta`$ from the problem, so the dynamics depends only on $`(\eta', J', I')`$. In all notebooks $`\Delta = 1`$ and primed and unprimed quantities coincide.

### Equilibria, saddle-nodes and stability (constant current)

Setting the derivatives to zero gives $`v'^{*} = -1/(2\pi r'^{*})`$ and

```math
H(r'^{*}) \equiv \pi^{2} r'^{*2} - \frac{1}{(2\pi r'^{*})^{2}} - J'\,r'^{*} = \eta' + I'
```

The Jacobian at an equilibrium is

```math
\mathbf{J} = \begin{pmatrix} 2v' & 2r' \\ J' - 2\pi^{2} r' & 2v' \end{pmatrix}, \qquad
\lambda_{\pm} = 2v' \pm \sqrt{2r'\,(J' - 2\pi^{2} r')}
```

- **Saddle-node bifurcations** occur where $`H'(r') = 0`$, i.e. $`J' = 2\pi^{2} r' + 1/(2\pi^{2} r'^{3})`$. This has two roots $`r'_{-} < r'_{+}`$ only for $`J' > J'_c = 4\sqrt{2}\,\pi/3^{3/4} \approx 7.80`$; the **cusp** is at $`(\eta'_c, J'_c) = (-\sqrt{3},\ 7.80)`$ for $`I' = 0`$. Between the two saddle-node curves the system is **bistable** (three equilibria).
- Since $`\mathrm{tr}\mathbf{J} = 4v'^{*} < 0`$ everywhere, there is **no Hopf bifurcation** in the 2D system; equilibria lose stability only through saddle-nodes. Equilibria are stable **foci** (complex eigenvalues, damped oscillations) when $`J' < 2\pi^{2} r'`$; otherwise the eigenvalues are real (node or saddle).

For $`(\Delta, \overline{\eta}, J, I) = (1, -5, 15, 0)`$ the system is bistable:

| $`r^{*}`$ | $`v^{*}`$ | eigenvalues | type |
|---|---|---|---|
| ≈ 0.082 | ≈ −1.95 | −2.43, −5.38 | stable node (low activity) |
| ≈ 0.473 | ≈ −0.34 | +1.64, −2.99 | saddle |
| ≈ 1.030 | ≈ −0.15 | −0.31 ± 3.32 i | stable focus (high activity) |

### Dynamical currents

For time-dependent drive, $`I`$ is promoted to a state variable with a prescribed derivative (3D), or, for a sinusoidal drive $`I(t) = I_0 \sin\varphi`$, together with its phase $`\varphi = \omega t`$ (4D autonomous system):

```math
\begin{aligned}
\dot{r} &= \frac{\Delta}{\pi} + 2\,r\,v \\
\dot{v} &= v^{2} + \overline{\eta} + J\,r - \pi^{2} r^{2} + I \\
\dot{I} &= I_{0}\,\omega\cos\varphi \\
\dot{\varphi} &= \omega
\end{aligned}
```

The 3D notebook uses a rectangular pulse $`I(t) = I_0[\Theta(t - t_0) - \Theta(t - t_f)]`$ (with $`\dot{I} = I_0[\delta(t-t_0) - \delta(t-t_f)]`$) and a switched-on sinusoid $`I(t) = I_0 \sin[\omega(t - t_0)]\,\Theta(t - t_0)`$. The 4D code works with the normalized variables ($`r'`$, $`v'`$, $`I'`$) and the original time.

## Repository structure

```
.
├── modules/
│   ├── simulator.py     # RK4 / Euler integrators, simulation loop, plotting
│   ├── stability.py     # equilibria, bifurcations, Jacobian, eigenvectors, phase diagram
│   └── velocities.py    # vector fields (2D, 3D, 4D) and parameter constructors
├── figs/
│   ├── 2D/              # figures saved by the 2D notebook (and the 4D phase portrait)
│   ├── 3D/
│   └── 4D/
├── QIF_2D_ConstantCurrent.ipynb
├── QIF_3D_DynamicCurrent.ipynb
├── QIF_4D_PeriodicCurrent.ipynb
└── README.md
```

The notebooks live at the repository root and import the code as `modules.<name>`.

## Installation

```bash
git clone <repository-url>
cd <repository-folder>
python -m venv .venv && source .venv/bin/activate     # optional
pip install numpy "matplotlib>=3.6" jupyter
mkdir -p figs/2D figs/3D figs/4D                      # needed only for save=True
jupyter lab
```

Requirements: Python 3.8+, NumPy, Matplotlib ≥ 3.6 (the plots use `subplot_mosaic` with `width_ratios`), and Jupyter to run the notebooks. The notebooks were developed with Python 3.12.

## Quick start

**Simulate the 2D model** (a stable focus: the trajectory spirals into the equilibrium):

```python
import modules.simulator as sim
import modules.velocities as vec

params = vec.get_Param_2D(1.0, -2.0, 15.0, 0.0)   # Δ, η̄, J, I
x0     = sim.get_InitCond([0.0, -2.0])            # r(0), v(0)

dt   = 0.001
data = sim.rodar_simulação(sim.integrador_RK4, vec.vetor_montbrio,
                           x0, dt, int(30/dt), params)

sim.plot_TimeSeries_2D(data, Y1axis="Rate", Y2axis="Potential")
```

**Find equilibria and check stability:**

```python
import modules.stability as sta

p = sta.get_NormParam_2D(vec.get_Param_2D(1.0, -5.0, 15.0, 0.0))   # [J', η', I']
points, eigenvectors = sta.vetor_pf_sela_no(sta.func_r_pf, p)
# points -> [[r*, v*], ...] ordered by increasing r*  (node, saddle, focus)
```

**Bifurcation diagram and phase diagram:**

```python
data_eta = sta.bif_eta_linha(sta.func_r_pf, p, precis=0.01)
sta.plot_bifurcation(data_eta, "eta")

data_pd = sta.eta_por_jota(p, precis=0.001)
sta.plot_PhaseDiagram(data_pd)
```

**Backward and forward trajectories around the saddle** (separatrix of the bistable regime):

```python
_, conds = sta.criar_conds_iniciais(sta.func_r_pf, p, delta=0.05)   # 8 points around the saddle
params   = vec.get_Param_2D(1.0, -5.0, 15.0, 0.0)
future = [sim.rodar_simulação(sim.integrador_RK4, vec.vetor_montbrio, c,  0.001, 10000, params) for c in conds]
past   = [sim.rodar_simulação(sim.integrador_RK4, vec.vetor_montbrio, c, -0.001,  5000, params) for c in conds]
sim.plot_PhaseSpace_2D(future, past, Y1axis="Rate", Y2axis="Potential")
```

## Notebooks

Figures are written to `figs/` when the notebooks are run with `save=True`. Plot time axes are in **time steps**, $`t = k\,dt`$.

### 2D — constant current

Analysis of the firing-rate equations for constant $`I`$:

1. **Saddle-node bifurcations** of the equilibrium rate and potential as $`\overline{\eta}/\Delta`$ and as $`J/\sqrt{\Delta}`$ are varied.
2. **Phase diagram** in the $`(\overline{\eta}/\Delta,\ J/\sqrt{\Delta})`$ plane: the two saddle-node curves, the bistable region between them and the cusp.
3. **Time series** for parameters chosen from the phase diagram ($`\Delta = 1`$, $`\overline{\eta} = -2`$, $`J = 15`$): a stable focus, so the trajectory spirals in.
4. **Bistable phase portrait** ($`\overline{\eta} = -5`$, $`J = 15`$), with two ways of choosing initial conditions, each integrated forward and backward in time:
   - *grid method*: a $`4 \times 4`$ grid in $`(r, v)`$, geometric in $`r`$;
   - *saddle-node method*: eight points around the saddle along its eigendirections, which trace the separatrix between the two basins of attraction.

| Saddle-node in $`\overline{\eta}`$ | Phase diagram |
|---|---|
| ![Saddle-node bifurcation](figs/2D/SaddleNode_eta.png) | ![Phase diagram](figs/2D/PhaseDiagram_ConstCurrent.png) |

| Time series (stable focus) | Bistable phase portrait (grid) |
|---|---|
| ![Time series](figs/2D/TimeSeries2D_Rate_Potential.png) | ![Phase portrait](figs/2D/PhasePortrait_16InitConds.png) |

### 3D — dynamical current

State $`(r, v, I)`$ in the bistable regime ($`\Delta = 1`$, $`\overline{\eta} = -5`$, $`J = 15`$), starting from the low-activity equilibrium, $`dt = 0.01`$:

- **Rectangular pulse** of height $`I_0 = 3`$ between $`t_0 = 10`$ and $`t_f = 40`$ — it switches the network to the high-activity state.
- **Sinusoid** $`I_0 \sin[\omega(t - t_0)]\,\Theta(t - t_0)`$ with $`I_0 = 3`$, $`\omega = \pi/20`$, $`t_0 = 10`$.

![3D pulse](figs/3D/TimeSeries3D_Rate_Potential_Theta%20Current.png)

### 4D — periodic current

The sinusoidal drive is made autonomous by adding the variables $`I`$ and $`\varphi = \omega t`$. The notebook integrates the 4D system ($`\overline{\eta} = -2.5`$, $`J = 10.5`$, $`I_0 = 3`$, $`\omega = \pi/5`$) and shows the projection of the flow onto the $`(r, v)`$ plane ("2D sheet" of the phase portrait, $`\omega = \pi`$), discarding a transient. A "Phase Diagram" section is reserved for future work.

![4D time series](figs/4D/TimeSeries4D_Rate_Potential_External%20Current_Input%20Phase.png)

> The figures above are produced by the notebooks; run them once to generate `figs/` if the images are not present in your checkout.

## Module reference

All functions have docstrings (`help(function)`). Names are partly in Portuguese (`_linha` = prime, `autovalores` = eigenvalues, `raiz` = root, `rodar_simulação` = run simulation).

### `modules/velocities.py` — vector fields and parameters

| Function | Description |
|---|---|
| `vetor_montbrio(x, param, t)` | 2D right-hand side, state $`(r, v)`$, `param = [Δ, η̄, J, I]` |
| `vetor_montbrio_Idin(x, param, t)` | 3D right-hand side, state $`(r, v, I)`$, `param = [Δ, η̄, J, kind]`, `kind` = `"seno"` or `"theta"` |
| `vetor_montbrio_4D_linha(x_linha, param, t)` | 4D autonomous system in normalized variables, state $`(r', v', I', \varphi)`$, `param = [Δ, η̄, J, I0, ω]` |
| `I_seno(t, t0, tf)` | $`dI/dt`$ of $`I_0 \sin[\omega(t - t_0)]\Theta(t - t_0)`$, with $`I_0 = 3`$, $`\omega = \pi/20`$ |
| `I_theta(t, t0, tf)` | $`dI/dt`$ of a rectangular pulse, deltas as one-step spikes $`\pm I_0/dt = \pm 3\times10^{2}`$ |
| `get_Param_2D`, `get_ParamIdyn`, `get_Param_4D` | build the `param` containers above |

### `modules/stability.py` — equilibria and bifurcations

| Function | Description |
|---|---|
| `get_NormParam_2D(param)` | $`[\Delta, \overline{\eta}, J, I] \to [J', \eta', I']`$ |
| `func_r_pf(r', param')` | equilibrium condition $`F(r') = 0`$ for the normalized rate |
| `achar_raiz(func, interval, step, param)` | roots by sign-change scanning (accuracy ≤ step/2) |
| `bif_eta_linha`, `bif_J_linha` | equilibrium branches versus $`\eta'`$ or $`J'`$ |
| `eta_por_jota(param')` | saddle-node curves $`\eta'_{SN}(J')`$ of the phase diagram |
| `vetor_pf_sela_no`, `jacobian`, `autovalores`, `autovetores` | equilibria, Jacobian, and its real eigenvalues/eigenvectors |
| `criar_conds_iniciais(func, param', pf, delta)` | eight initial conditions around the saddle (or the low-rate equilibrium) along its eigendirections |
| `plot_bifurcation`, `plot_PhaseDiagram` | plotting |

### `modules/simulator.py` — integration and plotting

| Function | Description |
|---|---|
| `integrador_RK4(t, dt, r, func, param)` | one 4th-order Runge-Kutta step |
| `integrador_euler(t, dt, r, func, param)` | one forward-Euler step (for two-argument autonomous fields `func(r, param)`) |
| `rodar_simulação(integrador, func, r0, dt, T, param)` | integrate for `T` samples; `dt < 0` integrates backward; returns an array `(T, N)` |
| `get_InitCond(x)` | list → state vector |
| `get_InitGrid_2D(grid, points)` | grid of initial conditions in $`(r, v)`$, geometric in $`r`$, linear in $`v`$ |
| `plot_TimeSeries_2D`, `plot_PhaseSpace_2D`, `plot_TimeSeries_3D` | plotting |

## Numerical notes and limitations

- **Integrator.** Fixed-step RK4. Row `k` of the output of `rodar_simulação` is the state at $`t = k\,dt`$; the total time is `(T-1)*dt`. The same time is passed to all four RK4 stages, so explicitly time-dependent terms ($`\dot{I}`$ in the 3D model) are integrated as forward Euler in time.
- **Backward integration** (`dt < 0`) is used to draw the past of each trajectory; backward branches near a saddle follow its stable manifold.
- **Root finding** is a sign-change scan with step `precis`; roots are accurate to `precis/2` and tangent (double) roots are missed. Equilibria are searched for $`r' \in [0.001,\, 1.8]`$ (bifurcation routines) or $`[0.001,\, 2.8]`$ (`vetor_pf_sela_no`).
- **Saddle-node method** (`pf="SelaNo"`) takes the *middle* equilibrium, so it requires parameters inside the bistable region (three equilibria).
- **Hard-coded currents.** `I_seno` uses $`I_0 = 3`$ and $`\omega = \pi/20`$; `I_theta` uses $`I_0 = 3`$ and spikes of height $`3\times10^{2}`$, valid only for $`dt = 0.01`$ and for $`t_0`$, $`t_f`$ that coincide exactly with a sample time $`k\,dt`$ (true for $`t_0 = 10`$, $`t_f = 40`$). Change these constants to explore other drives.
- **Output folders.** The `save=True` options write to `figs/2D`, `figs/3D` and `figs/4D`, which must exist.

## Reference

1. E. Montbrió, D. Pazó, A. Roxin, *Macroscopic description for networks of spiking neurons*, Phys. Rev. X **5**, 021028 (2015). [doi:10.1103/PhysRevX.5.021028](https://doi.org/10.1103/PhysRevX.5.021028) · [arXiv:1506.06581](https://arxiv.org/abs/1506.06581)

## Author

Denis Domeniconi Caprioti

License: not yet specified — add a `LICENSE` file before publishing.

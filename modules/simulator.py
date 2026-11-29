"""
Numerical integration and plotting utilities for the QIF firing-rate models.

Contents
--------
Integrators : integrador_RK4, integrador_euler, rodar_simulação
Helpers     : get_InitCond, get_InitGrid_2D
Plots       : plot_TimeSeries_2D, plot_PhaseSpace_2D, plot_TimeSeries_3D

Every vector field used with these routines (see ``velocities.py``) has the
signature ``func(x, param, t) -> dx/dt``, where ``x`` is the state vector,
``param`` the model parameters and ``t`` the time.
"""
import numpy as np
import matplotlib.pyplot as plt

def integrador_RK4(t, dt, r, func, param):
  """
  Advance the state by one step with the classical 4th-order Runge-Kutta scheme.

  For the ODE system  dr/dt = f(r, param, t)  the update is

      k1 = f(r,             param, t)
      k2 = f(r + dt/2 * k1, param, t)
      k3 = f(r + dt/2 * k2, param, t)
      k4 = f(r + dt   * k3, param, t)
      r(t + dt) = r + dt/6 * (k1 + 2*k2 + 2*k3 + k4)

  Parameters
  ----------
  t : float
      Time passed to the vector field.
  dt : float
      Time step. A negative value integrates backward in time.
  r : numpy.ndarray, shape (N,)
      Current state vector.
  func : callable
      Vector field with signature ``func(r, param, t) -> numpy.ndarray`` of
      shape (N,), e.g. ``velocities.vetor_montbrio``.
  param : array-like
      Model parameters forwarded unchanged to ``func``.

  Returns
  -------
  numpy.ndarray, shape (N,)
      State after one step, r(t + dt).

  Notes
  -----
  The *same* time ``t`` is passed to all four stages (not t + dt/2 or t + dt).
  For autonomous systems this is irrelevant. For the explicitly time-dependent
  terms of ``velocities.vetor_montbrio_Idin`` (the dI/dt components) it means
  that I advances as I + dt * (dI/dt)(t), i.e. forward Euler in time.
  """

  k1 = func(r, param,t)
  k2 = func(r + dt/2 * k1, param,t)
  k3 = func(r + dt/2 * k2, param,t)
  k4 = func(r + dt * k3, param,t)

  return r + dt/6 * (k1 + 2*k2 + 2*k3 + k4)

def integrador_euler(t, dt, r, func, param):
  """
  Advance the state by one step with the explicit (forward) Euler scheme.

      r(t + dt) = r + dt * f(r, param)

  Parameters
  ----------
  t : float
      Unused. Kept only so that the signature matches ``integrador_RK4``.
  dt : float
      Time step. A negative value integrates backward in time.
  r : numpy.ndarray, shape (N,)
      Current state vector.
  func : callable
      Autonomous vector field called as ``func(r, param)``.
  param : array-like
      Model parameters forwarded to ``func``.

  Returns
  -------
  numpy.ndarray, shape (N,)
      State after one step.

  Warnings
  --------
  ``func`` is called with two arguments, but every vector field in
  ``velocities.py`` expects three ``(x, param, t)``. Using this integrator with
  them raises ``TypeError``. It is not used by the notebooks.
  """

  x = r + dt * func( r, param)

  return x

def rodar_simulação(integrador, func, r0, dt, T, param):
  """
  Integrate an ODE system for a fixed number of steps and store the trajectory.

  Row ``k`` of the output is the state at time ``k * dt``:

      r_dados[0] = r0
      r_dados[k] = integrador(k*dt, dt, r_dados[k-1], func, param),  k = 1..T-1

  so the total time covered is ``(T - 1) * dt``. The time handed to the
  integrator at iteration ``k`` is the time of the sample being produced
  (end of the step), not of the sample it starts from.

  Parameters
  ----------
  integrador : callable
      One-step integrator ``integrador(t, dt, r, func, param) -> ndarray``,
      e.g. ``integrador_RK4``.
  func : callable
      Vector field ``func(r, param, t) -> dr/dt``, e.g.
      ``velocities.vetor_montbrio``.
  r0 : numpy.ndarray, shape (N,)
      Initial state (see ``get_InitCond``). It is copied, not modified.
  dt : float
      Time step. Use ``dt < 0`` to integrate backward in time; the notebooks
      use this to draw the "past" of each trajectory in the phase portraits.
  T : int
      Number of samples stored, including the initial one (duration / |dt|).
  param : array-like
      Model parameters forwarded to ``func``.

  Returns
  -------
  numpy.ndarray, shape (T, N)
      Trajectory; each row is the state vector at one time step.
  """

  r = r0.copy()

  r_dados = np.zeros((T, len(r0)))
  r_dados[0,:] = r0

  for t in range(1, T):
    r = integrador(t*dt, dt, r, func, param)
    r_dados[t,:] = r

  return r_dados

def get_InitCond(x):
  """
  Convert a sequence of initial values into a NumPy state vector.

  Parameters
  ----------
  x : sequence of float
      Initial state, e.g. ``[r0, v0]`` (2D), ``[r0, v0, I0]`` (3D) or
      ``[r0, v0, I0, phi0]`` (4D).

  Returns
  -------
  numpy.ndarray, shape (N,)
      The initial condition, ready for ``rodar_simulação``.
  """

  return np.array(x)

def plot_TimeSeries_2D(data2D,Y1axis = "r",Y2axis = "v", save=False):
    """
    Plot a 2D trajectory: both components versus time and the phase curve.

    Three panels (``plt.subplot_mosaic``): "A" first component versus time
    step (red), "B" second component versus time step (green) and "C" the
    phase-space curve of the second component versus the first (blue).
    The horizontal axis of A and B is the sample index; time is index * dt.

    Parameters
    ----------
    data2D : numpy.ndarray, shape (T, 2)
        Trajectory from ``rodar_simulação``; columns are (r, v).
    Y1axis, Y2axis : str, optional
        Labels of the first and second components (default "r" and "v").
    save : bool, optional
        If True, save the figure at ``figs/2D/TimeSeries2D_{Y1axis}_{Y2axis}``
        (PNG, 300 dpi). The ``figs/2D`` directory must already exist.

    Returns
    -------
    None
        The figure is shown with ``plt.show()``.
    """

    layout = [["A","C"],
              ["B","C"]]

    fig,ax = plt.subplot_mosaic(layout, figsize=(16,6))

    ax["A"].plot(data2D[:,0], label=f'{Y1axis} as function of time', color = "red")
    ax["B"].plot(data2D[:,1], label=f'{Y2axis} as function of time', color = "green")
    ax["C"].plot(data2D[:,0], data2D[:,1], label=f'{Y2axis} por {Y1axis}', color = "blue")

    #ax["A"].set_xlabel('Time Step',fontsize = 20)
    ax["B"].set_xlabel('Time Step',fontsize = 20)
    ax["C"].set_xlabel(f'{Y1axis}',fontsize = 20)

    ax["A"].set_ylabel(f'{Y1axis}',fontsize = 20)
    ax["B"].set_ylabel(f'{Y2axis}',fontsize = 20)
    ax["C"].set_ylabel(f'{Y2axis}',fontsize = 20)

    ax["A"].set_title("State Vector's Components's Time Series", fontsize = 22)
    ax["C"].set_title("Phase Space Curve", fontsize = 22)

    plt.tight_layout()

    if save:
        plt.savefig(f"figs/2D/TimeSeries2D_{Y1axis}_{Y2axis}",dpi = 300)

    plt.show()

    return None

def get_InitGrid_2D(grid,points=7):
  """
  Build a grid of initial conditions in the (r, v) plane.

  The firing rate r is sampled on a geometric (log-spaced) progression, which
  concentrates points near small rates, and the mean membrane potential v on
  a linear one:

      r_n = geomspace(r_min, r_max, points),   v_m = linspace(v_min, v_max, points)

  Parameters
  ----------
  grid : sequence of 4 floats
      ``[r_min, r_max, v_min, v_max]``. Both ``r_min`` and ``r_max`` must be
      positive (geometric spacing).
  points : int, optional
      Number of samples along each axis (default 7).

  Returns
  -------
  numpy.ndarray, shape (points**2, 2)
      Rows are ``[r_n, v_m]``; r is the slow index, v the fast one.
  """

  x = np.geomspace(grid[0],grid[1],points)
  y = np.linspace(grid[2],grid[3],points)

  conds = []
  for n in range(points):
    for m in range(points):
      conds.append([x[n],y[m]])

  return np.array(conds)

def plot_PhaseSpace_2D(FutureData,PastData,Y1axis = "r",Y2axis = "v",freelim = True, xint = [-0.08,2.2], yint = [-2.2,2.6],save = False):
    """
    Plot a phase portrait built from many trajectories, past and future.

    Each initial condition is integrated forward (``dt > 0``, "future") and
    backward (``dt < 0``, "past"). Panels: "A" first component versus time
    step, "B" second component versus time step (past on the negative time
    axis, lighter colours) and "C" the phase portrait (past light blue,
    future blue). Following the flow backward from points near a saddle
    traces its stable manifold, i.e. the separatrix between basins.

    Parameters
    ----------
    FutureData : list of numpy.ndarray
        One array of shape (steps, 2) per initial condition, integrated forward.
    PastData : list of numpy.ndarray
        Same initial conditions, integrated backward, in the same order.
    Y1axis, Y2axis : str, optional
        Labels of the first and second components.
    freelim : bool, optional
        If False, limit panel C to ``xint`` x ``yint``. Default True
        (automatic limits).
    xint, yint : list of 2 floats, optional
        Axis limits of panel C, used only when ``freelim`` is False.
    save : bool, optional
        If True, save to ``figs/2D/PhasePortrait_{N}InitConds`` (PNG, 300 dpi),
        with N the number of initial conditions. ``figs/2D`` must exist.

    Returns
    -------
    None
        The figure is shown with ``plt.show()``.
    """

    layout = [["A","C"],
              ["B","C"]]

    fig,ax = plt.subplot_mosaic(layout, figsize=(16,6))

    for i in range(len(FutureData)):
      tempo_passado = np.linspace(0,len(PastData[0]),PastData[i].shape[0])
      tempo_futuro = np.linspace(0,len(FutureData[0]),FutureData[i].shape[0])

      ax["A"].plot(-tempo_passado,PastData[i][:,0], label=Y1axis,color='pink')
      ax["A"].plot(tempo_futuro,FutureData[i][:,0], label=Y1axis,color='red')

      ax["B"].plot(-tempo_passado,PastData[i][:,1], label=Y2axis,color='lightgreen')
      ax["B"].plot(tempo_futuro,FutureData[i][:,1], label=Y2axis,color='green')

      ax["C"].plot(PastData[i][:,0], PastData[i][:,1], label=f'{Y2axis} por {Y1axis} passado',color='lightblue')
      ax["C"].plot(FutureData[i][:,0], FutureData[i][:,1], label=f'{Y2axis} por {Y1axis} futuro',color='blue')

    #ax["A"].set_xlabel('')
    ax["B"].set_xlabel('Time Step', fontsize = 20)
    ax["C"].set_xlabel(Y1axis, fontsize = 20)

    ax["A"].set_ylabel(Y1axis,fontsize = 20)
    ax["B"].set_ylabel(Y2axis,fontsize = 20)
    ax["C"].set_ylabel(Y2axis,fontsize = 20)
    #plt.legend()

    if not freelim:
      ax["C"].set_xlim(*xint)  
      ax["C"].set_ylim(*yint)

    ax["A"].set_title("Time Series from All Initial Conditions", fontsize = 22)
    ax["C"].set_title("Phase Portrait from Past to Future", fontsize = 22)


    plt.tight_layout()

    if save:
       plt.savefig(f"figs/2D/PhasePortrait_{len(FutureData)}InitConds", dpi = 300)

    plt.show()

    return None

def plot_TimeSeries_3D(data3D,Y1axis = "r",Y2axis = "v",Y3axis = "I"):
    """
    Plot the three components of a 3D trajectory as stacked time series.

    Parameters
    ----------
    data3D : numpy.ndarray, shape (T, 3)
        Trajectory from ``rodar_simulação`` with the 3D system of
        ``velocities.vetor_montbrio_Idin``; columns are (r, v, I).
    Y1axis, Y2axis, Y3axis : str, optional
        Labels of the three components (default "r", "v" and "I"). They also
        name the legend entries, which are drawn in the upper left corner.

    Returns
    -------
    None
        The figure is shown with ``plt.show()``. This module version has no
        ``save`` option (the notebook defines its own ``plot_TimeSeries3D``
        with one). The horizontal axis is the sample index; time = index * dt.
    """

    fig,ax = plt.subplots(3, 1, figsize=(18,9))

    ax[0].plot(data3D[:,0], label=f'{Y1axis}(t)',color = "red")
    ax[1].plot(data3D[:,1], label=f'{Y2axis}(t)',color = "green")
    ax[2].plot(data3D[:,2], label=f'{Y3axis}(t)',color = "blue")

    ax[0].set_xlabel('t')
    ax[1].set_xlabel('t')
    ax[2].set_xlabel('t')

    ax[0].set_ylabel(Y1axis)
    ax[1].set_ylabel(Y2axis)
    ax[2].set_ylabel(Y3axis)

    for i in range(3):
        ax[i].legend(fontsize=20,loc = "upper left")

    plt.tight_layout()
    plt.show()

    return None

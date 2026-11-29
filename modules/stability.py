"""
Equilibria, bifurcations and linear stability of the 2D QIF firing-rate model.

Normalization
-------------
With the rescaling  r' = r/√Δ,  v' = v/√Δ,  t' = √Δ t  and

    η' = η̄/Δ,   J' = J/√Δ,   I' = I/Δ

the model of ``velocities.vetor_montbrio`` becomes parameter-free in Δ:

    dr'/dt' = 1/π + 2 r' v'
    dv'/dt' = v'² + η' + I' + J' r' − π² r'²

Equilibria
----------
dr'/dt' = 0 gives  v' = −1/(2π r').  Inserting this into dv'/dt' = 0:

    π² r'² − (2π r')⁻² − J' r' = η' + I'

``func_r_pf`` is this condition, divided by J', written as F(r') = 0.

Saddle-node bifurcations
------------------------
Let H(r') = π² r'² − (2π r')⁻² − J' r'. Equilibria are the solutions of
H(r') = η' + I'. A saddle-node bifurcation occurs where H'(r') = 0:

    J' = 2π² r' + 1 / (2π² r'³)

which has two roots r'_- < r'_+ if J' exceeds the cusp value
J'_c = 4√2 π / 3^(3/4) ≈ 7.80 (at η' + I' = −√3), and none below it.
Between the two branches η'_SN = H(r'_±) − I' the system has three
equilibria (bistability).

Linear stability
----------------
The Jacobian at (r', v') is  [[2v', 2r'], [J' − 2π² r', 2v']]  with
eigenvalues  λ = 2v' ± √(2 r' (J' − 2π² r')).  Since tr = 4v' < 0 at every
equilibrium, a Hopf bifurcation is impossible; stability is lost only at
det = 0 (saddle-node). Eigenvalues are complex (stable focus) when
J' < 2π² r'.

Conventions
-----------
Quantities with a ``_linha`` suffix (Portuguese for "prime") are normalized;
``param_linha = [J', η', I']`` throughout this module. Functions that take a
``delta`` argument use it either as the Δ of the model (``jacobian``) or as a
step / displacement size (all others); each docstring says which.
"""
import numpy as np
import matplotlib.pyplot as plt

def get_NormParam_2D(parametros_2D):
  """
  Normalize the parameters of the 2D model by powers of Δ.

      [Δ, η̄, J, I]  ->  [J/√Δ, η̄/Δ, I/Δ] = [J', η', I']

  Parameters
  ----------
  parametros_2D : array-like, shape (4,)
      ``[Δ, η̄, J, I]`` as built by ``velocities.get_Param_2D``.

  Returns
  -------
  numpy.ndarray, shape (3,)
      ``[J', η', I']``, the ``param_linha`` used by the rest of this module.
      Δ is absent because it equals 1 after normalization.
  """

  param_linha = np.zeros(len(parametros_2D)-1)

  param_linha[0] = parametros_2D[2] / ( parametros_2D[0] ) ** 0.5
  param_linha[1] = parametros_2D[1] / ( parametros_2D[0] ) ** 1.0
  param_linha[2] = parametros_2D[3] / ( parametros_2D[0] ) ** 1.0

  return param_linha

def func_r_pf(r_linha,param_linha):
  '''
  Equilibrium condition for the normalized firing rate, F(r') = 0.

      F(r') = (1/J') [ π² r'² − (2π r')⁻² − η' − I' ] − r'

  Its zeros are the equilibrium rates r'* of the 2D model; the matching
  membrane potential is v'* = −1/(2π r'*). Derived by setting dr'/dt' = 0
  and dv'/dt' = 0 (see module docstring). F is singular at r' = 0 and
  requires J' != 0.

  Parameters
  ----------
  r_linha : float or numpy.ndarray
      Normalized rate r' = r/√Δ (> 0).
  param_linha : array-like, shape (3,)
      ``[J', η', I']`` = ``[J/√Δ, η̄/Δ, I/Δ]`` (see ``get_NormParam_2D``).

  Returns
  -------
  float or numpy.ndarray
      F(r'), same shape as ``r_linha``.
  '''

  return ( 1/param_linha[0] ) * ( (np.pi * r_linha)**2 - ( 2 * np.pi * r_linha )**(-2) - param_linha[1] - param_linha[2] ) - r_linha

def achar_raiz(func,intervalo_chute,delta,param):
  """
  Locate the zeros of a scalar function by scanning for sign changes.

  The interval is swept in steps of ``delta``; whenever
  ``func(x) * func(x + delta) < 0`` the midpoint x + delta/2 is stored as a
  root. The error of each root is therefore at most ``delta/2``.

  Parameters
  ----------
  func : callable
      ``func(x, param) -> float``, e.g. ``func_r_pf``.
  intervalo_chute : sequence of 2 floats
      Search interval ``[x_min, x_max]``. The last test point x + delta may
      lie slightly beyond ``x_max``.
  delta : float
      Scan step (here ``delta`` is a step size, not the model's Δ).
  param : array-like
      Parameters forwarded to ``func``.

  Returns
  -------
  numpy.ndarray
      Approximate roots in increasing order (empty array if none).

  Notes
  -----
  Zeros without a sign change (tangencies) are missed, and a pole where the
  function changes sign would be reported as a spurious root.
  """
  x      = intervalo_chute[0]
  raizes = []

  while x < intervalo_chute[1]:

    if func(x,param)*func(x+delta,param) < 0:
      raiz = (x + x+delta)/2
      raizes.append(raiz)
      x += delta

    else:
      x += delta

  return np.array(raizes)

def bif_eta_linha(func,param,precis=0.001,res=4000,int_chute=[0.001,1.8]):
  """
  Bifurcation diagram of the equilibria as the mean drive η' is varied.

  η' is swept over ``res`` equally spaced values in
  ``[η'_0 − |η'_0|, η'_0 + 9|η'_0|]`` (``η'_0 = param[1]``; e.g. −5 gives
  [−10, 40]). For each value the roots r'* of ``func`` are found in
  ``int_chute`` and the membrane potential is v'* = −1/(2π r'*).

  Parameters
  ----------
  func : callable
      Equilibrium condition ``func(r', param_linha)``, normally ``func_r_pf``.
  param : array-like, shape (3,)
      ``[J', η'_0, I']``; ``η'_0`` sets the sweep range and must be non-zero.
  precis : float, optional
      Scan step passed to ``achar_raiz`` (root accuracy ``precis/2``).
  res : int, optional
      Number of η' values (default 4000).
  int_chute : list of 2 floats, optional
      Interval searched for equilibrium rates (default [0.001, 1.8]).

  Returns
  -------
  numpy.ndarray, shape (n, 3)
      Rows ``[η', r'*, v'*]``, one per equilibrium found. Several rows can
      share the same η' in the bistable region. If no root is found at all,
      the final column assignment raises ``IndexError``.
  """
  etas = np.linspace(param[1]-abs(param[1]),param[1]+9*abs(param[1]),res)
  dados = []

  for eta in etas:
    parametros = np.array([param[0],eta,param[2]])
    raizes = achar_raiz(func,int_chute, precis, parametros)

    for raiz in raizes:
      dados.append([eta,raiz,0])

  dados = np.array(dados)

  dados[:,2] = - ( 2 * np.pi * dados[:,1] )**(-1)

  return dados

def plot_bifurcation(BifData,BifType,save=False):
    """
    Plot a bifurcation diagram: equilibrium rate and potential versus a parameter.

    Left panel: r' versus the control parameter; right panel: v' versus the
    same parameter (green / red markers joined by light lines).

    Parameters
    ----------
    BifData : numpy.ndarray, shape (n, 3)
        Rows ``[parameter, r'*, v'*]`` as returned by ``bif_eta_linha`` or
        ``bif_J_linha``.
    BifType : {"eta", "J"}
        Control parameter; selects the horizontal label
        (η̄/Δ or J Δ^(-1/2)). Any other value leaves it unlabeled.
    save : bool, optional
        If True, save to ``figs/2D/SaddleNode_{BifType}.png`` (300 dpi);
        ``figs/2D`` must exist. The file is written *before* the panel titles
        are set, so the saved image has no titles.

    Returns
    -------
    None
        The figure is shown with ``plt.show()``.
    """

    fig, ax = plt.subplots(1,2, figsize = (16,4))

    ax[0].plot(BifData[:,0], BifData[:,1],'-', markersize = 1,color = 'lightgreen')
    ax[1].plot(BifData[:,0], BifData[:,2],'-', markersize = 1,color = 'pink')

    ax[0].plot(BifData[:,0], BifData[:,1],'o', markersize = 1,color = 'green')
    ax[1].plot(BifData[:,0], BifData[:,2],'o', markersize = 1,color = 'red')

    if BifType == "eta":
        ax[0].set_xlabel(r"$\overline{\eta}/\Delta$",fontsize = 20)
        ax[1].set_xlabel(r"$\overline{\eta}/\Delta$",fontsize = 20)
    elif BifType == "J":
        ax[0].set_xlabel(r"$J\Delta^{-\frac{1}{2}}$",fontsize = 20)
        ax[1].set_xlabel(r"$J\Delta^{-\frac{1}{2}}$",fontsize = 20)

    ax[0].set_ylabel(r"$r\Delta^{-\frac{1}{2}}$",fontsize = 20)
    ax[1].set_ylabel(r"$\nu\Delta^{-\frac{1}{2}}$",fontsize = 20)

    plt.tight_layout()

    if save:
        plt.savefig(f'figs/2D/SaddleNode_{BifType}.png',dpi=300)

    ax[0].set_title("Firing Rate Bifurcation", fontsize=22)
    ax[1].set_title("Membrane Potential Bifurcation", fontsize=22)

    plt.show()

    return None

def bif_J_linha(func,param,precis=0.001,res=1000,int_chute=[0.001,1.8]):
  """
  Bifurcation diagram of the equilibria as the coupling J' is varied.

  J' is swept over ``res`` equally spaced values in
  ``[J'_0 − |J'_0| + 1, J'_0 + |J'_0|]`` (``J'_0 = param[0]``; e.g. 15 gives
  [1, 30]). For each value the roots r'* of ``func`` are found in
  ``int_chute`` and the membrane potential is v'* = −1/(2π r'*).

  Parameters
  ----------
  func : callable
      Equilibrium condition ``func(r', param_linha)``, normally ``func_r_pf``.
  param : array-like, shape (3,)
      ``[J'_0, η', I']``; ``J'_0`` sets the sweep range.
  precis : float, optional
      Scan step passed to ``achar_raiz`` (root accuracy ``precis/2``).
  res : int, optional
      Number of J' values (default 1000).
  int_chute : list of 2 floats, optional
      Interval searched for equilibrium rates (default [0.001, 1.8]).

  Returns
  -------
  numpy.ndarray, shape (n, 3)
      Rows ``[J', r'*, v'*]``, one per equilibrium found. If no root is found
      at all, the final column assignment raises ``IndexError``.
  """
  jotas = np.linspace(param[0]-abs(param[0])+1,param[0]+abs(param[0]),res)
  dados = []

  for jota in jotas:
    parametros = np.array([jota,param[1],param[2]])
    raizes = achar_raiz(func,int_chute, precis, parametros)

    for raiz in raizes:
      dados.append([jota,raiz,0])

  dados = np.array(dados)

  dados[:,2] = - ( 2 * np.pi * dados[:,1] )**(-1)

  return dados

def eta_por_jota(param,precis=0.001,res=6000,int_chute=[0.001,1.8]):
  """
  Saddle-node curves of the (η', J') phase diagram at fixed current I'.

  For each J' the saddle-node rates r'_± are the roots of H'(r') = 0,

      2π² r' + 1/(2π² r'³) − J' = 0

  (solved in the equivalent form (2π²)² r' − 2π² J' + r'⁻³ = 0), and the
  corresponding critical drive follows from the equilibrium condition,

      η'_SN = π² r'² − (2π r')⁻² − J' r' − I'.

  The two branches r'_- and r'_+ give the two boundaries of the bistable
  region, which closes at the cusp J'_c ≈ 7.80 (η'_c = −√3 for I' = 0).

  Parameters
  ----------
  param : array-like, shape (3,)
      ``[J'_0, η', I']``. ``J'_0`` sets the sweep range
      ``[J'_0 − 14.9, J'_0 + 7]`` (e.g. 15 gives [0.1, 22]); ``I'`` is used
      in η'_SN; ``η'`` is not used.
  precis : float, optional
      Scan step passed to ``achar_raiz`` (root accuracy ``precis/2``).
  res : int, optional
      Number of J' values (default 6000).
  int_chute : list of 2 floats, optional
      Interval searched for r'_± (default [0.001, 1.8]).

  Returns
  -------
  numpy.ndarray, shape (n, 3)
      Rows ``[J', η'_SN, r'_±]``; two rows per J' above the cusp.

  Notes
  -----
  Where no root exists (J' below the cusp, no saddle-node) the code falls
  back to r' = J'/(2π²), which is *not* a bifurcation point. Those rows have
  very negative η'_SN and lie outside the plotted window of
  ``plot_PhaseDiagram``.
  """
  dados = []
  jotas = np.linspace(param[0]-14.9,param[0]+7,res)

  def func_rmaismenos(r,param):
    """
    Saddle-node condition H'(r') = 0 multiplied by 2π².

        (2π²)² r' − 2π² J' + r'⁻³ = 0

    ``param[0]`` is J'. Its roots are the saddle-node rates r'_±.
    """
    return ( 2 * (np.pi)**2 )**2 * r - param[0] * ( 2 * (np.pi)**2 ) + r ** (-3)

  def sep_eta_jota(rmaismenos, param):
    """
    Critical drive η'_SN at a saddle-node rate r'_±.

        η'_SN = π² r'² − (J' r' + I' + (2π r')⁻²)

    ``param`` is ``[J', η', I']``; η' itself is not used.
    """
    return ( np.pi * rmaismenos )**2 - ( param[0] * rmaismenos + param[2] + ( 2 * np.pi * rmaismenos )**(-2) )

  for jota in jotas:
    param_mais_menos = np.array([jota,param[1],param[2]])
    raizes_mais_menos = achar_raiz(func_rmaismenos,int_chute,precis,param_mais_menos)
    if len(raizes_mais_menos) == 0:
      raizes_mais_menos = np.array([jota * ( 2 * (np.pi)**2 )**(-1)])

    for r in raizes_mais_menos:
      param_separatrix = np.array([jota,param[1],param[2]])
      eta_separatrix = sep_eta_jota(r,param_separatrix)
      dados.append([jota,eta_separatrix,r])

  dados = np.array(dados)

  return dados

def plot_PhaseDiagram(PDdata,save=False):
    """
    Plot the (η̄/Δ, J/√Δ) phase diagram of saddle-node curves.

    Parameters
    ----------
    PDdata : numpy.ndarray, shape (n, 3)
        Rows ``[J', η'_SN, r'_±]`` as returned by ``eta_por_jota``. The plot
        shows J' (vertical) versus η'_SN (horizontal).
    save : bool, optional
        If True, save to ``figs/2D/PhaseDiagram_ConstCurrent`` (PNG, 300 dpi);
        ``figs/2D`` must exist.

    Returns
    -------
    None
        The figure is shown with ``plt.show()``. The axes are fixed to
        η̄/Δ in [−12.2, 0] and J/√Δ in [0, 22].
    """

    fig = plt.figure(figsize=(8,6))

    plt.plot(PDdata[:,1], PDdata[:,0],'-', markersize = 1, color='lightblue')
    plt.plot(PDdata[:,1], PDdata[:,0],'o', markersize = 0.5, color='blue')

    plt.ylabel(r"$J\Delta^{-\frac{1}{2}}$",fontsize = 20)
    plt.xlabel(r"$\overline{\eta}/\Delta$",fontsize = 20)

    plt.xlim(-12.2,0)
    plt.ylim(0,22)

    plt.title(r"Phase Diagram for Constant $I^{ext}$", fontsize = 22)
    plt.tight_layout()

    if save:
        plt.savefig("figs/2D/PhaseDiagram_ConstCurrent",dpi = 300)

    plt.show()

    return None

def criar_conds_iniciais(func,param_linha,pf = "SelaNo", delta = 0.1):
  """
  Build initial conditions clustered around an equilibrium, along its eigendirections.

  With x* the chosen equilibrium and e1, e2 the (unnormalized) eigenvectors of
  the Jacobian there, the eight points are

      x* + δ e1,   x* − δ e1,   x* + δ e2,   x* − δ e2,
      x* + δ e1 + δ e2,   x* − δ e1 − δ e2,
      x* + δ e1 − δ e2,   x* − δ e1 + δ e2

  Integrating them forward and backward in time traces the stable and
  unstable manifolds of a saddle, i.e. the separatrix of the bistable regime.

  Parameters
  ----------
  func : callable
      Equilibrium condition ``func(r', param_linha)``, normally ``func_r_pf``.
  param_linha : array-like, shape (3,)
      ``[J', η', I']`` (see ``get_NormParam_2D``).
  pf : str, optional
      ``"SelaNo"`` (default) selects the *middle* equilibrium (index 1, the
      saddle in the bistable regime); any other string selects the one with
      the lowest rate (index 0, a stable node). Index 1 requires at least
      three equilibria.
  delta : float, optional
      Displacement amplitude δ along the eigenvectors (default 0.1). This is
      a distance in phase space, not the model's Δ.

  Returns
  -------
  v_pf : numpy.ndarray, shape (2,)
      The equilibrium ``[r'*, v'*]``.
  conds : numpy.ndarray, shape (8, 2)
      The eight initial conditions listed above.

  Notes
  -----
  Requires real eigenvalues at the chosen equilibrium (always true at a
  saddle); otherwise ``autovetores`` returns 0 and the indexing fails.
  """
  vetores_pf, autovet_pf = vetor_pf_sela_no(func,param_linha)

  if pf == "SelaNo":
    v_pf = np.array([vetores_pf[1][0],vetores_pf[1][1]])
    autovet = autovet_pf[1]

  else:
    v_pf = np.array([vetores_pf[0][0],vetores_pf[0][1]])
    autovet = autovet_pf[0]

  cond1 = v_pf + delta * autovet[0]
  cond2 = v_pf - delta * autovet[0]
  cond3 = v_pf + delta * autovet[1]
  cond4 = v_pf - delta * autovet[1]
  cond5 = v_pf + delta * autovet[0] + delta * autovet[1]
  cond6 = v_pf - delta * autovet[0] - delta * autovet[1]
  cond7 = v_pf + delta * autovet[0] - delta * autovet[1]
  cond8 = v_pf - delta * autovet[0] + delta * autovet[1]

  return v_pf, np.array([cond1,cond2,cond3,cond4,cond5,cond6,cond7,cond8])

def vetor_pf_sela_no(func,param_linha):
  """
  Find all equilibria of the normalized 2D model and their eigenvectors.

  Equilibrium rates are the roots of ``func`` in [0.001, 2.8] (scan step
  0.001); the potential is v'* = −1/(2π r'*).

  Parameters
  ----------
  func : callable
      Equilibrium condition ``func(r', param_linha)``, normally ``func_r_pf``.
  param_linha : array-like, shape (3,)
      ``[J', η', I']`` (see ``get_NormParam_2D``).

  Returns
  -------
  vetores_pf : list of [float, float]
      Equilibria ``[r'*, v'*]`` ordered by increasing rate. In the bistable
      regime: stable node (low rate), saddle, stable focus (high rate).
  autovet : list
      For each equilibrium, the pair of eigenvectors from ``autovetores``, or
      0 where the eigenvalues are complex.
  """
  delta = 0.001
  int_chute = [0.001,2.8]
  raizes = achar_raiz(func,int_chute, delta, param_linha)

  vetores_pf = []
  autovet = []
  for raiz in raizes:
    vetores_pf.append([raiz,-( 2 * np.pi * raiz )**(-1)])

  for v in vetores_pf:
    autovet.append(autovetores(v,param_linha))

  return vetores_pf, autovet

def autovetores(vetor_pf,param_linha, print = False):
  """
  Eigenvectors of the Jacobian at an equilibrium.

  For the matrix [[a, b], [c, d]] the eigenvector of eigenvalue λ is
  (b, λ − a). Here a = 2v', b = 2r', so

      e_i = (2 r', λ_i − 2 v')

  They are not normalized.

  Parameters
  ----------
  vetor_pf : array-like, shape (2,)
      Equilibrium ``[r', v']``.
  param_linha : array-like, shape (3,)
      ``[J', η', I']``.
  print : bool, optional
      Meant to print a message when the eigenvalues are complex. The name
      shadows the built-in, so passing ``True`` raises ``TypeError`` in the
      complex case.

  Returns
  -------
  tuple of numpy.ndarray or int
      ``(e1, e2)``, each of shape (2,), for the eigenvalues
      ``(λ1, λ2)`` from ``autovalores``; ``0`` if they are complex.
  """
  autovals = autovalores(vetor_pf,param_linha) if autovalores(vetor_pf,param_linha) != 0 else (0,0)

  if autovals == (0,0):
    if print:
      print('Não há autovalores reais')
    return 0

  else:
    J = jacobian(vetor_pf,param_linha)

    comp_r = J[0,1]
    comp_v_1 = autovals[0] - J[0,0]
    comp_v_2 = autovals[1] - J[0,0]

    autovet1 = np.array([comp_r, comp_v_1])
    autovet2 = np.array([comp_r, comp_v_2])

    return autovet1, autovet2

def autovalores(vetor_pf,param_lin, print =False):
  """
  Real eigenvalues of the Jacobian at an equilibrium.

  With tr = 4v' and det the Jacobian determinant,

      λ± = tr/2 ± (1/2) √(tr² − 4 det) = 2v' ± √(2 r' (J' − 2π² r'))

  Parameters
  ----------
  vetor_pf : array-like, shape (2,)
      Equilibrium ``[r', v']``.
  param_lin : array-like, shape (3,)
      ``[J', η', I']``.
  print : bool, optional
      Meant to print a message when the eigenvalues are complex. The name
      shadows the built-in, so passing ``True`` raises ``TypeError`` in the
      complex case.

  Returns
  -------
  tuple of float or int
      ``(λ+, λ-)`` if ``tr² − 4 det >= 0``. If the discriminant is negative
      (stable focus, J' < 2π² r') it returns ``0``; the complex pair
      2v' ± i √(2 r' (2π² r' − J')) is not computed.
  """
  J = jacobian(vetor_pf,param_lin)

  if  ( np.trace(J) ) ** 2 - 4 * np.linalg.det(J) < 0:
    if print:
      print('Não há autovalores reais')
    return 0

  alfa = 0.5 * np.trace(J)
  omega_linha = ( ( np.trace(J) ) ** 2 - 4 * np.linalg.det(J) ) ** 0.5

  lambda1 = alfa + 0.5 * omega_linha
  lambda2 = alfa - 0.5 * omega_linha

  return lambda1, lambda2

def jacobian(vetor_pf,param_lin, delta = 1.0):
  """
  Jacobian matrix of the 2D vector field at a point (r', v').

      J = √Δ [[ 2v',            2r' ],
              [ J' − 2π² r',    2v' ]]

  i.e. the partial derivatives of (1/π + 2r'v', v'² + η' + I' + J'r' − π²r'²)
  with respect to (r', v'). The factor √Δ converts from the normalized time
  t' to the original time t.

  Parameters
  ----------
  vetor_pf : array-like, shape (2,)
      Point ``[r', v']`` (typically an equilibrium).
  param_lin : array-like, shape (3,)
      ``[J', η', I']``; only ``J'`` enters.
  delta : float, optional
      The model's Δ (default 1.0, i.e. normalized time).

  Returns
  -------
  numpy.ndarray, shape (2, 2)
      The Jacobian.
  """
  j = np.zeros([2,2])

  j[0,0] = 2 * vetor_pf[1]
  j[0,1] = 2 * vetor_pf[0]
  j[1,0] = param_lin[0] - 2 * vetor_pf[0] * np.pi ** 2
  j[1,1] = 2 * vetor_pf[1]

  return j * ( delta ) ** 0.5

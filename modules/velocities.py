"""
Vector fields of the QIF firing-rate equations and parameter constructors.

The model is the exact mean-field description of an all-to-all network of
heterogeneous quadratic integrate-and-fire (QIF) neurons, Eq. (12) of
Montbrió, Pazó & Roxin, Phys. Rev. X 5, 021028 (2015) (Ref. [1] in the
notebooks), written with membrane time constant tau = 1:

    dr/dt = Δ/π + 2 r v
    dv/dt = v² + η̄ + J r − π² r² + I(t)

with

    r   population firing rate,
    v   mean membrane potential,
    Δ   half-width at half-maximum of the Lorentzian distribution of the
        neurons' excitabilities η (heterogeneity of the network),
    η̄   centre of that distribution (mean external drive),
    J   mean synaptic coupling (J > 0 excitatory, J < 0 inhibitory),
    I   external current.

Three versions of the dynamics are provided:

    vetor_montbrio           2D, constant I                  state (r, v)
    vetor_montbrio_Idin      3D, I(t) obeying a prescribed dI/dt   (r, v, I)
    vetor_montbrio_4D_linha  4D autonomous, normalized, I = I0 sin(ωt)
                                                            (r', v', I', φ)

Primes (r', v', I', ...) denote the variables rescaled by powers of Δ, see
``stability.py``. In the notebooks Δ = 1, where primed and unprimed variables
coincide.
"""
import numpy as np

def get_Param_2D(delta,eta,J,I):
    """
    Pack the parameters of the 2D model into an array.

    Parameters
    ----------
    delta : float
        Δ, half-width of the Lorentzian distribution of excitabilities.
    eta : float
        η̄, mean external drive (centre of the distribution).
    J : float
        Mean synaptic coupling.
    I : float
        Constant external current.

    Returns
    -------
    numpy.ndarray, shape (4,)
        ``[Δ, η̄, J, I]``, the ``param`` expected by ``vetor_montbrio`` and by
        ``stability.get_NormParam_2D``.
    """
    param = np.zeros(4)
    param[0] = delta
    param[1] = eta
    param[2] = J
    param[3] = I
    return param 

def vetor_montbrio(x, param,t):
  """
  Right-hand side of the 2D firing-rate equations with constant current.

      dr/dt = Δ/π + 2 r v
      dv/dt = v² + η̄ + J r − π² r² + I

  Parameters
  ----------
  x : array-like, shape (2,)
      State ``[r, v]``: mean firing rate and mean membrane potential.
  param : array-like, shape (4,)
      ``[Δ, η̄, J, I]`` (see ``get_Param_2D``); I is constant in time.
  t : float
      Time. Unused (autonomous system); kept for the integrator signature.

  Returns
  -------
  numpy.ndarray, shape (2,)
      ``[dr/dt, dv/dt]``.
  """

  vetor = np.empty(2)

  vetor[0] = (param[0]/np.pi) + 2 * x[0] * x[1]

  vetor[1] = x[1] ** 2 + param[1] + param[2] * x[0] - (np.pi * x[0]) ** 2 + param[3]

  return vetor

def vetor_montbrio_Idin(x, param,t):
  """
  Right-hand side of the 3D system: firing-rate equations with I as a variable.

  The external current becomes a third state variable whose time derivative is
  prescribed by ``I_theta`` or ``I_seno``:

      dr/dt = Δ/π + 2 r v
      dv/dt = v² + η̄ + J r − π² r² + I
      dI/dt = I_seno(t)  or  I_theta(t)

  Parameters
  ----------
  x : array-like, shape (3,)
      State ``[r, v, I]``.
  param : list, length 4
      ``[Δ, η̄, J, kind]`` as built by ``get_ParamIdyn``, where ``kind`` is
      ``"seno"`` (sinusoidal current switched on at t0) or ``"theta"``
      (rectangular pulse between t0 and tf). Δ enters as Δ/π, as in the 2D
      system (the original comment "delta/pi" referred to this term). Any
      other ``kind`` leaves the third component uninitialised.
  t : float
      Time, passed on to ``I_seno`` / ``I_theta``.

  Returns
  -------
  numpy.ndarray, shape (3,)
      ``[dr/dt, dv/dt, dI/dt]``.
  """

  vetor = np.empty(3)

  vetor[0] = (param[0]/np.pi)+ 2 * x[0] * x[1]

  vetor[1] = x[1] ** 2 + param[1] + param[2] * x[0] - (np.pi * x[0]) ** 2 + x[2]

  if param[3] == "seno":
    vetor[2] = I_seno(t)

  if param[3] == "theta":
    vetor[2] = I_theta(t)

  return vetor

def I_seno(t,t0=10.0,tf=40.0):
  """
  Time derivative dI/dt of a sinusoidal current switched on at t0.

      I(t)    = I0 sin[ω (t − t0)] Θ(t − t0)
      dI/dt   = I0 ω cos[ω (t − t0)] Θ(t − t0)

  with Θ the Heaviside step function. The amplitude I0 = 3 and the angular
  frequency ω = π/20 (period 40) are hard-coded. The current starts at
  I(t0) = 0, so integrating this derivative from I = 0 reproduces I(t).

  Parameters
  ----------
  t : float
      Time.
  t0 : float, optional
      Switch-on time (default 10.0).
  tf : float, optional
      Unused; kept to mirror ``I_theta``.

  Returns
  -------
  float
      ``0.0`` for t < t0 and ``I0 ω cos[ω (t − t0)]`` for t >= t0. At t == t0
      the code adds a term proportional to sin(0) = 0, so the value is
      I0 ω.
  """
  omega = np.pi/20
  if t == t0:
    return (3.0) * ( 10e3 * np.sin(omega * (t-t0) ) + omega * np.cos(omega * (t-t0)) )
  elif t > t0:
    return (3.0) * omega * np.cos(omega * (t-t0))
  else:
    return 0.0

def I_theta(t, t0=10.0, tf=40.0):
  """
  Time derivative dI/dt of a rectangular current pulse between t0 and tf.

      I(t)  = I0 [Θ(t − t0) − Θ(t − tf)]
      dI/dt = I0 [δ(t − t0) − δ(t − tf)]

  The Dirac deltas are represented by a one-step spike of height I0/dt, so
  that integrating over a single step changes I by I0. With I0 = 3 and
  dt = 0.01 (both hard-coded) the spike height is 3.0e2.

  Parameters
  ----------
  t : float
      Time. The spikes are triggered by exact floating-point equality with
      t0 or tf, so t must be of the form k * dt hitting those values (true
      for t0 = 10, tf = 40 and dt = 0.01).
  t0 : float, optional
      Pulse onset (default 10.0).
  tf : float, optional
      Pulse offset (default 40.0).

  Returns
  -------
  float
      ``+3.0e2`` at t == t0, ``-3.0e2`` at t == tf and ``0`` otherwise.
      Valid only for dt = 0.01 and I0 = 3.
  """
  if t == t0:
    return 3.0e2
  elif t == tf:
    return -3.0e2
  else:
    return 0

def get_ParamIdyn(delta,eta,J,I):
  """
  Pack the parameters of the 3D (dynamical current) model into a list.

  Parameters
  ----------
  delta : float
      Δ, half-width of the Lorentzian distribution of excitabilities.
  eta : float
      η̄, mean external drive.
  J : float
      Mean synaptic coupling.
  I : str
      Despite the name, the *type* of the current: ``"seno"`` or ``"theta"``
      (see ``I_seno`` and ``I_theta``).

  Returns
  -------
  list
      ``[Δ, η̄, J, kind]`` (a list, since it mixes numbers and a string), the
      ``param`` expected by ``vetor_montbrio_Idin``.
  """

  param = []
  param.append(delta)
  param.append(eta)
  param.append(J)
  param.append(I)

  return param

def vetor_montbrio_4D_linha(x_linha, param, t):
  """
  Right-hand side of the 4D autonomous system, in normalized variables.

  The periodic drive I(t) = I0 sin(φ), φ = ω t, is promoted to two dynamical
  variables (I, φ), giving an autonomous system. In the original variables

      dr/dt = Δ/π + 2 r v
      dv/dt = v² + η̄ + J r − π² r² + I
      dI/dt = I0 ω cos φ
      dφ/dt = ω

  Rescaling r' = r/√Δ, v' = v/√Δ, I' = I/Δ, η' = η̄/Δ, J' = J/√Δ, I0' = I0/Δ
  while keeping the original time t, gives what is implemented:

      dr'/dt = √Δ (1/π + 2 r' v')
      dv'/dt = √Δ (v'² + η' + I' + J' r' − π² r'²)
      dI'/dt = I0' ω cos φ
      dφ/dt  = ω

  Parameters
  ----------
  x_linha : array-like, shape (4,)
      State ``[r', v', I', φ]``: normalized rate r/√Δ, normalized potential
      v/√Δ, normalized current I(t)/Δ and phase φ = ω t (not wrapped to
      2π). Starting from I' = φ = 0 gives I'(t) = I0' sin(ω t).
  param : array-like, shape (5,)
      ``[Δ, η̄, J, I0, ω]`` in *original* units (see ``get_Param_4D``); the
      normalization is done inside the function.
  t : float
      Time. Unused (the system is autonomous).

  Returns
  -------
  numpy.ndarray, shape (4,)
      ``[dr'/dt, dv'/dt, dI'/dt, dφ/dt]`` with respect to the original time.
  """

  vetor = np.empty(4)

  delta      = param[0]
  eta_linha  = param[1] / delta
  jota_linha = param[2] / ( delta ) ** 0.5
  I0_linha   = param[3] / delta
  omega      = param[4]

  vetor[0] = ( (1/np.pi) + 2 * x_linha[0] * x_linha[1] ) * ( delta ) ** 0.5

  vetor[1] = ( ( x_linha[1] ) ** 2 + eta_linha + x_linha[2] + jota_linha * x_linha[0] - ( np.pi * x_linha[0] ) ** 2 ) * ( delta ) ** 0.5

  vetor[2] = I0_linha * omega * np.cos( x_linha[3] )

  vetor[3] = omega

  return vetor

def get_Param_4D(delta,eta,J,I0,omega):
    """
    Pack the parameters of the 4D periodically driven model into an array.

    Parameters
    ----------
    delta : float
        Δ, half-width of the Lorentzian distribution of excitabilities.
    eta : float
        η̄, mean external drive.
    J : float
        Mean synaptic coupling.
    I0 : float
        Amplitude of the sinusoidal current I(t) = I0 sin(ω t).
    omega : float
        Angular frequency ω of the current (period 2π/ω).

    Returns
    -------
    numpy.ndarray, shape (5,)
        ``[Δ, η̄, J, I0, ω]``, the ``param`` expected by
        ``vetor_montbrio_4D_linha``.
    """
    param = np.zeros(5)
    param[0] = delta
    param[1] = eta
    param[2] = J
    param[3] = I0
    param[4] = omega
    return param 

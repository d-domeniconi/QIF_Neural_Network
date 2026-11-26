import numpy as np

def get_Param_2D(delta,eta,J,I):
    param = np.zeros(4)
    param[0] = delta
    param[1] = eta
    param[2] = J
    param[3] = I
    return param 

def vetor_montbrio(x, param,t):
  '''
  x[0] = r_ponto : mean firing rate
  x[1] = v_ponto : mean membrane potencial

  param[0] = delta
  param[1] = mean eta
  param[2] = mean coupling, J
  param[3] = applied current, I(t)
  '''

  vetor = np.empty(2)

  vetor[0] = (param[0]/np.pi) + 2 * x[0] * x[1]

  vetor[1] = x[1] ** 2 + param[1] + param[2] * x[0] - (np.pi * x[0]) ** 2 + param[3]

  return vetor

def vetor_montbrio_Idin(x, param,t):
  '''
  x[0] = r_ponto : mean firing rate
  x[1] = v_ponto : mean membrane potencial
  x[2] = I(t) : applied current

  param[0] = delta/pi
  param[1] = mean eta
  param[2] = mean coupling, J
  param[3] = applied current type, "seno" or "theta"
  '''

  vetor = np.empty(3)

  vetor[0] = (param[0]/np.pi)+ 2 * x[0] * x[1]

  vetor[1] = x[1] ** 2 + param[1] + param[2] * x[0] - (np.pi * x[0]) ** 2 + x[2]

  if param[3] == "seno":
    vetor[2] = I_seno(t)

  if param[3] == "theta":
    vetor[2] = I_theta(t)

  return vetor

def I_seno(t,t0=10.0,tf=40.0):
  omega = np.pi/20
  if t == t0:
    return (3.0) * ( 10e3 * np.sin(omega * (t-t0) ) + omega * np.cos(omega * (t-t0)) )
  elif t > t0:
    return (3.0) * omega * np.cos(omega * (t-t0))
  else:
    return 0.0

def I_theta(t, t0=10.0, tf=40.0):
  if t == t0:
    return 3.0e2
  elif t == tf:
    return -3.0e2
  else:
    return 0

def get_ParamIdyn(delta,eta,J,I):

  param = []
  param.append(delta)
  param.append(eta)
  param.append(J)
  param.append(I)

  return param

def vetor_montbrio_4D_linha(x_linha, param, t):
  '''
  x_linha[0] = r_ponto / raiz de delta : new mean firing rate
  x_linha[1] = v_ponto / raiz de delta : new mean membrane potencial
  x_linha[2] = I(t)/delta : new applied current
  x_linha[3] = phi = omega * t

  param[0] = delta
  param[1] = mean eta
  param[2] = mean coupling, J
  param[3] = amplitude of the applied current, I0
  param[4] = omega
  '''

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
    param = np.zeros(5)
    param[0] = delta
    param[1] = eta
    param[2] = J
    param[3] = I0
    param[4] = omega
    return param 
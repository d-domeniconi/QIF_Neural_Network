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


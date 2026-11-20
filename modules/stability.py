import numpy as np
import matplotlib.pyplot as plt

def get_NormParam_2D(parametros_2D):

  param_linha = np.zeros(len(parametros_2D)-1)

  param_linha[0] = parametros_2D[2] / ( parametros_2D[0] ) ** 0.5
  param_linha[1] = parametros_2D[1] / ( parametros_2D[0] ) ** 1.0
  param_linha[2] = parametros_2D[3] / ( parametros_2D[0] ) ** 1.0

  return param_linha

def func_r_pf(r_linha,param_linha):
  '''
  param_linha[0] = J / raiz de delta
  param_linha[1] = eta / delta
  param_linha[2] = I / delta

  r_linha = r / raiz de delta
  '''

  return ( 1/param_linha[0] ) * ( (np.pi * r_linha)**2 - ( 2 * np.pi * r_linha )**(-2) - param_linha[1] - param_linha[2] ) - r_linha

def achar_raiz(func,intervalo_chute,delta,param):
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

def bif_eta_linha(func,param,precis=0.001,res=1000,int_chute=[0.001,1.8]):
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

def plot_bifurcation(BifData,BifType):

    fig, ax = plt.subplots(1,2, figsize = (16,4))

    ax[0].plot(BifData[:,0], BifData[:,1],'-', markersize = 1)
    ax[1].plot(BifData[:,0], BifData[:,2],'-', markersize = 1)

    ax[0].plot(BifData[:,0], BifData[:,1],'o', markersize = 1)
    ax[1].plot(BifData[:,0], BifData[:,2],'o', markersize = 1)

    ax[0].set_xlabel(f'{BifType}')
    ax[0].set_ylabel('r / raiz de delta')

    ax[1].set_xlabel(f'{BifType}')
    ax[1].set_ylabel('v / raiz de delta')

    plt.show()

    return None

def bif_J_linha(func,param,precis=0.001,res=1000,int_chute=[0.001,1.8]):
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

def eta_por_jota(param,precis=0.001,res=1000,int_chute=[0.001,1.8]):
  dados = []
  jotas = np.linspace(param[0]-14.9,param[0]+7,res)

  def func_rmaismenos(r,param):
    return ( 2 * (np.pi)**2 )**2 * r - param[0] * ( 2 * (np.pi)**2 ) + r ** (-3)

  def sep_eta_jota(rmaismenos, param):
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

def plot_PhaseDiagram(PDdata):

    fig = plt.figure()

    plt.plot(PDdata[:,1], PDdata[:,0],'-', markersize = 1)
    plt.plot(PDdata[:,1], PDdata[:,0],'o', markersize = 1)

    plt.ylabel('J / delta^1/2')
    plt.xlabel('eta / delta')

    plt.xlim(-12.2,0)
    plt.ylim(0,22)

    plt.show()

    return None
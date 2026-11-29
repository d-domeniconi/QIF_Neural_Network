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

def bif_eta_linha(func,param,precis=0.001,res=4000,int_chute=[0.001,1.8]):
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

def plot_PhaseDiagram(PDdata,save=False):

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
  j = np.zeros([2,2])

  j[0,0] = 2 * vetor_pf[1]
  j[0,1] = 2 * vetor_pf[0]
  j[1,0] = param_lin[0] - 2 * vetor_pf[0] * np.pi ** 2
  j[1,1] = 2 * vetor_pf[1]

  return j * ( delta ) ** 0.5
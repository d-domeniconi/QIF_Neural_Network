import numpy as np
import matplotlib.pyplot as plt

def integrador_RK4(t, dt, r, func, param):
  '''
  runge kutta de quarta ordem
  '''

  k1 = func(r, param,t)
  k2 = func(r + dt/2 * k1, param,t)
  k3 = func(r + dt/2 * k2, param,t)
  k4 = func(r + dt * k3, param,t)

  return r + dt/6 * (k1 + 2*k2 + 2*k3 + k4)

def integrador_euler(t, dt, r, func, param):

  x = r + dt * func( r, param)

  return x

def rodar_simulação(integrador, func, r0, dt, T, param):

  r = r0.copy()

  r_dados = np.zeros((T, len(r0)))
  r_dados[0,:] = r0

  for t in range(1, T):
    r = integrador(t*dt, dt, r, func, param)
    r_dados[t,:] = r

  return r_dados

def get_InitCond(x):

  return np.array(x)

def plot_TimeSeries_2D(data2D,Y1axis = "r",Y2axis = "v", save=False):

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

  x = np.geomspace(grid[0],grid[1],points)
  y = np.linspace(grid[2],grid[3],points)

  conds = []
  for n in range(points):
    for m in range(points):
      conds.append([x[n],y[m]])

  return np.array(conds)

def plot_PhaseSpace_2D(FutureData,PastData,Y1axis = "r",Y2axis = "v",freelim = True, xint = [-0.08,2.2], yint = [-2.2,2.6],save = False):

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
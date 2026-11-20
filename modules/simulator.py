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

def plot_TimeSeries_2D(data2D,X1axis = "x1",X2axis = "x2"):

    layout = [["A","C"],
              ["B","C"]]

    fig,ax = plt.subplot_mosaic(layout, figsize=(16,6))

    ax["A"].plot(data2D[:,0], label=f'{X1axis}')
    ax["B"].plot(data2D[:,1], label=f'{X2axis}')
    ax["C"].plot(data2D[:,0], data2D[:,1], label=f'{X2axis} por {X1axis}')

    ax["A"].set_xlabel('t')
    ax["B"].set_xlabel('t')
    ax["C"].set_xlabel(f'{X1axis}')

    ax["A"].set_ylabel(f'{X1axis}')
    ax["B"].set_ylabel(f'{X2axis}')
    ax["C"].set_ylabel(f'{X2axis}')

    plt.show()

    return None
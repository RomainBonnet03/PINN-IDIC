#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov  3 08:55:13 2025

@author: romainbonnet-eymard
"""

"""
Code to solve the DIC problem for the "Star" example of the "DIC Challenge 2.0" (https://doi.org/10.1007/s11340-021-00806-6) using 
a 1-domain approach.
"""

# %%
import numpy as np
import matplotlib.pyplot as plt
import torch
from Class_PINN import PINN
import DIC as dic
from skimage import io
device_str = 'cpu'
device = torch.device(device_str)
torch.set_default_device(device_str)

root = '/Users/romainbonnet-eymard/Desktop/These/DIC/Code Article 2/'
# %%
''' Generation of the image of reference '''
I_0 = np.asarray(io.imread(
    root+'Data/Star/DIC_Challenge_Wave_Reference_NoiseFree.tif', as_gray=True)).astype(np.float32)

''' Computation of the deformed image '''
I_t = np.asarray(io.imread(
    root+'Data/Star/DIC_Challenge_Wave_Deformed_NoiseFree.tif', as_gray=True)).astype(np.float32)

# %%
''' From now on, everything is dealt with in Pytorch '''
I_0_torch = torch.from_numpy(I_0).type(torch.float32).to(device)
I_t_torch = torch.from_numpy(I_t).type(torch.float32).to(device)

nb_px_row = I_0.shape[0]
nb_px_col = I_0.shape[1]


index_row = torch.arange(0, I_0_torch.shape[0])
index_col = torch.arange(0, I_t_torch.shape[1])

X, Y = torch.meshgrid(index_row, index_col)
train_set_global = torch.vstack((X.flatten(), Y.flatten())).T

index_row = torch.arange(5, I_0_torch.shape[0]-5, 2)
index_col = torch.arange(0, I_t_torch.shape[1], 2)

X, Y = torch.meshgrid(index_row, index_col)
train_set = torch.vstack((X.flatten(), Y.flatten())).T

I_0_cut = I_0_torch[5:-5:2, ::2]

# %%
''' Definition of the models and optimization '''
model_u_0 = PINN(device, extent=[0, nb_px_row, 0, nb_px_col], layers=[
    2, 200, 2], Fourier_features=True, N_FF=10)


def u_0(inputs):
    return model_u_0(inputs)


optimizer = torch.optim.Adam(model_u_0.parameters(), lr=1e-3)
N_iter = 3000
loss_monitoring = []
for epoch in range(N_iter):
    dic.descente_gradient(train_set_global, train_set, I_0_cut,
                          I_t_torch, optimizer, u_0, loss_monitoring)
    if epoch % 10 == 0:
        print("Epoch: ", epoch+1, "// Loss: ", loss_monitoring[-1])

# %%
''' Display the final DIC residual '''
I_t_wraped = dic.reconstruction(
    train_set_global, train_set, I_0_cut, I_t_torch, u_0)
residu = (I_t_wraped - I_0_cut.flatten().cpu().numpy()
          ).reshape(I_0_cut.shape)

fig, ax = plt.subplots()
maxi = np.std(residu)
h = ax.imshow(residu, cmap='RdBu', vmin=-3*maxi, vmax=3*maxi)
plt.colorbar(h, ax = ax)
plt.show()

# %%
''' Display the measured displacement field '''
fig, axs = plt.subplots(2, 1, figsize=(5, 10))
plt.subplots_adjust(hspace=0.4, wspace=0.4)

x, y = torch.linspace(0, nb_px_row, 1000), torch.linspace(
    0, nb_px_col, 1000)
[X, Y] = torch.meshgrid(x, y)
domain = torch.hstack(
    (X.reshape((X.numel(), 1)), Y.reshape((Y.numel(), 1))))
u_tilde = u_0(domain)
u_x = u_tilde[:, 0].cpu().detach().numpy()
u_y = u_tilde[:, 1].cpu().detach().numpy()

h = axs[0].imshow(u_x.reshape((1000, 1000)),
                  cmap='RdBu', extent=[0, nb_px_col, 0, nb_px_row],
                  vmin=-0.5, vmax=0.5)
plt.colorbar(h, ax=axs[0])
axs[0].set_xlabel(r'$x$ \ [mm]')
axs[0].set_ylabel(r'$y$ \ [mm]')
axs[0].set_title(r'$u_{x}$ \ [mm]')
axs[0].axis('equal')

h = axs[1].imshow(u_y.reshape((1000, 1000)),
                  cmap='RdBu', extent=[0, nb_px_col, 0, nb_px_row],
                  vmin=-0.5, vmax=0.5)
plt.colorbar(h, ax=axs[1])
axs[1].set_xlabel(r'$x$ \ [mm]')
axs[1].set_ylabel(r'$y$ \ [mm]')
axs[1].set_title(r'$u_{y}$ \ [mm]')
axs[1].axis('equal')

plt.show()

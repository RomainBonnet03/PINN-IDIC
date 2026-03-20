#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov  3 08:55:13 2025

@author: romainbonnet-eymard
"""
# %%
""" Import libraries """
import numpy as np
import matplotlib.pyplot as plt
import torch
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib import colors
from skimage import io
import cv2
from Class_DIC import DIC
from Class_PINN import PINN
device = torch.device('cpu')

root = '/Users/romainbonnet-eymard/Desktop/These/DIC/Code Article 2/'

# %%
""" Physical parameters """
# Physical parameters of the specimen
length = 20  # in mm
heigth = 50  # in mm

# %%
''' Import the image of reference '''
I_0 = np.asarray(io.imread(
    root+'Data/Elastic Case/Sample14_Reference.tif', as_gray=True)).astype(np.float32).T
I_0 = cv2.resize(I_0, dsize=(0, 0), fx=1, fy=1)

''' Import the deformed image '''
I_t = np.loadtxt('I_t.txt')
I_t = cv2.resize(I_t, dsize=(0, 0), fx=1, fy=1)

''' Display the two images and the grey-level residual '''
fig, axs = plt.subplots(1, 3, figsize=(10, 5))

h = axs[0].imshow(I_0, cmap='gray')
plt.colorbar(h, ax=axs[0])
axs[0].set_title(r'$I_0(x)$')
axs[0].set_xlabel(r'$x$ \ [px]')
axs[0].set_ylabel(r'$y$ \ [px]')

h = axs[1].imshow(I_t, cmap='gray')
plt.colorbar(h, ax=axs[1])
axs[1].set_title(r'$I_t(x)$')
axs[1].set_xlabel(r'$x$ \ [px]')
axs[1].set_ylabel(r'$y$ \ [px]')

h = axs[2].imshow(I_0 - I_t, cmap='RdBu')
plt.colorbar(h, ax=axs[2])
axs[2].set_title(r'$I_0(x)-I_t(x)$')
axs[2].set_xlabel(r'$x$ \ [px]')
axs[2].set_ylabel(r'$y$ \ [px]')

plt.show()
# %%
''' Definition of the DIC model '''
I_0_torch = torch.from_numpy(I_0).type(torch.float32).to(device)
I_t_torch = torch.from_numpy(I_t).type(torch.float32).to(device)

index_row = torch.arange(0, I_0_torch.shape[0])
index_col = torch.arange(0, I_t_torch.shape[1])

X, Y = torch.meshgrid(index_row, index_col)
pixel_grid = torch.vstack((X.flatten(), Y.flatten())).T

index_row = torch.arange(40, I_0_torch.shape[0]-40, 2)
index_col = torch.arange(5, I_t_torch.shape[1]-5, 2)

X, Y = torch.meshgrid(index_row, index_col)
pixel_train = torch.vstack((X.flatten(), Y.flatten())
                           ).T  # sub-grid of pixel_grid
dic_model = DIC(I_0_torch, I_t_torch, pixel_grid, [length, heigth])

I_0_cut = I_0_torch[40:-40:2, :][:, 5:-5:2]  # sub-image of I_0


# %%
''' Definition of the PINNs '''
model_u_1 = PINN(device, extent=[0, length, 0, heigth], layers=[
    # model for the subdomain Omega_1
    2, 50, 2], Fourier_features=True, N_FF=0)
model_u_2 = PINN(device, extent=[0, length, 0, heigth], layers=[
    # model for the subdomain Omega_2
    2, 50, 50, 50, 2], Fourier_features=True, N_FF=1)

# %%
''' Solving the DIC problem '''

## The first level is trained ##


def u_1(inputs):  # First level
    return model_u_1(inputs)


optimizer = torch.optim.Adam(model_u_1.parameters(), lr=1e-3)
N_iter = 2000
loss_monitoring = []
for epoch in range(N_iter):
    dic_model.descente_gradient(pixel_train, I_0_cut,
                                I_t_torch, optimizer, u_1, loss_monitoring)
    if epoch % 10 == 0:
        print("Epoch: ", epoch+1, "// Loss: ", loss_monitoring[-1])

# Scaling factor of the 2nd level
scale_2 = torch.mean(torch.abs(u_1(
    dic_model.from_px_2_rwc(pixel_train))[:, 1].detach()))/10

## The 2nd level is trained on the residual of the 1st level ##


def u_2(inputs):
    return u_1(inputs).detach() + scale_2*model_u_2(inputs)


optimizer = torch.optim.Adam(model_u_2.parameters(), lr=1e-3)
N_iter = 1000
for epoch in range(N_iter):
    dic_model.descente_gradient(pixel_train, I_0_cut,
                                I_t_torch, optimizer, u_2, loss_monitoring)
    if epoch % 10 == 0:
        print("Epoch: ", epoch+1, "// Loss: ", loss_monitoring[-1])

# %%
""" Display the final grey-level residual """


def u_tot(inputs):
    return u_1(inputs) + scale_2*model_u_2(inputs)


I_reconstruite = dic_model.reconstruction(
    pixel_train, I_0_cut, I_t_torch, u_tot)
residu = (I_reconstruite - I_0_cut.flatten().numpy()).reshape(I_0_cut.shape)

maxi = np.std(residu)
plt.imshow(residu, cmap='RdBu', vmin=-3*maxi, vmax=3*maxi)
plt.colorbar()
plt.show()

# %%
''' Display the measured displacement field '''
fig, axs = plt.subplots(2, 1, figsize=(5, 10))
plt.subplots_adjust(hspace=0.4, wspace=0.4)

x, y = torch.linspace(0, length, 200), torch.linspace(
    0, heigth, 500)
[X, Y] = torch.meshgrid(x, y)
domain = torch.hstack(
    (X.reshape((X.numel(), 1)), Y.reshape((Y.numel(), 1))))
u_tilde = u_tot(domain)
u_x = u_tilde[:, 0].cpu().detach().numpy()
u_y = u_tilde[:, 1].cpu().detach().numpy()

h = axs[0].imshow(u_x.reshape((200, 500)).T,
                  cmap='plasma', extent=[0, length, 0, heigth],
                  origin='lower')
plt.colorbar(h, ax=axs[0])
axs[0].set_xlabel(r'$x$ \ [mm]')
axs[0].set_ylabel(r'$y$ \ [mm]')
axs[0].set_title(r'$u_{x}$ \ [mm]')
axs[0].axis('equal')

h = axs[1].imshow(u_y.reshape((200, 500)).T,
                  cmap='plasma', extent=[0, length, 0, heigth],
                  origin='lower')
plt.colorbar(h, ax=axs[1])
axs[1].set_xlabel(r'$x$ \ [mm]')
axs[1].set_ylabel(r'$y$ \ [mm]')
axs[1].set_title(r'$u_{y}$ \ [mm]')
axs[1].axis('equal')

plt.show()

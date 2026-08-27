#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov  3 08:55:13 2025

@author: romainbonnet-eymard
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 21 13:25:23 2025

@author: romainbonnet-eymard
"""
# %%

import numpy as np
import matplotlib.pyplot as plt
import torch
from skimage import io
import cv2
from package.Class_PINN import PINN
from package.Class_DIC import DIC
from package.Class_Inputs import Inputs
from package.Class_MultiLevelPINN import MultiLevelPINN
from package.Class_Metamodel import MetaModel
from package import display
import pickle
from pathlib import Path
device = torch.device('cpu')

root = '/Users/romainbonnet-eymard/Desktop/These/DIC/Code Article 2/'

# Physical parameters of the specimen
length = 20  # in mm
heigth = 50  # in mm

## Inputs of the simulation ##
coloc_inputs = Inputs(device, N_coloc=[100, 1000], N_coloc_bc=[100, 100, 500, 500], nbr_hlines=500,
                      extent=[0., length, 0., heigth])

## Definition of the PINN for sigma ##
model_sigma = PINN(device, coloc_inputs, layers=[
                   2, 50, 50, 50, 3], N_FF=1,
                   seed=3112001)

## Definiton of the multilevel PINN for u ##


def alpha_bot(domain, alpha=1):
    border = heigth/2
    return (1 - 1/(1+torch.exp(-alpha*(domain[:, 1] - border)))).view(-1, 1)


def alpha_top(domain, alpha=1):
    return 1 - alpha_bot(domain, alpha)


# Remark: the top domain is denoted "0" and the bottom domain is denoted "1"
layers = {'0,0': [2, 50, 2],
          '0,1': [2, 25, 25, 25, 2],
          '1,0': [2, 50, 2],
          '1,1': [2, 25, 25, 25, 2]}

scale_factors = {'0,0': 1,
                 '0,1': 1,
                 '1,0': 1,
                 '1,1': 1}

N_FFs = {'0,0': 0,
         '0,1': 1,
         '1,0': 0,
         '1,1': 1}

shape_fncts = [alpha_top, alpha_bot]

multilevel_u = MultiLevelPINN(device, coloc_inputs, 2, 2, layers, shape_fncts, scale_factors,
                              N_FFs, seed=None)

## Definition of the DIC model ##
I_0 = np.asarray(io.imread(
    root+'Data/Elastic Case/Sample14_Reference.tif', as_gray=True)).astype(np.float32).T
I_0 = cv2.resize(I_0, dsize=(0, 0), fx=1, fy=1)

I_t = np.loadtxt(root+'Data/Elastic Case/I_t.txt')
I_t = cv2.resize(I_t, dsize=(0, 0), fx=1, fy=1)


I_0_torch = torch.from_numpy(I_0).type(torch.float32).to(device)
I_t_torch = torch.from_numpy(I_t).type(torch.float32).to(device)


index_row = torch.arange(0, I_0_torch.shape[0])
index_col = torch.arange(0, I_t_torch.shape[1])

X, Y = torch.meshgrid(index_row, index_col)
pixel_grid = torch.vstack((X.flatten(), Y.flatten())).T

index_row = torch.arange(40, I_0_torch.shape[0]-40, 2)
index_col = torch.arange(5, I_t_torch.shape[1]-5, 2)

X, Y = torch.meshgrid(index_row, index_col)
pixel_train = torch.vstack((X.flatten(), Y.flatten())).T
dic_model = DIC(I_0_torch, I_t_torch, pixel_grid, [length, heigth])

I_0_cut = I_0_torch[40:-40:2, :][:, 5:-5:2]

## Definition of the metamodel ##

# Theoretical Young's modulus field
def Efunc(x):
    return (2000 - 1000*(1/(1+np.exp(-(x[:, 1]+heigth/(2*length)*x[:, 0]-heigth/3)*5))
                         - 1/(1+np.exp(-(x[:, 1]+heigth/(2*length)*x[:, 0]-heigth/3-heigth/8)*5)))) - 1500*np.exp(-(((x[:, 0]-2*length/3)/3)**2+((x[:, 1]-2*heigth/3)/5)**2))


# Initialisation of the metamodel
E_ref = 2000
metamodel = MetaModel(device, coloc_inputs,
                      model_sigma,
                      multilevel_u,
                      E_ref=E_ref, gridsize_E=[20, 40],
                      dic_model=dic_model,
                      seed=3112001,
                      Efunc=Efunc,
                      max_iter_saved=10**6)

initialise_u = True
initialise_sigma = True
fixed_point = True

# %%
''' Initialisation of u '''

if initialise_u:
    nb_iter_level = {'0': 2000,
                     '1': 1000}
    metamodel.initialization_displacement(
        pixel_train, I_0_cut, I_t_torch, nb_iter_level)

    # Save models
    torch.save(metamodel.multilevel_u.models_u['0,0'].state_dict(),
               'Saved_results/model_u_0_0_initialised.pth')
    torch.save(metamodel.multilevel_u.models_u['0,1'].state_dict(),
               'Saved_results/model_u_0_1_initialised.pth')
    torch.save(metamodel.multilevel_u.models_u['1,0'].state_dict(),
               'Saved_results/model_u_1_0_initialised.pth')
    torch.save(metamodel.multilevel_u.models_u['1,1'].state_dict(),
               'Saved_results/model_u_1_1_initialised.pth')
else:
    # Load saved models
    metamodel.multilevel_u.models_u['0,0'].load_state_dict(
        torch.load('Saved_results/model_u_0_0_initialised.pth',
                   weights_only=True))
    metamodel.multilevel_u.models_u['0,1'].load_state_dict(
        torch.load('Saved_results/model_u_0_1_initialised.pth',
                   weights_only=True))
    metamodel.multilevel_u.models_u['1,0'].load_state_dict(
        torch.load('Saved_results/model_u_1_0_initialised.pth',
                   weights_only=True))
    metamodel.multilevel_u.models_u['1,1'].load_state_dict(
        torch.load('Saved_results/model_u_1_1_initialised.pth',
                   weights_only=True))

    # Compute the correct scaling factors
    def u_0(domain):
        alpha_0 = metamodel.multilevel_u.shape_fncts[0](domain)
        alpha_1 = metamodel.multilevel_u.shape_fncts[1](domain)
        u_0_0 = metamodel.multilevel_u.models_u['0,0'](domain)
        u_1_0 = metamodel.multilevel_u.models_u['1,0'](domain)

        return alpha_0 * u_0_0 + alpha_1 * u_1_0

    scale_factor = torch.mean(
        torch.abs(u_0(metamodel.dic_model.from_px_2_rwc(pixel_train))[:, 1].detach()))/10

    metamodel.multilevel_u.scale_factors['0,1'] = scale_factor
    metamodel.multilevel_u.scale_factors['1,1'] = scale_factor

# %%
''' Display the grey-level residual after initialisation '''
I_0_wrapped = dic_model.reconstruction(
    pixel_train, I_0_cut, I_t_torch, metamodel.model_u)
residu = (I_0_wrapped - I_0_cut.flatten().numpy()).reshape(I_0_cut.shape)

fig, ax = plt.subplots()
maxi = 3*np.std(residu)
h = ax.imshow(residu, extent=[0, length, 0, heigth],
              origin='lower', cmap='RdBu', vmin=-maxi, vmax=maxi)
plt.colorbar(h, ax=ax)
ax.set_xlabel(r'x \ [mm]')
ax.set_ylabel(r'y \ [mm]')
ax.set_title('Grey-Level Residual after Initialisation')

plt.show()
# %%
''' Display the displacement after initialisation '''
X, Y = torch.meshgrid(torch.linspace(0, length, 200),
                      torch.linspace(0, heigth, 500))
display.display_u(metamodel, X, Y)

# %%
''' Display the strain field after initialisation '''
X, Y = torch.meshgrid(torch.linspace(0, length, 200),
                      torch.linspace(0, heigth, 500))
display.display_epsilon(metamodel, X, Y)
# %%
''' Initialisation of sigma '''

if initialise_sigma:
    metamodel.initialize_sigma(lambdas={'res': 0.01, 'DIC': 0,
                                        'obs_F_u': 0, 'BC': 0.1, 'obs_F_sigma': 0.1,
                                        'constitutive': 1},
                               nb_iter=500)

    torch.save(metamodel.model_sigma.state_dict(),
               'Saved_results/model_sigma_initialised.pth')
    with open('Saved_results/normalized_losses_pretrained.pkl', 'wb') as outp:
        pickle.dump(metamodel._MetaModel__normalized_losses,
                    outp, pickle.HIGHEST_PROTOCOL)

else:
    metamodel.model_sigma.load_state_dict(
        torch.load('Saved_results/model_sigma_initialised.pth',
                   weights_only=True))
    with open('Saved_results/normalized_losses_pretrained.pkl', 'rb') as inp:
        metamodel._MetaModel__normalized_losses = pickle.load(inp)


# %%
''' Display sigma after initialisation '''
X, Y = torch.meshgrid(torch.linspace(0, length, 200),
                      torch.linspace(0, heigth, 500))
display.display_sigma(metamodel, X, Y, Fobs=50)

# %%
''' Fixed-Point '''

if fixed_point:
    metamodel.fixed_point(pixel_train,
                          I_0_cut, I_t_torch,
                          lambdas={'res': 0.01, 'DIC': 1,
                                   'obs_F_u': 1, 'BC': 1, 'obs_F_sigma': 1,
                                   'constitutive': 1},
                          nb_steps=50,
                          nb_iter_per_step=[30, 5, 20, 20])

    # Save results
    torch.save(metamodel.model_sigma.state_dict(),
               'Saved_results/model_sigma_trained.pth')
    torch.save(metamodel.multilevel_u.models_u['0,0'].state_dict(),
               'Saved_results/model_u_0_0_trained.pth')
    torch.save(metamodel.multilevel_u.models_u['0,1'].state_dict(),
               'Saved_results/model_u_0_1_trained.pth')
    torch.save(metamodel.multilevel_u.models_u['1,0'].state_dict(),
               'Saved_results/model_u_1_0_trained.pth')
    torch.save(metamodel.multilevel_u.models_u['1,1'].state_dict(),
               'Saved_results/model_u_1_1_trained.pth')
    np.savetxt('Saved_results/liste_E_identified.txt',
               np.asarray(metamodel.list_E_matrix))

# %%
''' Display the identified Young's modulus '''
X, Y = torch.meshgrid(torch.linspace(0, length, 200),
                      torch.linspace(0, heigth, 500))
display.display_E(metamodel, X, Y)

# %%
E_est = (metamodel.mesh_E.interpolation_Q4(
    metamodel.mesh_E.nodes, metamodel.E, metamodel.gridsize_E) * metamodel.E_ref).detach().numpy()
E_solution = metamodel.mesh_E.interpolation_Q4(metamodel.mesh_E.nodes, metamodel.E_solution,
                                               metamodel.gridsize_E).cpu().detach().numpy()

print(np.mean(np.abs(np.divide(E_est-E_solution, E_solution))))

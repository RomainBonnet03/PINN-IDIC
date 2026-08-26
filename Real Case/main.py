#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 19 14:07:26 2026

@author: romainbonnet-eymard
"""
# %%
from matplotlib import colors
import numpy as np
import matplotlib.pyplot as plt
import torch
from skimage import io
from package.Class_PINN import PINN
from package.Class_DIC import DIC
from package.Class_Inputs import Inputs
from package.Class_MultiLevelPINN import MultiLevelPINN
from package.Class_Metamodel import MetaModel
from package import display
from package.Class_Mesh import Mesh
import pickle
from pathlib import Path

device = torch.device('cpu')

root = '/Users/romainbonnet-eymard/Desktop/These/DIC/Code Article 2/'

# Physical parameters of the specimen
mesh_E = Mesh()
mesh_E.readmesh(root+'Data/Real Case/mesh_E_trueGeo_385.mesh')
r = mesh_E.caracteristic_elt_size()
mesh_E.structuredmesh_projection(elt_size=r)
mesh_E.elementType = 'T3'

L = 4.39855e+01   # Length [mm]
H = 37.4  # Heigth [mm]
L_picture = 56.2  # mm
H_picture = 37.4  # mm
e = 4.8  # width
E_ref_value = 3450.0

dic_image_load = {'10': 220.71931625,
                  '15': 471.83,
                  '19': 667.24,
                  '20': 715.51,
                  '21': 763.022,
                  '22': 811.94,
                  '23': 859.38,
                  '24': 906.39,
                  '25': 952.860151,
                  '26': 1000.61,
                  '30': 1187.287315,
                  '40': 1640.022935, '50': 2074.308507, '60': 2485.395255, '69': 2834.621729, '70': 2455.579063, '71': 2286.825809}
image = '69'
## !! CHANGE IT IN MECHANICS MODEL AS WELL !! ##
Force = dic_image_load[image]
Fobs = Force / (L*e)

## Inputs of the simulation ##

if Path('Saved_results/save_inputs.pkl').exists():
    print('Importing inputs')
    with open('Saved_results/save_inputs.pkl', 'rb') as inp:
        inputs = pickle.load(inp)
else:
    inputs = Inputs(device, N_coloc=[200, 150], N_coloc_bc=[
                    200, 150, 50], nbr_hlines=75, mesh_E=mesh_E)
    with open('Saved_results/save_inputs.pkl', 'wb') as outp:
        pickle.dump(inputs, outp, pickle.HIGHEST_PROTOCOL)
    print('Saving inputs')

## Definition of the PINN for sigma ##
model_sigma = PINN(device, inputs, layers=[
                   2, 50, 50, 50, 50, 3], N_FF=5, Fourier_features=True,
                   seed=10)

## Definiton of the multilevel PINN for u ##


# Remark: the top domain is denoted "0" and the bottom domain is denoted "1"
layers = {'0,0': [2, 100, 100, 2],
          '0,1': [2, 50, 100, 50, 2]}

scale_factors = {'0,0': 1,
                 '0,1': 1}

N_FFs = {'0,0': 0,
         '0,1': 2}

shape_fncts = []

multilevel_u = MultiLevelPINN(device, inputs, 1, 2, layers, shape_fncts, scale_factors,
                              N_FFs, seed=10, activation=torch.sin)

## Definition of the DIC model ##
I_0_torch = torch.from_numpy(np.asarray(io.imread(
    root+'Data/Real Case/Trefle_1-00000_0.tif', as_gray=True))).type(torch.float32).to(device)
I_t_torch = torch.from_numpy(np.asarray(io.imread(
    root + 'Data/Real Case/Trefle_1-000'+image+'_0.tif', as_gray=True))).type(torch.float32).to(device)


index_row = torch.arange(0, I_0_torch.shape[0])
index_col = torch.arange(0, I_0_torch.shape[1])

X, Y = torch.meshgrid(index_row, index_col)
pixel_grid = torch.vstack((X.flatten(), Y.flatten())).T

step = 4
index_row = torch.arange(50, I_0_torch.shape[0]-50, step)
index_col = torch.arange(730, 5860, step)

X, Y = torch.meshgrid(index_row, index_col)
pixel_train = torch.vstack((X.flatten(), Y.flatten())).T
dic_model = DIC(I_0_torch, I_t_torch, pixel_grid,
                [L_picture, H_picture, inputs.j_corner_left_bot])
I_0_cut = I_0_torch[50:-50:step, :][:, 730:5860:step]

## Definition of the metamodel ##

metamodel = MetaModel(device, inputs,
                      model_sigma,
                      multilevel_u,
                      E_ref=E_ref_value, mesh_E=mesh_E,
                      dic_model=dic_model,
                      seed=10,
                      Efunc=None,
                      max_iter_saved=10**6)

initialise_u = False
initialise_sigma = True
fixed_point = True

# %%
''' Initialisation of u '''

if initialise_u:
    # Initialisation with DIC of the previous step
    if image == '69':
        image_init = '60'
    else:
        image_init = '69'
    metamodel.multilevel_u.models_u['0,0'].load_state_dict(torch.load(
        'Saved_results/DIC/1 domain/model_u_0_im'+image_init+'.pth', weights_only=True))
    metamodel.multilevel_u.models_u['0,1'].load_state_dict(torch.load(
        'Saved_results/DIC/1 domain/model_u_1_im'+image_init+'.pth', weights_only=True))

    # Coarse grid
    step = 10
    index_row = torch.arange(50, I_0_torch.shape[0]-50, step)
    index_col = torch.arange(730, 5860, step)

    X, Y = torch.meshgrid(index_row, index_col)
    pixel_train = torch.vstack((X.flatten(), Y.flatten())).T
    dic_model = DIC(I_0_torch, I_t_torch, pixel_grid,
                    [L_picture, H_picture, inputs.j_corner_left_bot])
    metamodel.dic_model = dic_model
    I_0_cut = I_0_torch[50:-50:step, :][:, 730:5860:step]

    nb_iter_level = {'0': 1000,
                     '1': 1000}
    metamodel.initialization_displacement(
        pixel_train, I_0_cut, I_t_torch, nb_iter_level, lr=1e-3)

    # Fine grid
    step = 4
    index_row = torch.arange(50, I_0_torch.shape[0]-50, step)
    index_col = torch.arange(730, 5860, step)

    X, Y = torch.meshgrid(index_row, index_col)
    pixel_train = torch.vstack((X.flatten(), Y.flatten())).T
    dic_model = DIC(I_0_torch, I_t_torch, pixel_grid,
                    [L_picture, H_picture, inputs.j_corner_left_bot])
    metamodel.dic_model = dic_model
    I_0_cut = I_0_torch[50:-50:step, :][:, 730:5860:step]

    nb_iter_level = {'0': 500,
                     '1': 500}
    metamodel.initialization_displacement(
        pixel_train, I_0_cut, I_t_torch, nb_iter_level, lr=1e-4)

    # Save models
    torch.save(metamodel.multilevel_u.models_u['0,0'].state_dict(),
               'Saved_results/Image'+image+'/model_u_0_initialised.pth')
    torch.save(metamodel.multilevel_u.models_u['0,1'].state_dict(),
               'Saved_results/Image'+image+'/model_u_1_initialised.pth')
else:
    # Load saved models
    metamodel.multilevel_u.models_u['0,0'].load_state_dict(
        torch.load('Saved_results/Image'+image+'/model_u_0_initialised.pth',
                   weights_only=True))
    metamodel.multilevel_u.models_u['0,1'].load_state_dict(
        torch.load('Saved_results/Image'+image+'/model_u_1_initialised.pth',
                   weights_only=True))

    # Compute the correct scaling factors
    def u_0(domain):
        u_0 = metamodel.multilevel_u.models_u['0,0'](domain)

        return u_0

    scale_factor = torch.mean(
        torch.abs(u_0(metamodel.dic_model.from_px_2_rwc(pixel_train))[:, 1].detach()))/10

    metamodel.multilevel_u.scale_factors['0,1'] = scale_factor

# %%
''' Display the grey-level residual after initialisation '''
I_0_wrapped = dic_model.reconstruction(
    pixel_train, I_0_cut, I_t_torch, metamodel.model_u)
residu = (I_0_wrapped - I_0_cut.flatten().numpy()).reshape(I_0_cut.shape)

fig, ax = plt.subplots()
maxi = 3*np.std(residu)
h = ax.imshow(residu, extent=[0, L, 0, H],
              origin='lower', cmap='RdBu', vmin=-maxi, vmax=maxi)
plt.colorbar(h, ax=ax)
ax.set_xlabel(r'x \ [mm]')
ax.set_ylabel(r'y \ [mm]')
ax.set_title('Grey-Level Residual after Initialisation')

plt.show()
# %%
''' Display the displacement after initialisation '''
display.display_u(metamodel)

# %%
''' Display the strain field after initialisation '''
display.display_epsilon(metamodel)
# %%
''' Initialisation of sigma '''

if initialise_sigma:
    metamodel.initialize_sigma(lambdas={'res': 0.001, 'DIC': 0,
                                        'obs_F_u': 0, 'BC': 0.01, 'obs_F_sigma': 0.01,
                                        'constitutive': 1,
                                        'tikhonov': 0},
                               nb_iter=2000)

    torch.save(metamodel.model_sigma.state_dict(),
               'Saved_results/Image'+image+'/model_sigma_initialised.pth')
    with open('Saved_results/Image'+image+'/normalized_losses_pretrained.pkl', 'wb') as outp:
        pickle.dump(metamodel._MetaModel__normalized_losses,
                    outp, pickle.HIGHEST_PROTOCOL)

else:
    metamodel.model_sigma.load_state_dict(
        torch.load('Saved_results/Image'+image+'/model_sigma_initialised.pth',
                   weights_only=True))
    with open('Saved_results/Image'+image+'/normalized_losses_pretrained.pkl', 'rb') as inp:
        metamodel._MetaModel__normalized_losses = pickle.load(inp)

# %%
''' Display sigma after initialisation '''
display.display_sigma(metamodel, Fobs=Fobs)

# %%
''' Fixed-Point '''

if fixed_point:
    if image == '69':
        tikhonov = 250
    else:
        tikhonov = 150

    metamodel.fixed_point(pixel_train,
                          I_0_cut, I_t_torch,
                          lambdas={'res': 0.01, 'DIC': 1,
                                   'obs_F_u': 5, 'BC': 0.01, 'obs_F_sigma': 0.1,
                                   'constitutive': 1,
                                   'tikhonov': tikhonov},
                          nb_steps=40,
                          nb_iter_per_step=[5, 5, 100, 50])

    # Save results
    torch.save(metamodel.model_sigma.state_dict(),
               'Saved_results/Image'+image+'/model_sigma_trained.pth')
    torch.save(metamodel.multilevel_u.models_u['0,0'].state_dict(),
               'Saved_results/Image'+image+'/model_u_0_trained.pth')
    torch.save(metamodel.multilevel_u.models_u['0,1'].state_dict(),
               'Saved_results/Image'+image+'/model_u_1_trained.pth')
    np.savetxt('Saved_results/liste_E_identified.txt',
               np.asarray(metamodel.list_E_matrix))

# %%
''' Display the identified Young's modulus '''
display.display_E(metamodel)

# %%
fig, ax = plt.subplots()

nb_edges = mesh_E.connectivity_table.shape[1]
ax.scatter(mesh_E.nodes[:, 0], mesh_E.nodes[:, 1], s=2**4, color='k')

for index_elt in range(mesh_E.nb_elt):
    for i in range(nb_edges):
        x = [mesh_E.nodes[mesh_E.connectivity_table[index_elt, i], 0],
             mesh_E.nodes[mesh_E.connectivity_table[index_elt, (i+1) % nb_edges], 0]]
        y = [mesh_E.nodes[mesh_E.connectivity_table[index_elt, i], 1],
             mesh_E.nodes[mesh_E.connectivity_table[index_elt, (i+1) % nb_edges], 1]]
        ax.plot(x, y, '-k', linewidth=1.)

index = np.random.randint(inputs.train.shape[0])
index_elt = inputs.train_2_elt[index]
coord_nodes = mesh_E.nodes[mesh_E.connectivity_table[index_elt, :]]
ax.scatter(inputs.train[index, 0].detach(),
           inputs.train[index, 1].detach(), c='r', s=2**4)
ax.scatter(coord_nodes[:, 0], coord_nodes[:, 1], c='g', s=2**5)
plt.show()

# %%

if True:
    metamodel.E = 0.5 + 0.3 * \
        torch.sin(mesh_E.nodes[:, 0]*2*np.pi/L) * \
        torch.sin(mesh_E.nodes[:, 1]*4*np.pi/H)
    E_est = (metamodel.mesh_E.interpolation_T3(
        metamodel.inputs.train,
        metamodel.inputs.train_2_elt,
        metamodel.E) * metamodel.E_ref).detach().numpy()

    fig, ax = plt.subplots()
    bounds = np.arange(0.1, 1, 0.02)*metamodel.E_ref
    norm = colors.BoundaryNorm(boundaries=bounds, ncolors=256)

    x = metamodel.inputs.train[:, 0].detach().numpy()
    y = metamodel.inputs.train[:, 1].detach().numpy()
    h = ax.scatter(x, y, c=E_est, s=2**4,
                   cmap='jet',
                   norm=norm)
    plt.colorbar(h, ax=ax)
    ax.set_xlabel(r'$x$ \ [mm]')
    ax.set_ylabel(r'$y$ \ [mm]')
    ax.set_title(r'$E_{est}(x,y)$')
    ax.axis('equal')

    plt.show()

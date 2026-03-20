import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib import colors
from package.Mechanics_model import epsilon


def display_sigma(metamodel, Fobs):
    ''' 
    Plot the different components of the stress tensor `metamodel.model_sigma`

    Parameters
    ----------
    * **metamodel** (MetaModel): `metamodel` which embeds the stress tensor to display
    * **X** (torch.FloatTensor): x-coordinates of points, sampled along a regular grid which covers the whole physical domain, on which is evaluated `metamodel.model_sigma`
    * **Y** (torch.FloatTensor): y-coordinates of points, sampled along a regular grid which covers the whole physical domain, on which is evaluated `metamodel.model_sigma`
    * **Fobs** (float): scaling factor of `metamodel.model_P`
    '''
    domain = metamodel.inputs.train
    sigma = Fobs * metamodel.model_sigma(domain)
    sigma_xx = sigma[:, 0].detach().numpy()
    sigma_yy = sigma[:, 1].detach().numpy()
    sigma_xy = sigma[:, 2].detach().numpy()

    x = domain[:, 0].detach().numpy()
    y = domain[:, 1].detach().numpy()

    fig, axs = plt.subplots(1, 3, figsize=(15, 10))
    plt.subplots_adjust(wspace=0.4)

    bounds = np.linspace(np.min(sigma_xx), np.max(sigma_xx), 21)
    norm = colors.BoundaryNorm(boundaries=bounds, ncolors=256)
    h = axs[0].scatter(x, y, c=sigma_xx, s=2**4,
                       cmap='plasma',
                       norm=norm)
    axs[0].set_xlabel(r'$x$ \ [mm]')
    axs[0].set_ylabel(r'$y$ \ [mm]')
    axs[0].set_title(r'$\sigma_{xx}$')
    axs[0].set_aspect('equal')
    plt.colorbar(h, ax=axs[0], fraction=0.046, pad=0.04)

    bounds = np.linspace(np.min(sigma_yy), np.max(sigma_yy), 21)
    norm = colors.BoundaryNorm(boundaries=bounds, ncolors=256)
    h = axs[1].scatter(x, y, c=sigma_yy, s=2**4,
                       cmap='plasma',
                       norm=norm)
    axs[1].set_xlabel(r'$x$ \ [mm]')
    axs[1].set_ylabel(r'$y$ \ [mm]')
    axs[1].set_title(r'$\sigma_{yy}$')
    axs[1].set_aspect('equal')
    plt.colorbar(h, ax=axs[1], fraction=0.046, pad=0.04)

    bounds = np.linspace(np.min(sigma_xy), np.max(sigma_xy), 21)
    norm = colors.BoundaryNorm(boundaries=bounds, ncolors=256)
    h = axs[2].scatter(x, y, c=sigma_xy, s=2**4,
                       cmap='plasma',
                       norm=norm)
    axs[2].set_xlabel(r'$x$ \ [mm]')
    axs[2].set_ylabel(r'$y$ \ [mm]')
    axs[2].set_title(r'$\sigma_{xy}$')
    axs[2].set_aspect('equal')
    plt.colorbar(h, ax=axs[2], fraction=0.046, pad=0.04)

    plt.show()


def display_u(metamodel):
    ''' 
    Plot the different components of the displacement field computed with the method `metamodel.model_u`

    Parameters
    ----------
    * **metamodel** (MetaModel): `metamodel` which embeds the displacement field to display
    * **X** (torch.FloatTensor): x-coordinates of points, sampled along a regular grid which covers the whole physical domain, on which is evaluated `metamodel.model_u`
    * **Y** (torch.FloatTensor): y-coordinates of points, sampled along a regular grid which covers the whole physical domain, on which is evaluated `metamodel.model_u`
    '''

    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    plt.subplots_adjust(wspace=0.4)

    domain = metamodel.inputs.train
    u_tilde = metamodel.model_u(domain)
    u_x = u_tilde[:, 0].detach().numpy()
    u_y = u_tilde[:, 1].detach().numpy()

    x = domain[:, 0].detach().numpy()
    y = domain[:, 1].detach().numpy()

    bounds = np.linspace(np.min(u_x), np.max(u_x), 21)
    norm = colors.BoundaryNorm(boundaries=bounds, ncolors=256)
    h = axs[0].scatter(x, y, c=u_x, s=2**4,
                       cmap='plasma',
                       norm=norm)
    plt.colorbar(h, ax=axs[0], fraction=0.046, pad=0.04)
    axs[0].set_xlabel(r'$x$ \ [mm]')
    axs[0].set_ylabel(r'$y$ \ [mm]')
    axs[0].set_title(r'$u_{x}$ \ [mm]')
    axs[0].set_aspect('equal')

    bounds = np.linspace(np.min(u_y), np.max(u_y), 21)
    norm = colors.BoundaryNorm(boundaries=bounds, ncolors=256)
    h = axs[1].scatter(x, y, c=u_y, s=2**4,
                       cmap='plasma',
                       norm=norm)
    plt.colorbar(h, ax=axs[1], fraction=0.046, pad=0.04)
    axs[1].set_xlabel(r'$x$ \ [mm]')
    axs[1].set_ylabel(r'$y$ \ [mm]')
    axs[1].set_title(r'$u_{y}$ \ [mm]')
    axs[1].set_aspect('equal')

    plt.show()


def display_epsilon(metamodel):
    ''' 
    Plot the different components of the strain tensor derived from `metamodel.model_u`

    Parameters
    ----------
    * **metamodel** (MetaModel): `metamodel` which embeds the displacement field to display
    * **X** (torch.FloatTensor): x-coordinates of points, sampled along a regular grid which covers the whole physical domain, on which is evaluated `metamodel.model_u`
    * **Y** (torch.FloatTensor): y-coordinates of points, sampled along a regular grid which covers the whole physical domain, on which is evaluated `metamodel.model_u`

    Notes
    -----
    * The gradient of `X` and `Y` should enabled, otherwise an error would be raised
    '''

    domain = metamodel.inputs.train
    eps = epsilon(metamodel.model_u, domain)
    eps_xx = eps[:, 0].detach().numpy()
    eps_yy = eps[:, 1].detach().numpy()
    eps_xy = eps[:, 2].detach().numpy()

    x = domain[:, 0].detach().numpy()
    y = domain[:, 1].detach().numpy()

    fig, axs = plt.subplots(1, 3, figsize=(15, 10))
    plt.subplots_adjust(wspace=0.4)

    bounds = np.linspace(np.min(eps_xx), np.max(eps_xx), 21)
    norm = colors.BoundaryNorm(boundaries=bounds, ncolors=256)
    h = axs[0].scatter(x, y, c=eps_xx, s=2**4,
                       cmap='plasma',
                       norm=norm)
    axs[0].set_xlabel(r'$x$ \ [mm]')
    axs[0].set_ylabel(r'$y$ \ [mm]')
    axs[0].set_title(r'$\varepsilon_{xx}$')
    axs[0].set_aspect('equal')
    plt.colorbar(h, ax=axs[0], fraction=0.046, pad=0.04)

    bounds = np.linspace(np.min(eps_yy), np.max(eps_yy), 21)
    norm = colors.BoundaryNorm(boundaries=bounds, ncolors=256)
    h = axs[1].scatter(x, y, c=eps_yy, s=2**4,
                       cmap='plasma',
                       norm=norm)
    axs[1].set_xlabel(r'$x$ \ [mm]')
    axs[1].set_ylabel(r'$y$ \ [mm]')
    axs[1].set_title(r'$\varepsilon_{yy}$')
    axs[1].set_aspect('equal')
    plt.colorbar(h, ax=axs[1], fraction=0.046, pad=0.04)

    bounds = np.linspace(np.min(eps_xy), np.max(eps_xy), 21)
    norm = colors.BoundaryNorm(boundaries=bounds, ncolors=256)
    h = axs[2].scatter(x, y, c=eps_xy, s=2**4,
                       cmap='plasma',
                       norm=norm)
    axs[2].set_xlabel(r'$x$ \ [mm]')
    axs[2].set_ylabel(r'$y$ \ [mm]')
    axs[2].set_title(r'$\varepsilon_{xy}$')
    axs[2].set_aspect('equal')
    plt.colorbar(h, ax=axs[2], fraction=0.046, pad=0.04)

    plt.show()


def display_E(metamodel, display_mesh=True, alpha_mesh=0.5):
    ''' 
    Plot the Young's modulus distribution `metamodel.E`

    Parameters
    ----------
    * **metamodel** (MetaModel): `metamodel` which embeds the displacement field to display

    * **X** (torch.FloatTensor): x-coordinates of points, sampled along a regular grid which covers the whole physical domain, on which is evaluated `metamodel.E`

    * **Y** (torch.FloatTensor): y-coordinates of points, sampled along a regular grid which covers the whole physical domain, on which is evaluated `metamodel.E`

    * **display_mesh** (bool): If `True`, the mesh on which is discretized `metamodel.E` is plotted.

    * **alpha_mesh** (float): The alpha value used to plot the mesh on which is discretized `metamodel.E`, if `display_mesh == True`
    '''
    E_est = (metamodel.mesh_E.interpolation_T3(
        metamodel.inputs.train,
        metamodel.inputs.train_2_elt,
        metamodel.E) * metamodel.E_ref).detach().numpy()

    fig, ax = plt.subplots()
    bounds = np.arange(0.65, 1, 0.02)*metamodel.E_ref
    norm = colors.BoundaryNorm(boundaries=bounds, ncolors=256)

    x = metamodel.inputs.train[:, 0].detach().numpy()
    y = metamodel.inputs.train[:, 1].detach().numpy()
    h = ax.scatter(x, y, c=E_est, s=2**4,
                   cmap=plt.cm.get_cmap('jet').reversed(),
                   norm=norm)
    plt.colorbar(h, ax=ax)
    ax.set_xlabel(r'$x$ \ [mm]')
    ax.set_ylabel(r'$y$ \ [mm]')
    ax.set_title(r'$E_{est}(x,y)$')
    ax.axis('equal')

    plt.show()

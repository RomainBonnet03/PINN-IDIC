import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib import colors
from package.Mechanics_model import deformation_gradient


def display_P(metamodel, X, Y, Fobs):
    ''' 
    Plot the different components of the stress tensor `metamodel.model_P`

    Parameters
    ----------
    * **metamodel** (MetaModel): `metamodel` which embeds the stress tensor to display
    * **X** (torch.FloatTensor): x-coordinates of points, sampled along a regular grid which covers the whole physical domain, on which is evaluated `metamodel.model_P`
    * **Y** (torch.FloatTensor): y-coordinates of points, sampled along a regular grid which covers the whole physical domain, on which is evaluated `metamodel.model_P`
    * **Fobs** (float): scaling factor of `metamodel.model_P`
    '''
    domain = torch.hstack((X.flatten().view(-1, 1), Y.flatten().view(-1, 1)))
    P = Fobs * metamodel.model_P(domain)
    P_xx = P[:, 0].detach().numpy()
    P_xy = P[:, 1].detach().numpy()
    P_yx = P[:, 2].detach().numpy()
    P_yy = P[:, 3].detach().numpy()

    fig, axs = plt.subplots(2, 2, figsize=(15, 15))
    plt.subplots_adjust(wspace=0.4)

    bounds = np.linspace(np.min(P_xx), np.max(P_xx), 21)
    norm = colors.BoundaryNorm(boundaries=bounds, ncolors=256)
    h = axs[0, 0].imshow(P_xx.reshape(X.shape).T,
                         origin='lower',
                         extent=[torch.min(X), torch.max(
                             X), torch.min(Y), torch.max(Y)],
                         cmap='plasma',
                         norm=norm)
    axs[0, 0].set_xlabel(r'$x$ \ [mm]')
    axs[0, 0].set_ylabel(r'$y$ \ [mm]')
    axs[0, 0].set_title(r'$P_{xx}$')
    axs[0, 0].set_aspect('equal')
    plt.colorbar(h, ax=axs[0, 0], fraction=0.046, pad=0.04)

    bounds = np.linspace(np.min(P_xy), np.max(P_xy), 21)
    norm = colors.BoundaryNorm(boundaries=bounds, ncolors=256)
    h = axs[0, 1].imshow(P_xy.reshape(X.shape).T,
                         origin='lower',
                         extent=[torch.min(X), torch.max(
                             X), torch.min(Y), torch.max(Y)],
                         cmap='plasma',
                         norm=norm)
    axs[0, 1].set_xlabel(r'$x$ \ [mm]')
    axs[0, 1].set_ylabel(r'$y$ \ [mm]')
    axs[0, 1].set_title(r'$P_{xy}$')
    axs[0, 1].set_aspect('equal')
    plt.colorbar(h, ax=axs[0, 1], fraction=0.046, pad=0.04)

    bounds = np.linspace(np.min(P_yx), np.max(P_yx), 21)
    norm = colors.BoundaryNorm(boundaries=bounds, ncolors=256)
    h = axs[1, 0].imshow(P_yx.reshape(X.shape).T,
                         origin='lower',
                         extent=[torch.min(X), torch.max(
                             X), torch.min(Y), torch.max(Y)],
                         cmap='plasma',
                         norm=norm)
    axs[1, 0].set_xlabel(r'$x$ \ [mm]')
    axs[1, 0].set_ylabel(r'$y$ \ [mm]')
    axs[1, 0].set_title(r'$P_{yx}$ \ [GPa]')
    axs[1, 0].set_aspect('equal')
    plt.colorbar(h, ax=axs[1, 0], fraction=0.046, pad=0.04)

    bounds = np.linspace(np.min(P_yy), np.max(P_yy), 21)
    norm = colors.BoundaryNorm(boundaries=bounds, ncolors=256)
    h = axs[1, 1].imshow(P_yy.reshape(X.shape).T,
                         origin='lower',
                         extent=[torch.min(X), torch.max(
                             X), torch.min(Y), torch.max(Y)],
                         cmap='plasma',
                         norm=norm)
    axs[1, 1].set_xlabel(r'$x$ \ [mm]')
    axs[1, 1].set_ylabel(r'$y$ \ [mm]')
    axs[1, 1].set_title(r'$P_{yx}$')
    axs[1, 1].set_aspect('equal')
    plt.colorbar(h, ax=axs[1, 1], fraction=0.046, pad=0.04)

    plt.show()


def display_u(metamodel, X, Y):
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

    domain = torch.hstack((X.flatten().view(-1, 1), Y.flatten().view(-1, 1)))
    u_tilde = metamodel.model_u(domain)
    u_x = u_tilde[:, 0].detach().numpy()
    u_y = u_tilde[:, 1].detach().numpy()

    bounds = np.linspace(np.min(u_x), np.max(u_x), 21)
    norm = colors.BoundaryNorm(boundaries=bounds, ncolors=256)
    h = axs[0].imshow(u_x.reshape(X.shape).T,
                      origin='lower',
                      extent=[torch.min(X), torch.max(
                          X), torch.min(Y), torch.max(Y)],
                      cmap='plasma',
                      norm=norm)
    plt.colorbar(h, ax=axs[0], fraction=0.046, pad=0.04)
    axs[0].set_xlabel(r'$x$ \ [mm]')
    axs[0].set_ylabel(r'$y$ \ [mm]')
    axs[0].set_title(r'$u_{x}$ \ [mm]')
    axs[0].set_aspect('equal')

    bounds = np.linspace(np.min(u_y), np.max(u_y), 21)
    norm = colors.BoundaryNorm(boundaries=bounds, ncolors=256)
    h = axs[1].imshow(u_y.reshape(X.shape).T,
                      origin='lower',
                      extent=[torch.min(X), torch.max(
                          X), torch.min(Y), torch.max(Y)],
                      cmap='plasma',
                      norm=norm)
    plt.colorbar(h, ax=axs[1], fraction=0.046, pad=0.04)
    axs[1].set_xlabel(r'$x$ \ [mm]')
    axs[1].set_ylabel(r'$y$ \ [mm]')
    axs[1].set_title(r'$u_{y}$ \ [mm]')
    axs[1].set_aspect('equal')

    plt.show()


def display_F(metamodel, X, Y):
    ''' 
    Plot the different components of the deformation gradient tensor derived from `metamodel.model_u`

    Parameters
    ----------
    * **metamodel** (MetaModel): `metamodel` which embeds the displacement field to display
    * **X** (torch.FloatTensor): x-coordinates of points, sampled along a regular grid which covers the whole physical domain, on which is evaluated `metamodel.model_u`
    * **Y** (torch.FloatTensor): y-coordinates of points, sampled along a regular grid which covers the whole physical domain, on which is evaluated `metamodel.model_u`

    Notes
    -----
    * The gradient of `X` and `Y` should enabled, otherwise an error would be raised
    '''

    domain = torch.hstack((X.flatten().view(-1, 1), Y.flatten().view(-1, 1)))
    domain.requires_grad = True

    F = deformation_gradient(metamodel.model_u, domain)
    F_xx = F[:, 0].detach().numpy()
    F_xy = F[:, 1].detach().numpy()
    F_yx = F[:, 2].detach().numpy()
    F_yy = F[:, 3].detach().numpy()

    fig, axs = plt.subplots(2, 2, figsize=(15, 15))
    plt.subplots_adjust(wspace=0.4)

    bounds = np.linspace(np.min(F_xx), np.max(F_xx), 21)
    norm = colors.BoundaryNorm(boundaries=bounds, ncolors=256)
    h = axs[0, 0].imshow(F_xx.reshape(X.shape).T,
                         origin='lower',
                         extent=[torch.min(X), torch.max(
                             X), torch.min(Y), torch.max(Y)],
                         cmap='plasma',
                         norm=norm)
    axs[0, 0].set_xlabel(r'$x$ \ [mm]')
    axs[0, 0].set_ylabel(r'$y$ \ [mm]')
    axs[0, 0].set_title(r'$F_{xx}$')
    axs[0, 0].set_aspect('equal')
    plt.colorbar(h, ax=axs[0, 0], fraction=0.046, pad=0.04)

    bounds = np.linspace(np.min(F_xy), np.max(F_xy), 21)
    norm = colors.BoundaryNorm(boundaries=bounds, ncolors=256)
    h = axs[0, 1].imshow(F_xy.reshape(X.shape).T,
                         origin='lower',
                         extent=[torch.min(X), torch.max(
                             X), torch.min(Y), torch.max(Y)],
                         cmap='plasma',
                         norm=norm)
    axs[0, 1].set_xlabel(r'$x$ \ [mm]')
    axs[0, 1].set_ylabel(r'$y$ \ [mm]')
    axs[0, 1].set_title(r'$F_{xy}$')
    axs[0, 1].set_aspect('equal')
    plt.colorbar(h, ax=axs[0, 1], fraction=0.046, pad=0.04)

    bounds = np.linspace(np.min(F_yx), np.max(F_yx), 21)
    norm = colors.BoundaryNorm(boundaries=bounds, ncolors=256)
    h = axs[1, 0].imshow(F_yx.reshape(X.shape).T,
                         origin='lower',
                         extent=[torch.min(X), torch.max(
                             X), torch.min(Y), torch.max(Y)],
                         cmap='plasma',
                         norm=norm)
    axs[1, 0].set_xlabel(r'$x$ \ [mm]')
    axs[1, 0].set_ylabel(r'$y$ \ [mm]')
    axs[1, 0].set_title(r'$F_{yx}$')
    axs[1, 0].set_aspect('equal')
    plt.colorbar(h, ax=axs[1, 0], fraction=0.046, pad=0.04)

    bounds = np.linspace(np.min(F_yy), np.max(F_yy), 21)
    norm = colors.BoundaryNorm(boundaries=bounds, ncolors=256)
    h = axs[1, 1].imshow(F_yy.reshape(X.shape).T,
                         origin='lower',
                         extent=[torch.min(X), torch.max(
                             X), torch.min(Y), torch.max(Y)],
                         cmap='plasma',
                         norm=norm)
    axs[1, 1].set_xlabel(r'$x$ \ [mm]')
    axs[1, 1].set_ylabel(r'$y$ \ [mm]')
    axs[1, 1].set_title(r'$F_{yx}$')
    axs[1, 1].set_aspect('equal')
    plt.colorbar(h, ax=axs[1, 1], fraction=0.046, pad=0.04)

    plt.show()


def display_E(metamodel, X, Y, display_mesh=True, alpha_mesh=0.5):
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
    domain = torch.hstack((X.flatten().view(-1, 1), Y.flatten().view(-1, 1)))

    E_est = (metamodel.mesh_E.interpolation_Q4(
        domain, metamodel.E, metamodel.gridsize_E) * metamodel.E_ref).detach().numpy()

    bounds = np.linspace(np.min(E_est), np.max(E_est), 21)
    norm = colors.BoundaryNorm(boundaries=bounds, ncolors=256)
    fig, ax = plt.subplots()
    h = ax.imshow(E_est.reshape(X.shape).T,
                  cmap='jet',
                  norm=norm,
                  extent=[torch.min(X), torch.max(
                      X), torch.min(Y), torch.max(Y)],
                  origin='lower')
    ax.colorbar(h, ax=ax)
    ax.set_xlabel(r'$x$ \ [mm]')
    ax.set_ylabel(r'$y$ \ [mm]')
    ax.set_title(r'$E_{est}(x,y)$')
    ax.set_aspect('equal')

    plt.show()

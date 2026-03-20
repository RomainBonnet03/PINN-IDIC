# %% Library imports

import torch
import numpy as np
from package.Class_Mesh import Mesh
from package.Class_DIC import DIC

''' Physical constants '''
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
L = 4.39855e+01   # Longueur de la plaque
H = 37.4  # Hauteur de la plaque
e = 4.8  # epaisseur
image = '69'
Force = dic_image_load[image]
Fobs = Force / (L*e)
nu = 0.3  # Poisson ratio

# %% Loss functions


def epsilon(model_u, domain):
    """
    Compute the strain field derived from the displacement field `model_u` on the collocation points `domain`

    Parameters
    ----------
    * **model_u**: callable function which is an approximation of the displacement field

    * **domain** (torch.FloatTensor): collection of collocation points on which are evaluated the strain field. 
    The shape of `domain` is $(N_{col}, 2)$ with $N_{col}$ the number of collocation points.

    Returns
    -------
    * torch.FloatTensor: tensor of shape $(N_{col}, 3)$ whose columns correspond to a component of the linearised strain field $\varepsilon$:
        * column 0: $epsilon_{xx}$
        * column 1: $epsilon_{yy}$
        * column 2: $epsilon_{xy}$
    """
    u = model_u(domain)
    grad_u_x = torch.autograd.grad(u[:, 0], domain,
                                   grad_outputs=torch.ones_like(u[:, 0]),
                                   create_graph=True, retain_graph=True)[0]
    grad_u_y = torch.autograd.grad(u[:, 1], domain,
                                   grad_outputs=torch.ones_like(u[:, 1]),
                                   create_graph=True, retain_graph=True)[0]

    return torch.hstack((grad_u_x[:, 0].view(-1, 1),
                         grad_u_y[:, 1].view(-1, 1),
                         0.5*(grad_u_x[:, 1]+grad_u_y[:, 0]).view(-1, 1)))


def constitutive_law(metamodel, domain, domain_2_elt):
    """
    Derive the Cauchy stress tensor $\sigma$ from a displacement field, thanks to the constitutive law 

    Parameters
    ----------
    * **metamodel** (MetaModel): metamodel which embeds the displacement field from which the stress tensor is derived

    * **domain** (torch.FloatTensor): collection of collocation points on which are evaluated the stress tensor field. 
    The shape of `domain` is $(N_{col}, 2)$ with $N_{col}$ the number of collocation points. 

    Returns
    -------
    * torch.FloatTensor: tensor of shape $(N_{col}, 3)$ regrouping the components of the Cauchy tensor $\sigma$ for the $N_{col}$ collocation points.
        * column 0: $sigma_{xx}$
        * column 1: $sigma_{yy}$
        * column 2: $sigma_{xy}$
    """
    epsilon_tilde = epsilon(metamodel.model_u, domain)

    E = metamodel.E_ref * \
        metamodel.mesh_E.interpolation_T3(
            domain, domain_2_elt, metamodel.E)

    sigma_xx = E/(1-nu**2) * (epsilon_tilde[:, 0] + nu*epsilon_tilde[:, 1])
    sigma_yy = E/(1-nu**2) * (nu*epsilon_tilde[:, 0] + epsilon_tilde[:, 1])
    sigma_xy = E/(1+nu) * epsilon_tilde[:, 2]

    return torch.hstack((sigma_xx.view(-1, 1),
                         sigma_yy.view(-1, 1),
                         sigma_xy.view(-1, 1)))


def J_res(metamodel, domain):
    """
    Compute the residual of the local equilibrium equation ($\\mathrm{div}(\sigma)=0$), computed with the `metamodel.model_sigma` stress tensor.

    Parameters
    ----------    
    * **metamodel** (MetaModel): metamodel which embeds the stress tensor field `metamodel.model_sigma` for which the loss function is evaluated
    * **domain** (torch.FloatTensor): collection of collocation points on which are evaluated the stress tensor field. 
    The shape of `domain` is $(N_{col}, 2)$ with $N_{col}$ the number of collocation points. 

    Returns
    -------
    * float: normalized residual $\\frac{1}{N_{col}}\\sum_{i=1}^{N_{col}} \\|\\mathrm{div}\\big(\sigma(x_{col,i},~y_{col,i})\\big)\\|^2_2$
    """
    sigma_tilde = Fobs*metamodel.model_sigma(domain)
    grad_sigma_xx = torch.autograd.grad(sigma_tilde[:, 0], domain,
                                        grad_outputs=torch.ones_like(
                                            sigma_tilde[:, 0]),
                                        create_graph=True, retain_graph=True)[0]
    grad_sigma_yy = torch.autograd.grad(sigma_tilde[:, 1], domain,
                                        grad_outputs=torch.ones_like(
                                            sigma_tilde[:, 1]),
                                        create_graph=True, retain_graph=True)[0]
    grad_sigma_xy = torch.autograd.grad(sigma_tilde[:, 2], domain,
                                        grad_outputs=torch.ones_like(
                                            sigma_tilde[:, 2]),
                                        create_graph=True, retain_graph=True)[0]
    div_sigma = torch.hstack(((grad_sigma_xx[:, 0]+grad_sigma_xy[:, 1]).view(-1, 1),
                              (grad_sigma_xy[:, 0]+grad_sigma_yy[:, 1]).view(-1, 1)))

    return 1/domain.shape[0]*torch.norm(div_sigma, p=2)**2


def J_obs_F_u(metamodel, inputs):
    """
    Compute the loss function enforcing global equilibrium, expressing that any cross section of the specimen should transfer the same vertcial effort $F_{obs}$, 
    expressed in term of the stress tensor derived from `metamodel.model_u`.

    Parameters
    ---------- 
    * **metamodel** (MetaModel): metamodel which embeds the displacement field `metamodel.model_u` for which the loss function is evaluated
    * **inputs** (Inputs): `Inputs` instance which contains the $N_{hlines}$ cross sections $\\{\\Gamma_{i}\\}_{i=1}^{N_{hlines}}$, `Inputs.hlines`, of the specimen on which the loss function is evaluated

    Returns
    -------
    * float : normalized residual $\\frac{1}{N_{hlines}}\\sum_{i=1}^{N_{hlines}} \\bigg(\\int_{\\Gamma_i}C\\big(E\\big):\varepsilon\\cdot e_y\\cdot e_y - F_{obs}\\bigg)^2$
    """

    nbr_colloc_points_x, nbr_hlines = inputs.N_coloc_bc[0], inputs.nbr_hlines

    h_sigma_tilde = constitutive_law(
        metamodel, inputs.hlines_2, inputs.hlines_2_element)[:, 1]
    h_sigma_bool = (
        h_sigma_tilde * inputs.bool[:, 0]).reshape((nbr_colloc_points_x, nbr_hlines))
    h_sigma_dx = torch.multiply(
        h_sigma_bool[:-1, :], inputs.dx.reshape((nbr_colloc_points_x-1, nbr_hlines)))

    eval_h_integral = torch.sum(h_sigma_dx, axis=0)

    loss_hlines = torch.norm(eval_h_integral - Fobs*inputs.length, 2)**2
    result = (1/(nbr_hlines-1) * loss_hlines)

    return result


def J_BC(metamodel, inputs):
    """
    Compute the residual of the static boundary conditions, computed with the `metamodel.model_sigma` stress tensor

    Parameters
    ---------- 
    * **metamodel** (MetaModel): metamodel which embeds the stress tensor field `metamodel.model_sigma` for which the loss function is evaluated
    * **inputs** (Inputs): `Inputs` instance which contains the boundary collocation points `Inputs.top_BC`, `Inputs.bot_BC`, `Inputs.left_BC` and`Inputs.right_BC` on which the loss is evaluated

    Returns
    -------
    * **float**: Sum of the normalized loss for each static boundary condition
    """
    def normale_sur_ellipse(x, y, x_centre, y_centre, Rx, Ry):
        normal_vector = torch.hstack(
            ((x - x_centre).view(-1, 1)/Rx**2, (y-y_centre).view(-1, 1)/Ry**2))
        norm = torch.norm(normal_vector, dim=1)
        return torch.divide(- normal_vector, torch.hstack((norm.view(-1, 1), norm.view(-1, 1))))

    def normale_sur_gauche(x, y):
        normal_vector = torch.hstack(
            (inputs.coeff_directeur_gauche * torch.ones_like(x).view(-1, 1),
             torch.ones_like(x).view(-1, 1)))
        norm = torch.norm(normal_vector, dim=1)
        return torch.divide(normal_vector, torch.hstack((norm.view(-1, 1), norm.view(-1, 1))))

    def normale_sur_droite(x, y):
        normal_vector = torch.hstack(
            (-inputs.coeff_directeur_droite * torch.ones_like(x).view(-1, 1),
             torch.ones_like(x).view(-1, 1)))
        norm = torch.norm(normal_vector, dim=1)
        return torch.divide(normal_vector, torch.hstack((norm.view(-1, 1), norm.view(-1, 1))))

    def compute_normalized_stresses(which_normal, input_data, centres, radius, sigma_xx, sigma_xy, sigma_yy):
        if which_normal == 'ellipse':
            normal_vector = normale_sur_ellipse(
                input_data[:, 0].detach(), input_data[:,
                                                      1].detach(), centres[0], centres[1],
                radius[0], radius[1])
        elif which_normal == 'left':
            normal_vector = normale_sur_gauche(
                input_data[:, 0].detach(), input_data[:, 1].detach())
        elif which_normal == 'right':
            normal_vector = normale_sur_droite(
                input_data[:, 0].detach(), input_data[:, 1].detach())
        else:
            print('Wrong normal asked')

        sigma_xx = torch.multiply(sigma_xx, normal_vector[:, 0])
        sigma_xy = torch.multiply(sigma_xy, normal_vector[:, 1])
        sigma_yy = torch.multiply(sigma_yy, normal_vector[:, 1])
        sigma_yx = torch.multiply(sigma_xy, normal_vector[:, 0])
        return sigma_xx, sigma_xy, sigma_yy, sigma_yx

    # Compute stresses
    sigma_xx_left, sigma_yy_left, sigma_xy_left = torch.split(
        metamodel.model_sigma(inputs.left_BC)*Fobs, split_size_or_sections=1, dim=1)
    sigma_xx_right, sigma_yy_right, sigma_xy_right = torch.split(
        metamodel.model_sigma(inputs.right_BC)*Fobs, split_size_or_sections=1, dim=1)
    sigma_xx_nA, sigma_yy_nA, sigma_xy_nA = torch.split(
        metamodel.model_sigma(inputs.nA)*Fobs, split_size_or_sections=1, dim=1)
    sigma_xx_nB, sigma_yy_nB, sigma_xy_nB = torch.split(
        metamodel.model_sigma(inputs.nB)*Fobs, split_size_or_sections=1, dim=1)
    sigma_xx_nC, sigma_yy_nC, sigma_xy_nC = torch.split(
        metamodel.model_sigma(inputs.nC)*Fobs, split_size_or_sections=1, dim=1)
    sigma_xx_nD, sigma_yy_nD, sigma_xy_nD = torch.split(
        metamodel.model_sigma(inputs.nD)*Fobs, split_size_or_sections=1, dim=1)

    # Boundary conditions terms
    sigma_xx_left, sigma_xy_left, sigma_yy_left, sigma_yx_left = compute_normalized_stresses('left',
                                                                                             inputs.left_BC, None, None, sigma_xx_left, sigma_yy_left, sigma_xy_left)
    sigma_xx_right, sigma_xy_right, sigma_yy_right, sigma_yx_right = compute_normalized_stresses('right',
                                                                                                 inputs.right_BC, None, None, sigma_xx_right, sigma_yy_right, sigma_xy_right)
    j_bc_left = 1 / sigma_xx_left.shape[0] * (torch.norm(
        sigma_xx_left + sigma_xy_left, p=2)**2 + torch.norm(sigma_yy_left + sigma_yx_left, p=2)**2)
    j_bc_right = 1 / sigma_xx_right.shape[0] * (torch.norm(
        sigma_xx_right + sigma_xy_right, p=2)**2 + torch.norm(sigma_yy_right + sigma_yx_right, p=2)**2)

    centres = inputs.centres_cercles_rwc
    radius = inputs.radius_rwc

    # Process normal stresses and strains for each node
    sigma_xx_nA, sigma_xy_nA, sigma_yy_nA, sigma_yx_nA = compute_normalized_stresses('ellipse',
                                                                                     inputs.nA, centres[0, :], radius[0, :], sigma_xx_nA, sigma_xy_nA, sigma_yy_nA)
    sigma_xx_nB, sigma_xy_nB, sigma_yy_nB, sigma_yx_nB = compute_normalized_stresses('ellipse',
                                                                                     inputs.nB, centres[1, :], radius[1, :], sigma_xx_nB, sigma_xy_nB, sigma_yy_nB)
    sigma_xx_nC, sigma_xy_nC, sigma_yy_nC, sigma_yx_nC = compute_normalized_stresses('ellipse',
                                                                                     inputs.nC, centres[2, :], radius[2, :], sigma_xx_nC, sigma_xy_nC, sigma_yy_nC)
    sigma_xx_nD, sigma_xy_nD, sigma_yy_nD, sigma_yx_nD = compute_normalized_stresses('ellipse',
                                                                                     inputs.nD, centres[3, :], radius[3, :], sigma_xx_nD, sigma_xy_nD, sigma_yy_nD)

    # Compute j_bc for each node
    j_bc_nA = 1 / sigma_xx_nA.shape[0] * (torch.norm(
        sigma_xx_nA + sigma_xy_nA, p=2)**2 + torch.norm(sigma_yx_nA + sigma_yy_nA, p=2)**2)
    j_bc_nB = 1 / sigma_xx_nB.shape[0] * (torch.norm(
        sigma_xx_nB + sigma_xy_nB, p=2)**2 + torch.norm(sigma_yx_nB + sigma_yy_nB, p=2)**2)
    j_bc_nC = 1 / sigma_xx_nC.shape[0] * (torch.norm(
        sigma_xx_nC + sigma_xy_nC, p=2)**2 + torch.norm(sigma_yx_nC + sigma_yy_nC, p=2)**2)
    j_bc_nD = 1 / sigma_xx_nD.shape[0] * (torch.norm(
        sigma_xx_nD + sigma_xy_nD, p=2)**2 + torch.norm(sigma_yx_nD + sigma_yy_nD, p=2)**2)

    # Total boundary condition term
    j_bc = j_bc_left + j_bc_right + j_bc_nA + j_bc_nB + j_bc_nC + j_bc_nD
    return j_bc


def J_obs_F_sigma(metamodel, inputs):
    """
    Compute the loss function enforcing global equilibrium, expressing that any cross section of the specimen should transfer the same vertcial effort $F_{obs}$, 
    expressed in term of the `metamodel.model_sigma` stress tensor.

    Parameters
    ---------- 
    * **metamodel** (MetaModel): metamodel which embeds the stress tensor field `metamodel.model_sigma` for which the loss function is evaluated
    * **inputs** (Inputs): `Inputs` instance which contains the $N_{hlines}$ cross sections $\\{\\Gamma_{i}\\}_{i=1}^{N_{hlines}}$, `Inputs.hlines`, of the specimen on which the loss function is evaluated

    Returns
    -------
    * float : normalized residual $\\frac{1}{N_{hlines}}\\sum_{i=1}^{N_{hlines}} \\bigg(\\int_{\\Gamma_i}\sigma\\cdot e_y\\cdot e_y - F_{obs}\\bigg)^2$
    """

    nbr_colloc_points_x, nbr_hlines = inputs.N_coloc_bc[0], inputs.nbr_hlines

    h_sigma_tilde = Fobs*metamodel.model_sigma(inputs.hlines_2)[:, 1]
    h_sigma_bool = (
        h_sigma_tilde * inputs.bool[:, 0]).reshape((nbr_colloc_points_x, nbr_hlines))
    h_sigma_dx = torch.multiply(
        h_sigma_bool[:-1, :], inputs.dx.reshape((nbr_colloc_points_x-1, nbr_hlines)))

    eval_h_integral = torch.sum(h_sigma_dx, axis=0)

    loss_hlines = torch.norm(eval_h_integral - Fobs*inputs.length, 2)**2
    result = (1/(nbr_hlines-1) * loss_hlines)

    return result


def J_constitutive(metamodel, domain, domain_2_elt):
    """
    Compute the loss function for the error in constitutive law ($C(E):\varepsilon = \sigma$), between the stress tensor `metamodel.model_sigma` and the stress tensor derived from `metamodel.model_u`

    Parameters
    ---------- 
    * **metamodel** (MetaModel): metamodel which embeds the stress tensor field `metamodel.model_sigma` and the displacement field `metamodel.model_u` for which the loss function is evaluated
    * **domain** (torch.FloatTensor): collection of collocation points on which are evaluated the stress tensor field. 
    The shape of `domain` is $(N_{col}, 2)$ with $N_{col}$ the number of collocation points.

    Returns
    -------
    * float: normalized residual $\\frac{1}{N_{col}}\\sum_{i=1}^{N_{col}} \\|\sigma(x_{col,i},~y_{col,i}) - C\\big(E(x_{col,i},~y_{col,i})\\big):\varepsilon(x_{col,i},~y_{col,i})\\|^2_2$ 
    """
    sigma_tilde = Fobs*metamodel.model_sigma(domain)
    sigma_estimated = constitutive_law(metamodel, domain, domain_2_elt)

    relation_1 = sigma_tilde[:, 0] - sigma_estimated[:, 0]
    relation_2 = sigma_tilde[:, 1] - sigma_estimated[:, 1]
    relation_3 = sigma_tilde[:, 2] - sigma_estimated[:, 2]

    return 1/domain.shape[0] * (torch.norm(relation_1, p=2)**2 + torch.norm(relation_2, p=2)**2 + torch.norm(relation_3, p=2)**2)


def Tikhonov_E(metamodel, order=0):
    if metamodel.E.numel() == 1:
        return torch.zeros(1)
    if order == 0:
        return 1/metamodel.mesh_E.nb_nodes * torch.norm(metamodel.E * metamodel.E_ref - metamodel.E_solution, p=1)
    elif order == 1:
        return 1/metamodel.mesh_E.nb_nodes * torch.matmul(metamodel.E, torch.matmul(metamodel.L_dense, metamodel.E))
    elif order == 2:
        LE = torch.matmul(metamodel.L_dense, metamodel.E)
        return 1/metamodel.mesh_E.nb_nodes * torch.norm(LE, p=2)

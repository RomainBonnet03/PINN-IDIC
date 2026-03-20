# %% Library imports

import torch
import numpy as np
from package.Class_Mesh import Mesh
from package.Class_DIC import DIC

''' Constants'''
Fobs = torch.tensor([50.])  # traction effort in MPa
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


def constitutive_law(metamodel, domain):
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
        metamodel.mesh_E.interpolation_Q4(
            domain, metamodel.E, metamodel.gridsize_E)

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
    length = inputs.x_variable_max - inputs.x_variable_min

    dx = length / (nbr_colloc_points_x - 1)

    h_sigma_tilde = constitutive_law(metamodel, inputs.hlines)[:, 1]

    eval_h_integral = torch.sum(h_sigma_tilde.reshape(
        (nbr_hlines, nbr_colloc_points_x)), axis=1)*dx

    loss_hlines = torch.norm(eval_h_integral - Fobs*length, 2)**2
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
    sigma_top = Fobs*metamodel.model_sigma(inputs.top_BC)
    sigma_bottom = Fobs*metamodel.model_sigma(inputs.bottom_BC)
    sigma_left = Fobs*metamodel.model_sigma(inputs.left_BC)
    sigma_right = Fobs*metamodel.model_sigma(inputs.right_BC)

    loss_top = torch.norm(sigma_top[:, 1:] - torch.tensor([Fobs, 0.]), 2)**2
    loss_bottom = torch.norm(
        sigma_bottom[:, 1:] - torch.tensor([Fobs, 0.]), 2)**2
    loss_left = torch.norm(sigma_left[:, ::2] - torch.tensor([0., 0.]), 2)**2
    loss_right = torch.norm(sigma_right[:, ::2] - torch.tensor([0., 0.]), 2)**2

    result = (1/inputs.left_BC.shape[0]*loss_left +
              1/inputs.right_BC.shape[0]*loss_right +
              1/inputs.top_BC.shape[0]*loss_top +
              1/inputs.bottom_BC.shape[0]*loss_bottom)

    return result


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
    length = inputs.x_variable_max - inputs.x_variable_min

    dx = length / (nbr_colloc_points_x - 1)

    h_sigma_tilde = Fobs*metamodel.model_sigma(inputs.hlines)[:, 1]
    eval_h_integral = torch.sum(h_sigma_tilde.reshape(
        (nbr_hlines, nbr_colloc_points_x)), axis=1)*dx

    loss_hlines = torch.norm(eval_h_integral - Fobs*length, 2)**2
    result = (1/(nbr_hlines-1) * loss_hlines)

    return result


def J_constitutive(metamodel, domain):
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
    sigma_estimated = constitutive_law(metamodel, domain)

    relation_1 = sigma_tilde[:, 0] - sigma_estimated[:, 0]
    relation_2 = sigma_tilde[:, 1] - sigma_estimated[:, 1]
    relation_3 = sigma_tilde[:, 2] - sigma_estimated[:, 2]

    return 1/domain.shape[0] * (torch.norm(relation_1, p=2)**2 + torch.norm(relation_2, p=2)**2 + torch.norm(relation_3, p=2)**2)

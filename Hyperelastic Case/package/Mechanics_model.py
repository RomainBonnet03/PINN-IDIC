# %% Library imports

import torch

# %%
''' Constants'''
Fobs = torch.tensor([2.5])  # traction effort in MPa
nu = 0.3  # Poisson ratio

# %% Loss functions


def deformation_gradient(model_u, domain: torch.FloatTensor) -> torch.FloatTensor:
    """
    Compute the strain field derived from the displacement field `model_u` on the collocation points `domain`

    Parameters
    ----------
    * **model_u**: callable function which is an approximation of the displacement field

    * **domain** (torch.FloatTensor): collection of collocation points on which are evaluated the strain field. 
    The shape of `domain` is $(N_{col}, 2)$ with $N_{col}$ the number of collocation points.

    Returns
    -------
    * torch.FloatTensor: tensor of shape $(N_{col}, 4)$ whose columns correspond to a component of the deformation gradient $F$:
        * column 0: $F_{xx}$
        * column 1: $F_{xy}$
        * column 2: $F_{yx}$
        * column 3: $F_{yy}$
    """
    u = model_u(domain)
    grad_u_x = torch.autograd.grad(u[:, 0], domain,
                                   grad_outputs=torch.ones_like(u[:, 0]),
                                   create_graph=True, retain_graph=True)[0]
    grad_u_y = torch.autograd.grad(u[:, 1], domain,
                                   grad_outputs=torch.ones_like(u[:, 1]),
                                   create_graph=True, retain_graph=True)[0]

    return torch.hstack((grad_u_x[:, 0].view(-1, 1)+torch.tensor([1]),
                         grad_u_x[:, 1].view(-1, 1),
                         grad_u_y[:, 0].view(-1, 1),
                         grad_u_y[:, 1].view(-1, 1)+torch.tensor([1])))


def green_deformation(F: torch.FloatTensor) -> torch.FloatTensor:
    """
    Compute the right Green deformation tensor $C = FF^T$ from a deformation gradient $F$.

    Parameters
    ----------
    * **F** (torch.FloatTensor): tensor of shape $(N_{col},4)$ regrouping the components of the deformation gradient $F$ for $N_{col}$ collocation points

    Returns
    -------
    * torch.FloatTensor: tensor of shape $(N_{col},4)$ regrouping the components of the right Green deformation tensor the for $N_{col}$ collocation points
    """
    C = torch.zeros_like(F)
    C[:, 0] = F[:, 0]**2 + F[:, 2]**2
    C[:, 1] = F[:, 0]*F[:, 1] + F[:, 2]*F[:, 3]
    C[:, 2] = F[:, 0]*F[:, 1] + F[:, 2]*F[:, 3]
    C[:, 3] = F[:, 1]**2 + F[:, 3]**2
    return C


def constitutive_law(metamodel, domain: torch.FloatTensor) -> torch.FloatTensor:
    """
    Derive the 1st Piola-Kirchoff stress tensor from a displacement field, thanks to the constitutive law 

    Parameters
    ----------
    * **metamodel** (MetaModel): metamodel which embeds the displacement field from which the stress tensor is derived

    * **domain** (torch.FloatTensor): collection of collocation points on which are evaluated the stress tensor field. 
    The shape of `domain` is $(N_{col}, 2)$ with $N_{col}$ the number of collocation points. 

    Returns
    -------
    * torch.FloatTensor: tensor of shape $(N_{col}, 4)$ regrouping the components of the 1st Piola-Kirchoff tensor P for the $N_{col}$ collocation points.
        * column 0: $P_{xx}$
        * column 1: $P_{xy}$
        * column 2: $P_{yx}$
        * column 3: $P_{yy}$    
    """
    E_eval = metamodel.mesh_E.interpolation_Q4(
        domain, metamodel.E, metamodel.gridsize_E) * metamodel.E_ref
    mu = E_eval / (2*(1+nu))
    lmbda = E_eval * nu / ((1+nu) * (1-2*nu))

    F = deformation_gradient(metamodel.model_u, domain)

    # Only the diagonal of the right Green deformation tensor are needed
    C_xx = F[:, 0]**2 + F[:, 2]**2
    C_yy = F[:, 1]**2 + F[:, 3]**2

    Ic = C_xx + C_yy  # Invariant of the Green deformation tensor
    J = F[:, 0] * F[:, 3] - F[:, 2] * F[:, 1]  # Jacobian of the transformation

    # Strain energy W for Neo-Hookean law
    psi = (mu/2) * (Ic-3) - mu * torch.log(J) + (lmbda / 2) * torch.log(J) ** 2

    # 1st Piola-Kirchoff stress tensor derived from W
    P = torch.autograd.grad(psi, F, grad_outputs=torch.ones_like(F[:, 0]),
                            retain_graph=True, create_graph=True)[0]

    return P


def J_res(metamodel, domain: torch.FloatTensor) -> float:
    """
    Compute the residual of the local equilibrium equation ($\\mathrm{div}(P)=0$), computed with the `metamodel.model_P` stress tensor.

    Parameters
    ----------    
    * **metamodel** (MetaModel): metamodel which embeds the stress tensor field `metamodel.model_P` for which the loss function is evaluated
    * **domain** (torch.FloatTensor): collection of collocation points on which are evaluated the stress tensor field. 
    The shape of `domain` is $(N_{col}, 2)$ with $N_{col}$ the number of collocation points. 

    Returns
    -------
    * float: normalized residual $\\frac{1}{N_{col}}\\sum_{i=1}^{N_{col}} \\|\\mathrm{div}\\big(P(x_{col,i},~y_{col,i})\\big)\\|^2_2$
    """

    P_tilde = Fobs * metamodel.model_P(domain)
    grad_P_xx = torch.autograd.grad(P_tilde[:, 0], domain,
                                    grad_outputs=torch.ones_like(
                                        P_tilde[:, 0]),
                                    create_graph=True, retain_graph=True)[0]
    grad_P_xy = torch.autograd.grad(P_tilde[:, 1], domain,
                                    grad_outputs=torch.ones_like(
                                        P_tilde[:, 1]),
                                    create_graph=True, retain_graph=True)[0]
    grad_P_yx = torch.autograd.grad(P_tilde[:, 2], domain,
                                    grad_outputs=torch.ones_like(
                                        P_tilde[:, 2]),
                                    create_graph=True, retain_graph=True)[0]
    grad_P_yy = torch.autograd.grad(P_tilde[:, 3], domain,
                                    grad_outputs=torch.ones_like(
                                        P_tilde[:, 3]),
                                    create_graph=True, retain_graph=True)[0]
    div_P = torch.hstack(((grad_P_xx[:, 0]+grad_P_xy[:, 1]).view(-1, 1),
                          (grad_P_yx[:, 0]+grad_P_yy[:, 1]).view(-1, 1)))

    return 1/domain.shape[0]*torch.norm(div_P, p=2)**2


def J_BC(metamodel, inputs) -> float:
    """
    Compute the residual of the static boundary conditions, computed with the `metamodel.model_P` stress tensor

    Parameters
    ---------- 
    * **metamodel** (MetaModel): metamodel which embeds the stress tensor field `metamodel.model_P` for which the loss function is evaluated
    * **inputs** (Inputs): `Inputs` instance which contains the boundary collocation points `Inputs.top_BC`, `Inputs.bot_BC`, `Inputs.left_BC` and`Inputs.right_BC` on which the loss is evaluated

    Returns
    -------
    * **float**: Sum of the normalized loss for each static boundary condition
    """

    # Evaluation of the metamodel.model_P stress tensor
    P_left = Fobs*metamodel.model_P(inputs.left_BC)
    P_right = Fobs*metamodel.model_P(inputs.right_BC)
    P_top = Fobs*metamodel.model_P(inputs.top_BC)
    P_bot = Fobs*metamodel.model_P(inputs.bottom_BC)

    # The boundary condition are written in the domain of reference
    # For this purpose we use the pull-back operation
    F_left = deformation_gradient(metamodel.model_u, inputs.left_BC)
    F_right = deformation_gradient(metamodel.model_u, inputs.right_BC)
    F_top = deformation_gradient(metamodel.model_u, inputs.top_BC)
    F_bot = deformation_gradient(metamodel.model_u, inputs.bottom_BC)

    signe = torch.hstack((torch.ones(P_left.shape[0]).view(-1, 1),
                          -torch.ones(P_left.shape[0]).view(-1, 1)))
    loss_left = torch.norm(P_left[:, [0, 2]] -
                           Fobs * signe * F_left[:, [3, 2]], 2)**2

    signe = torch.hstack((torch.ones(P_right.shape[0]).view(-1, 1),
                          -torch.ones(P_right.shape[0]).view(-1, 1)))
    loss_right = torch.norm(
        P_right[:, [0, 2]] - Fobs * signe * F_right[:, [3, 2]], 2)**2

    signe = torch.hstack((-torch.ones(P_top.shape[0]).view(-1, 1),
                          torch.ones(P_top.shape[0]).view(-1, 1)))
    loss_top = torch.norm(
        P_top[:, [1, 3]] - Fobs * signe * F_top[:, [1, 0]], 2)**2
    signe = torch.hstack((-torch.ones(P_bot.shape[0]).view(-1, 1),
                          torch.ones(P_bot.shape[0]).view(-1, 1)))
    loss_bot = torch.norm(
        P_bot[:, [1, 3]] - Fobs * signe * F_bot[:, [1, 0]], 2)**2

    result = (1/inputs.left_BC.shape[0]*loss_left +
              1/inputs.right_BC.shape[0]*loss_right +
              1/inputs.top_BC.shape[0]*loss_top +
              1/inputs.bottom_BC.shape[0]*loss_bot)

    return result


def J_obs_F_P(metamodel, inputs) -> float:
    """
    Compute the loss function enforcing global equilibrium, expressing that any cross section of the specimen should transfer the same vertcial effort $F_{obs}$, 
    expressed in term of the `metamodel.model_P` stress tensor.

    Parameters
    ---------- 
    * **metamodel** (MetaModel): metamodel which embeds the stress tensor field `metamodel.model_P` for which the loss function is evaluated
    * **inputs** (Inputs): `Inputs` instance which contains the $N_{hlines}$ cross sections $\\{\\Gamma_{i}\\}_{i=1}^{N_{hlines}}$, `Inputs.hlines`, of the specimen on which the loss function is evaluated

    Returns
    -------
    * float : normalized residual $\\frac{1}{N_{hlines}}\\sum_{i=1}^{N_{hlines}} \\bigg(\\int_{\\Gamma_i}P\\cdot e_y\\cdot e_y - F_{obs}\\bigg)^2$
    """
    nbr_colloc_points_x, nbr_hlines = inputs.N_coloc_bc[0], inputs.nbr_hlines
    length = inputs.x_variable_max - inputs.x_variable_min

    dx = length / (nbr_colloc_points_x - 1)

    h_sigma_tilde = Fobs * \
        metamodel.model_P(inputs.hlines)[:, 3]
    eval_h_integral = torch.sum(h_sigma_tilde.reshape(
        (nbr_hlines, nbr_colloc_points_x)), axis=1)*dx

    loss_hlines = torch.norm(eval_h_integral - Fobs*length, 2)**2
    result = (1/(nbr_hlines-1) * loss_hlines)

    return result


def J_constitutive(metamodel, domain: torch.FloatTensor) -> float:
    """
    Compute the loss function for the error in constitutive law ($\\frac{\\partial \\mathcal{W}(E)}{\\partial F} = P$), between the stress tensor `metamodel.model_P` and the stress tensor derived from `metamodel.model_u`

    Parameters
    ---------- 
    * **metamodel** (MetaModel): metamodel which embeds the stress tensor field `metamodel.model_P` and the displacement field `metamodel.model_u` for which the loss function is evaluated
    * **domain** (torch.FloatTensor): collection of collocation points on which are evaluated the stress tensor field. 
    The shape of `domain` is $(N_{col}, 2)$ with $N_{col}$ the number of collocation points.

    Returns
    -------
    * float: normalized residual $\\frac{1}{N_{col}}\\sum_{i=1}^{N_{col}} \\|P(x_{col,i},~y_{col,i}) - \\frac{\\partial \\mathcal{W}(E)}{\\partial F}(x_{col,i},~y_{col,i})\\|^2_2$ 
    """
    P_estimated = constitutive_law(metamodel, domain)
    P_tilde = Fobs * metamodel.model_P(domain)

    relation_1 = P_tilde[:, 0] - P_estimated[:, 0]
    relation_2 = P_tilde[:, 1] - P_estimated[:, 1]
    relation_3 = P_tilde[:, 2] - P_estimated[:, 2]
    relation_4 = P_tilde[:, 3] - P_estimated[:, 3]

    return 1/domain.shape[0] * (torch.norm(relation_1, p=2)**2
                                + torch.norm(relation_2, p=2)**2
                                + torch.norm(relation_3, p=2)**2
                                + torch.norm(relation_4, p=2)**2)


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
    * float : normalized residual $\\frac{1}{N_{hlines}}\\sum_{i=1}^{N_{hlines}} \\bigg(\\int_{\\Gamma_i}\\frac{\\partial\\mathcal{W}}{\\partial F}\\cdot e_y\\cdot e_y - F_{obs}\\bigg)^2$
    """
    nbr_colloc_points_x, nbr_hlines = inputs.N_coloc_bc[0], inputs.nbr_hlines
    length = inputs.x_variable_max - inputs.x_variable_min

    dx = length / (nbr_colloc_points_x - 1)

    h_sigma_tilde = constitutive_law(
        metamodel, inputs.hlines)[:, 3]
    eval_h_integral = torch.sum(h_sigma_tilde.reshape(
        (nbr_hlines, nbr_colloc_points_x)), axis=1)*dx

    loss_hlines = torch.norm(eval_h_integral - Fobs*length, 2)**2
    result = (1/(nbr_hlines-1) * loss_hlines)

    return result

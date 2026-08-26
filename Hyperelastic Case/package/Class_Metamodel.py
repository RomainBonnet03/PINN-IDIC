import torch
import torch.nn as nn
import numpy as np
import package.Mechanics_model as Mechanics_model
from package.Class_Mesh import create_Q4


class MetaModel():
    """
    Regroups the displacement field `multilevel_u` (`MultiLevelPINN` instance), the stress tensor `model_P` (`PINN` instance) and the Young's modulus distribution `model.E`,
    and manages their training (initialization and fixed-point)
    """

    def __init__(self, device: torch.device, inputs,
                 model_P,
                 multilevel_u,
                 E_ref: float, gridsize_E: list[int] = [10, 10],
                 dic_model=None,
                 seed: int = None,
                 Efunc=None,
                 max_iter_saved: int = 10**6):
        """
        Initialize a `MetaModel` instance.

        Parameters
        ----------
        * **device** (torch.device): device on which are stored the `PINN` and `Inputs` instances

        * **inputs** (Inputs): `Inputs` instance which contains all the geometrical information of the model as well as the collocation points

        * **model_P** (PINN): 1st Piola-Kirchoff stress tensor

        * **multilevel_u** (MultiLevelPINN): Displacement field

        * **E_ref** (float): Normalization factor for the Young's modulus, generally set as its nominal value

        * **gridsize_E** (list[int], optional): $[N_x, N_y]$ specifies the grid size of the quad-bilinear regular mesh used to discretize `E`. Defaults to `[10,10]`.

        * **dic_model** (DIC): `DIC` instance, containing all the variables and functions to perform DIC for the initialization and training of the displacement.

        * **seed** (int, optional): Impose the seed for reproductibility. Defaults to None.

        * **Efunc** (optional): Young's modulus distribution of reference, if known. Defaults to None.

        * **max_iter_saved** (int, optional): Maximum number of optimization iterations that will stored in the metamodel. Defaults to 10**6
        """

        # Seed for initialization reproductibility
        if seed is not None:
            torch.manual_seed(seed)

        self.device = device  # Device specification
        self.inputs = inputs

        self.multilevel_u = multilevel_u

        self.model_P = model_P

        self.E_ref = E_ref
        self.E = torch.ones((gridsize_E[0]+1)*(gridsize_E[1]+1)).to(device)
        self.E.requires_grad = True

        self.dic_model = dic_model
        # Create the mesh for the interpolation for E
        self.mesh_E = create_Q4(extent=[inputs.x_variable_min,
                                        inputs.x_variable_max,
                                        inputs.y_variable_min,
                                        inputs.y_variable_max],
                                grid_size=gridsize_E)
        self.gridsize_E = gridsize_E
        self.Efunc = Efunc
        if not (Efunc is None):
            self.E_solution = Efunc(self.mesh_E.nodes)

        # Lists initialization
        self.list_J_train = torch.zeros((7, max_iter_saved))
        print('Mémoire allouée à la sauvegarde des itérations: {:.3e} Mb'.format(
            self.list_J_train.element_size() * self.list_J_train.nelement() / 10**6))

        self.list_E_matrix = []

        self.__iter = 0

        # normalization factor for each loss function
        self.__normalized_losses = {'res': torch.tensor(np.inf).to(self.device),
                                    'DIC': torch.tensor(np.inf).to(self.device),
                                    'obs_F_u': torch.tensor(np.inf).to(self.device),
                                    'BC': torch.tensor(np.inf).to(self.device),
                                    'obs_F_P': torch.tensor(np.inf).to(self.device),
                                    'constitutive': torch.tensor(np.inf).to(self.device)}

        # weights associated to each loss function
        self.__lambdas = {'res': 1, 'DIC': 1, 'obs_F_u': 1,
                          'BC': 1, 'obs_F_P': 1, 'constitutive': 1}

    def model_u(self, domain: torch.FloatTensor) -> torch.FloatTensor:
        """
        Evaluate `multilevel_u` (`MultiLevelPINN` instance) output, when it is assembled with all levels, over all subdomains.

        Equivalent to `multilevel_u.u_domain(domain, bool_detach = False)`.

        Parameters
        ----------
        * **domain** (torch.FloatTensor): collocation points on which is evaluated the `MultiLevelPINN` instance

        Returns
        -------
        * torch.FloatTensor: the evaluated displacement field for each collocation points
        """
        res = 0

        alpha_0 = self.multilevel_u.shape_fncts[0](domain)
        alpha_1 = self.multilevel_u.shape_fncts[1](domain)

        # Level 0
        u_0_0 = self.multilevel_u.models_u['0,0'](domain)
        u_1_0 = self.multilevel_u.models_u['1,0'](domain)

        res += alpha_0*u_0_0 + alpha_1*u_1_0

        # Level 1
        scale_0_1 = self.multilevel_u.scale_factors['0,1']
        scale_1_1 = self.multilevel_u.scale_factors['1,1']

        u_0_1 = self.multilevel_u.models_u['0,1'](domain)
        u_1_1 = self.multilevel_u.models_u['1,1'](domain)

        res += scale_0_1 * alpha_0 * u_0_1 + scale_1_1 * alpha_1 * u_1_1

        return res

    def initialization_displacement(self, pixel_train: torch.FloatTensor,
                                    I_0_sub: torch.FloatTensor,
                                    I_t_sub: torch.FloatTensor,
                                    nb_iter_level: dict):
        """
        Peform the initialization of the displacement field by iteratively solving the DIC problem for each additional Fourier level.

        Parameters
        ----------
        * **pixel_train** (torch.FloatTensor): pixels on which is evaluated the grey-level residual. Tensor of shape $(N_{pix},2)$ 
        with $N_{pix}$ the total number of training pixels. Let us emphasize that `pixel_train` is a subset of `dic_model.pixel_grid`. 

        * **I_0_sub** (torch.FloatTensor): `dic_model.I_0` restricted to `pixel_train`. 

        * **I_t_sub** (torch.FloatTensor): `dic_model.I_t` restricted to `pixel_train`. 

        * **nb_iter_level** (dict): dictionary whose keys are of the form 'i', with i denoting the index of a Fourier level. The corresponding value is the number of iterations
        performed for solving the DIC problem for the displacement field with the associated number of Fourier levels. 

        Examples
        --------
        Let's say `multilevel_u` is 2-level deep (i.e. `multilevel_u.nb_FFlevel = 2`) and you want to initialize it using pinned version, 
        by a factor 4, of `dic_model.I_0` and `dic_model.I_t` for computational cost reasons:
        >>> I_0_sub = dic_model.I_0[::4,:][:,::4]
        >>> I_t_sub = dic_model.I_t[::4,:][:,::4]
        >>> pixel_train = dic_model.pixel_grid[::4]
        >>> nb_iter_level = {'0': 1000, # number of iterations for the 1st level
        ...                 '1': 2000} # number of iterations for the 2nd level
        >>> metamodel.initialization_displacement(pixel_train, 
        ...                                         I_0_sub,
        ...                                         I_t_sub,
        ...                                         nb_iter_level)
        """
        self.__lambdas = {'res': 0, 'DIC': 1, 'obs_F_u': 0,
                          'BC': 0, 'obs_F_P': 0, 'constitutive': 0}

        ###############################################
        # Normalization of losses if not done already #
        ###############################################

        if self.__normalized_losses['DIC'] == np.inf:
            self.__normalized_losses['DIC'] = self.dic_model.loss_DIC(
                pixel_train, I_0_sub, I_t_sub, self.model_u).detach().clone()

        ###############################
        # Helper functions definition #
        ###############################

        def J(model_u):
            # return self.__lambdas['DIC'] * 1/self.__normalized_losses['DIC'] * self.dic_model.loss_DIC(pixel_train, I_0_sub, I_t_sub, model_u)
            return self.dic_model.loss_DIC(pixel_train, I_0_sub, I_t_sub, model_u)

        def gradient_descent(model_u):
            def closure():
                optimizer.zero_grad()

                self.J_train = J(model_u)
                self.list_J_train[2, self.__iter] = self.J_train.detach()
                self.list_J_train[0, self.__iter] = self.J_train.detach()
                self.J_train.backward(retain_graph=True)

                self.__iter += 1

                return self.J_train

            optimizer.step(closure)

        ################
        # Optimization #
        ################

        def u_0(domain):
            alpha_0 = self.multilevel_u.shape_fncts[0](domain)
            alpha_1 = self.multilevel_u.shape_fncts[1](domain)
            u_0_0 = self.multilevel_u.models_u['0,0'](domain)
            u_1_0 = self.multilevel_u.models_u['1,0'](domain)

            return alpha_0 * u_0_0 + alpha_1 * u_1_0

        optimizer = torch.optim.Adam(list(self.multilevel_u.models_u['0,0'].parameters()) +
                                     list(
                                         self.multilevel_u.models_u['1,0'].parameters()),
                                     lr=1e-3)
        nb_iter = nb_iter_level['0']
        for epoch in range(nb_iter):
            gradient_descent(u_0)
            print("Epoch: ", epoch+1, "/", nb_iter,
                  " Loss: ", self.J_train.item())

        scale_1 = torch.mean(
            torch.abs(u_0(self.dic_model.from_px_2_rwc(pixel_train))[:, 1].detach()))/10

        self.multilevel_u.scale_factors['0,1'] = scale_1
        self.multilevel_u.scale_factors['1,1'] = scale_1

        def u_1(domain):
            alpha_0 = self.multilevel_u.shape_fncts[0](domain)
            alpha_1 = self.multilevel_u.shape_fncts[1](domain)
            u_0_1 = self.multilevel_u.models_u['0,1'](domain)
            u_1_1 = self.multilevel_u.models_u['1,1'](domain)

            return u_0(domain).detach() + scale_1 * (alpha_0 * u_0_1 + alpha_1 * u_1_1)

        optimizer = torch.optim.Adam(list(self.multilevel_u.models_u['0,1'].parameters()) +
                                     list(
                                         self.multilevel_u.models_u['1,1'].parameters()),
                                     lr=1e-3)
        nb_iter = nb_iter_level['1']
        for epoch in range(nb_iter):
            gradient_descent(u_1)
            print("Epoch: ", epoch+1, "/", nb_iter,
                  " Loss: ", self.J_train.item())

    def initialize_P(self, lambdas: dict = {'res': 1, 'DIC': 0, 'obs_F_u': 0, 'BC': 1, 'obs_F_P': 1, 'constitutive': 1}, nb_iter: int = 1000):
        """
        Peform the initialization of the stress tensor.

        Parameters
        ----------
        * **lambdas** (dict, optional): hyper-parameter weightening each loss function. Defaults to `{'res': 1, 'obs': 0, 'obs_F_u': 0, 'BC': 1, 'obs_F_P': 1, 'constitutive': 1}`.

        * **nb_iter** (int, optional): number of iteration performed during the initialization. Defaults to `100`.
        """
        self.__lambdas = lambdas

        ###############################################
        # Normalization of losses if not done already #
        ###############################################

        if self.__normalized_losses['res'] == np.inf:
            self.__normalized_losses['res'] = Mechanics_model.J_res(
                self, self.inputs.train).detach().clone()
        if self.__normalized_losses['BC'] == np.inf:
            self.__normalized_losses['BC'] = Mechanics_model.J_BC(
                self, self.inputs).detach().clone()
        if self.__normalized_losses['obs_F_P'] == np.inf:
            self.__normalized_losses['obs_F_P'] = Mechanics_model.J_obs_F_P(
                self, self.inputs).detach().clone()
        if self.__normalized_losses['constitutive'] == np.inf:
            self.__normalized_losses['constitutive'] = Mechanics_model.J_constitutive(
                self, self.inputs.train).detach().clone()

        ###############################
        # Helper functions definition #
        ###############################

        def J():
            return (self.__lambdas['res'] * 1/self.__normalized_losses['res'] * Mechanics_model.J_res(
                self, self.inputs.train),
                self.__lambdas['BC'] * 1/self.__normalized_losses['BC'] * Mechanics_model.J_BC(
                self, self.inputs),
                self.__lambdas['obs_F_P'] * 1/self.__normalized_losses['obs_F_P'] *
                Mechanics_model.J_obs_F_P(
                self, self.inputs),
                self.__lambdas['constitutive'] * 1/self.__normalized_losses['constitutive'] *
                Mechanics_model.J_constitutive(
                self, self.inputs.train))

        def gradient_descent():
            def closure():
                optimizer.zero_grad()

                loss = J()
                self.list_J_train[1, self.__iter] = loss[0].detach()
                self.list_J_train[4, self.__iter] = loss[1].detach()
                self.list_J_train[5, self.__iter] = loss[2].detach()
                self.list_J_train[6, self.__iter] = loss[3].detach()
                self.J_train = sum(loss)
                self.list_J_train[0, self.__iter] = self.J_train.detach()
                self.J_train.backward(retain_graph=True)

                self.__iter += 1

                return self.J_train

            optimizer.step(closure)

        ################
        # Optimization #
        ################

        optimizer = torch.optim.Adam(self.model_P.parameters(), lr=1e-3)

        for epoch in range(nb_iter):
            gradient_descent()
            print("Epoch: ", epoch+1, "/", nb_iter,
                  " Loss: ", self.J_train.item())

    def fixed_point(self,
                    pixel_train: torch.FloatTensor,
                    I_0_sub: torch.FloatTensor,
                    I_t_sub: torch.FloatTensor,
                    lambdas: dict,
                    nb_steps: int = 10,
                    nb_iter_per_step: list[int] = [50, 50, 50, 50]):
        """
        Perform the fixed-point step

        Parameters
        ----------
        * **pixel_train** (torch.FloatTensor): pixels on which is evaluated the grey-level residual. Tensor of shape $(N_{pix},2)$ 
        with $N_{pix}$ the total number of training pixels. Let us emphasize that `pixel_train` is a subset of `dic_model.pixel_grid`. 

        * **I_0_sub** (torch.FloatTensor): `dic_model.I_0` restricted to `pixel_train`. 

        * **I_t_sub** (torch.FloatTensor): `dic_model.I_t` restricted to `pixel_train`. 

        * **lambdas** (dict): hyper-parameter weightening each loss function.

        * **nb_steps** (int, optional): number of fixed-point steps. Defaults to `10`.

        * **nb_iter_per_step** (list[int], optional): Takes the form `nb_iter_per_step = [n_iter_E_Adam, n_iter_E_LBFGS, n_iter_P, n_iter_u]`. Each fixed-point step then consists of four phases: 
                - identification of `metamodel.E` with Adam over `n_iter_E_Adam` iterations, 
                - refinement of `metamodel.E` with LBFGS over `n_iter_E_LBFGS` iterations, 
                - update of `metamodel.model_P` over `n_iter_P` iterations
                - update of `metamodel.multilevel_u` over `n_iter_u` iterations

        """
        ###############################################
        # Normalization of losses if not done already #
        ###############################################

        if self.__normalized_losses['DIC'] == np.inf:
            self.__normalized_losses['DIC'] = self.dic_model.loss_DIC(
                pixel_train, I_0_sub, I_t_sub, self.model_u).detach().clone()
        if self.__normalized_losses['res'] == np.inf:
            self.__normalized_losses['res'] = Mechanics_model.J_res(
                self, self.inputs.train).detach().clone()
        if self.__normalized_losses['BC'] == np.inf:
            self.__normalized_losses['BC'] = Mechanics_model.J_BC(
                self, self.inputs).detach().clone()
        if self.__normalized_losses['obs_F_P'] == np.inf:
            self.__normalized_losses['obs_F_P'] = Mechanics_model.J_obs_F_P(
                self, self.inputs).detach().clone()
        if self.__normalized_losses['constitutive'] == np.inf:
            self.__normalized_losses['constitutive'] = Mechanics_model.J_constitutive(
                self, self.inputs.train).detach().clone()
        if self.__normalized_losses['obs_F_u'] == np.inf:
            self.__normalized_losses['obs_F_u'] = Mechanics_model.J_obs_F_u(
                self, self.inputs).detach().clone()

        ###############################
        # Helper functions definition #
        ###############################

        def model_u_DIC(domain):
            """_summary_
            Assemble the displacement field but only the graph of the last level is kept. This model is used for the DIC loss function.

            Args:
                domain (torch.tensor): collocation points on which is evaluated the assembled function
            """
            res = 0

            alpha_0 = self.multilevel_u.shape_fncts[0](domain)
            alpha_1 = self.multilevel_u.shape_fncts[1](domain)

            # Level 0
            u_0_0 = self.multilevel_u.models_u['0,0'](domain)
            u_1_0 = self.multilevel_u.models_u['1,0'](domain)

            res += (alpha_0*u_0_0 + alpha_1*u_1_0).detach()

            # Level 1
            scale_0_1 = self.multilevel_u.scale_factors['0,1']
            scale_1_1 = self.multilevel_u.scale_factors['1,1']

            u_0_1 = self.multilevel_u.models_u['0,1'](domain)
            u_1_1 = self.multilevel_u.models_u['1,1'](domain)

            res += scale_0_1 * alpha_0 * u_0_1 + scale_1_1 * alpha_1 * u_1_1

            return res

        def J_update_u():
            return (torch.tensor(0.),
                    self.__lambdas['DIC'] * 1/self.__normalized_losses['DIC'] *
                    self.dic_model.loss_DIC(
                        pixel_train, I_0_sub, I_t_sub, model_u_DIC),
                    self.__lambdas['obs_F_u'] * 1/self.__normalized_losses['obs_F_u'] *
                    Mechanics_model.J_obs_F_u(self, self.inputs),
                    torch.tensor(0.),
                    torch.tensor(0.),
                    self.__lambdas['constitutive'] * 1/self.__normalized_losses['constitutive'] *
                    Mechanics_model.J_constitutive(
                        self, self.inputs.train))

        def J_update_sigma():
            return (self.__lambdas['res'] * 1/self.__normalized_losses['res'] * Mechanics_model.J_res(self, self.inputs.train),
                    torch.tensor(0.),
                    torch.tensor(0.),
                    self.__lambdas['BC'] * 1/self.__normalized_losses['BC'] *
                    Mechanics_model.J_BC(
                        self, self.inputs),
                    self.__lambdas['obs_F_P'] * 1/self.__normalized_losses['obs_F_P'] *
                    Mechanics_model.J_obs_F_P(
                        self, self.inputs),
                    self.__lambdas['constitutive'] * 1/self.__normalized_losses['constitutive'] *
                    Mechanics_model.J_constitutive(
                        self, self.inputs.train))

        def J_identif_E():
            return (torch.tensor(0),
                    torch.tensor(0),
                    self.__lambdas['obs_F_u'] * 1/self.__normalized_losses['obs_F_u'] *
                    Mechanics_model.J_obs_F_u(self, self.inputs),
                    torch.tensor(0),
                    torch.tensor(0),
                    self.__lambdas['constitutive'] * 1/self.__normalized_losses['constitutive'] *
                    Mechanics_model.J_constitutive(
                        self, self.inputs.train))

        def gradient_descent(J):
            def closure():
                optimizer.zero_grad()

                loss = J()
                self.list_J_train[1, self.__iter] = loss[0].detach()
                self.list_J_train[2, self.__iter] = loss[1].detach()
                self.list_J_train[3, self.__iter] = loss[2].detach()
                self.list_J_train[4, self.__iter] = loss[3].detach()
                self.list_J_train[5, self.__iter] = loss[4].detach()
                self.list_J_train[6, self.__iter] = loss[5].detach()
                self.J_train = sum(loss)
                self.list_J_train[0, self.__iter] = self.J_train.detach()
                self.J_train.backward(retain_graph=True)

                self.__iter += 1
                return self.J_train

            optimizer.step(closure)

        ############################
        # Fixed-point minimization #
        ############################

        self.__lambdas = lambdas
        # save the initialization of E
        self.list_E_matrix.append(self.E.detach().clone())

        for step_i in range(nb_steps):
            print('ITERATION n°%d' % step_i)

            ## Identification of E ##

            optimizer = torch.optim.Adam([self.E])

            for epoch in range(nb_iter_per_step[0]):
                gradient_descent(J_identif_E)
                if epoch % 10 == 0:
                    print("Epoch: ", epoch+1, "/",
                          nb_iter_per_step[0], " Loss: ", self.J_train.item())

            optimizer = torch.optim.LBFGS([self.E],
                                          lr=1,
                                          max_iter=nb_iter_per_step[1],
                                          max_eval=10*nb_iter_per_step[1],
                                          line_search_fn="strong_wolfe",
                                          tolerance_grad=-1,
                                          tolerance_change=-1)
            gradient_descent(J_identif_E)

            self.list_E_matrix.append(self.E.detach().clone())  # saving E

            ## Update of P ##

            optimizer = torch.optim.LBFGS(self.model_P.parameters(),
                                          lr=1,
                                          max_iter=nb_iter_per_step[2],
                                          max_eval=10*nb_iter_per_step[2],
                                          line_search_fn="strong_wolfe",
                                          tolerance_grad=-1,
                                          tolerance_change=-1)
            gradient_descent(J_update_sigma)

            ## Update of u ##
            parameters = (list(self.multilevel_u.models_u['0,1'].parameters()) +
                          list(self.multilevel_u.models_u['1,1'].parameters()))

            optimizer = torch.optim.Adam(parameters, lr=1e-4)
            for epoch in range(nb_iter_per_step[3]):
                gradient_descent(J_update_u)
                if epoch % 10 == 0:
                    print("Epoch: ", epoch+1, "/",
                          nb_iter_per_step[3], " Loss: ", self.J_train.item())

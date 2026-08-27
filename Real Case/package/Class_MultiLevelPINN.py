#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan 29 13:51:04 2026

@author: romainbonnet-eymard
"""

import torch
from package.Class_PINN import PINN
import torch.nn as nn


class MultiLevelPINN():
    """
    Object that encapsulates both multi-level and multi-domain Fourier PINNs. 
    """

    def __init__(self, device, inputs, nb_domain, nb_NNlevel, layers, shape_fncts, scale_factors,
                 N_FFs,
                 seed=None,
                 activation=nn.Tanh()):
        """
        Initialize a `MultiLevelPINN` instance.

        Parameters
        ----------
        * **device**  (torch.device):
            Device on which are stored the different PINNs. 

        * **inputs** (Inputs): 
            `Inputs` instance which contains all the geometrical information of the model. It is used to choose the right scaling factor for the input layer of the networks.

        * **nb_domain** (int): 
            Number of subdomain considered for the domain-decomposition

        * **nb_NNlevel** (int): 
            Number of Fourier level considered for the multi-level decomposition

        * **layers** (dict): 
            Dictionary that regroups the layer parameters. The layer of the PINN of the i-th Fourier level in the j-th subdomain is given by the key 'i,j'. 

        * **shape_fncts** (dict): 
            Dictionary that regroups the shape functions defining the partition of unity associated to the domain-decomposition. The value of shape_fncts['i'] is the shape 
            function of the i-th subdomain 

        * **scale_factors** (dict): 
            Dictionary that regroups the scale factor of the i-th Fourier level in the j-th subdomain; the corresponding key is then 'i,j'. 

        * **N_FFs** (dict): 
            Dictionary that regroups the Fourier-Feature ranks. The rank of the PINN of the i-th Fourier level in the j-th subdomain is given by the key 'i,j'. 

        * **seed** (int, optional): 
            Impose the seed for reproductibility. Defaults to None.

        * **activation** (optional): activation function. Defaults to `torch.nn.Tanh()`.

        Notes
        -----
        In the currant version, each subdomain must embeds the same number of Fourier levels.

        Examples
        --------
        Let's consider splitting the physical domain $\\Omega$ into $2$ subdomains $\\Omega_0,~\\Omega_1$ that overlap. The connection between the subdomains is 
        ensured by shape functions $\\chi_0,~\\chi_1$ which define a partition of unity over $\\Omega$:
        >>> nb_domain = 2
        >>> def chi_0(x):
        ...     # define the shape function over Omega_0
        >>> def chi_1(x):
        ...     # define the shape function over Omega_1
        >>> shape_fncts = {'0' : chi_0, '1' : chi_1}   

        For each subdomain, we consider a 2-level deep PINN:
        >>> nb_NNlevel = 2
        >>> layers = {'0,0' : [2,50,2], # 1st level of Omega_0
        ...        '0,1' : [2,50,50,50,2], # 2nd level of Omega_0
        ...        '1,0' : [2,25,2], # 1st level of Omega_1
        ...        '1,1' : [2,25,25,2]} # 2nd level of Omega_1
        >>> N_FFs = {'0,0' : 0,
        ...             '0,1' : 5, # 2nd level of Omega_0
        ...             '1,0' : 0, # 1st level of Omega_1
        ...             '1,1' : 2} # 2nd level of Omega_1  
        >>> scale_factors = {'0,0' : 1,
        ...             '0,1' : 0.1, # 2nd level of Omega_0
        ...             '1,0' : 1, # 1st level of Omega_1
        ...             '1,1' : 0.2} # 2nd level of Omega_1  

        In $\\Omega_0$, the first level is a `[2,50,2]`-type MLP with no Fourier-Feature layer and a scaling factor equal to `1`; the second 
        level is a `[2,50,50,50,2]`-type MLP with a Fourier-Feature layer of rank `5` and a scaling factor equal to `0.1`. 

        In $\\Omega_1$, the first level is a `[2,25,2]`-type MLP with no Fourier-Feature layer and a scaling factor equal to `1`; the second 
        level is a `[2,25,25,25,2]`-type MLP with a Fourier-Feature layer of rank `2` and a scaling factor equal to `0.2`.               
        """

        self.nb_domains = nb_domain
        self.nb_FFlevels = nb_NNlevel

        self.models_u = {}
        self.shape_fncts = shape_fncts
        self.scale_factors = scale_factors

        for index_FF in range(self.nb_FFlevels):
            for index_domain in range(self.nb_domains):
                key_dicts = '{:d},{:d}'.format(index_domain, index_FF)
                u_value = PINN(device, inputs, layers[key_dicts],
                               activation=activation,
                               N_FF=N_FFs[key_dicts],
                               Fourier_features=True,
                               seed=seed)
                self.models_u.update({key_dicts: u_value})

    def u_domain(self, domain: torch.FloatTensor, bool_detach: bool = False) -> torch.FloatTensor:
        """
        Evaluate the `MultiLevelPINN` output, when it is assembled with all levels, over all subdomains.

        Parameters
        ----------
        * **domain** (torch.FloatTensor): collocation points on which is evaluated the `MultiLevelPINN` instance

        * **bool_detach** (bool, optional): if True, only the graph associated to the last Fourier level (in each subdomain) is kept. Defaults to False.

        Returns
        -------
        The output of the full `MultiLevelPINN` model, evaluated on each collocation point in `domain`

        Notes
        -----
        If `bool_detach=True` and we compute the gradient of `u_domain(domain)` with respect to `domain`, then only the gradient associated to the last levels in each subdomain
        is actually taken into account. 

        This option was designed to alleviate the computational cost of solving Digital Image Correlation problems with multiple levels.
        """
        res = 0

        for index_FF in range(self.nb_FFlevels-1):
            for index_domain in range(self.nb_domains):
                key_dicts = '{:d},{:d}'.format(index_domain, index_FF)
                alpha_ = self.shape_fncts[index_domain](domain)
                scale_ = self.scale_factors[key_dicts]
                u_ = self.models_u[key_dicts](domain)
                if bool_detach:
                    res += scale_ * (alpha_ * u_).detach()
                else:
                    res += scale_ * (alpha_ * u_)

        for index_domain in range(self.nb_domains):
            key_dicts = '{:d},{:d}'.format(self.nb_FFlevels-1, index_domain)
            alpha_ = self.shape_fncts[index_domain](domain)
            scale_ = self.scale_factors[key_dicts]
            u_ = self.models_u[key_dicts](domain)
            res += scale_ * (alpha_ * u_)

        return res

    def u_sublevel(self, domain: torch.FloatTensor, index_level: int, bool_detach: bool = True) -> torch.FloatTensor:
        """
        Evaluate the `MultiLevelPINN` output, when it is assembled considering only the levels of index between `0` and `index_domain` (for all subdomains).

        It is notably used to iteratively solve an Digital Image Correlation problem with a multi-level Fourier approach.   

        Parameters
        ----------
        * **domain** (torch.FloatTensor): collocation points on which is evaluated the `MultiLevelPINN` instance

        * **index_level** (int): the index of the last Fourier level to be taken into account in the function assembly

        * **bool_detach** (bool, optional): if True, only the graph associated to the last Fourier level taken into account in the function assembly is kept (for all subdomains). Defaults to True.

        Returns
        -------
        The output of the full `MultiLevelPINN` model, evaluated on each collocation point in `domain`

        Notes
        -----
        If `bool_detach=True` and we compute the gradient of `u_domain(domain)` with respect to `domain`, then only the gradient associated to the last levels in each subdomain
        is actually taken into account. 

        This option was designed to alleviate the computational cost of solving Digital Image Correlation problems with multiple levels.
        """
        res = 0

        for index_FF in range(index_level-1):
            for index_domain in range(self.nb_domains):
                key_dicts = '{:d},{:d}'.format(index_FF, index_domain)
                alpha_ = self.shape_fncts['{:d}'.format(index_domain)](domain)
                scale_ = self.scale_factors[key_dicts]
                u_ = self.models_u[key_dicts](domain)
                if bool_detach:
                    res += scale_ * (alpha_ * u_).detach()
                else:
                    res += scale_ * (alpha_ * u_)

        for index_domain in range(self.nb_domains):
            key_dicts = '{:d},{:d}'.format(self.nb_FFlevels-1, index_domain)
            alpha_ = self.shape_fncts['{:d}'.format(index_domain)](domain)
            scale_ = self.scale_factors[key_dicts]
            u_ = self.models_u[key_dicts](domain)
            res += scale_ * (alpha_ * u_)

        return res

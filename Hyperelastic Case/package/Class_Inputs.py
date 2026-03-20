import torch


class Inputs:
    """
    Inputs class defines and stores the collocation points sampled in the physical domain and on the boundaries. These collocation points are then used to compute the loss functions.
    """

    def __init__(self, device, N_coloc, N_coloc_bc, extent, nbr_hlines=10, seed=None):
        """
        Initialize a `Inputs` instance.

        Parameters
        ----------
        * **device** (torch.device): 
                Device on which are stored the generated object

        * **N_coloc** (list[int]): 
                $[N_x, N_y]$ with $N_x$ and $N_y$ the number of collocation points along the x-axis and y-axis respectively

        * **N_coloc_bc** (list[int]): 
                $[N_t, N_b, N_l, N_r]$ with $N_t$ and $N_b$ the number of collocation points along the top and bottom edges respectively,
            and $N_l$ and $N_r$ the number of collocation points along the left and right edges respectively

        * **extent** (list[float]): 
                $[x_{min}, x_{max}, y_{min}, y_{max}]$ coordinates defining the four corners of the physical rectangular domain

        * **nbr_hlines** (int, optional): 
                Number of evenly spaced horizontal lines on which is inforced the global equilibrium equation. Defaults to 10.

        * **seed** (int, optional): 
                Impose the seed for reproductibility. Defaults to None.
        """
        # Seed for random colocation points and training/testing sets reproductibility
        if (seed != None):
            torch.manual_seed(seed)

        self.device = device

        self.N_coloc = N_coloc
        self.N_coloc_bc = N_coloc_bc
        self.nbr_hlines = nbr_hlines
        self.x_variable_min = extent[0]
        self.x_variable_max = extent[1]
        self.y_variable_min = extent[2]
        self.y_variable_max = extent[3]

        # Get the collocation points in the domain
        x_grid = torch.linspace(self.x_variable_min,
                                self.x_variable_max,
                                N_coloc[0])

        y_grid = torch.linspace(self.y_variable_min,
                                self.y_variable_max,
                                N_coloc[1])

        [X, Y] = torch.meshgrid(x_grid, y_grid, indexing='xy')

        self.train = torch.hstack(
            (X.reshape(X.numel(), 1), Y.reshape(Y.numel(), 1)))

        self.train.requires_grad = True

        # Get the collocation points on the boundaries
        self.top_BC = torch.hstack((torch.linspace(self.x_variable_min, self.x_variable_max,
                                   N_coloc_bc[0]).view(-1, 1), self.y_variable_max*torch.ones(N_coloc_bc[0]).view(-1, 1)))
        self.bottom_BC = torch.hstack((torch.linspace(self.x_variable_min, self.x_variable_max,
                                      N_coloc_bc[1]).view(-1, 1), self.y_variable_min*torch.ones(N_coloc_bc[1]).view(-1, 1)))
        self.left_BC = torch.hstack((self.x_variable_min*torch.ones(N_coloc_bc[2]).view(-1, 1), torch.linspace(
            self.y_variable_min, self.y_variable_max, N_coloc_bc[2]).view(-1, 1)))
        self.right_BC = torch.hstack((self.x_variable_max*torch.ones(N_coloc_bc[3]).view(-1, 1), torch.linspace(
            self.y_variable_min, self.y_variable_max, N_coloc_bc[3]).view(-1, 1)))
        self.top_BC.requires_grad = True
        self.bottom_BC.requires_grad = True
        self.right_BC.requires_grad = True
        self.left_BC.requires_grad = True

        # Get the collocation points on horizontal lines
        y_points = torch.linspace(
            self.y_variable_min, self.y_variable_max, nbr_hlines)
        x_points = torch.linspace(self.x_variable_min, self.x_variable_max,
                                  N_coloc_bc[0])
        self.hlines = torch.hstack(
            (x_points.view(-1, 1), y_points[0]*torch.ones(N_coloc_bc[0]).view(-1, 1)))
        for y_index in range(1, nbr_hlines):
            self.hlines = torch.vstack(
                (self.hlines, torch.hstack((x_points.view(-1, 1), y_points[y_index]*torch.ones(N_coloc_bc[0]).view(-1, 1)))))

        self.hlines.requires_grad = True

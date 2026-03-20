import numpy as np
import matplotlib.pyplot as plt
import torch


class Mesh():
    """
    Class Mesh store mesh informations: number of nodes, number of elements, types of elements, node coordinates and the connectivity table.
    The mesh can be either rade from a .msh file or be generated provided some designing parameters.
    """

    def __init__(self, nb_nodes, nb_elt, dim=0,
                 elementType=None,
                 nodes=None,
                 connectivity_table=None):
        """
        Initialize a `Mesh` instance.

        Parameters
        ----------
        * **nb_nodes**  (int):
            number of nodes  

        * **nb_elt** (int):
            number of elements   

        * **dim** (int):
            dimension of the ambiant space 

        * **elementType** (str):
            type of elements

        * **nodes** (torch.FloatTensor): 
            node coordinates, tensor of size (nb_nodes, dim)

        * **connectivity_table** (torch.FloatTensor):
            connectivty table linking elements and nodes, tensor of length nb_elt and its width depends on the element type. Defaults to None.  
        """
        self.nb_nodes = nb_nodes
        self.nb_elt = nb_elt
        self.dim = dim
        self.elementType = elementType
        self.nodes = nodes
        self.connectivity_table = connectivity_table

    def readmesh(self, filename):
        """
        Generate a mesh based on a .msh file 

        Parameters
        ----------
        * **filename** (str): .msh file 

        > [!CAUTION]
        > Only works with Medit (Inria) format for the current version 
        """

        f = open(filename, 'r')

        # Read the headers to get the interesting informations
        f.readline()
        f.readline()
        f.readline()
        f.readline()
        self.nb_nodes = int(f.readline())

        # Read the nodes
        self.nodes = torch.zeros((self.nb_nodes, 3), dtype=torch.float32)
        line = f.readline()
        for index_line in range(self.nb_nodes):
            self.nodes[index_line, :] = list(map(float, line.split()))[:3]
            line = f.readline()

        # Read the elements
        # remove the first space and the '\n' at the end
        self.elementType = line[1:-1]
        if self.elementType == 'Triangles':
            self.dim = 2
            self.nb_elt = int(f.readline())
            self.connectivity_table = torch.zeros((self.nb_elt, 3), dtype=int)
            line = f.readline()
            for index_line in range(self.nb_elt):
                self.connectivity_table[index_line, :] = list(
                    map(int, line.split()))[:3]
                line = f.readline()

        self.connectivity_table -= 1  # Gmsh starts indexing at 1 and not 0

    def plot(self, ax, alpha=1):
        """
        Plot the mesh if it 2 dimension

        Parameters
        ----------
        * **ax** (matplotlib.Axes, optional): ax of an already created matplotlib Figure. Defaults to None.

        * **alpha** (int, optional): set the alpha value used for blending the elements. Defaults to 1.

        Returns
        -------
        * matplotlib.Axes: 
        """
        assert self.dim == 2

        nb_edges = torch.shape(self.connectivity_table)[1]
        if ax == None:
            fig, ax = plt.subplots()

        ax.scatter(self.nodes[:, 0], self.nodes[:, 1], s=2**4, color='k')

        for index_elt in range(self.nb_elt):
            for i in range(nb_edges):
                x = [self.nodes[self.connectivity_table[index_elt, i], 0],
                     self.nodes[self.connectivity_table[index_elt, (i+1) % nb_edges], 0]]
                y = [self.nodes[self.connectivity_table[index_elt, i], 1],
                     self.nodes[self.connectivity_table[index_elt, (i+1) % nb_edges], 1]]
                ax.plot(x, y, '-k', linewidth=1., alpha=alpha)

        return ax

    def interpolation_Q4(self, x, node_vals, grid_size):
        """
        Interpolate a field defined by its nodal values on the points x, for a quad-bilinear regular mesh

        Parameters
        ----------
        * **x** (torch.FloatTensor): points on which node_vals are interpolated

        * **node_vals** (torch.FloatTensor): nodal values of the field to interpolate

        * **grid_size (List[int])**: [Nx, Ny] the number of elements along the horizontal and vertical axis

        Returns
        -------
        * torch.FloatTensor: interpolated values in x
        """
        # Shape functions for Q4 centered in (0,0) with dimension dx*dy
        def N0(x, dx=1, dy=1):
            return 1/(dx*dy)*(dx/2 - x[:, 0])*(dy/2 - x[:, 1])

        def N1(x, dx=1, dy=1):
            return 1/(dx*dy)*(dx/2 - x[:, 0])*(dy/2 + x[:, 1])

        def N2(x, dx=1, dy=1):
            return 1/(dx*dy)*(dx/2 + x[:, 0])*(dy/2 + x[:, 1])

        def N3(x, dx=1, dy=1):
            return 1/(dx*dy)*(dx/2 + x[:, 0])*(dy/2 - x[:, 1])

        def condition(x):
            return torch.sum(x < 0).item() == 0

        if (node_vals.numel() == 1):
            return node_vals*torch.tensor([1.])

        else:
            Nx, Ny = grid_size
            xmin, xmax = torch.min(
                self.nodes[:, 0]), torch.max(self.nodes[:, 0])
            ymin, ymax = torch.min(
                self.nodes[:, 1]), torch.max(self.nodes[:, 1])

            # Same for all element by hypothesis
            dx = (xmax-xmin) / Nx
            # Same for all element by hypothesis
            dy = (ymax-ymin) / Ny

            # x component index of the lower left corner node of the element in which lies the currant point
            index_x = (((x[:, 0] - xmin) // dx).type(torch.int)
                       ).clamp(min=0, max=Nx-1)
            # y component index of the lower left corner node of the element in which lies the currant point
            index_y = (((x[:, 1] - ymin) // dy).type(torch.int)
                       ).clamp(min=0, max=Ny-1)

            # index of the element in which lies the currant point
            index_elt = index_x * Ny + index_y
            # index of the nodes composing the element in which lies the currant point
            index_nodes = self.connectivity_table[index_elt, :]

            # Transform the currant Q4 element to the element of reference, to use the shape functions above-defined
            x_translated = x - \
                (self.nodes[index_nodes[:, 0]
                            ] + torch.tensor([dx/2, dy/2]))

            assert condition(N0(x_translated, dx=dx, dy=dy)) and condition(N1(x_translated, dx=dx, dy=dy)) and condition(
                N2(x_translated, dx=dx, dy=dy)) and condition(N3(x_translated, dx=dx, dy=dy))

            return (node_vals[index_nodes[:, 0]] * N0(x_translated, dx=dx, dy=dy) +
                    node_vals[index_nodes[:, 1]] * N1(x_translated, dx=dx, dy=dy) +
                    node_vals[index_nodes[:, 2]] * N2(x_translated, dx=dx, dy=dy) +
                    node_vals[index_nodes[:, 3]] * N3(x_translated, dx=dx, dy=dy))


def create_Q4(extent, grid_size):
    """
    Generate a regular quad-bilinear mesh over a rectangular domain

    Parameters
    ----------
    * **extent** (List[float]):
        The bounding box in physical coordinates that the mesh will fill.

    * **grid_size** (List[int]):
        Specify the number of elements Nx and Ny along the x-axis and the y-axis respectively. 

    Notes
    -----
    The nodes are indexed according to the following convention:

    """
    x_min, x_max, y_min, y_max = extent
    Nx, Ny = grid_size

    def from_vector_2_grid(k, nx, ny):
        """
        Convert the index of the k-th node into its grid coordinates, 
        determined by its size (nx, ny)

        Parameters
        ----------
        * **k** (int): node index

        Returns
        -------
        * tuple[int]: the index of the node coordinates along the x-axis and y-axis respectively 
        """
        return (k // ny, k % ny)

    def from_grid_2_vector(i, j, nx, ny):
        """
        Inverse operation to `from_vector_2_grid`

        Parameters
        ----------
        * **i** (int): index of node coordinates along the x-axis
        * **j** (int): index of node coordinates along the y-axis

        Returns
        -------
        * int: index k of the node 
        """
        return i * ny + j

    nodes_x = torch.linspace(x_min, x_max, Nx+1)
    nodes_y = torch.linspace(y_min, y_max, Ny+1)

    nodes = torch.zeros(((Nx+1)*(Ny+1), 2))
    nb_nodes = (Nx+1)*(Ny+1)
    dim = 2

    for index_nodes in range(nb_nodes):
        index_x, index_y = from_vector_2_grid(index_nodes, Nx+1, Ny+1)
        nodes[index_nodes, 0] = nodes_x[index_x]
        nodes[index_nodes, 1] = nodes_y[index_y]

    # attribute of Mesh class which connect each element to their corresponding
    connectivity_table = torch.zeros((Nx*Ny, 4), dtype=int)
    nb_elt = Nx*Ny
    # nodes
    for index_elt in range(nb_elt):
        index_row, index_col = from_vector_2_grid(index_elt, Nx, Ny)
        connectivity_table[index_elt, 0] = from_grid_2_vector(
            index_row, index_col, Nx+1, Ny+1)
        connectivity_table[index_elt, 1] = from_grid_2_vector(
            index_row, index_col+1, Nx+1, Ny+1)
        connectivity_table[index_elt, 2] = from_grid_2_vector(
            index_row+1, index_col+1, Nx+1, Ny+1)
        connectivity_table[index_elt, 3] = from_grid_2_vector(
            index_row+1, index_col, Nx+1, Ny+1)

    elementType = 'Q4'

    return Mesh(nb_nodes, nb_elt, dim,
                elementType,
                nodes,
                connectivity_table)

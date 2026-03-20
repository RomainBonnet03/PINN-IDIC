import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix
import torch


class Mesh():
    """
    Class Mesh store mesh informations: number of nodes, number of elements, types of elements, node coordinates and the connectivity table.
    The mesh can be either rade from a .msh file or be generated provided some designing parameters.
    """

    def __init__(self, nb_nodes=0, nb_elt=0, dim=0,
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
            self.nodes[index_line, :] = torch.tensor(
                list(map(float, line.split()))[:3])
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
                self.connectivity_table[index_line, :] = torch.tensor(list(
                    map(int, line.split()))[:3])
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

    def interpolation_T3(self, x, x_2_elt, node_vals):
        """
        Interpolate a field defined by its nodal values on the points x, for a linear triangular mesh

        Parameters
        ----------
        * **x** (torch.FloatTensor): points on which node_vals are interpolated

        * **x_2_elt (dict): index of the element in which lies each point in `x`

        * **node_vals** (torch.FloatTensor): nodal values of the field to interpolate

        Returns
        -------
        * torch.FloatTensor: interpolated values in x
        """
        def condition(x):
            return torch.sum(x < 0).item() == 0

        if (node_vals.numel() == 1):
            return node_vals*torch.ones(x.shape[0])

        else:
            indice_nodes = self.connectivity_table[x_2_elt]
            coord_nodes = self.nodes[indice_nodes]
            D = torch.multiply(coord_nodes[:, 1, 0] - coord_nodes[:, 0, 0], coord_nodes[:, 2, 1] - coord_nodes[:, 0, 1]) - \
                torch.multiply(coord_nodes[:, 2, 0] - coord_nodes[:, 0, 0],
                               coord_nodes[:, 1, 1] - coord_nodes[:, 0, 1])
            N0 = torch.divide(torch.multiply(coord_nodes[:, 1, 0] - x[:, 0], coord_nodes[:, 2, 1] - x[:, 1]) - torch.multiply(
                coord_nodes[:, 2, 0] - x[:, 0], coord_nodes[:, 1, 1] - x[:, 1]), D)
            N1 = torch.divide(torch.multiply(coord_nodes[:, 2, 0] - x[:, 0], coord_nodes[:, 0, 1] - x[:, 1]) - torch.multiply(
                coord_nodes[:, 0, 0] - x[:, 0], coord_nodes[:, 2, 1] - x[:, 1]), D)
            N2 = 1 - N0 - N1
            return (node_vals[indice_nodes[:, 0]] * N0 +
                    node_vals[indice_nodes[:, 1]] * N1 +
                    node_vals[indice_nodes[:, 2]] * N2)

    def caracteristic_elt_size(self):
        """
        Function that returns a upper bound of the caracteristic element size, which is choosen as the 
        largest length of an element.
        """
        caract_elt_size = 0

        nb_edges = self.connectivity_table.shape[1]

        for index_elt in range(self.nb_elt):
            for index_nodes in range(nb_edges-1):
                node_1 = self.nodes[self.connectivity_table[index_elt, index_nodes]]
                node_2 = self.nodes[self.connectivity_table[index_elt,
                                                            (index_nodes+1) % nb_edges]]
                length_edge = torch.norm(node_2 - node_1, 2)
                caract_elt_size = max(caract_elt_size, length_edge)

        return caract_elt_size

    def structuredmesh_projection(self, elt_size):
        """
        Function that maps the domain (discarding potential holes) with a structured Q4 mesh, of which the element size is
        typically set as the caracteristic element size of the parent mesh. It creates as well a connectivity table 
        between the two meshes.
        """
        assert self.dim == 2

        # Creation of a structured mesh
        x_min, x_max = torch.min(self.nodes[:, 0]), torch.max(self.nodes[:, 0])
        y_min, y_max = torch.min(self.nodes[:, 1]), torch.max(self.nodes[:, 1])
        n_E = [int((x_max - x_min)/elt_size), int((y_max - y_min)/elt_size)]

        def from_global_2_local(N, n_x, n_y): return (
            N // n_y, N % n_y)  # convert a k-index to (i,j)

        # convert (i,j) to k-index
        def from_local_2_global(i, j, n_x, n_y): return i*n_y + j

        nodes_x = torch.linspace(x_min, x_max, n_E[0]+1)
        nodes_y = torch.linspace(y_min, y_max, n_E[1]+1)

        # attribute of Mesh class which stores the coordinates of nodes
        nodes = torch.zeros(((n_E[0]+1)*(n_E[1]+1), 2))
        for index_nodes in range(nodes.shape[0]):
            index_x, index_y = from_global_2_local(
                index_nodes, n_E[0]+1, n_E[1]+1)
            nodes[index_nodes, 0] = nodes_x[index_x]
            nodes[index_nodes, 1] = nodes_y[index_y]

        # attribute of Mesh class which connect each element to their corresponding
        connectivity_table = torch.zeros((n_E[0]*n_E[1], 4), dtype=int)
        # nodes
        for index_elt in range(connectivity_table.shape[0]):
            index_row, index_col = from_global_2_local(
                index_elt, n_E[0], n_E[1])
            connectivity_table[index_elt, 0] = from_local_2_global(
                index_row, index_col, n_E[0]+1, n_E[1]+1)
            connectivity_table[index_elt, 1] = from_local_2_global(
                index_row, index_col+1, n_E[0]+1, n_E[1]+1)
            connectivity_table[index_elt, 2] = from_local_2_global(
                index_row+1, index_col+1, n_E[0]+1, n_E[1]+1)
            connectivity_table[index_elt, 3] = from_local_2_global(
                index_row+1, index_col, n_E[0]+1, n_E[1]+1)

        self.structuredmesh = Mesh(nb_nodes=nodes.shape[0], nb_elt=connectivity_table.shape[0], dim=2, elementType='Q4',
                                   nodes=nodes, connectivity_table=connectivity_table)

        # Connectivity table between the original and structured meshes
        dx = (x_max - x_min) / n_E[0]  # Same for all element
        dy = (y_max - y_min) / n_E[1]  # Same for all element

        row = []
        col = []
        data = []
        for index_elt in range(self.nb_elt):
            for index_nodes in range(self.connectivity_table.shape[1]):
                nodes_coor = self.nodes[self.connectivity_table[index_elt, index_nodes]]

                # x component index of the lower left corner node of the element in which lies x
                indice_x = (
                    nodes_coor[0] // dx).type(torch.int).clamp(min=0, max=n_E[0]-1)
                # y component index of the lower left corner node of the element in which lies x
                indice_y = (
                    nodes_coor[1] // dy).type(torch.int).clamp(min=0, max=n_E[1]-1)

                indice_elt_Q4 = indice_x * n_E[1] + indice_y
                row.append(indice_elt_Q4)
                col.append(index_elt)
                data.append(1)

        self.meshes_connectivity_table = csr_matrix(
            (data, (row, col)), shape=(n_E[0]*n_E[1], self.nb_elt))
        self.size_structuredmesh = [dx, dy, n_E]

    def find_embedding_elt(self, x):
        """
        Function which returns the element index (of the parent mesh) in which lies the point x.
        First, we look in which element of the structured Q4 mesh lies x (efficient computation). Then, the 
        connectivity table between the two meshes enable to restrict the number potential elements of the parent mesh to 
        a few ones. It remains to check in which one x actually lies in.
        """
        def sgn(point, node_1, node_2):
            """ 
            Computes the dot product between the vector point --> node_2 and the normal to the vector
            node_1 --> node_2.
            """
            return (point[0]-node_2[0]) * (node_1[1]-node_2[1]) - (point[1]-node_2[1]) * (node_1[0]-node_2[0])

        def is_in_elt(mesh, x, index_elt):
            """
            Check if the point x is indeed in the element number index_elt of the mesh. 
            For this purpose, its computes for each edge in which side lies x (via the sgn function). The point x
            is indeed in the element if and only if all the computations are all positive (or negative, depending in which
            direction points the normal vector). 
            """
            count_sng = []

            for index_nodes in range(mesh.connectivity_table.shape[1]):
                node_1 = mesh.nodes[mesh.connectivity_table[index_elt, index_nodes]]
                node_2 = self.nodes[self.connectivity_table[index_elt,
                                                            (index_nodes+1) % mesh.connectivity_table.shape[1]]]
                count_sng.append(sgn(x, node_1, node_2))
            return all(val >= 0 for val in count_sng) or all(val <= 0 for val in count_sng)

        assert x.shape[1] == 2

        embedding_elt = torch.zeros((x.shape[0],), dtype=int)
        dx, dy, n_E = self.size_structuredmesh

        indice_x = ((x[:, 0] // dx).type(torch.int)).clamp(min=0, max=n_E[0]-1)
        indice_y = ((x[:, 1] // dy).type(torch.int)).clamp(min=0, max=n_E[1]-1)

        indice_elt_Q4 = indice_x * n_E[1] + indice_y
        for index_x in range(x.shape[0]):
            potential_elt = self.meshes_connectivity_table[indice_elt_Q4[index_x], :].nonzero()[
                1]
            flag = 0
            for index_elt in potential_elt:
                if is_in_elt(self, x[index_x, :], index_elt):
                    flag += 1
                    embedding_elt[index_x] = index_elt
                    break
            if flag == 0:
                for index_elt in range(self.nb_elt):
                    if is_in_elt(self, x[index_x, :], index_elt):
                        flag += 1
                        embedding_elt[index_x] = index_elt
                        break
            # assert flag == 1, "Problem, flag = {flag} // x = {point} // num = {num} // potential elt = {pot} ".format(flag =flag, point= x, num = index_x, pot = potential_elt)
        return embedding_elt

    def L_operator(self):
        """
        Compute the gradient operator in Finite Element, associated to the mesh
        """
        assert self.dim == 2
        row_ind = []
        col_ind = []
        data = []

        e3 = torch.tensor([0., 0., 1.])
        for index_elt in range(self.nb_elt):
            coord_nodes = self.nodes[self.connectivity_table[index_elt, :], :]
            surf = 0.5 * torch.norm(torch.cross(
                coord_nodes[0, :] - coord_nodes[1, :], coord_nodes[1, :] - coord_nodes[2, :]), p=2)
            for index_node1 in range(3):
                normal_node1 = torch.cross(
                    e3, coord_nodes[(index_node1+2) % 3, :] - coord_nodes[(index_node1+1) % 3, :])
                normal_node1 /= torch.norm(normal_node1, 2)

                for index_node2 in range(3):
                    row_ind.append(
                        self.connectivity_table[index_elt, index_node1])
                    col_ind.append(
                        self.connectivity_table[index_elt, index_node2])
                    normal_node2 = torch.cross(
                        e3, coord_nodes[(index_node2+2) % 3, :] - coord_nodes[(index_node2+1) % 3, :])
                    normal_node2 /= torch.norm(normal_node2, 2)

                    numerator = torch.dot(normal_node1, normal_node2) * surf
                    denominator = torch.dot(
                        coord_nodes[index_node1, :] - coord_nodes[(index_node1+1) % 3, :], normal_node1)
                    denominator *= torch.dot(
                        coord_nodes[index_node2, :] - coord_nodes[(index_node2+1) % 3, :], normal_node2)
                    data.append(numerator / denominator)
        print(len(row_ind), min(row_ind), max(row_ind))
        L = csr_matrix((data, (row_ind, col_ind)),
                       (self.nb_nodes, self.nb_nodes), dtype=np.float32)
        self.L = L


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

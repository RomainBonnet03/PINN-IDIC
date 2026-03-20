from scipy.optimize import minimize
import numpy as np
import matplotlib.pyplot as plt
from skimage import io
import cv2
from scipy.ndimage import gaussian_filter
import torch

root = '/Users/romainbonnet-eymard/Desktop/These/DIC/Code Article 2/'

"""
First, we process the image to extract the geometry of the specimen
"""
# %% Process of the image
I_0 = cv2.imread(root + 'Data/Real Case/Trefle_1-00000_0.tif',
                 cv2.IMREAD_GRAYSCALE)
resize = 1  # 2
I_0 = cv2.resize(I_0, dsize=(0, 0), fx=1/resize, fy=1/resize)
N_row, N_col = I_0.shape

I_0_blurred = cv2.GaussianBlur(I_0, (5, 5), 10)
I_0_blurred = cv2.GaussianBlur(I_0_blurred, (5, 5), 10)
I_0_blurred = cv2.GaussianBlur(I_0_blurred, (5, 5), 10)
I_0_blurred = cv2.GaussianBlur(I_0_blurred, (5, 5), 10)
I_0_blurred = cv2.GaussianBlur(I_0_blurred, (5, 5), 10)
I_0_blurred = cv2.GaussianBlur(I_0_blurred, (5, 5), 10)


_, I_0_treshed = cv2.threshold(
    I_0_blurred, 30, 255, cv2.THRESH_BINARY)

# Apply Sobel operator
sobelx = cv2.Sobel(I_0_treshed, cv2.CV_64F, 1, 0, ksize=3)  # Horizontal edges
sobely = cv2.Sobel(I_0_treshed, cv2.CV_64F, 0, 1, ksize=3)  # Vertical edges
# Compute gradient magnitude
gradient_magnitude = cv2.magnitude(sobelx, sobely)

# Convert to uint8
gradient_magnitude = cv2.convertScaleAbs(gradient_magnitude)

# Display result
plt.imshow(gradient_magnitude)

# %% Identify the edges
'''
First, we isolate subregions which contain the geometries of interest, based
on the gradient mask
'''
j_lim_min, j_lim_max = 500//resize, 800//resize
i_left_edge, j_left_edge = np.where(
    gradient_magnitude[:, j_lim_min:j_lim_max] != 0)
j_left_edge += j_lim_min

j_lim_min, j_lim_max = 5700//resize, 6000//resize
i_right_edge, j_right_edge = np.where(
    gradient_magnitude[:, j_lim_min:j_lim_max] != 0)
j_right_edge += j_lim_min
j_top_edge = np.arange(j_left_edge[0], j_right_edge[0])
i_top_edge = np.zeros_like(j_top_edge)
j_bot_edge = np.arange(j_left_edge[-1], j_right_edge[-1])
i_bot_edge = np.ones_like(j_bot_edge) * i_left_edge[-1]

'''
The edges are modeled by affine lines of equation:
    i = alpha*j + j_0
The coefficients (alpha, j_0) are computed with mean square optimization 
problem
'''
j_0_left, alpha_left = 733, 0
j_0_right, alpha_right = 5800, 0


def loss(param, i_edge, j_edge):
    i_estim = param[1]*j_edge + param[0]

    return 1/i_edge.size * np.linalg.norm(i_edge - i_estim, 2)**2


param_left = minimize(loss, [j_0_left, alpha_left],
                      method='CG', args=(i_left_edge, j_left_edge)).x
param_right = minimize(loss, [j_0_right, alpha_right],
                       method='CG', args=(i_right_edge, j_right_edge)).x

# %% Identify the circles
'''
First, we isolate subregions which contain the geometries of interest, based
on the gradient mask
'''
i_lim_min, i_lim_max = 1500//resize, 3100//resize
j_lim_min, j_lim_max = 1200//resize, 2670//resize
i_circ_1, j_circ_1 = np.where(
    gradient_magnitude[i_lim_min:i_lim_max, j_lim_min:j_lim_max] != 0)
i_circ_1 += i_lim_min
j_circ_1 += j_lim_min

i_lim_min, i_lim_max = 200//resize, 1600//resize
j_lim_min, j_lim_max = 2300//resize, 4300//resize
i_circ_2, j_circ_2 = np.where(
    gradient_magnitude[i_lim_min:i_lim_max, j_lim_min:j_lim_max] != 0)
i_circ_2 += i_lim_min
j_circ_2 += j_lim_min

i_lim_min, i_lim_max = 2950//resize, 4250//resize
j_lim_min, j_lim_max = 2300//resize, 4300//resize
i_circ_3, j_circ_3 = np.where(
    gradient_magnitude[i_lim_min:i_lim_max, j_lim_min:j_lim_max] != 0)
i_circ_3 += i_lim_min
j_circ_3 += j_lim_min

i_lim_min, i_lim_max = 1500//resize, 3100//resize
j_lim_min, j_lim_max = 3950//resize, 5500//resize
i_circ_4, j_circ_4 = np.where(
    gradient_magnitude[i_lim_min:i_lim_max, j_lim_min:j_lim_max] != 0)
i_circ_4 += i_lim_min
j_circ_4 += j_lim_min

'''
The parameters to identify are the center (i_c, j_c) of each cercle and the 
radius r. The parameters are computed with mean square optimization problem.
'''

i_center_1, j_center_1, r_1 = 1300//resize, 50//resize, 10/resize
i_center_2, j_center_2, r_2 = 640//resize, 3300//resize, 10/resize
i_center_3, j_center_3, r_3 = 3000//resize, 3300//resize, 10/resize
i_center_4, j_center_4, r_4 = 1300//resize, 4500//resize, 10/resize


def loss(param_circle, i_circ, j_circ):
    i_center = param_circle[0]
    j_center = param_circle[1]
    radius = param_circle[2]
    return 1/i_circ_1.size * np.linalg.norm((i_circ - i_center)**2 + (j_circ - j_center)**2 - radius**2)**2


param_cerc_1 = minimize(
    loss, [i_center_1, j_center_1, r_1], method='CG', args=(i_circ_1, j_circ_1)).x
param_cerc_2 = minimize(
    loss, [i_center_2, j_center_2, r_2], method='CG', args=(i_circ_2, j_circ_2)).x
param_cerc_3 = minimize(
    loss, [i_center_3, j_center_3, r_3], method='CG', args=(i_circ_3, j_circ_3)).x
param_cerc_4 = minimize(
    loss, [i_center_4, j_center_4, r_4], method='CG', args=(i_circ_4, j_circ_4)).x

# %%
'''
Define the transformation between the pixel referential and the real world
referential.
'''
L_picture = 56.2  # mm
H_picture = 37.4  # mm
ratio_x = L_picture / (N_col - 1)
ratio_y = H_picture / (N_row - 1)

j_corner_left_bot = (N_row - 1 - param_left[0])/param_left[1]
j_corner_left_top = - param_left[0]/param_left[1]
j_corner_right_bot = (N_row - 1 - param_right[0])/param_right[1]
j_corner_right_top = - param_right[0]/param_right[1]


def from_px_2_rwc(inputs_px):
    """ Convert the pixel coordinates to real-world coordinates 
    Inputs: inputs_px : coordinates in pixel
    Outputs: inputs_rwc: converted coordinated into real-world coordinates
    """
    return torch.hstack(((inputs_px[:, 1].view(-1, 1) - j_corner_left_bot) * ratio_x,
                        H_picture - inputs_px[:, 0].view(-1, 1) * ratio_y))


def from_rwc_2_px(inputs_rwc):
    """ Convert the real-world coordinates to pixel coordinates 
    Inputs: inputs_rwc : coordinates in real-world
    Outputs: inputs_px: converted coordinated into pixel
    """
    return torch.hstack((((-inputs_rwc[:, 1].view(-1, 1) + H_picture) / ratio_y,
                         j_corner_left_bot + inputs_rwc[:, 0].view(-1, 1) / ratio_x)))


def disp_from_rwc_2_px(disp_rwc):
    """ Convert a displacement in real-world coordinates to pixel coordinates
    Inputs: disp_rwc : displacements in real-world coordinate system
    Outputs: disp_px : converted coordinated into pixel coordinates
    """
    return torch.hstack((-disp_rwc[:, 1].view(-1, 1) / ratio_y,
                         disp_rwc[:, 0].view(-1, 1) / ratio_x))


def distance_au_cercle(point, centre):
    return torch.sqrt((point[0] - centre[0])**2 + (point[1] - centre[1])**2)


def parametric_circle(theta, centre, radius):
    return torch.hstack(((centre[0] + radius * torch.cos(theta)).view(-1, 1),
                         (centre[1] + radius * torch.sin(theta)).view(-1, 1)))


class Inputs:

    def __init__(self, device, N_coloc, N_coloc_bc, nbr_hlines, mesh_E):
        """
        Few points of attention:
            - In order to fasten the interpolation computation, we create a connectivity table between the collocation points
            and the element index of the mesh_E. This connectivity table is called "points_2_elt" and is a dictionnary in which
            the key is a code which allows to identify a collocation point and the value is the index of element in which lies
            the collocation point. The code z identifying a collocation point (x,y) is computed as follows: z = x + y*1j. 
        """
        self.device = device
        self.N_coloc = N_coloc
        self.N_coloc_bc = N_coloc_bc
        self.device = device
        self.ratio_x = ratio_x
        self.ratio_y = ratio_y
        self.j_corner_left_bot = j_corner_left_bot
        self.L_picture = L_picture
        self.H_picture = H_picture
        self.resize_factor_picture = resize
        self.nbr_hlines = nbr_hlines

        centres_cercles = [(param_cerc_1[0], param_cerc_1[1]),
                           (param_cerc_2[0], param_cerc_2[1]),
                           (param_cerc_3[0], param_cerc_3[1]),
                           (param_cerc_4[0], param_cerc_4[1])]
        self.centres_cercles = centres_cercles
        rayon_cercle = [param_cerc_1[2],
                        param_cerc_2[2],
                        param_cerc_3[2],
                        param_cerc_4[2]]
        self.rayon_cercle = rayon_cercle
        self.coeff_directeur_gauche = param_left[1]*ratio_y/ratio_x
        self.coeff_directeur_droite = param_right[1]*ratio_y/ratio_x
        self.centres_cercles_rwc = from_px_2_rwc(torch.tensor(centres_cercles))
        self.radius_rwc = torch.tensor([[rayon_cercle[0]*ratio_x, rayon_cercle[0]*ratio_y],
                                        [rayon_cercle[1]*ratio_x,
                                            rayon_cercle[1]*ratio_y],
                                        [rayon_cercle[2]*ratio_x,
                                            rayon_cercle[2]*ratio_y],
                                        [rayon_cercle[3]*ratio_x, rayon_cercle[3]*ratio_y]])

        tolérance = 1e-6

        j = torch.linspace(j_corner_left_bot, j_corner_right_top,
                           N_coloc[0])
        i = torch.linspace(0, N_row-1,
                           N_coloc[1])
        J, I = torch.meshgrid(j, i)
        domain = torch.stack([I.flatten(), J.flatten()], dim=1)
        domain_valides = []

        count = 0
        for point in domain:
            print('Point n°%d' % count)
            point_valid = True
            for i, (ci, cj) in enumerate(centres_cercles):
                distance = distance_au_cercle(point, (ci, cj))
                if not (distance > rayon_cercle[i] + tolérance):
                    point_valid = False
                    break
            if point[1] < (point[0] - param_left[0])/param_left[1] or point[1] > (point[0] - param_right[0])/param_right[1]:
                print('here')
                point_valid = False
            if point_valid:
                domain_valides.append(point)
            count += 1
        train = torch.stack(domain_valides)

        top_BC = torch.hstack((torch.zeros(N_coloc_bc[0]).view(-1, 1),
                               torch.linspace(j_corner_left_top, j_corner_right_top, N_coloc_bc[0]).view(-1, 1)))
        bottom_BC = torch.hstack(((N_row-1)*torch.ones(N_coloc_bc[0]).view(-1, 1),
                                  torch.linspace(j_corner_left_bot, j_corner_right_bot, N_coloc_bc[0]).view(-1, 1)))
        left_BC = torch.hstack((torch.linspace(0, N_row-1, N_coloc_bc[1]).view(-1, 1),
                                ((torch.linspace(0, N_row-1, N_coloc_bc[1]) - param_left[0])/param_left[1]).view(-1, 1)))
        right_BC = torch.hstack((torch.linspace(0, N_row-1, N_coloc_bc[1]).view(-1, 1),
                                 ((torch.linspace(0, N_row-1, N_coloc_bc[1]) - param_right[0])/param_right[1]).view(-1, 1)))

        theta = torch.linspace(0, 2*torch.pi, N_coloc_bc[2])
        nA = parametric_circle(theta, centres_cercles[0], rayon_cercle[0])
        nB = parametric_circle(theta, centres_cercles[1], rayon_cercle[1])
        nC = parametric_circle(theta, centres_cercles[2], rayon_cercle[2])
        nD = parametric_circle(theta, centres_cercles[3], rayon_cercle[3])

        self.train = from_px_2_rwc(train)
        self.train.requires_grad = True
        self.top_BC = from_px_2_rwc(top_BC)
        self.bot_BC = from_px_2_rwc(bottom_BC)
        self.left_BC = from_px_2_rwc(left_BC)
        self.right_BC = from_px_2_rwc(right_BC)
        self.nA = from_px_2_rwc(nA)
        self.nB = from_px_2_rwc(nB)
        self.nC = from_px_2_rwc(nC)
        self.nD = from_px_2_rwc(nD)

        self.x_variable_max = torch.max(self.train[:, 0]).detach()
        self.x_variable_min = torch.min(self.train[:, 0]).detach()
        self.y_variable_max = torch.max(self.train[:, 1]).detach()
        self.y_variable_min = torch.min(self.train[:, 1]).detach()

        connectivity_table_train = []

        count = 0
        for point in self.train:
            print('Point n°%d' % count)
            elt_embedding = mesh_E.find_embedding_elt(
                point.reshape((1, 2)))
            connectivity_table_train.append(elt_embedding[0].item())
            count += 1

        self.train_2_elt = connectivity_table_train

        j_points = torch.linspace(j_corner_left_bot, j_corner_right_top,
                                  N_coloc[0])
        i_points = torch.linspace(0, N_row-1, nbr_hlines)

        def get_line_segments_new(i_value):

            hlines_px = torch.hstack(
                (i_value*torch.ones(N_coloc_bc[0]).view(-1, 1), j_points.view(-1, 1)))
            hlines_rwc = from_px_2_rwc(hlines_px)
            hlines_2_element_ = torch.zeros(j_points.shape[0])
            bool_ = torch.zeros(j_points.shape[0])

            for l in range(j_points.shape[0]):
                point_px = hlines_px[l, :]
                point_rwc = hlines_rwc[l, :]

                point_valid = True
                for i, (ci, cj) in enumerate(centres_cercles):
                    distance = distance_au_cercle(point_px, (ci, cj))
                    if not (distance > rayon_cercle[i] + tolérance):
                        point_valid = False
                        break
                if point_px[1] < (point_px[0] - param_left[0])/param_left[1] or point_px[1] > (point_px[0] - param_right[0])/param_right[1]:
                    point_valid = False
                if point_valid:
                    bool_[l] = 1
                    elt_embedding = mesh_E.find_embedding_elt(
                        point_rwc.reshape((1, 2)))
                    hlines_2_element_[l] = elt_embedding[0].item()

            dx_ = hlines_rwc[1:, 0] - hlines_rwc[:-1, 0]
            return hlines_rwc, bool_.view(-1, 1), dx_.view(-1, 1), hlines_2_element_.view(-1, 1)

        hlines_px = torch.hstack(
            (0.*torch.ones(N_coloc_bc[0]).view(-1, 1), j_points.view(-1, 1)))
        hlines_rwc = from_px_2_rwc(hlines_px)
        self.hlines_2_element = (torch.zeros(j_points.shape[0])).view(-1, 1)
        self.bool = (torch.zeros(j_points.shape[0])).view(-1, 1)

        for l in range(j_points.shape[0]):
            point_px = hlines_px[l, :]
            point_rwc = hlines_rwc[l, :]
            point_valid = True
            for i, (ci, cj) in enumerate(centres_cercles):
                distance = distance_au_cercle(point_px, (ci, cj))
                if not (distance > rayon_cercle[i] + tolérance):
                    point_valid = False
                    break
            if point_px[1] < (point_px[0] - param_left[0])/param_left[1] or point_px[1] > (point_px[0] - param_right[0])/param_right[1]:
                point_valid = False
            if point_valid:
                self.bool[l] = 1
                elt_embedding = mesh_E.find_embedding_elt(
                    point_rwc.reshape((1, 2)))
                self.hlines_2_element[l] = elt_embedding[0].item()

        self.hlines_2 = hlines_rwc
        self.dx = (self.hlines_2[1:, 0] - self.hlines_2[:-1, 0]).view(-1, 1)

        self.indice_ligne = torch.arange(
            0, self.nbr_hlines, device=device)

        for i in range(1, self.nbr_hlines):
            print('line %d' % i)
            hlines_, bool_, dx_, hlines_2_element_ = get_line_segments_new(
                i_points[i])
            self.hlines_2 = torch.vstack(
                (self.hlines_2, hlines_))
            self.dx = torch.vstack((self.dx, dx_))
            self.bool = torch.vstack((self.bool, bool_))
            self.hlines_2_element = torch.vstack(
                (self.hlines_2_element, hlines_2_element_))

        self.length = torch.max(
            self.hlines_2[:, 0]) - torch.min(self.hlines_2[:, 0])
        self.hlines_2.requires_grad = True
        self.hlines_2_element = [x.item() for x in self.hlines_2_element]

import torch

""" Utilities functions """
def N0(x : torch.FloatTensor, dx : torch.FloatTensor, dy : torch.FloatTensor) -> torch.FloatTensor:
    """
    Shape function associated to bottom left corner of a quad-bilinear finite element
    
    Parameters
    ----------
    * **x** (torch.FloatTensor): tensor of shape $(N,2)$, with $N$ the total number of evaluated points
    * **dx** (torch.FloatTensor): tensor of shape $(N,1)$, gathering the horizontal side length of the elements in which lie the points `x`
    * **dy** (torch.FloatTensor): tensor of shape $(N,1)$, gathering the vertical side length of the elements in which lie the points `x`

    Returns
    -------
    * torch.FloatTensor: tensor of shape $(N,1)$ with the evaluation of the shape function for each point in `x`, in function of the size of the corresponding element.
    """
    res = 1/(dx*dy)*(dx/2 - x[:, 0])*(dy/2 - x[:, 1])
    return res


def N1(x, dx, dy):
    """
    Shape function associated to bottom right corner of a quad-bilinear finite element
    
    Parameters
    ----------
    * **x** (torch.FloatTensor): tensor of shape $(N,2)$, with $N$ the total number of evaluated points
    * **dx** (torch.FloatTensor): tensor of shape $(N,1)$, gathering the horizontal side length of the elements in which lie the points `x`
    * **dy** (torch.FloatTensor): tensor of shape $(N,1)$, gathering the vertical side length of the elements in which lie the points `x`

    Returns
    -------
    * torch.FloatTensor: tensor of shape $(N,1)$ with the evaluation of the shape function for each point in `x`, in function of the size of the corresponding element.
    """
    res = 1/(dx*dy)*(dx/2 + x[:, 0])*(dy/2 - x[:, 1])
    return res


def N2(x, dx, dy):
    """
    Shape function associated to top right corner of a quad-bilinear finite element
    
    Parameters
    ----------
    * **x** (torch.FloatTensor): tensor of shape $(N,2)$, with $N$ the total number of evaluated points
    * **dx** (torch.FloatTensor): tensor of shape $(N,1)$, gathering the horizontal side length of the elements in which lie the points `x`
    * **dy** (torch.FloatTensor): tensor of shape $(N,1)$, gathering the vertical side length of the elements in which lie the points `x`

    Returns
    -------
    * torch.FloatTensor: tensor of shape $(N,1)$ with the evaluation of the shape function for each point in `x`, in function of the size of the corresponding element.
    """
    res = 1/(dx*dy)*(dx/2 + x[:, 0])*(dy/2 + x[:, 1])
    return res


def N3(x, dx, dy):
    """
    Shape function associated to top left corner of a quad-bilinear finite element
    
    Parameters
    ----------
    * **x** (torch.FloatTensor): tensor of shape $(N,2)$, with $N$ the total number of evaluated points
    * **dx** (torch.FloatTensor): tensor of shape $(N,1)$, gathering the horizontal side length of the elements in which lie the points `x`
    * **dy** (torch.FloatTensor): tensor of shape $(N,1)$, gathering the vertical side length of the elements in which lie the points `x`

    Returns
    -------
    * torch.FloatTensor: tensor of shape $(N,1)$ with the evaluation of the shape function for each point in `x`, in function of the size of the corresponding element.
    """
    res = 1/(dx*dy)*(dx/2 - x[:, 0])*(dy/2 + x[:, 1])
    return res


def from_px_2_rwc(inputs_px):
    """
    Convert pixel coordinates to real-world coordinates 
        
    Parameters
    ----------
    * **inputs_px** (torch.FloatTensor): tensor of shape $(N_{px},2)$ regrouping all pixel coordinates to convert.

    Returns
    -------
    * torch.FloatTensor: tensor of shape $(N_{px},2)$ regrouping the equivalent real-world coordinates
    """
    return torch.hstack((inputs_px[:, 0].view(-1, 1),
                         inputs_px[:, 1].view(-1, 1)))


def from_rwc_2_px(inputs_rwc):
    """
    Convert real-world coordinates to pixels coordinates 
        
    Parameters
    ----------
    * **inputs_rwc** (torch.FloatTensor): tensor of shape $(N_{rwc},2)$ regrouping all real-world coordinates to convert.

    Returns
    -------
    * torch.FloatTensor: tensor of shape $(N_{rwc},2)$ regrouping the equivalent pixel coordinates
    """
    return torch.hstack((inputs_rwc[:, 0].view(-1, 1),
                         inputs_rwc[:, 1].view(-1, 1)))


def disp_from_rwc_2_px(disp_rwc):
    """
    Convert a displacement in real-world coordinates to pixels coordinates 
        
    Parameters
    ----------
    * **disp_rwc** (torch.FloatTensor): tensor of shape $(N_{rwc},2)$ regrouping the displacement field evaluated in $N_{rwc}$ points in real-world coordinates.

    Returns
    -------
    * torch.FloatTensor: tensor of shape $(N_{rwc},2)$ regrouping the equivalent displacement in pixel coordinates
    """
    return torch.hstack((disp_rwc[:, 0].view(-1, 1),
                         disp_rwc[:, 1].view(-1, 1)))


def loss_DIC(pixel_grid, pixel_train, I_0_sub, I_t_sub, model_u):
    """
    Compute the grey-level residual between the reference image and the deformed image which is corrected by the displacement `model_u`
        
    Parameters
    ----------
    * **pixel_grid** (torch.FloatTensor): The complete set of pixel coordinates of I_0 and I_t 
        
    * **pixel_train** (torch.FloatTensor): pixels on which is evaluated the grey-level residual. Tensor of shape $(N_{pix},2)$ with $N_{pix}$ the total number of training pixels. 
    Let us emphasize that `pixel_train` is a subset of `pixel_grid`. 
        
    * **I_0_sub** (torch.FloatTensor): `I_0` restricted to `pixel_train`. 
            
    * **I_t_sub** (torch.FloatTensor): `I_t` restricted to `pixel_train`.
         
    * **model_u**: displacement model used to deform `I_t` and make it match `I_0`.

    Returns
    -------
    * float: grey level residual $\\frac{1}{N_{pix}}\\sum_{i=1}{N_{pix}}\\bigg(I_0\\big(x_{px,i}\\big)-I_t\\big(x_{px,i}+u(x_{px,i})\\big)\\bigg)^2$
    """
    N_i = I_t_sub.shape[0] # number of rows of the sub-images
    N_j = I_t_sub.shape[1] # number of columns of the sub-images

    I_0_vec = I_0_sub.flatten()
    I_t_vec = I_t_sub.flatten()

    disp = model_u(from_px_2_rwc(pixel_train))
    inputs_translate = pixel_train + disp_from_rwc_2_px(disp) # pixel grid wraped with the displacement

    # Compute the pixel coordinates of each translated point
    i_def = torch.floor(inputs_translate[:, 0]).type(torch.int) 
    j_def = torch.floor(inputs_translate[:, 1]).type(torch.int)

    ij_def = torch.hstack((i_def.view(-1, 1), j_def.view(-1, 1)))
    index_top_left = i_def*N_j + j_def
    index_bot_left = (i_def+1)*N_j + j_def
    index_bot_right = (i_def+1)*N_j + j_def + 1
    index_top_right = i_def*N_j + j_def + 1

    # Keep the points that remain in the ROI  
    cond = (0 < ij_def[:, 0]) & (ij_def[:, 0] < N_i -
                                 2) & (0 < ij_def[:, 1]) & (ij_def[:, 1] < N_j-2)
    good_index = torch.where(cond)[0]

    I_0_predict = torch.zeros_like(I_0_vec)

    # Transformation to the element of reference to evaluate the shape functions 
    coord_locales = inputs_translate[good_index] - \
        pixel_grid[index_top_left[good_index], :] - \
        torch.tensor([1/2, 1/2])
    
    I_0_predict[good_index] += N0(coord_locales, dx=1, dy=1)*I_t_vec[index_top_left[good_index]] + \
        N1(coord_locales, dx=1, dy=1)*I_t_vec[index_bot_left[good_index]] + \
        N2(coord_locales, dx=1, dy=1)*I_t_vec[index_bot_right[good_index]] + \
        N3(coord_locales, dx=1, dy=1) * \
        I_t_vec[index_top_right[good_index]]

    return 1/pixel_train.shape[0]*torch.norm(I_0_vec - I_0_predict, 2)**2


def descente_gradient(pixel_grid, pixel_train, I_0_sub, I_t_sub, optimizer, model_u, loss_monitoring):
    """
    Perform a gradient descente step on loss_DIC
        
    Parameters
    ----------
    * **pixel_grid** (torch.FloatTensor): The complete set of pixel coordinates of I_0 and I_t 
           
    * **pixel_train** (torch.FloatTensor): pixels on which is evaluated the grey-level residual. Tensor of shape $(N_{pix},2)$ with $N_{pix}$ the total number of training pixels. 
    Let us emphasize that `pixel_train` is a subset of `pixel_grid`. 
        
    * **I_0_sub** (torch.FloatTensor): `I_0` restricted to `pixel_train`. 
            
    * **I_t_sub** (torch.FloatTensor): `I_t` restricted to `pixel_train`.
         
    * **model_u**: displacement model used to deform `I_t` and make it match `I_0`.

    * **optimizer** (torch.optim): optimizer object with respect to which is performed the gradient descente
        
    * **loss_monitoring** (list[float]): keep track of the optimization process
    """
    def closure():
        optimizer.zero_grad()

        loss_eval = loss_DIC(pixel_grid, pixel_train, I_0_sub, I_t_sub, model_u)
        loss_eval.backward()
        loss_monitoring.append(loss_eval.detach())

        return loss_eval

    optimizer.step(closure)


def reconstruction(pixel_grid, pixel_train, I_0_sub, I_t_sub, model_u):
    """
    Compute the image $I_t$ warped by the displacement field `model_u`
        
    Parameters
    ----------
    * **pixel_grid** (torch.FloatTensor): The complete set of pixel coordinates of I_0 and I_t 

    * **pixel_train** (torch.FloatTensor): pixels on which is evaluated the grey-level residual. Tensor of shape $(N_{pix},2)$ with $N_{pix}$ the total number of training pixels. 
    Let us emphasize that `pixel_train` is a subset of `pixel_grid`. 
        
    * **I_0_sub** (torch.FloatTensor): `I_0` restricted to `pixel_train`. 
            
    * **I_t_sub** (torch.FloatTensor): `I_t` restricted to `pixel_train`.
         
    * **model_u**: displacement model used to deform `I_t` and make it match `I_0`.
        
    Returns
    -------
    * torch.FloatTensor: tensor of shape $(N,M)$ representing $I_t$ warped by the displacement field `model_u`
    """
    
    N_i = I_t_sub.shape[0]
    N_j = I_t_sub.shape[1]

    I_0_vec = I_0_sub.flatten()
    I_t_vec = I_t_sub.flatten()

    disp = model_u(from_px_2_rwc(pixel_train))
    inputs_translate = pixel_train + disp_from_rwc_2_px(disp)

    i_def = torch.floor(inputs_translate[:, 0]).type(torch.int)
    j_def = torch.floor(inputs_translate[:, 1]).type(torch.int)

    ij_def = torch.hstack((i_def.view(-1, 1), j_def.view(-1, 1)))
    index_top_left = i_def*N_j + j_def
    index_bot_left = (i_def+1)*N_j + j_def
    index_bot_right = (i_def+1)*N_j + j_def + 1
    index_top_right = i_def*N_j + j_def + 1

    cond = (0 < ij_def[:, 0]) & (ij_def[:, 0] < N_i -
                                 2) & (0 < ij_def[:, 1]) & (ij_def[:, 1] < N_j-2)
    good_index = torch.where(cond)[0]

    I_0_predict = torch.zeros_like(I_0_vec)

    coord_locales = inputs_translate[good_index] - \
        pixel_grid[index_top_left[good_index], :] - \
        torch.tensor([1/2, 1/2])

    I_0_predict[good_index] += N0(coord_locales, dx=1, dy=1)*I_t_vec[index_top_left[good_index]] + \
        N1(coord_locales, dx=1, dy=1)*I_t_vec[index_bot_left[good_index]] + \
        N2(coord_locales, dx=1, dy=1)*I_t_vec[index_bot_right[good_index]] + \
        N3(coord_locales, dx=1, dy=1) * \
        I_t_vec[index_top_right[good_index]]

    return I_0_predict.cpu().detach().numpy()
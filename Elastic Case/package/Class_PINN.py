import torch
import torch.nn as nn


class PINN(nn.Module):
    """
    This is the PINN class, the Neural Network will be defined as a instance of that class. 
    """

    device: torch.device
    layers: list[int]
    N_FF: int

    def __init__(self, device, inputs, layers, N_FF, seed=None, activation=nn.Tanh()):
        """
        Initialize a `PINN` instance.

        Parameters
        ----------
        * **device**  (torch.device):
            Device on which is stored the PINN.

        * **inputs** (Inputs): 
            `Inputs` instance which contains all the geometrical information of the model. It is used to choose the right scaling factor for the input layer

        * **layers** (list[int]): 
            $[N_i, N_1,…,N_m, N_o]$ with $N_i$ the number of neurons in the input layer, $N_o$ the number of neurons in the ouput layer, $m$ the number of hidden layers and $N_i$ is the 
            number of neurons the $i$-th hidden layer.

        * **N_FF** (int): 
            Fourier-Feature rank

        * **seed** (int, optional): 
            Impose the seed for reproductibility. Defaults to None.

        * **activation** (optional): 
            Activation function. Defaults to `torch.nn.Tanh()`.
        """

        super(PINN, self).__init__()

        # Seed for initialization reproductibility
        if seed is not None:
            torch.manual_seed(seed)

        self.device = device  # Device specification

        self.__variable_min = torch.tensor(
            [inputs.x_variable_min, inputs.y_variable_min])
        self.__variable_max = torch.tensor(
            [inputs.x_variable_max, inputs.y_variable_max])

        self.__hidden = nn.ModuleList().to(self.device)
        self.layers = layers
        self.activation = activation

        self.N_FF = N_FF
        self.__freqs = torch.zeros(
            self.N_FF * self.layers[0], self.layers[0]).to(self.device)
        for i in range(self.layers[0]):
            self.__freqs[i::2, i] = torch.arange(1, self.N_FF+1)
        # Input Layer
        input_layer = nn.Linear(
            self.layers[0] * (2 * self.N_FF + 1), self.layers[1], bias=True)
        nn.init.xavier_normal_(input_layer.weight.data, gain=1.0)
        nn.init.zeros_(input_layer.bias.data)
        self.__hidden.append(input_layer)

        # Hidden layers
        for i, (input_size, output_size) in enumerate(zip(self.layers[1:-1], self.layers[2:-1])):
            linear = nn.Linear(input_size, output_size, bias=True)
            nn.init.xavier_normal_(linear.weight.data, gain=1.0)
            nn.init.zeros_(linear.bias.data)
            self.__hidden.append(linear)

        # Output layer
        output_layer = nn.Linear(self.layers[-2], self.layers[-1], bias=False)
        nn.init.xavier_normal_(output_layer.weight.data, gain=1.0)
        self.__hidden.append(output_layer)

    def forward(self, input_tensor):

        # Normalization layer
        input_tensor = input_tensor.to(self.device)
        input_tensor = torch.div(
            input_tensor - self.__variable_min, self.__variable_max - self.__variable_min)

        # Fourier features
        FF = torch.zeros(
            input_tensor.shape[0], input_tensor.shape[1] * (2 * self.N_FF + 1)).to(self.device)
        FF[:, 0:input_tensor.shape[1]] = input_tensor
        FF[:, input_tensor.shape[1]:input_tensor.shape[1] * (self.N_FF + 1)] = torch.sin(
            2 * torch.pi * torch.matmul(self.__freqs, input_tensor.T).T)
        FF[:, input_tensor.shape[1] * (self.N_FF + 1):input_tensor.shape[1] * (
            2 * self.N_FF + 1)] = torch.cos(2 * torch.pi * torch.matmul(self.__freqs, input_tensor.T).T)
        input_tensor = FF
        input_tensor.to(self.device)

        # Forward
        for (l, linear_transform) in zip(range(len(self.__hidden)), self.__hidden):
            # For input and hidden layers, apply activation function after linear transformation
            if l < len(self.__hidden) - 1:
                input_tensor = self.activation(linear_transform(input_tensor))

            # For output layer, apply only linear transformation
            else:
                output = linear_transform(input_tensor)

        return output

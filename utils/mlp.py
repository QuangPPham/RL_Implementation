import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_sizes=[64,64], hidden_activation='tanh', output_activation=None):
        super(MLP, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim

        # Map activation function names to PyTorch modules
        activation_dict = {
            None: nn.Identity(),
            'softmax': nn.Softmax(),
            'relu': nn.ReLU(),
            'tanh': nn.Tanh(),
            'sigmoid': nn.Sigmoid(),
            'leaky_relu': nn.LeakyReLU(),
            'elu': nn.ELU(),
            'gelu': nn.GELU()
        }

        if hidden_activation not in activation_dict:
            raise ValueError(f"Unsupported activation: {hidden_activation}. "
                             f"Choose from {list(activation_dict.keys())}")
        
        self.activation = activation_dict[hidden_activation]
        self.output_activation = activation_dict[output_activation]

        # Build layers for the network
        layers = []
        prev_dim = input_dim

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_dim, hidden_size))
            layers.append(self.activation)
            prev_dim = hidden_size

        layers.append(nn.Linear(prev_dim, output_dim))

        layers.append(self.output_activation)

        # Build network
        self.net = nn.Sequential(*layers)
        
    
    def forward(self, x):
        return self.net(x)
    
    def get_num_parameters(self):
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# Example usage:
if __name__ == "__main__":
    # Create a network with 10 input features, 2 output classes,
    # and 3 hidden layers of sizes [64, 32, 16]
    model = MLP(
        input_dim=10,
        output_dim=2,
        hidden_sizes=[64, 32, 16],
        hidden_activation='tanh'
    )
    
    print(model)
    print(f"\nTotal parameters: {model.get_num_parameters()}")
    
    # Test with random input
    batch_size = 5
    x = torch.randn(batch_size, 10)
    output = model(x)
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {output.shape}")

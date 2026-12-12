import torch
import torch.nn as nn

class MSEHead(nn.Module):
    
    def __init__(self, embed_dim: int, num_targets: int):
        super().__init__()
        self.linear = nn.Linear(embed_dim, num_targets)
        self.mse_loss = nn.MSELoss()

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        y_pred = self.linear(z)
        return self.mse_loss(y_pred, y)

    @torch.no_grad()
    def predict(self, z: torch.Tensor) -> torch.Tensor:
        return self.linear(z)

class MSEIdentityHead(nn.Module):
    """MSE head for encoders whose outputs already are the predictions; it has no parameters."""

    def __init__(self):
        super().__init__()
        self.mse_loss = nn.MSELoss()

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.mse_loss(z, y)

    @torch.no_grad()
    def predict(self, z: torch.Tensor) -> torch.Tensor:
        return z

class MSEModel(nn.Module):

    def __init__(self, encoder: nn.Module, embed_dim: int, num_targets: int, identity_head: bool = False):
        super().__init__()
        self.encoder = encoder
        self.num_targets = num_targets
        self.embed_dim = embed_dim
        self.loss = MSEIdentityHead() if identity_head else MSEHead(self.embed_dim, self.num_targets)

    def forward(self, inputs, weights, targets: torch.Tensor) -> torch.Tensor:
        predictions = self.encoder(inputs, weights)
        return self.loss(predictions, targets)

    @torch.no_grad()
    def predict(self, inputs, weights) -> torch.Tensor:
        predictions, _ = self.predict_with_embeddings(inputs, weights)
        return predictions

    @torch.no_grad()
    def predict_with_embeddings(self, inputs, weights) -> tuple[torch.Tensor, torch.Tensor]:
        """Return predictions together with the raw encoder embeddings.

        The embeddings are the encoder outputs before they are passed to the
        loss head, i.e. the features on which the regression head operates.
        """
        embeddings = self.encoder(inputs, weights)
        predictions = self.loss.predict(embeddings)
        return predictions, embeddings

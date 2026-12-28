import math

import torch
import torch.nn as nn
from torch import Tensor
from typing import Union, Tuple


def get_activation(type: str, dim: int) -> nn.Module:
    if type == "relu":
        return nn.ReLU()
    elif type == "leaky_relu":
        return nn.LeakyReLU()
    elif type == "elu":
        return nn.ELU()
    elif type == "prelu":
        return nn.PReLU(dim)
    else:
        raise ValueError(f"Activation {type} is not supported.")


class Deconv1d(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: int = 2,
                 stride: Union[Tuple[int, int], int] = 2,
                 padding: int = 0,
                 dropout: float = 0.2,
                 activation_type: str = "relu"):
        super(Deconv1d, self).__init__()
        self.out_channels = out_channels
        self.dropout = nn.Dropout(dropout)
        self.deconv = nn.ConvTranspose1d(in_channels,
                                         out_channels,
                                         kernel_size,
                                         stride=stride,
                                         padding=padding,
                                         bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = get_activation(activation_type, out_channels)

    def forward(self, x: Tensor) -> Tensor:
        """Defined Deconvolution operation

        Args:
            x (Tensor): tensor of shape `[batch, in_channels, dim1]`

        Returns:
            Tensor: tensor of shape `[batch, out_channels, dim2]`
        """
        x = self.dropout(x)
        x = self.deconv(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class Upsampling(nn.Module):
    def __init__(self,
                 latent_dim: int,
                 max_filters: int,
                 low_res_dim: int = 64,
                 min_deconv_dim: int = 32,
                 num_deconv_layers: int = 3,
                 kernel_size: int = 2,
                 stride: int = 2,
                 padding: int = 0,
                 dropout: float = 0.2,
                 activation_type: str = "relu",
                 device: Union[torch.device, str] = "cpu"):
        super(Upsampling, self).__init__()
        self.low_res_dim = low_res_dim
        low_res_features = min(min_deconv_dim * 2 ** num_deconv_layers, max_filters)
        self.low_res_features = low_res_features
        self.latent_lin = nn.Linear(latent_dim, low_res_dim * low_res_features)
        self.deconvs = nn.ModuleList()
        for i in range(num_deconv_layers):
            out_channels = min(min_deconv_dim * 2 ** (num_deconv_layers - i - 1), max_filters)
            deconv = Deconv1d(low_res_features, out_channels, kernel_size,
                              stride, padding, dropout, activation_type)
            self.deconvs.append(deconv)
            low_res_features = out_channels

    def forward(self, latent: Tensor) -> Tensor:
        """Upsampling

        Args:
            latent (Tensor): latent vector of shape `[batch, latent_dim]`

        Returns:
            h (Tensor):  tensor of shape `[B, min_deconv_dim, low_res_dim * stride**n_deconv_layer]`
        """
        h = self.latent_lin(latent)
        h = h.view(-1, self.low_res_features, self.low_res_dim)
        for deconv_layer in self.deconvs:
            h = deconv_layer(h)

        h = h.transpose(1, 2)

        return h


class LatentEncoder(nn.Module):
    """
    Diagonal-Gaussian amortisation head: hidden -> (z, mu, logsigma).

    `eps_dist` selects the reparameterisation noise:

      'gaussian' (default, correct)
          eps ~ N(0, I), so z ~ N(mu, sigma^2). This is the distribution the
          closed-form KL in `KLDivergence` is derived for.

      'uniform' (legacy, WRONG -- reproduces the published checkpoints)
          eps ~ U[0, 1). This is not a reparameterised Gaussian: eps is never
          negative and has mean 0.5, so samples are biased to mu + 0.5*sigma
          and span only half a sigma. Every KL value logged under this setting
          describes a distribution other than the one actually sampled. Kept
          solely so the NeurIPS-2025 architecture can be re-run for
          comparison; do not use it for new results.
    """

    #: Accepted values for `eps_dist`.
    EPS_DISTRIBUTIONS = ("gaussian", "uniform")

    def __init__(self, latent_dim: int, hidden_dim: int, eps_dist: str = "gaussian"):
        super(LatentEncoder, self).__init__()
        if eps_dist not in self.EPS_DISTRIBUTIONS:
            raise ValueError(
                f"eps_dist must be one of {self.EPS_DISTRIBUTIONS}, got {eps_dist!r}"
            )
        self.eps_dist = eps_dist
        self.linear_mu = nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 2),
                                       nn.Tanh(),
                                       nn.Linear(hidden_dim * 2, latent_dim))
        self.linear_logsigma = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.Tanh(),
            nn.Linear(hidden_dim * 2, latent_dim)
        )

    def forward(self, hidden: Tensor):
        mu = self.linear_mu(hidden)
        logsigma = self.linear_logsigma(hidden)
        if self.eps_dist == "gaussian":
            eps = torch.randn_like(mu)
        else:
            eps = torch.rand_like(mu)
        z = mu + eps * torch.exp(logsigma * 0.5)
        return z, mu, logsigma


def gaussian_kl(
        mu_q: Tensor,
        logvar_q: Tensor,
        mu_p: Tensor = None,
        logvar_p: Tensor = None,
) -> Tensor:
    """
    KL( N(mu_q, exp(logvar_q)) || N(mu_p, exp(logvar_p)) ), summed over the
    latent dimension, returned per batch element.

    With `mu_p`/`logvar_p` omitted the reference is the standard normal, which
    reduces to the familiar -0.5 * sum(1 + logvar - mu^2 - exp(logvar)).
    """
    if mu_p is None and logvar_p is None:
        kl = -0.5 * (1.0 + logvar_q - mu_q ** 2 - logvar_q.exp())
        return torch.sum(kl, dim=1)
    if mu_p is None or logvar_p is None:
        raise ValueError("pass both mu_p and logvar_p, or neither")
    kl = 0.5 * (
        (logvar_p - logvar_q)
        + (logvar_q.exp() + (mu_q - mu_p) ** 2) / logvar_p.exp()
        - 1.0
    )
    return torch.sum(kl, dim=1)


class KLDivergence:
    def __init__(self, reduction: str = "mean", **kwargs):
        super().__init__(**kwargs)
        assert reduction in ["sum", "mean", "none"]
        self.reduction = reduction

    def __call__(
            self,
            means: Tensor,
            logvars: Tensor,
            prior_means: Tensor = None,
            prior_logvars: Tensor = None,
    ) -> Tensor:
        """
        KL of the posterior from its prior. The prior defaults to N(0, I); pass
        `prior_means`/`prior_logvars` to score against a learned conditional
        prior p(z|c) instead, which is what `posterior: sequence` needs.
        """
        kl_cost = gaussian_kl(means, logvars, prior_means, prior_logvars)
        if self.reduction == "none":
            return kl_cost
        elif self.reduction == "sum":
            return torch.sum(kl_cost)
        else:
            return torch.mean(kl_cost, 0)


class SequenceEncoder(nn.Module):
    """
    Pools a token sequence into one fixed-width vector, for the CVAE posterior.

    This is the module that makes `q(z | x, c)` depend on x. Without it the
    "posterior" reads only the conditions -- which are identical for every
    antibody sharing an antigen and a description -- so the latent carries no
    information about which sequence is being reconstructed, the KL term has
    nothing to trade against, and the ELBO is not a bound on anything.

    It must be fed the TRUE target sequence, masked span included. Feeding it
    the masked sequence would make it one more view of the condition.
    """

    def __init__(
            self,
            num_embeddings: int,
            hidden_dim: int,
            max_len: int,
            padding_idx: int,
            num_layers: int = 2,
            nhead: int = 4,
            dropout: float = 0.1,
    ):
        super().__init__()
        self.padding_idx = padding_idx
        self.out_dim = hidden_dim
        self.token_embedding = nn.Embedding(num_embeddings, hidden_dim, padding_idx=padding_idx)
        pe = torch.zeros(max_len, hidden_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, hidden_dim, 2).float() * (-math.log(10000.0) / hidden_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # A buffer, so it follows .to(device) and lands in the checkpoint.
        self.register_buffer("positional_encoding", pe.unsqueeze(0), persistent=False)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nhead, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, token_ids: Tensor) -> Tensor:
        """token_ids: [batch, seq_len] -> [batch, hidden_dim]"""
        if token_ids.dim() != 2:
            raise ValueError(f"token_ids must be [batch, seq_len], got {tuple(token_ids.shape)}")
        seq_len = token_ids.size(1)
        if seq_len > self.positional_encoding.size(1):
            raise ValueError(
                f"sequence length {seq_len} exceeds the positional encoding table "
                f"({self.positional_encoding.size(1)}); raise cfg.model.max_ab_seq_len"
            )
        pad_mask = token_ids == self.padding_idx
        x = self.token_embedding(token_ids) + self.positional_encoding[:, :seq_len, :]
        h = self.encoder(x, src_key_padding_mask=pad_mask)
        # Masked mean pool: padding must not dilute the representation.
        keep = (~pad_mask).unsqueeze(-1).to(h.dtype)
        return (h * keep).sum(dim=1) / keep.sum(dim=1).clamp(min=1.0)

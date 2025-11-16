# feature_extractors.py
from typing import Sequence, Callable, Union, Optional

import gymnasium as gym
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class WeatherCNNExtractor(BaseFeaturesExtractor):
    """A CNN-based feature extractor for weather and navigation data.

    This feature extractor processes two types of observations:
    1. Navigation data ("nav"): 1D vector containing navigation information
    2. Weather data ("wx"): 4D tensor with shape (time, vars, height, width) containing
        spatiotemporal weather information

    The extractor applies:
    - A fully connected layer to navigation data
    - A convolutional neural network to weather data across spatial dimensions
    - Temporal flattening of weather features
    - Concatenation of navigation and weather embeddings
    - Optional final projection layer

    Args:
         observation_space (gym.spaces.Dict): Dictionary observation space containing
            "nav" and "wx" keys
         conv_channels (Sequence[int], optional): Number of output channels for each conv
            layer. Defaults to (16, 32, 64).
         kernel_sizes (Union[int, Sequence[int]], optional): Kernel sizes for conv layers.
              If int, same size used for all layers. Defaults to 3.
         strides (Union[int, Sequence[int]], optional): Stride values for conv layers.
              If int, same stride used for all layers. Defaults to 1.
         paddings (Union[int, Sequence[int]], optional): Padding values for conv layers.
              If int, same padding used for all layers. Defaults to 1.
         activation_fn (Callable[[], nn.Module], optional): Activation function factory.
              Defaults to nn.ReLU.
         pool_every (Optional[int], optional): Add MaxPool2d every N conv layers.
              If None, no pooling is applied. Defaults to None.
         pool_kernel (int, optional): Kernel size for MaxPool2d layers. Defaults to 2.
         nav_hidden (int, optional): Hidden dimension for navigation FC layer. Defaults
            to 32.
         fc_units (Optional[int], optional): Units in weather FC layer after conv.
              If None, uses Identity. Defaults to 128.
         features_dim (Optional[int], optional): Final output feature dimension.
              If None, uses concatenated nav+weather features. Defaults to 256.
         freeze (bool, optional): Whether to freeze weather conv and FC layers. Defaults
            to False.

    Attributes:
         t (int): Number of time steps in weather data
         nav_fc (nn.Sequential): Navigation feature extractor
         wx_conv (nn.Sequential): Weather convolutional layers
         wx_fc (nn.Sequential): Weather fully connected layer
         project (nn.Module): Final projection layer (Identity if features_dim is None)
         _features_dim (int): Final output feature dimension

    Forward Pass:
         Input: Dictionary with keys "nav" (B, N_nav) and "wx" (B, T, F, H, W)
         Output: Tensor of shape (B, features_dim) containing extracted features
    """

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        *,
        conv_channels: Sequence[int] = (16, 32, 64),
        kernel_sizes: Union[int, Sequence[int]] = 3,
        strides: Union[int, Sequence[int]] = 1,
        paddings: Union[int, Sequence[int]] = 1,
        activation_fn: Callable = None,
        pool_every: Optional[int] = None,
        pool_kernel: int = 2,
        nav_hidden: int = 32,
        fc_units: Optional[int] = 128,
        features_dim: Optional[int] = 256,
        freeze: bool = False,
    ):
        import torch
        import torch.nn as nn

        self._torch = torch

        if activation_fn is None:
            activation_fn = nn.ReLU

        super().__init__(observation_space, features_dim or 1)  # temp value
        nav_size = observation_space["nav"].shape[0]
        t, f, h, w = observation_space["wx"].shape  # (time, var, H, W)
        self.t = t
        self.nav_fc = nn.Sequential(
            nn.Linear(nav_size, nav_hidden),
            activation_fn(),
        )
        # broadcast scalar hyper-params
        if isinstance(kernel_sizes, int):
            kernel_sizes = [kernel_sizes] * len(conv_channels)
        if isinstance(strides, int):
            strides = [strides] * len(conv_channels)
        if isinstance(paddings, int):
            paddings = [paddings] * len(conv_channels)

        conv_blocks = []
        in_ch = f
        for i, out_ch in enumerate(conv_channels):
            conv_blocks.append(
                nn.Conv2d(
                    in_ch,
                    out_ch,
                    kernel_size=kernel_sizes[i],
                    stride=strides[i],
                    padding=paddings[i],
                )
            )
            conv_blocks.append(activation_fn())
            if pool_every is not None and (i + 1) % pool_every == 0:
                conv_blocks.append(nn.MaxPool2d(kernel_size=pool_kernel))
            in_ch = out_ch
        self.wx_conv = nn.Sequential(*conv_blocks)

        with torch.no_grad():
            dummy = torch.zeros(1, *observation_space["wx"].shape[1:])  # (1, F, H, W)
            conv_out = self.wx_conv(dummy).view(1, -1).shape[1]

        if fc_units is not None:
            self.wx_fc = nn.Sequential(
                nn.Linear(conv_out, fc_units),
                activation_fn(),
            )
            conv_out = fc_units
        else:
            self.wx_fc = nn.Identity()

        if freeze:
            for p in self.wx_conv.parameters():
                p.requires_grad = False
            for p in self.wx_fc.parameters():
                p.requires_grad = False

        # final feature size (nav + time×conv_out)
        self._features_dim = nav_hidden + conv_out * t
        if features_dim is not None:
            # final linear projector to requested dim
            self.project = nn.Linear(self._features_dim, features_dim)
            self._features_dim = features_dim
        else:
            self.project = nn.Identity()

    def forward(self, obs: dict):  # -> "torch.Tensor":
        """
        Parameters:
        obs : Dict[str, torch.Tensor]
            * "nav" → shape (B, N_nav)
            * "wx"  → shape (B, T, F, H, W)

        Returns:
        z : torch.Tensor
            Shape (B, self._features_dim) - the state embedding consumed by PPO.
        """
        nav_emb = self.nav_fc(obs["nav"])  # (B, nav_hidden)

        wx = obs["wx"]  # (B, T, F, H, W)
        b, t, f, h, w = wx.shape
        wx = wx.reshape(b * t, f, h, w)  # merge time into batch
        wx = self.wx_conv(wx)  # (B*T, C, H', W')
        wx = wx.view(b * t, -1)  # flatten spatial dims
        wx = self.wx_fc(wx)  # (B*T, conv_out)
        wx = wx.view(b, t, -1)  # (B, T, conv_out)
        wx_emb = wx.flatten(start_dim=1)  # (B, T*conv_out)

        z = self._torch.cat([nav_emb, wx_emb], dim=1)
        return self.project(z)

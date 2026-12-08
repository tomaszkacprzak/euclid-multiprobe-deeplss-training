from .nested_transfomer import NestedHierarchicalLocalWindowTransformer
from .common import RunningAvgStdScaler
import healpy as hp
import numpy as np
import torch
import torch.nn as nn

from euclid_multiprobe_deeplss_training.utils import logger
LOGGER = logger.get_logger(__file__)


class FlatToNested(nn.Module):
    def __init__(self, nested_shape):
        super().__init__()
        self.nested_shape = nested_shape

    def forward(self, x):
        # dimensions: (batch_size, num_channels, num_top_level_tokens, *nested_shape)
        return x.movedim(2, 1).contiguous().reshape(x.shape[0], *self.nested_shape)

class HealpixNestedHierarchicalLocalWindowTransformer(nn.Module):

    def __init__(self, batch_size, spins, num_pixels, nside, nside_down, num_input_maps, **kwargs):

        super().__init__()

        assert nside>nside_down, "nside must be greater than nside_down"

        self.batch_size = batch_size
        self.spins = spins
        self.nside = nside
        self.nside_down = nside_down
        self.num_pixels = num_pixels
        self.num_input_maps = num_input_maps
        self.num_scalar_maps = int(torch.sum(torch.where(spins==0, 1, 0)))
        self.num_complex_maps = int(torch.sum(torch.where(spins==2, 1, 0)))
        self.num_channels = int(self.num_scalar_maps + 2*self.num_complex_maps)
        self.num_nested_levels =  hp.nside2order(nside) - hp.nside2order(nside_down)
       
        # get the number of top-level healpix pixels present in the map, at nside_down
        num_pixels_per_top_level_token = hp.nside2npix(nside) // hp.nside2npix(nside_down)
        assert self.num_pixels % num_pixels_per_top_level_token ==0, f"Cannot split {num_pixels} pixels into {num_pixels_per_top_level_token} top-level tokens"
        num_top_level_tokens = num_pixels // num_pixels_per_top_level_token
        
        # get the number of nested levels of each top-level pixel
        nested_shape = (4,) * self.num_nested_levels
        self.nested_shape = (self.num_channels, num_top_level_tokens, *nested_shape)

        # nn modules
        self.transformer = NestedHierarchicalLocalWindowTransformer(num_nested_levels=self.num_nested_levels, in_channels=self.num_channels, **kwargs)
        self.scaler = RunningAvgStdScaler(num_channels=self.num_channels, per_sample=True, name="scaler_healpix_transformer")
        self.nester = FlatToNested(nested_shape=self.nested_shape)

        self.embed_dim = self.transformer.embed_dim
        self.trainable_sequence = nn.Sequential(
            self.scaler,
            self.nester,
            self.transformer,
        )
        self.trainable_input_shape = (self.batch_size, self.num_pixels, self.num_channels)

        LOGGER.debug(f"created HealpixNestedHierarchicalLocalWindowTransformer with nside={nside} nside_down={nside_down} num_pixels={num_pixels}")
        LOGGER.debug(f" -- spins={spins}")
        LOGGER.debug(f" -- num_input_maps={self.num_input_maps}")
        LOGGER.debug(f" -- num_channels={self.num_channels}")
        LOGGER.debug(f" -- num_nested_levels={self.num_nested_levels}")
        LOGGER.debug(f" -- nested_shape={self.nested_shape}")
        
    def forward(self, x, w=None):
        """Encode the unweighted maps; ``w`` is accepted for the shared interface."""

        # x is a list of channel tensors with shape (batch_size, num_pixels), they can have scalars or complex data types
        x_stacked = []
        for i, x_i in enumerate(x):
            if x_i.is_complex(): # convert complex tensors to real,imag channels if needed
                x_stacked.append(x_i.real)
                x_stacked.append(x_i.imag)
            else: # stack scalar tensors
                x_stacked.append(x_i)
        # dimensions: (batch_size, num_pixels, num_channels)
        x_stacked = torch.stack(x_stacked, dim=-1)

        return self.trainable_sequence(x_stacked)

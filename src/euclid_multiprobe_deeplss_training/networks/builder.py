import torch
import torch.nn as nn

from ..utils.logger import get_logger, prints_to_log

LOGGER = get_logger(__file__)

    
def build_encoder(encoder_name: str,
                  num_input_maps: int,
                  embed_dim: int | None,
                  nside: int,
                  nside_down: int,
                  num_pixels: int,
                  batch_size: int = None,
                  indices: list[int] = None,
                  encoder_args: dict | None = None,
                  physics_model = None,
                  device: torch.device | str | None = None):

    embed_dim = embed_dim if embed_dim is not None else physics_model.num_targets

    if encoder_name == "nested_transformer_hierarchical":
        
        from .healpix_transformer_hierarchical import HealpixNestedHierarchicalLocalWindowTransformer as TransformerClass

        constructor_args = {
            "base_embed_dim": 256,
            "growth": "128",
            "num_heads": 4,
            "window_levels": 3,
            "local_blocks_per_level": 1,
            "global_blocks": 1,
            "mlp_ratio": 4,
        }

        constructor_args.update(encoder_args or {})
        model = TransformerClass(
            batch_size=batch_size,
            nside=nside,
            nside_down=nside_down,
            num_pixels=num_pixels,
            num_input_maps=num_input_maps,
            embed_dim=embed_dim,
            spins=physics_model.maps_spins,
            **constructor_args,
        )

        LOGGER.info(f"Built {TransformerClass.__name__} {encoder_name}")
        LOGGER.info(f"  num_input_maps: {num_input_maps}, embed_dim: {embed_dim}")
        LOGGER.info(f"  encoder_args: {constructor_args}")

    elif encoder_name == "nested_transformer_plain":

        # predicts the targets directly, so embed_dim and nside_down are not used
        from .healpix_transformer_plain import HealpixPlainVisionTransformer
        model = HealpixPlainVisionTransformer(
            batch_size=batch_size,
            spins=physics_model.maps_spins,
            num_pixels=num_pixels,
            nside=nside,
            indices=indices,
            num_targets=physics_model.num_targets,
            **(encoder_args or {}),
        )


    elif encoder_name in ("nestattn", "nested_transformer_nestattn"):

        # predicts the targets directly, so embed_dim and nside_down are not used
        from .healpix_transformer_nestattn import HealpixNestattnTransformer
        model = HealpixNestattnTransformer(
            batch_size=batch_size,
            spins=physics_model.maps_spins,
            num_pixels=num_pixels,
            nside=nside,
            indices=indices,
            num_targets=physics_model.num_targets,
            **(encoder_args or {}),
        )


    elif encoder_name == "corrs_transformer":

        from .corrs_transformer import ShiftedWindowTransformerCorrNetwork
        constructor_args = {
            "batch_size": batch_size,
            "indices": indices,
            "nside": nside,
            "nside_down": nside_down,
            "num_channels": num_input_maps,
            "spins": physics_model.maps_spins,
            "embed_dim": embed_dim,
            "device": device,
        }
        constructor_args.update(encoder_args or {})

        with prints_to_log("corrs_transformer"):
            model = ShiftedWindowTransformerCorrNetwork(**constructor_args)


    elif encoder_name == "corrs_mlp":

        from .corrs_mlp import CorrsMLP
        constructor_args = {
            "batch_size": batch_size,
            "indices": indices,
            "nside": nside,
            "nside_down": nside_down,
            "num_channels": num_input_maps,
            "spins": physics_model.maps_spins,
            "embed_dim": embed_dim,
            "device": device,
        }
        constructor_args.update(encoder_args or {})

        with prints_to_log("corrs_mlp"):
            model = CorrsMLP(**constructor_args)


    elif encoder_name == "corrs_pca":

        from .corrs_pca import CorrsPCA
        constructor_args = {
            "batch_size": batch_size,
            "indices": indices,
            "nside": nside,
            "nside_down": nside_down,
            "num_channels": num_input_maps,
            "spins": physics_model.maps_spins,
            "embed_dim": embed_dim,
            "device": device,
        }
        constructor_args.update(encoder_args or {})

        with prints_to_log("corrs_pca"):
            model = CorrsPCA(**constructor_args)


    elif encoder_name == "deepsphere_resnet":

        from .deepsphere_resnet import ResnetDeepSphereRegressor
        constructor_args = {
            "nside": nside,
            "nside_down": nside_down,
            "indices": indices,
            "num_pixels": num_pixels,
            "num_input_maps": num_input_maps,
            "batch_size": batch_size,
            "embed_dim": embed_dim,
            "spins": physics_model.maps_spins,
            "n_filters": 32,
            "downsampling_layers": 2,
            "cheby_layers": 2,
            "residual_layers": 6,
            "poly_degree": 5,
            "n_neighbors": 20,
        }
        constructor_args.update(encoder_args or {})

        model = ResnetDeepSphereRegressor(**constructor_args)

        LOGGER.info(f"Built ResnetDeepSphereRegressor {encoder_name}")
        LOGGER.info(f"  num_input_maps: {num_input_maps}, embed_dim: {constructor_args['embed_dim']}")
        LOGGER.info(f"  encoder_args: {constructor_args}")




    elif encoder_name == "patchcnn_resnet":

        # predicts the targets directly, so embed_dim is not used
        from .patchcnn_resnet import PatchCnnResnet
        model = PatchCnnResnet(
            batch_size=batch_size,
            spins=physics_model.maps_spins,
            num_pixels=num_pixels,
            nside=nside,
            nside_down=nside_down,
            indices=indices,
            num_targets=physics_model.num_targets,
            num_input_maps=num_input_maps,
            **(encoder_args or {}),
        )


    else:

        raise ValueError(f"Encoder {encoder_name} not supported")

    return model



def build_loss(loss_name: str,
               encoder: nn.Module,
               embed_dim: int,
               num_targets: int,
               batch_size: int,
               loss_args: dict | None = None):

    embed_dim = embed_dim if embed_dim is not None else num_targets

    if loss_name == "mse":

        from .losses import MSEModel
        # encoders that predict the targets themselves get the identity head instead of a linear one
        model = MSEModel(encoder, embed_dim, num_targets, identity_head=getattr(encoder, "predicts_targets", False))
        

    else:

        raise ValueError(f"Loss {loss_name} not supported")

    


    return model

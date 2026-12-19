# Copyright (C) 2026 FHNW, Institute for Data Science

"""
Created February 2026
Author: Tomasz Kacprzak
"""

import glob
import warnings

import torch
import webdataset
import numpy as np

from euclid_multiprobe_deeplss_training.utils import logger

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("once", category=UserWarning)
LOGGER = logger.get_logger(__file__)

# Seed for the train/validation file split and the shard order when the caller
# gives none. It matches the ``training.seed`` used in the configs, so tools
# that build a validation loader without a seed get the trainer's split.
DEFAULT_SEED = 42


class OntheflyPipeline:
    """
    Sets up a dataset for the onthefly cosmologies.

    Channel lists are stacked at that boundary and restored afterwards.
    The physics model returns ``(inputs, weights, targets)``. Each batch yields
    ``(inputs, weights, targets, indices)``, preserving the physics weights.

    ``seed`` fixes the file permutation behind the train/validation split and
    the shard order. Training and validation loaders built with the same seed
    get disjoint files; ``None`` means ``DEFAULT_SEED``.
    """
    def __init__(
        self, 
        webds_pattern, 
        batch_size, 
        physics_model, 
        batch_sampler=None,
        device="cuda", 
        validation=False, 
        num_workers=1,
        seed=DEFAULT_SEED,
        infer_shapes=True,
    ):

        self.physics_model = physics_model
        self.device = device
        self.batch_size = batch_size
        # A missing seed used to reseed from OS entropy, giving every loader
        # (training, validation, each rank, each restart) its own split.
        self.seed = DEFAULT_SEED if seed is None else int(seed)

        # get webdataset dataset; a local generator leaves NumPy's global
        # random state untouched
        list_files = np.array(sorted(glob.glob(webds_pattern)))
        permutation = np.random.RandomState(self.seed).permutation(len(list_files))
        list_files = list(list_files[permutation])
        LOGGER.info(f"found {len(list_files)} files, split seed {self.seed}")

        # split the files into training and validation
        validation_fraction = 0.2
        if validation:
            list_files = list_files[:int(len(list_files) * validation_fraction)]
            LOGGER.info(f"using {len(list_files)} files for validation")
        else:
            list_files = list_files[int(len(list_files) * validation_fraction):]
            LOGGER.info(f"using {len(list_files)} files for training")

        dataset = (
            webdataset.WebDataset(
                list_files, 
                shardshuffle=1000,
                seed = self.seed,
                nodesplitter=webdataset.split_by_node,
                workersplitter=webdataset.split_by_worker,
            )
            .decode()
            .to_tuple(
                "maps_float32.pth",
                "vec_int32.pth",
                "vec_float32.pth",
            )
            # .batched(self.batch_size, partial=False)
        )
        
        # get torch DataLoader
        # self.loader = DataLoader(dataset, **kwargs)
        worker_options = {"prefetch_factor": 1, "persistent_workers": True} if num_workers else {}
        self.loader = webdataset.WebLoader(
                        dataset,
                        pin_memory=torch.device(device).type == "cuda",
                        num_workers=num_workers, 
                        **worker_options,
                        batch_size=self.batch_size,
                        drop_last=True,
                      )


        # Training needs metadata before constructing its encoder. One-batch
        # diagnostics can skip this extra physics evaluation and allocation.
        if infer_shapes:
            for inputs, _weights, targets, _indices in self.__iter__():
                if isinstance(inputs, torch.Tensor):
                    self.num_maps = inputs.shape[-1]
                    self.num_pixels = inputs.shape[1]
                else:
                    self.num_maps = len(inputs)
                    self.num_pixels = inputs[0].shape[1]
                self.num_targets = targets.shape[1]
                break

            LOGGER.info(f"Created OntheflyPipeline with num_pixels={self.num_pixels}, num_maps={self.num_maps}, num_targets={self.num_targets}")


    def __iter__(self):

        batch_count = 0
        
        for batch in self.loader:

            with torch.no_grad():

                # move to GPU
                batch = tuple(tensor.to(self.device, non_blocking=True) for tensor in batch)

                # add physics augmentations
                inputs, weights, targets = self.physics_model(batch)

                for i, inp in enumerate(inputs):
                    LOGGER.debug(f"OntheflyPipeline: Batch {batch_count:>6d} inputs[{i}].shape={inp.shape} dtype={inp.dtype}")

            LOGGER.debug(f"Batch {batch_count:>6d} physics len {len(inputs)}")

            batch_count += 1

            yield inputs, weights, targets, batch[1]



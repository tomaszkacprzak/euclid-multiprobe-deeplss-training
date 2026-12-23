# euclid-multiprobe-deeplss-training

PyTorch tools for training and inference in the Euclid multiprobe DeepLSS
pipeline. The repository packages projected CosmoGrid maps into survey-patch
datasets, applies on-the-fly physics models, trains neural summaries of
large-scale structure, and fits conditional likelihoods to their predictions.

Applications include joint weak-lensing and galaxy-clustering parameter
inference, cosmological and nuisance-parameter estimation, and comparisons of
map-based and two-point-statistic encoders. Survey geometry, redshift bins,
noise, modelling choices and priors are configured in YAML. The repository
consumes simulation products and survey auxiliary files; it does not generate
the underlying cosmological simulations.

## Installation

Python 3.12 or later is required (matching Nestcorr). Install with uv:

```bash
uv sync --extra dev
uv run euclid-deeplss-training info
```

Power-spectrum routes require `cuhpx` and CUDA. Correlation routes use
`nestcorr` on CPU or CUDA; its Git source is pinned in `pyproject.toml` to the
current API. `trianglechain` is fetched from the external GitLab source in
`pyproject.toml`. A complete installation requires access to both sources.
`cuhpx` is imported by the relevant modules but is not declared as a runtime
dependency. CPU execution is available for compatible model routes, not every
command.

For development with the sibling Nestcorr checkout, install it into the same
environment with `uv pip install --python .venv/bin/python --no-deps -e ../nestcorr`.
Use `.venv/bin/python` and `.venv/bin/euclid-deeplss-training` directly to retain
that editable installation without an automatic project sync.

The shear physics model's configured scale cuts also require the sibling
Nestconv checkout: install it in the same environment with
`uv pip install --python .venv/bin/python --no-deps -e ../nestconv`.

### Correlation geometry

Generate a reusable Nestcorr schema-9 cache before training a
`corrs_transformer` encoder or running `calccorrs`. For `nside=512` (`L=9`):

```bash
uv run nestcorr generate_pairs 9 --nd 1 -o pairs_L09_nd1.h5
```

Encoders default to `pairs_L{L:02d}_nd1.h5` in the working directory; set
`training.encoder_args.pairs_filename` to use another path. The `calccorrs`
diagnostic requires an explicit cache through `calccorrs.pairs_filename` in
YAML. Generate
angular bins with `--binning angular`; both encoders read the bin count from
the cache rather than assuming a fixed sequence length. Old Pyracorr caches
must be regenerated; models never generate geometry during construction.

The integration uses `NestcorrFastFootprint` with symmetrized channel pairs.
Inputs contain all descendants of the sorted NESTED footprint pixels at
`nside_down`. Outputs are real plus-like correlations with shape
`[batch, channels, channels, bins]`; spin-2 minus and imaginary components are
not included. Standard caches have `L+1` bins, so older correlation-network
checkpoints using doubled bins are incompatible and must be retrained.
Empty/zero-weight bins remain NaN in diagnostic files and are replaced by zero
before the encoders' normalization layers. Encoder execution uses PyTorch to
preserve gradients.

The supplied configs contain machine-specific dataset and auxiliary-file paths.
Adapt them before running data-dependent commands.


## Conventions

Code variables 

| Name      | Decription                                                 |
|-----------|------------------------------------------------------------|
| `kg`      | Weak lensing convergence                                   | 
| `dg`      | Galaxy clustering density contrast (lenses)                | 
| `ia`      | Linear intrinsic galaxy alignment convergence (NLA model)  | 
| `ds`      | Galaxy clustering density contrast (sources)               |
| `dm`      | Clustering magnification map for lenses                    |


## Workflow

1. `webdataset`: package projected simulation maps into tar shards.
2. `datastats`: inspect map channels and parameter labels.
3. Optionally use `calccls` or `calccorrs` to inspect two-point statistics, and
   `modelprofile` to inspect model cost.
4. `train`: learn a neural summary/parameter predictor.
5. `predict`: apply a checkpoint to validation examples and save label/prediction pairs.
6. `likelihood`: fit a conditional density from those pairs and optionally sample posteriors.

The statistics commands are diagnostic branches, not prerequisites for training:
statistic-based encoders compute their summaries inside the model. The loader
uses a fixed 20% shard split for validation and the remaining 80% for training,
selected from `training.records_pattern`.

After adapting paths and completing the settings, a typical sequence is:

```bash
# Skip packaging if WebDataset shards already exist.
uv run euclid-deeplss-training --config configs/example.yaml \
  webdataset --indices '0>9' --max-sleep 0

# Shared survey settings + experiment settings + local overrides.
uv run euclid-deeplss-training --config configs/example.yaml \
  configs/conf_nside512_EuclidDR1F.yaml configs/conf_nside512_mse_mapnvit.yaml \
  local-overrides.yaml train --tag map-experiment --wandb-mode offline

# Reuse the resolved model and physics configuration.
uv run euclid-deeplss-training --config results/map-experiment/config.yaml \
  predict --checkpoint results/map-experiment/checkpoint-latest.pt \
  --output-file predictions.h5 --num-examples 1000 --device cuda

uv run euclid-deeplss-training --config results/map-experiment/config.yaml \
  likelihood --input-file predictions.h5 --output-file likelihood.pt
```

Use a distinct training tag for each new run: starting without a resume
checkpoint clears existing contents of `checkpoint_dir/tag`.

The linear shear physics model caches NestConv geometry for both small- and
large-scale smoothing in `checkpoint_dir/tag/smoothers/`. In DDP, rank zero
creates missing files before other ranks load them; existing files are loaded
on every rank. This directory must be on storage shared by all ranks. Cache
filenames include the resolution, ordered pixel footprint, and smoothing scale
in a fingerprint so changed settings cannot reuse incompatible geometry.
Smoothers follow checkpoint cleanup: resuming preserves and reuses them,
while starting a fresh run clears them along with the other run outputs.
Without a checkpoint directory, smoothers are constructed in memory as before.

## Configuration

Every data/model command requires `--config`. Supply YAML filenames **before the
subcommand**. Both forms below work:

```bash
uv run euclid-deeplss-training --config base.yaml experiment.yaml local.yaml train
uv run euclid-deeplss-training --config base.yaml --config experiment.yaml \
  --config local.yaml train
```

The same forms apply to `calccorrs`. Comma-separated path groups also work,
including when mixed with repeated `--config` options:

```bash
uv run euclid-deeplss-training --config survey.yaml experiment.yaml local.yaml calccorrs
uv run euclid-deeplss-training --config=survey.yaml,experiment.yaml --config local.yaml calccorrs
```

Files merge from left to right. Nested mappings merge recursively; later scalar
values, lists and nulls replace earlier values. Unrelated keys survive. A file
can contain only the sections/options it contributes, so survey, experiment,
likelihood and local settings can live in separate files. CLI overrides apply
after merging. Some flags have explicit defaults that also override YAML values.

| Top-level section | Purpose and consumers |
| --- | --- |
| `forward_model` | Survey and physics: `dirs`, `files`, `survey`, `analysis`, `master_seed`, modelling and priors. Used by map workflows and likelihood posterior plots. `forward_model.webdataset` holds shard-generation options. |
| `training` | Records pattern, physics model, encoder, loss, optimization, batching, device, validation, checkpoints and W&B. Also supplies data/model settings for diagnostics and prediction. |
| `likelihood` | Density-model type/arguments, fitting settings and optional MCMC settings for `likelihood`. |
| `calccls` | Optional `lmax` override for the power-spectrum diagnostic. |
| `calccorrs` | Required `pairs_filename` geometry cache and optional `device` override. |

The supplied files illustrate this organization:

- `configs/example.yaml`: combined reference settings for the three main sections.
- `configs/conf_nside512_EuclidDR1F.yaml`: shared survey/physics settings.
- `configs/conf_nside512_mse_mapnvit.yaml`: map-transformer training and likelihood settings.
- `configs/conf_nside512_mse_corrswin.yaml`: correlation-transformer training and likelihood settings.
- A user-created local file: machine paths, devices, batch sizes and logging overrides.

For example, `local-overrides.yaml` could contain:

```yaml
forward_model:
  webdataset:
    input_dir: /data/CosmoGridV1
    output_dir: /data/shards
training:
  records_pattern: /data/shards/EuclidDR1F*.tar
  checkpoint_dir: results
  batch_size: 8
  num_workers: 2
  use_ddp: false
  wandb_mode: offline
likelihood:
  batch_size: 128
```

There are no separate top-level `predict`, `datastats` or `modelprofile`
sections: these commands reuse `training`. The experiment files contain
`training.config_forward_model`, but the current loader does **not** use it to
include another file automatically; pass the survey file explicitly.
`configs/example.yaml` is not loaded implicitly either. Some workflows index
required keys directly, so ensure the merged configuration contains their
complete settings. Relative config filenames are resolved from the working
directory; resource paths follow the consuming module's path handling.

## Commands in workflow order

All commands accept `--help`. Global options are `--config`,
`--verbosity {debug,info,warning,error,critical}` (default `info`) and `--version`.
Place global options before the subcommand, for example:

```bash
uv run euclid-deeplss-training --config configs/example.yaml --verbosity debug train --help
```

### 1. `info` — inspect the installed package

**Config:** none. **Additional arguments:** none.
**Output:** package name and version on stdout. Running without a subcommand
also prints this information; `--version` prints the console-script version.

### 2. `webdataset` — prepare map shards

**Config:** `forward_model`: survey/map selection, analysis settings, pixel and
metadata files, and nested `forward_model.webdataset` options. Neither
`training` nor `likelihood` is required.

| Additional argument | Meaning |
| --- | --- |
| `--input-dir PATH` | Override the projected CosmoGrid input directory. |
| `--output-dir PATH` | Override the shard output directory. |
| `--cosmogrid-version {1,1.1}` | Select the input file conventions. |
| `--file-suffix TEXT` | Add a suffix to shard filenames. |
| `--indices SPEC` | Processing indices, e.g. `0,1,4` or inclusive `'0>9'`. |
| `--n-cosmos-per-file N` | Cosmology block size per output file. |
| `--max-sleep SECONDS` | Maximum pre-copy delay to reduce I/O clashes. |
| `--debug` / `--no-debug` | Override debug mode. |

All flags default to unset and override their corresponding nested config keys.
**Output:** tar shards per survey patch and processing index, with
`maps_float32.pth` map tensors, `vec_int32.pth` metadata and `vec_float32.pth`
parameters; a merged `config.yaml` is saved alongside them. Debug output goes
into an output `debug/` subdirectory.

### 3. `datastats` — inspect the training data

**Config:** `forward_model` and `training`: survey/physics and resolution settings,
`records_pattern`, `batch_size` and `num_workers`. The current implementation
uses the linear on-the-fly physics model.
**Additional arguments:** none.
**Output:** map-channel/label statistics and profiler summaries on stdout/logs,
`maps_batch_1.npz` in the working directory (one `channel_<index>` array per
channel, preserving complex shear), and scheduled traces under
`torch_profiler_logs/`. Device selection is automatic (CUDA if available, else CPU).
Complex channels report separate real and imaginary statistics.

### `plot_channel_maps` — view a physics-processed example

This diagnostic uses the same composite configuration, physics-model selection,
model arguments and training scalers as `train`. It processes one batch of size
one with zero loader workers, without building an encoder. Smoothing is applied
by the physics model according to `training.physics_model_args`.

Run from the directory containing the two survey/experiment files:

```bash
euclid-deeplss-training --config conf_nside512_shear_EuclidDR1F.yaml \
  conf_nside512_mse_mapnvit.yaml plot_channel_maps --device cpu \
  --output-file output/pdf/channel_maps_EuclidDR1F_nside512.pdf
```

`--device` defaults to the training configuration; `--output-file` defaults to
`channel_maps.pdf`; `--dpi` defaults to 300. The command uses `training.seed`
(falling back to `forward_model.master_seed`) for physics and shard sampling.
It loads only the explicitly supplied config files.

The large, single-page PDF has one row per scalar channel, with a half-sky
`orthview` and a 10 x 10 degree `gnomview`. Complex shear becomes separate
gamma-1 and gamma-2 rows, giving 24 rows for the six-bin shear model. Both views
center on the loaded NESTED footprint and share percentile color limits per
row. Unloaded pixels are masked. The caption reports how many loaded pixels
are visible in the half-sky view, since disconnected footprints may extend
behind the horizon. Shear components retain their original map basis.

### 4. `calccls` — inspect angular power spectra (optional)

**Config:** `forward_model` and `training` for survey geometry, physics model,
training data, resolution and device; optional `calccls.lmax` for the multipole
limit. Requires CuHPX/CUDA transforms.

| Additional argument | Meaning / default |
| --- | --- |
| `--output-path PATH` | Auto-spectrum HDF5 output; default `cls.h5`. |
| `--num-examples N` | Requested example limit; default `100`. |

**Output:** the requested HDF5 file containing `cls_0`, `cls_1`, etc., `labels`
and `inds`; a companion `<stem>_cross.h5` containing all auto/cross pairs; and
HTML dashboards alongside both files.

### 5. `calccorrs` — inspect two-point correlations (optional)

**Config:** `forward_model` and `training`: survey geometry,
`analysis.n_side`/`n_side_down`, physics model, records, batch size and workers.
Uses Nestcorr and a pre-generated geometry cache (see installation above).
Select it with `calccorrs.pairs_filename` in YAML.
The file determines the neighbour distance, output binning, and bin
count. Its resolution must match `analysis.n_side`. This command never creates
pairs or changes the cache's bins. For example:

```yaml
calccorrs:
  pairs_filename: /data/geometry/pairs_L09_nd1.h5
  device: cpu
```

After adding this block to `local-overrides.yaml`, run:

```bash
uv run euclid-deeplss-training --config configs/example.yaml local-overrides.yaml calccorrs
```

`--device` overrides `calccorrs.device`, which overrides `training.device`.
If none is set, CUDA is selected when available and CPU otherwise.

| Additional argument | Meaning / default |
| --- | --- |
| `--device DEVICE` | Override the diagnostic device, e.g. `cpu` or `cuda`. |
| `--output-dir PATH` | Destination directory; default `corrs`. |
| `--file-index N` | Output index and random-seed selector; default `0`. |
| `--num-batches-per-file N` | Maximum input batches written per output file; default `100`. |
| `--dataset-split {training,validation}` | Input split; default `training`. |

**Output:** `corrs_<split>_<index:06d>.h5` with per-batch `separations`,
`correlations`, `labels` and `inds` datasets, and an HTML dashboard. File metadata
records the source cache, resolution, neighbour distance, and binning scheme.
Standard bins retain inherited output orders `L, L-1, ..., 0`, saved in
`output_orders`; angular bins retain the saved increasing intervals in
`angular_bin_edges` and their `bins_per_octave`. The final correlation axis and
separations follow this stored order, including empty bins with NaN values.
Separations are representative accepted-block centre medians in radians; angular
edges are not exact bounds on all descendant-pixel separations. `--file-index`
does not select a single input tar shard.

### 6. `modelprofile` — inspect model cost (optional)

**Config:** `forward_model` and `training`: records/batching, resolutions,
`physics_model`, `physics_model_args`, `encoder_name`, `encoder_args`, `embed_dim`
and `loss_function`/`loss_args`. The profiler creates the same physics model,
dataloader, encoder and loss model as `train` and passes per-channel maps from
the configured physics model directly to the configured encoder. Multi-model
configurations (`training.encoder_models`) are rejected; use a single-model
configuration.

| Additional argument | Meaning / default |
| --- | --- |
| `--stage {loader,forward,backward,all}` | Which stage to profile (default `all`): `loader` runs only the dataloader, batch preparation and physics transforms (including smoothing); `forward` runs the encoder and loss; `backward` also backpropagates; `all` covers loader, forward and backward. |

**Output:** model specifications, tensor shapes and timing/memory profiler
summaries, with scheduled traces under `torch_profiler_logs/`. It profiles up
to 20 batches without fitting or saving a checkpoint. Device selection is
automatic.

### 7. `train` — fit the neural model

**Config:** `forward_model` and `training`. Supply data and physics-model settings,
encoder/arguments, embedding dimension, loss/arguments, optimization, batching,
validation schedule, checkpointing and logging settings. Encoders include map
transformers and power-spectrum/correlation networks, whose dependencies and
device requirements differ.

Optimizers are configured with an `optimizer` block containing a `recipe` and
`recipe_args`; multi-model configs place this block in each `encoder_models`
entry. The `basic` recipe uses AdamW with a constant learning rate and accepts
`learning_rate` and `weight_decay` (default `1e-4`). The `cosine_schedule`
recipe additionally accepts `t_max` (cosine decay length in optimizer steps) and
`eta_min` (default `0`). The `warmup_cosine` recipe linearly warms up the
learning rate over `warmup_steps` optimizer steps and then cosine-anneals it to
`eta_min` over `total_steps` (aliases `t_max`, `max_steps` or `T_max`); it
holds at `eta_min` afterwards unless `oscillate: true` is set, in which case
the cosine repeats between `eta_min` and `learning_rate` like
`CosineAnnealingLR`.
Legacy `learning_rate` settings map to the `basic` recipe. Optimizer and
scheduler state are stored in checkpoints and restored on resume.

| Additional argument | Meaning / default |
| --- | --- |
| `--resume-from-checkpoint PATH` | Restore model/optimizer and training progress. |
| `--checkpoint-dir PATH` | Override the base checkpoint directory. |
| `--max-steps N` | Limit steps in this invocation. |
| `--device DEVICE` | Override the training device, e.g. `cpu` or `cuda`. |
| `--wandb-mode {online,offline,disabled}` | Override W&B logging mode. |
| `--tag TEXT` | Run subdirectory/name; CLI default `test-run` overrides a configured tag. |

Other flags default to unset. Multi-process training uses `torchrun` environment
variables when `training.use_ddp` is enabled.
**Output:** loss/evaluation logs and optional W&B records;
`checkpoint_dir/tag/config.yaml`, `checkpoint-latest.pt` and periodic
`checkpoint-step-XXXXXX.pt`. Validation produces evaluation label/prediction
HDF5 files and diagnostic plots according to the configured schedule.

### 8. `predict` — generate validation summaries

**Config:** `forward_model` and `training`, with data, physics, encoder,
embedding and loss settings matching the checkpoint. `likelihood` is not required.

| Additional argument | Meaning / default |
| --- | --- |
| `--checkpoint PATH` | **Required:** checkpoint with model weights. |
| `--output-file PATH` | **Required:** destination HDF5 file. |
| `--batch-size N` | Override `training.batch_size`. |
| `--num-examples N` | Requested validation example count; default `1000`. |
| `--device DEVICE` | Evaluation device; CLI default `cuda`. Use `cpu` for compatible CPU routes. |

**Output:** HDF5 datasets `labels`, `predictions` and `indices`, plus
physics-model and parameter-name attributes. The command consumes the validation
split subject to the example limit; it does not necessarily process the full
validation set despite the short CLI help description.

### 9. `likelihood` — fit a density and optionally sample posteriors

**Config:** `likelihood`: model type (`mdn` or `cnffm`), `model_args`, epochs,
batch size, learning rate, validation fraction, seed and device. Adding
`mcmc_num_samples` enables posterior sampling/plots and also requires `training`
(physics model/arguments) and `forward_model` (parameters/priors). MCMC settings
select Metropolis–Hastings (`mh`) or Hamiltonian Monte Carlo (`hmc`), observations,
sample count, burn-in and proposal/integration settings.

| Additional argument | Meaning / default |
| --- | --- |
| `--input-file PATH` | **Required:** prediction HDF5 containing `labels` and `predictions`. |
| `--output-file PATH` | **Required:** trained likelihood model destination. |
| `--device DEVICE` | Override `likelihood.device`; unset by default. |

**Output:** saved likelihood model, fit diagnostic `<output-stem>.png`, and,
when MCMC is enabled, `<stem>_<sampler>_triangle_chain_<observation>.png` plots.
Input pairs are split into disjoint training/validation sets using
`likelihood.validation_fraction`, independently of the map-shard split.

## Development

`onthefly_linear_shear` returns `(inputs, weights, targets)`. Inputs and weights
are matching channel lists; weights retain the physics model's source counts
and masks before map smoothing, normalization, and scaling. `OntheflyPipeline`
yields `(inputs, weights, targets, indices)`.

Weight arguments are named `weights` alongside descriptive map arguments such
as `inputs` or `maps`. Mathematical argument names match case: `x` pairs with
`w` (map encoders and smoothing), and `X` pairs with `W` (the flow-matching loss).

Loss models accept `model(inputs, weights, targets)` and
`model.predict(inputs, weights)`, forwarding both inputs and weights to their
encoder. Map encoders ignore the weights and process the maps as before.
`corrs_transformer` uses the supplied weights for correlations, unless
`weighted_correlations: false` is explicitly configured.

`NestChannelScalecut` applies a channel-specific HEALPix scale cut by reducing
each NESTED descendant block and copying its value back to the original pixels.
It requires both the map tensor `x` (batch, pixels, channels) and real,
nonnegative statistical weights `w` broadcastable to that shape:

```python
from euclid_multiprobe_deeplss_training.networks.smoothing import NestChannelScalecut

scalecut = NestChannelScalecut(
    nside=512, nside_base=16, nside_lower=[128, 256], operator="mean",
)
smoothed_maps = scalecut(x, w)
```

For each channel and target pixel, `mean` computes `sum(w*x) / sum(w)`;
`sum` (the default) computes `sum(w*x)`. Zero-weight inputs are ignored,
including masked NaN values, and blocks with zero total weight reduce to zero
before any optional coarse-background subtraction.
Both modes return maps at the original pixel count. Unit weights reproduce
the unweighted reduction.

To subtract a coarse background as well, supply optional per-channel
`nside_upper` values:

```python
scalecut = NestChannelScalecut(
    nside=512, nside_base=16, nside_lower=[128, 256],
    nside_upper=[32, 64], operator="mean",
)
filtered_maps = scalecut(x, w)
```

Each channel must satisfy `nside_base <= nside_upper <= nside_lower <= nside`.
The background is reduced directly from the original maps with the original
statistical weights. For `mean`, its value is copied into every target pixel
at `nside_lower`; for `sum`, its total is divided by
`(nside_lower / nside_upper)**2` before copying, distributing it equally among
those target pixels. This background is subtracted from the existing
`nside_lower` result, then the residual is repeated to the original input pixel
count. Equal upper/lower resolutions give zero for finite inputs. Omitting
`nside_upper` preserves the original one-sided scale cut.

The subtraction is applied to every target pixel, including zero-weight target
pixels inside a populated background pixel; these receive the negative
background value. An entirely zero-weight background pixel remains zero.

The data pipeline applies this operation after physics augmentation through its
`smoother` argument, using the weights returned by the physics model.
`NestDownsampler` remains the
separate one-input operation for reducing the raw map resolution before physics.
Map statistics and plots remain unweighted.

```bash
uv run pytest
uv run ruff check .
```

The command reference describes current interfaces and intended outputs.
In the current source, `calccls` imports `load_pixel_indices`, which is absent
from the configuration module; that route needs the repository issue resolved
before it can run.

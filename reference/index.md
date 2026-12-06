# Package index

## Package & Sensor Catalog

Inspect preconfigured optical and radar platforms and DOFA wavelength
specifications.

- [`rclay`](https://alrobles.github.io/rclay/reference/rclay-package.md)
  [`rclay-package`](https://alrobles.github.io/rclay/reference/rclay-package.md)
  : rclay: Native Interface to the 'Clay' Earth-Observation Foundation
  Model
- [`clay_sensors()`](https://alrobles.github.io/rclay/reference/clay_sensors.md)
  : List Preconfigured 'Clay' v1.5 Satellite Sensors
- [`clay_sensor_spec()`](https://alrobles.github.io/rclay/reference/clay_sensor_spec.md)
  : Retrieve 'Clay' v1.5 Band Normalization and Wavelength Specification

## Weights & Model Loading

Download, verify (SHA-256), and instantiate pretrained or synthetic Clay
v1.5 encoders.

- [`clay_load_encoder()`](https://alrobles.github.io/rclay/reference/clay_load_encoder.md)
  : Load the Pretrained 'Clay' v1.5 Vision Transformer Encoder
- [`clay_weights_registry()`](https://alrobles.github.io/rclay/reference/clay_weights_registry.md)
  : Registry of Official 'Clay' v1.5 'SafeTensors' Encoder Weights
- [`clay_weights_path()`](https://alrobles.github.io/rclay/reference/clay_weights_path.md)
  : Resolve, Cache, and Verify 'Clay' v1.5 'SafeTensors' Weights
- [`clay_default_device()`](https://alrobles.github.io/rclay/reference/clay_default_device.md)
  : Detect Default Compute Device for 'Clay' Inference
- [`clay_synthetic_encoder()`](https://alrobles.github.io/rclay/reference/clay_synthetic_encoder.md)
  : Create a Tiny Synthetic 'Clay' Encoder for Offline Testing and
  Examples

## Geospatial Embedding Extraction

Extract pooled chip embeddings and dense spatial patch rasters from
terra::SpatRaster or arrays.

- [`clay_embed()`](https://alrobles.github.io/rclay/reference/clay_embed.md)
  : Extract Clay Embeddings from Raster Chips
- [`clay_embed_patches()`](https://alrobles.github.io/rclay/reference/clay_embed_patches.md)
  : Extract Dense Patch Embeddings as a Raster
- [`clay_prepare_tensor()`](https://alrobles.github.io/rclay/reference/clay_prepare_tensor.md)
  : Prepare Clay input tensors from rasters, arrays, or torch tensors
- [`new_clay_embeddings()`](https://alrobles.github.io/rclay/reference/new_clay_embeddings.md)
  : Construct a Clay Embeddings Object
- [`print(`*`<clay_embeddings>`*`)`](https://alrobles.github.io/rclay/reference/print.clay_embeddings.md)
  : Print Clay Embeddings
- [`dim(`*`<clay_embeddings>`*`)`](https://alrobles.github.io/rclay/reference/dim.clay_embeddings.md)
  : Dimensions of Clay Embeddings
- [`as.matrix(`*`<clay_embeddings>`*`)`](https://alrobles.github.io/rclay/reference/as.matrix.clay_embeddings.md)
  : Coerce Clay Embeddings to a Matrix
- [`as.data.frame(`*`<clay_embeddings>`*`)`](https://alrobles.github.io/rclay/reference/as.data.frame.clay_embeddings.md)
  : Coerce Clay Embeddings to a Data Frame

## STAC Satellite Imagery Retrieval

Fetch cloud-screened UTM chips from Microsoft Planetary Computer via
rstac and GDAL.

- [`clay_fetch_chip()`](https://alrobles.github.io/rclay/reference/clay_fetch_chip.md)
  : Fetch a Single Spectral Chip from STAC
- [`clay_fetch_chips()`](https://alrobles.github.io/rclay/reference/clay_fetch_chips.md)
  : Fetch Spectral Chips for Multiple Points
- [`clay_stac_asset_map()`](https://alrobles.github.io/rclay/reference/clay_stac_asset_map.md)
  : Map a Clay Sensor Name to a STAC Collection and Asset Keys
- [`clay_utm_epsg()`](https://alrobles.github.io/rclay/reference/clay_utm_epsg.md)
  : UTM EPSG Code for a WGS84 Coordinate

## Spatial Similarity & Area of Applicability

Unit-sphere spatial blocking, cosine similarity search, and Meyer &
Pebesma (2021) AOA diagnostics.

- [`clay_cosine_similarity()`](https://alrobles.github.io/rclay/reference/clay_cosine_similarity.md)
  : Row-wise Cosine Similarity Between Embeddings

- [`clay_aoa()`](https://alrobles.github.io/rclay/reference/clay_aoa.md)
  : Area of Applicability (AOA) of a Trained Model

- [`print(`*`<clay_aoa>`*`)`](https://alrobles.github.io/rclay/reference/print.clay_aoa.md)
  :

  Print a `clay_aoa` Object

- [`clay_spatial_folds()`](https://alrobles.github.io/rclay/reference/clay_spatial_folds.md)
  : Spatially Balanced Folds via Chord-Space k-Means

- [`clay_chord_coords()`](https://alrobles.github.io/rclay/reference/clay_chord_coords.md)
  : Convert WGS84 Coordinates to Unit-Sphere Chord Coordinates

## Low-Level Clay v1.5 Torch Modules & Encodings

Native LibTorch nn_module building blocks and positional/metadata
encodings matching PyTorch Clay v1.5.

- [`clay_encoder_module()`](https://alrobles.github.io/rclay/reference/clay_encoder_module.md)
  : 'Clay' v1.5 Vision Transformer Encoder Module
- [`clay_dynamic_embedding()`](https://alrobles.github.io/rclay/reference/clay_dynamic_embedding.md)
  : Dynamic Wavelength-Conditioned Patch Embedding ('DOFA' in 'Clay'
  v1.5)
- [`clay_waves_transformer()`](https://alrobles.github.io/rclay/reference/clay_waves_transformer.md)
  : Dynamic Wavelength Hypernetwork ('WavesTransformer' in 'Clay' v1.5)
- [`clay_waves_encoder_layer()`](https://alrobles.github.io/rclay/reference/clay_waves_encoder_layer.md)
  : Post-Norm Transformer Encoder Layer for 'Clay' Wavelength
  Hypernetwork
- [`clay_waves_self_attn()`](https://alrobles.github.io/rclay/reference/clay_waves_self_attn.md)
  : Multi-Head Self-Attention for 'Clay' Wavelength Hypernetwork
- [`clay_fc_block()`](https://alrobles.github.io/rclay/reference/clay_fc_block.md)
  : Residual Fully Connected Wavelength Block ('Clay' v1.5 'DOFA')
- [`clay_transformer()`](https://alrobles.github.io/rclay/reference/clay_transformer.md)
  : Pre-Norm Vision Transformer Backbone for 'Clay' v1.5
- [`clay_attention()`](https://alrobles.github.io/rclay/reference/clay_attention.md)
  : Pre-Norm Multi-Head Self-Attention Block for 'Clay' v1.5
- [`clay_feedforward()`](https://alrobles.github.io/rclay/reference/clay_feedforward.md)
  : Pre-Norm Feed-Forward Network Block for 'Clay' v1.5
- [`posemb_sincos_1d()`](https://alrobles.github.io/rclay/reference/posemb_sincos_1d.md)
  : 1D Sine-Cosine Wavelength Positional Encoding ('DOFA')
- [`posemb_sincos_2d_with_gsd()`](https://alrobles.github.io/rclay/reference/posemb_sincos_2d_with_gsd.md)
  : 2D Sine-Cosine Spatial Positional Encoding Scaled by GSD
- [`clay_encode_metadata()`](https://alrobles.github.io/rclay/reference/clay_encode_metadata.md)
  : Encode 'Clay' Temporal and Geographic Metadata Tensors

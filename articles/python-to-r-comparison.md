# Python (claymodel) vs. R (rclay): Side-by-Side Practical Guide

## Why `rclay` Needs Zero Python

Until now, using Earth-observation foundation models such as **Clay
v1.5** from R required bridging to a Conda/virtualenv stack
(`claymodel`, `lightning`, `torch`, `einops`, `rasterio`, `stackstac`)
through `reticulate` or intermediate `.npz`/`.parquet` files.

`rclay` eliminates the Python bridge completely:

1.  CRAN [torch](https://torch.mlverse.org/docs) links directly in C++
    against **LibTorch** (the exact same CPU/CUDA/MPS tensor engine
    underneath PyTorch).
2.  CRAN [safetensors](https://github.com/mlverse/safetensors) reads
    zero-pickle `.safetensors` checkpoints natively in R (`265` encoder
    tensors, SHA-256 verified).
3.  `rclay` re-implements every mathematical detail of Clay v1.5
    (`ViT-MAE` + Dynamic One-For-All `DOFA` wavelength hypernetwork) so
    R and Python produce **numerically indistinguishable embeddings**
    (`cosine similarity >= 0.9999999`, `max |delta| <= 2.56e-7` in
    `float32`).

Below are **six practical workflows** comparing official Python
(`claymodel`) code side-by-side against native R (`rclay`).

------------------------------------------------------------------------

## 1. Environment Setup and Loading Pretrained Weights

In Python, `claymodel` loads a PyTorch Lightning `.ckpt` (`pickle`
archive containing both encoder, MAE reconstruction decoder, and
optimizer states) and extracts `model.encoder.*`. In R,
[`clay_load_encoder()`](https://alrobles.github.io/rclay/reference/clay_load_encoder.md)
downloads and caches the verified encoder-only `.safetensors` (`fp32` or
half-size `fp16`) inside `tools::R_user_dir("rclay", which = "cache")`.

Python · claymodel + PyTorch~18 lines

``` python
import torch
import yaml
from claymodel.finetune.embedder.factory import Embedder

device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

embedder = Embedder(
    img_size=256,
    ckpt_path="checkpoints/clay-v1.5.ckpt",
    device=device,
)
for p in embedder.parameters():
    p.requires_grad_(False)
embedder.eval()
enc = embedder.clay_encoder.to(device)
```

R · rclay (Zero Python)2 lines

``` r

library(rclay)

# Auto-detects "cuda", "mps", or "cpu" and verifies SHA-256
# Use "v1.5" (1.16 GiB fp32) or "v1.5-fp16" (594 MiB download)
enc <- clay_load_encoder("v1.5")
```

------------------------------------------------------------------------

## 2. Cloud-Screened Sentinel-2 L2A Chip Retrieval via STAC

Fetching a UTM-projected `256 x 256` (`2.56 x 2.56 km` at `10 m`)
10-band Sentinel-2 L2A chip on Microsoft Planetary Computer requires
manual bounding box math, STAC signing, UTM EPSG zone calculation,
resampling, and nodata screening in Python.
[`clay_fetch_chip()`](https://alrobles.github.io/rclay/reference/clay_fetch_chip.md)
and
[`clay_fetch_chips()`](https://alrobles.github.io/rclay/reference/clay_fetch_chips.md)
wrap that entire workflow over
[rstac](https://brazil-data-cube.github.io/rstac/) and
[terra](https://rspatial.org/) `/vsicurl/`.

Python · pystac-client + planetary-computer + rioxarray~34 lines

``` python
import math
import numpy as np
import planetary_computer as pc
import pystac_client
import rasterio
from rasterio.warp import transform_bounds
from pyproj import Transformer

lon, lat, chip_size, gsd = -103.6583, 19.2431, 256, 10
zone = min(int(math.floor((lon + 180) / 6)) + 1, 60)
epsg = (32700 if lat < 0 else 32600) + zone

cat = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=pc.sign_inplace,
)
half_deg = (chip_size * gsd / 2) / 110540.0
search = cat.search(
    collections=["sentinel-2-l2a"],
    bbox=[lon - half_deg, lat - half_deg, lon + half_deg, lat + half_deg],
    datetime="2024-01-01/2025-07-01",
    query={"eo:cloud_cover": {"lt": 40}},
)
items = sorted(search.items(), key=lambda it: it.properties["eo:cloud_cover"])

assets = ["B02","B03","B04","B05","B06","B07","B08","B8A","B11","B12"]
tr = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
cx, cy = tr.transform(lon, lat)
# ... open each COG via rasterio WarpedVRT onto 256x256 UTM window ...
```

R · rclay + sf + terra8 lines

``` r

# Single WGS84 coordinate -> 10-band UTM terra::SpatRaster (256 x 256)
chip <- clay_fetch_chip(
  lon = -103.6583, lat = 19.2431,
  sensor = "sentinel-2-l2a",
  datetime = "2024-01-01/2025-07-01",
  max_cloud = 40, chip_size = 256L
)

# Or batch-fetch directly from an sf POINT table or data.frame:
pts <- data.frame(id = c("site_a", "site_b"),
                  lon = c(-103.6583, -99.1332),
                  lat = c(19.2431, 18.9218))
chips <- clay_fetch_chips(pts, id_col = "id", cache_dir = tempdir())
```

------------------------------------------------------------------------

## 3. Extracting Pooled Embeddings (`metadata = "none"` vs `"full"`)

In ecological and species distribution modeling, sun-synchronous
satellite pass times in UTC correlate strongly with longitude
($`r \approx -0.99`$). Passing raw UTC timestamps and coordinates
(`metadata = "full"`) can inject geographic shortcuts rather than pure
habitat signal.
[`clay_embed()`](https://alrobles.github.io/rclay/reference/clay_embed.md)
therefore defaults to `metadata = "none"` (zeroing both `time` and
`latlon` tensors, matching Clay’s pretrained metadata-dropout branch),
while supporting `metadata = "full"` whenever explicit spatiotemporal
conditioning is desired.

Python · Manual Normalization + Datacube Dict~28 lines

``` python
import math, yaml, torch
from dateutil.parser import isoparse

meta = yaml.safe_load(open("configs/metadata.yaml"))["sentinel-2-l2a"]
order = meta["band_order"]
mean = torch.tensor([meta["bands"]["mean"][b] for b in order])[:, None, None]
std  = torch.tensor([meta["bands"]["std"][b]  for b in order])[:, None, None]
waves = torch.tensor([meta["bands"]["wavelength"][b] for b in order])
gsd   = torch.tensor(float(meta["gsd"]))

# pixels_raw: float32 tensor (B, 10, 256, 256)
px_norm = (pixels_raw - mean) / std
B = px_norm.shape[0]

# Metadata-free ("none") mode: zero both time and latlon
datacube = {
    "pixels": px_norm.to(device),
    "time":   torch.zeros((B, 4), device=device),
    "latlon": torch.zeros((B, 4), device=device),
    "waves":  waves.to(device),
    "gsd":    gsd.to(device),
}
with torch.no_grad():
    unmsk_patch, *_ = enc(datacube)          # (B, 1025, 1024)
    emb_cls  = unmsk_patch[:, 0, :].cpu().numpy()
    emb_mean = unmsk_patch[:, 1:, :].mean(dim=1).cpu().numpy()
```

R · clay_embed() on SpatRaster or Array12 lines

``` r

# Accepts a terra::SpatRaster, a list of SpatRasters, or a 3D/4D array
emb <- clay_embed(
  chips,
  model    = enc,
  sensor   = "sentinel-2-l2a",
  pooling  = c("mean", "cls"),
  metadata = "none",      # default: zeroes time & latlon
  batch_size = 16L
)

emb_mean <- as.matrix(emb, pooling = "mean") # (B, 1024)
emb_cls  <- as.matrix(emb, pooling = "cls")  # (B, 1024)
emb_df   <- as.data.frame(emb)               # id + emb_0001..emb_1024
```

**Verified Numerical Parity ( Clay v1.5 Golden Gate ):** Across real
10-band `256 x 256` Sentinel-2 L2A chips tested against upstream PyTorch
`claymodel` v1.5 (commit `f14e698f`):

- `metadata = “none”`: `cosine_similarity = 1.0000000`,
  `max |R - PyTorch| = 1.19e-7` (`emb_mean`) and `2.56e-7` (`emb_cls`).
- `metadata = “full”`: `cosine_similarity = 1.0000000`,
  `max |R - PyTorch| = 1.49e-7`.
- `v1.5-fp16` half-size weights: `cosine_similarity > 0.9999` vs. `fp32`
  PyTorch reference.

------------------------------------------------------------------------

## 4. Dynamic Wavelengths (`DOFA`) and Radar SAR (`sentinel-1-rtc`)

Because Clay v1.5 synthesizes patch-convolution weights on the fly from
central wavelengths (`WavesTransformer`), you can pass **any band
subset**, **reordered named `SpatRaster` layers**, **custom
hyperspectral/drone sensors**, or **Sentinel-1 SAR** (where Clay applies
$`10 \log_{10}(\max(x, 10^{-8}))`$ before per-band z-scoring):

Python · Manual Band Subset & SAR dB Transform~17 lines

``` python
# 1. 4-band RGB + NIR subset from Sentinel-2
sub = ["blue", "green", "red", "nir"]
idx = [meta["band_order"].index(b) for b in sub]
px_sub = (pixels_raw[:, idx] - mean[idx]) / std[idx]
waves_sub = waves[idx]

# 2. Sentinel-1 RTC linear backscatter -> dB -> z-score
s1 = yaml.safe_load(open("configs/metadata.yaml"))["sentinel-1-rtc"]
s1_mean = torch.tensor([s1["bands"]["mean"][b] for b in ["vv", "vh"]])[:, None, None]
s1_std  = torch.tensor([s1["bands"]["std"][b]  for b in ["vv", "vh"]])[:, None, None]
s1_db   = 10.0 * torch.log10(torch.clamp(s1_linear, min=1e-8))
s1_norm = (s1_db - s1_mean) / s1_std
```

R · Built-in Band Subsetting, Custom Sensors & SAR15 lines

``` r

# 1. Subset a 10-band Sentinel-2 SpatRaster to 4 bands automatically
emb_rgb_nir <- clay_embed(
  chip, model = enc,
  sensor = "sentinel-2-l2a",
  bands  = c("blue", "green", "red", "nir")
)

# 2. Sentinel-1 SAR (auto-applies 10*log10(pmax(x, 1e-8)) before z-score)
emb_s1 <- clay_embed(s1_rast, model = enc, sensor = "sentinel-1-rtc")

# 3. Custom drone / airborne sensor with arbitrary wavelengths (um)
emb_uav <- clay_embed(
  uav_rast, model = enc,
  wavelengths = c(blue = 0.475, green = 0.560, red = 0.668, rededge = 0.717, nir = 0.842),
  mean = c(400, 550, 500, 1100, 2100), std = c(250, 300, 350, 600, 900), gsd = 0.25
)
```

We can verify DOFA wavelength flexibility offline in milliseconds using
[`clay_synthetic_encoder()`](https://alrobles.github.io/rclay/reference/clay_synthetic_encoder.md):

``` r

library(rclay)

mini <- clay_synthetic_encoder()
r_s2 <- terra::rast(nrows = 16, ncols = 16, nlyr = 10, vals = runif(16 * 16 * 10, 200, 2500))
names(r_s2) <- clay_sensor_spec("sentinel-2-l2a")$band_names

# Subset 10-band raster down to 4 bands directly inside clay_embed()
emb_4b <- clay_embed(r_s2, model = mini, sensor = "sentinel-2-l2a",
                     bands = c("blue", "green", "red", "nir"))
dim(emb_4b)
#> [1]  1 32
```

------------------------------------------------------------------------

## 5. Dense Within-Scene Patch Embeddings (`clay_embed_patches()`)

Instead of collapsing a `256 x 256` scene into a single vector,
retaining the `L = (H/8) * (W/8) = 32 * 32 = 1024` spatial patch tokens
produces a continuous sub-scene feature grid (`80 m` cells for `10 m`
Sentinel-2) ideal for habitat segmentation, edge detection, or
micro-habitat mapping.

Python · Token Reshape + PCA + Affine GeoTIFF~20 lines

``` python
from sklearn.decomposition import PCA
import rasterio
from rasterio.transform import Affine

with torch.no_grad():
    tokens, *_ = enc(datacube)               # (1, 1025, 1024)
patch_mat = tokens[0, 1:, :].cpu().numpy()   # (1024, 1024)

pcs = PCA(n_components=3).fit_transform(patch_mat) # (1024, 3)
grid = pcs.reshape(32, 32, 3).transpose(2, 0, 1)   # (3, 32, 32)

# Manually scale Affine transform by patch_size = 8
src_tr = chip_ds.transform
dst_tr = Affine(src_tr.a * 8, 0, src_tr.c, 0, src_tr.e * 8, src_tr.f)
```

R · Aligned SpatRaster in One Call7 lines

``` r

# Returns a 32x32 terra::SpatRaster inheriting input CRS and extent!
patch_pcs <- clay_embed_patches(
  chip, model = enc,
  sensor = "sentinel-2-l2a",
  n_pcs  = 3L   # or NULL for all 1024 latent channels
)
terra::plotRGB(patch_pcs, r = 1, g = 2, b = 3, stretch = "lin")
```

------------------------------------------------------------------------

## 6. Spatial Cross-Validation, Suitability Probes & Area of Applicability (`AOA`)

When fitting species distribution or environmental models on
1024-dimensional foundation-model embeddings, random cross-validation
inflates accuracy via spatial autocorrelation, and predicting into novel
ecosystems risks silent extrapolation. `rclay` implements unit-sphere
chord spatial blocking
([`clay_spatial_folds()`](https://alrobles.github.io/rclay/reference/clay_spatial_folds.md)),
cosine similarity search
([`clay_cosine_similarity()`](https://alrobles.github.io/rclay/reference/clay_cosine_similarity.md)),
and the Dissimilarity Index / Area of Applicability of **Meyer & Pebesma
(2021)**
([`clay_aoa()`](https://alrobles.github.io/rclay/reference/clay_aoa.md))
in pure base R + `{stats}`:

Python · scikit-learn + scipy.spatial.cKDTree~32 lines

``` python
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Unit-sphere chord k-means spatial folds
lon_r, lat_r = np.radians(lon), np.radians(lat)
xyz = np.c_[np.cos(lat_r)*np.cos(lon_r), np.cos(lat_r)*np.sin(lon_r), np.sin(lat_r)]
folds = KMeans(n_clusters=5, n_init=20, random_state=42).fit_predict(xyz)

# 2. L2-regularized logistic probe
clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
clf.fit(X_train, y_train)
w = np.abs(clf.named_steps["logisticregression"].coef_[0])
w = w / w.mean()
Xw = clf.named_steps["standardscaler"].transform(X_train) * w

# 3. Cross-fold nearest-neighbour DI & IQR threshold
d_bar = np.linalg.norm(Xw[:, None] - Xw[None, :], axis=-1).mean()
di_tr = np.empty(len(Xw))
for f in np.unique(folds):
    di_tr[folds == f], _ = cKDTree(Xw[folds != f]).query(Xw[folds == f], k=1)
di_tr /= d_bar
q25, q75 = np.percentile(di_tr, [25, 75])
thresh = q75 + 1.5 * (q75 - q25)
di_new = cKDTree(Xw).query(Xw_new, k=1)[0] / d_bar
aoa_mask = di_new <= thresh
```

R · clay_spatial_folds() + glmnet + clay_aoa()15 lines

``` r

# 1. Unit-sphere chord spatial folds (antimeridian & pole safe)
folds <- clay_spatial_folds(pts$lon, pts$lat, k = 5L, seed = 42L)

# 2. L2-regularized logistic probe (e.g. glmnet alpha = 0)
fit  <- glmnet::cv.glmnet(X_train, y_train, family = "binomial",
                          alpha = 0, foldid = folds)
beta <- as.numeric(coef(fit, s = "lambda.min"))[-1]

# 3. Spatially calibrated Meyer & Pebesma (2021) AOA + cosine search
aoa <- clay_aoa(
  train_emb = X_train,
  new_emb   = X_grid,
  weights   = abs(beta),
  folds     = folds
)
sim_to_ref <- clay_cosine_similarity(X_grid, y = X_train[1, , drop = FALSE])
```

On the empirical *Rhipicephalus microplus* ($`N = 668`$ occurrences +
background across North & Central America) Sentinel-2 Clay v1.5
benchmark (`metadata = "none"`), both pipelines converge to the exact
same spatially blocked performance:

| Metric | Python (`claymodel` + `scikit-learn` + `scipy`) | R (`rclay` native) |
|----|---:|---:|
| Embedding dimension (`emb_mean`) | `1024` | `1024` |
| Pairwise embedding cosine parity | `1.0000000` (reference) | `1.0000000` ($`\max|\Delta| = 1.19 \times 10^{-7}`$) |
| 5-fold spatially blocked `ROC-AUC` | `0.857` | `0.8573` |
| Meyer & Pebesma (2021) `AOA` threshold | `0.868` | `0.8684` (`97.5%` training inside AOA) |

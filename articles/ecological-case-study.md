# Case Study: Spatial Suitability, Similarity & Area of Applicability

## Scenario

Foundation-model embeddings summarize spectral, textural, and
phenological structure across an image chip without hand-crafted
vegetation indices. However, high-dimensional embeddings ($`D = 1024`$
in Clay v1.5) require three safeguards in spatial ecology:

1.  **Metadata-free inference (`metadata = "none"`):** Prevents
    sun-synchronous satellite pass-time and coordinate encodings from
    acting as pure geographic proxies.
2.  **Spherical chord spatial cross-validation
    ([`clay_spatial_folds()`](https://alrobles.github.io/rclay/reference/clay_spatial_folds.md)):**
    Evaluates predictive transfer across spatially separated regions
    rather than nearby autocorrelated pixels.
3.  **Area of Applicability
    ([`clay_aoa()`](https://alrobles.github.io/rclay/reference/clay_aoa.md),
    Meyer & Pebesma 2021):** Flags target landscapes whose weighted
    embedding distance (`DI`) exceeds the upper whisker
    (`Q75 + 1.5 * IQR`) of cross-fold nearest-neighbor training
    distances.

Below is a complete, reproducible workflow running offline in seconds
with
[`clay_synthetic_encoder()`](https://alrobles.github.io/rclay/reference/clay_synthetic_encoder.md)
(in production, swap in `clay_load_encoder("v1.5")` and
[`clay_fetch_chips()`](https://alrobles.github.io/rclay/reference/clay_fetch_chips.md)).

------------------------------------------------------------------------

## 1. Simulating Heterogeneous Multi-Band Landscapes & Sampling Sites

We generate `90` training sites across western and central Mexico (`6`
spectral bands matching Landsat Collection 2 Surface Reflectance) where
species presence responds to NIR/SWIR canopy moisture structure, plus
`30` projection sites that include `8` novel high-albedo
desert/salt-flat chips outside the training domain:

``` r

library(rclay)

set.seed(2026)
n_train <- 90L
lon_tr <- c(runif(45, -105.0, -101.0), runif(45, -99.5, -95.5))
lat_tr <- c(runif(45,   18.5,   22.5), runif(45,  17.5,  21.5))

# Spatially blocked 5-fold partition on unit-sphere chord coordinates
folds <- clay_spatial_folds(lon_tr, lat_tr, k = 5L, seed = 42L)
table(folds)
#> folds
#>  1  2  3  4  5 
#> 19 12 20 14 25
```

``` r

cols <- c("#1b5e3a", "#2b7bba", "#d95f02", "#7570b3", "#e7298a")
plot(
  lon_tr, lat_tr,
  col = cols[folds], pch = 19, cex = 1.15,
  xlab = "Longitude (WGS84)", ylab = "Latitude (WGS84)",
  main = "Spatial Cross-Validation Folds (clay_spatial_folds)"
)
legend("topright", legend = paste("Fold", 1:5), col = cols, pch = 19, bty = "n")
```

![Spatially balanced k-means folds computed in 3D unit-sphere chord
space.](ecological-case-study_files/figure-html/unnamed-chunk-3-1.png)

Spatially balanced k-means folds computed in 3D unit-sphere chord space.

------------------------------------------------------------------------

## 2. Extracting Pooled Embeddings & Dense Patch Structure

We construct `16 x 16` 6-band `landsat-c2l2-sr` chips (`red`, `green`,
`blue`, `nir08`, `swir16`, `swir22`) and extract embeddings with
`metadata = "none"`:

``` r

enc <- clay_synthetic_encoder()
ls_spec <- clay_sensor_spec("landsat-c2l2-sr")

make_chip <- function(canopy_idx, novel = FALSE) {
  base_means <- as.numeric(ls_spec$mean)
  base_stds  <- as.numeric(ls_spec$std)
  arr <- array(0, dim = c(6L, 16L, 16L))
  for (b in 1:6) {
    shift <- if (b %in% c(4L, 5L)) canopy_idx * base_stds[b] else -0.4 * canopy_idx * base_stds[b]
    if (novel) shift <- shift + 6.5 * base_stds[b]
    arr[b, , ] <- pmax(100, rnorm(256L, mean = base_means[b] + shift, sd = 0.35 * base_stds[b]))
  }
  arr
}

habitat_gradient <- rnorm(n_train)
y_train <- rbinom(n_train, size = 1L, prob = plogis(1.8 * habitat_gradient))

train_arr <- array(0, dim = c(n_train, 6L, 16L, 16L))
for (i in seq_len(n_train)) train_arr[i, , , ] <- make_chip(habitat_gradient[i])

# Extract pooled embeddings (metadata = "none" prevents coordinate leakage)
emb_tr <- clay_embed(
  train_arr,
  model = enc,
  sensor = "landsat-c2l2-sr",
  pooling = c("mean", "cls"),
  metadata = "none",
  ids = paste0("train_", seq_len(n_train))
)
print(emb_tr)
#> Clay embeddings object (clay_embeddings)
#>   chips:           90
#>   embedding dim:   32
#>   poolings:        mean, cls
#>   sensor:          landsat-c2l2-sr
#>   gsd:             30 m/px
#>   metadata mode:   none
```

For any individual
[`terra::SpatRaster`](https://rspatial.github.io/terra/reference/SpatRaster-class.html)
scene,
[`clay_embed_patches()`](https://alrobles.github.io/rclay/reference/clay_embed_patches.md)
maps latent patch variation across space without collapsing to a single
vector:

``` r

# Build a 64x64 UTM SpatRaster with a sharp forest-to-dryland transition
r_scene <- terra::rast(
  nrows = 64, ncols = 64, nlyr = 6,
  xmin = 620000, xmax = 621920, ymin = 2130000, ymax = 2131920,
  crs = "EPSG:32613"
)
names(r_scene) <- ls_spec$band_names
xg <- matrix(rep(seq(-1.5, 1.5, length.out = 64), each = 64), nrow = 64, byrow = TRUE)
vals <- matrix(0, nrow = 64 * 64, ncol = 6)
for (b in 1:6) {
  grad <- if (b >= 4L) as.vector(t(xg)) else -0.5 * as.vector(t(xg))
  vals[, b] <- pmax(100, ls_spec$mean[[b]] + ls_spec$std[[b]] * (grad + rnorm(4096, sd = 0.25)))
}
terra::values(r_scene) <- vals

patch_pcs <- clay_embed_patches(r_scene, model = enc, sensor = "landsat-c2l2-sr", n_pcs = 3L)
terra::plot(patch_pcs, main = c("Patch PC1", "Patch PC2", "Patch PC3"))
```

![First three principal components of dense 8x8 patch embeddings over a
64x64
scene.](ecological-case-study_files/figure-html/unnamed-chunk-5-1.png)

First three principal components of dense 8x8 patch embeddings over a
64x64 scene.

------------------------------------------------------------------------

## 3. Fitting a Ridge Probe, Cosine Search & Area of Applicability (`clay_aoa()`)

Next we score `30` candidate sites (`22` within the environmental
envelope and `8` novel extreme-albedo landscapes) using a lightweight
L2-regularized logistic probe and
[`clay_aoa()`](https://alrobles.github.io/rclay/reference/clay_aoa.md):

``` r

X_tr <- as.matrix(emb_tr, pooling = "mean")

# Score 22 in-domain + 8 out-of-distribution landscapes
n_new <- 30L
is_novel <- c(rep(FALSE, 22L), rep(TRUE, 8L))
new_grad <- c(seq(-1.5, 1.5, length.out = 22L), rep(0, 8L))
new_arr <- array(0, dim = c(n_new, 6L, 16L, 16L))
for (i in seq_len(n_new)) new_arr[i, , , ] <- make_chip(new_grad[i], novel = is_novel[i])

emb_new <- clay_embed(new_arr, model = enc, sensor = "landsat-c2l2-sr", metadata = "none")
X_new <- as.matrix(emb_new, pooling = "mean")

# Fit standardized ridge-penalized linear/logistic weights in base R
mu <- colMeans(X_tr)
sdv <- apply(X_tr, 2L, sd); sdv[sdv < 1e-8] <- 1
Z_tr <- sweep(sweep(X_tr, 2L, mu, "-"), 2L, sdv, "/")
Z_new <- sweep(sweep(X_new, 2L, mu, "-"), 2L, sdv, "/")
ridge_w <- as.numeric(solve(crossprod(Z_tr) + diag(10, ncol(Z_tr)), crossprod(Z_tr, y_train - mean(y_train))))
suit_prob <- plogis(qlogis(mean(y_train)) + as.numeric(Z_new %*% ridge_w))

# Spatially calibrated Area of Applicability weighted by |ridge_w|
aoa <- clay_aoa(
  train_emb = emb_tr,
  new_emb   = emb_new,
  weights   = abs(ridge_w),
  folds     = folds
)
print(aoa)
#> <clay_aoa> Area of Applicability
#> scored rows : 30
#> inside AOA : 22 (73.3%)
#> threshold : 0.6247
#> d_bar : 8.984

# Landscape cosine similarity to highest-suitability training reference site
ref_site <- which.max(habitat_gradient)
cos_sim <- clay_cosine_similarity(emb_new, y = X_tr[ref_site, , drop = FALSE])

plot(
  aoa$di, suit_prob,
  pch = ifelse(aoa$aoa, 19, 17),
  col = ifelse(aoa$aoa, "#1b5e3a", "#c0392b"),
  cex = 1.25,
  xlab = "Meyer & Pebesma (2021) Dissimilarity Index (DI)",
  ylab = "Predicted Suitability",
  main = "Extrapolation Screening in Embedding Space (clay_aoa)"
)
abline(v = aoa$threshold, lty = 2, lwd = 2, col = "#c0392b")
legend(
  "topright",
  legend = c("Inside AOA (reliable)", "Outside AOA (extrapolation)", "AOA Threshold"),
  pch = c(19, 17, NA), lty = c(NA, NA, 2), lwd = c(NA, NA, 2),
  col = c("#1b5e3a", "#c0392b", "#c0392b"), bty = "n"
)
```

![Dissimilarity Index (DI) vs. predicted suitability; novel landscapes
fall outside the AOA
threshold.](ecological-case-study_files/figure-html/unnamed-chunk-6-1.png)

Dissimilarity Index (DI) vs. predicted suitability; novel landscapes
fall outside the AOA threshold.

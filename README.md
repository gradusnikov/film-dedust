# film-dedust

Standalone Rust CLI and desktop GUI for **AI film dust removal** and **physically-based negative-to-positive conversion**.

![film-dedust desktop GUI split-screen preview](docs/images/gui-screenshot.png)

- Uses [`film-dust`](https://github.com/gradusnikov/film-dust) (`v6` / `r22-dual` ONNX pack, RGB + monochrome) with **mask-aware contrast filtering** (excludes detected dust + 2 px halo via BFS before estimating local background and grain, so large 300–800 px dust blobs and dense dust clouds are never self-contaminated).
- **Texture-preserving Poisson seamless cloning** in linear log-transmission space (clones authentic nearby film grain onto healed dust blobs; Laplace membrane diffusion for tiny specks; **perpendicular-strip donor healing** for long scratches and hairs so donors stay tone-matched right beside the defect).
- **Physically-based log-density negative inversion** (automatic B&W / colour detection, orange-mask / film-base removal, per-channel auto-levels, filmic print highlight roll-off and paper S-curve).
- **Desktop GUI (`film-dedust-gui`)**: dark-themed `egui`/`eframe` interface styled after `rawmakase-scanner` with drag-and-drop scan loading, live Before / After / Split / Overlay comparison, `Fit` / `100%` / `200%` pan & zoom, cached ONNX confidence map for instant Sensitivity / Dilation / Filter re-healing, live negative-to-positive preview controls, export, and batch folder processing.

## Download

Self-contained prebuilt archives (including `film-dedust-gui`, `film-dedust`, ONNX Runtime, and the bundled `film-dust v6 / r22-dual` model pack) are available on the [GitHub Releases](https://github.com/gradusnikov/film-dedust/releases) page for **Windows (`x86_64`)** and **Linux (`x86_64`)**. Extract and launch `film-dedust-gui` — the bundled model and ONNX Runtime are discovered automatically.

## Build from source

```sh
cargo build --release --bins
```

This builds both `target/release/film-dedust` (CLI) and `target/release/film-dedust-gui` (desktop GUI).

## Desktop GUI

```sh
# Launch GUI (auto-discovers bundled models/r22-dual and onnxruntime beside the binary)
./target/release/film-dedust-gui

# Or launch with a scan pre-loaded
./target/release/film-dedust-gui scan.tif
```

## CLI Usage

```sh
# Convert + AI de-dust a single 16-bit linear scan (writes positive JPEG + before/after comparison)
./target/release/film-dedust \
  --model ~/film-dust-work/packs/r22-dual \
  --runtime ~/film-dust-work/ort/libonnxruntime.so \
  --assume-linear-negative \
  --compare-out compare.jpg \
  --out positive.jpg \
  scan.tif

# Batch convert a folder of scans
./target/release/film-dedust \
  --model ~/film-dust-work/packs/r22-dual \
  --runtime ~/film-dust-work/ort/libonnxruntime.so \
  --assume-linear-negative \
  --out positives/ \
  scans/*.tif

# De-dust only (write healed 16-bit linear negative TIFF for external converters)
./target/release/film-dedust \
  --model ~/film-dust-work/packs/r22-dual \
  --runtime ~/film-dust-work/ort/libonnxruntime.so \
  --assume-linear-negative \
  --no-invert \
  --out healed-negative.tif \
  scan.tif
```

### Key options
- `--sensitivity <0..100>` (default `50`): matches RAWmakase's operating curve (`50` → `conf ≥ 0.50`, mask-aware `contrast ≥ 4.0`; `70` → `0.42 / 3.0`).
- `--no-filter`: keep all pixels with `conf ≥ threshold` (useful on extreme-grain B&W).
- `--dilate <px>` (default `2`): mask dilation before healing to cover soft dust halos.
- `--film auto|color|bw`, `--exposure <stops>`, `--contrast <float>` (default `1.0`).
- `--mask-out <PATH>`, `--compare-out <PATH>`, `--no-dedust`, `--no-invert`.

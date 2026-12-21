# film-dedust

Standalone Rust CLI and desktop GUI for **AI film dust removal** and **physically-based negative-to-positive conversion**.

![film-dedust desktop GUI split-screen preview](docs/images/gui-screenshot.png)

- Uses [`film-dust`](https://github.com/gradusnikov/film-dust) (`v7` / `r26-dual-v7` ONNX pack, RGB + monochrome, with anisotropic strip context for long transport/emulsion scratches and giant 30–150 px fibrous lint clumps) with **mask-aware contrast filtering** and **intensity-verified enclosed-hole filling** (prevents large dust blobs from self-contaminating or leaving hollow donuts).
- **Texture-preserving Poisson seamless cloning** in linear log-transmission space (clones authentic nearby film grain onto healed dust blobs; Laplace membrane diffusion for tiny specks; **perpendicular-strip donor healing** for long scratches and hairs so donors stay tone-matched right beside the defect).
- **Physically-based log-density negative inversion** (automatic B&W / colour detection, automatic camera-holder border trimming for centered 6×6 / 35mm camera scans, interactive **Film Base Picker (`B`)** eyedropper for exact rebate / orange-mask sampling, per-channel auto-levels, filmic print highlight roll-off, and paper S-curve).
- **Native camera RAW & scanner input:** reads 16-bit linear scanner TIFFs, SilverFast LinearRaw DNGs, and **camera RAW files** (Canon `.CR2` / `.CR3`, Nikon `.NEF`, Sony `.ARW`, Fujifilm `.RAF`, Olympus `.ORF`, Panasonic `.RW2`, Pentax `.PEF`, Bayer `.DNG`) via pure-Rust linear PPG/X-Trans demosaicing with automatic exposure normalization and EXIF orientation.
- **Desktop GUI (`film-dedust-gui`)**: dark-themed `egui`/`eframe` interface styled after `rawmakase-scanner` with drag-and-drop scan loading, live Before / After / Split / Overlay comparison, `Fit` / `100%` / `200%` pan & zoom, cached ONNX confidence map for instant Sensitivity / Dilation / Filter re-healing, **interactive Mask Add (`A`) / Erase FP (`E`) brush tools** with live re-healing and **training feedback export (`Save training feedback (FP/FN)…`)**, live negative-to-positive preview controls, export, and batch folder processing.

## Download

Get the archive for your platform from [GitHub Releases](https://github.com/gradusnikov/film-dedust/releases). Each includes the GUI, CLI, ONNX Runtime and the `r26-dual-v7` model.

- **Windows and Linux (x86_64)** — Extract the archive and launch `film-dedust-gui`.
- **macOS 13.4 or later (Apple Silicon)** — Unzip and open `film-dedust.app`. You can move the app to Applications on its own. For the CLI, run `./film-dedust --help` in the extracted folder while the app is there, or use `/Applications/film-dedust.app/Contents/MacOS/film-dedust --help` after moving it.

## Build from source

```sh
cargo build --release --bins
```

This builds both `target/release/film-dedust` (CLI) and `target/release/film-dedust-gui` (desktop GUI).

### Package for macOS

On Apple Silicon, pass the [v0.7.0 model pack](https://github.com/gradusnikov/film-dust/releases/tag/v0.7.0) directory (including `SHA256SUMS`) and the extracted [ONNX Runtime 1.23.2](https://github.com/microsoft/onnxruntime/releases/tag/v1.23.2) directory to the packaging script.

```sh
./scripts/package-macos.sh /path/to/r26-dual-v7 /path/to/onnxruntime-osx-arm64-1.23.2
```

The script writes a verified ZIP to `target/`. It signs locally by default. For distribution, set `SIGN_IDENTITY` to a Developer ID Application identity and `NOTARY_PROFILE` to a saved `notarytool` keychain profile. Only the latter enables submission to Apple.

The archive includes [Rawler](https://github.com/dnglab/dnglab) source under LGPL-2.1. To rebuild with a modified copy, extract the source, add a local `rawler` path override under `[patch.crates-io]` in `Cargo.toml`, and run `cargo build --release --bins` before repackaging.

## Desktop GUI

```sh
# Launch GUI (auto-discovers bundled models/r26-dual-v7 and ONNX Runtime)
./target/release/film-dedust-gui

# Or launch with a scan pre-loaded
./target/release/film-dedust-gui scan.tif
```

## CLI Usage

```sh
# Convert + AI de-dust a single 16-bit linear scan (writes positive JPEG + before/after comparison)
./target/release/film-dedust \
  --model ~/film-dust-work/packs/r26-dual-v7 \
  --runtime ~/film-dust-work/ort/libonnxruntime.so \
  --assume-linear-negative \
  --compare-out compare.jpg \
  --out positive.jpg \
  scan.tif

# Batch convert a folder of scans
./target/release/film-dedust \
  --model ~/film-dust-work/packs/r26-dual-v7 \
  --runtime ~/film-dust-work/ort/libonnxruntime.so \
  --assume-linear-negative \
  --out positives/ \
  scans/*.tif

# De-dust only (write healed 16-bit linear negative TIFF for external converters)
./target/release/film-dedust \
  --model ~/film-dust-work/packs/r26-dual-v7 \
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

# film-dedust

Standalone Rust CLI and desktop GUI for **AI film dust removal** and **physically-based negative-to-positive conversion**.

![film-dedust desktop GUI split-screen preview](docs/images/gui-screenshot.png)

- Uses [film-dust v8](https://github.com/gradusnikov/film-dust/releases/tag/v0.8.0) for colour and monochrome negatives, with mask-aware contrast filtering and intensity-verified hole filling. The model runs locally without an infrared scan.
- **Texture-preserving Poisson seamless cloning** in linear log-transmission space (clones authentic nearby film grain onto healed dust blobs; Laplace membrane diffusion for tiny specks; **perpendicular-strip donor healing** for long scratches and hairs so donors stay tone-matched right beside the defect).
- **Physically-based log-density negative inversion** (automatic B&W / colour detection, automatic camera-holder border trimming for centered 6×6 / 35mm camera scans, interactive **Film Base Picker (`B`)** eyedropper for exact rebate / orange-mask sampling, per-channel auto-levels, filmic print highlight roll-off, and paper S-curve).
- **Native camera RAW & scanner input:** reads 16-bit linear scanner TIFFs, SilverFast LinearRaw DNGs, and **camera RAW files** (Canon `.CR2` / `.CR3`, Nikon `.NEF`, Sony `.ARW`, Fujifilm `.RAF`, Olympus `.ORF`, Panasonic `.RW2`, Pentax `.PEF`, Bayer `.DNG`) via pure-Rust linear PPG/X-Trans demosaicing with automatic exposure normalization and EXIF orientation.
- **Desktop GUI (`film-dedust-gui`)**: dark-themed `egui`/`eframe` interface styled after `rawmakase-scanner` with drag-and-drop scan loading, live Before / After / Split / Overlay comparison, `Fit` / `100%` / `200%` pan & zoom, cached ONNX confidence map for instant Sensitivity / Dilation / Filter re-healing, **interactive Mask Add (`A`) / Erase FP (`X`) brush tools** with live re-healing and **training feedback export (`Save training feedback (FP/FN)…`)**, live negative-to-positive preview controls, export, and batch folder processing.

## Download

Get the archive for your platform from [GitHub Releases](https://github.com/gradusnikov/film-dedust/releases). Each platform archive includes the GUI, CLI, ONNX Runtime, the `r35-balanced-v8` detector and optional `grouped-v1` highlight protection. The separate [grouped-v1.zip](https://github.com/gradusnikov/film-dedust/releases/download/v0.3.4/grouped-v1.zip) is for source builds. Extract it under `models/` next to the executable.

- **Windows and Linux (x86_64)** — Extract the archive and launch `film-dedust-gui`.
- **macOS 13.4 or later (Apple Silicon)** — Unzip and open `film-dedust.app`. You can move the app to Applications on its own. For the CLI, run `./film-dedust --help` in the extracted folder while the app is there, or use `/Applications/film-dedust.app/Contents/MacOS/film-dedust --help` after moving it.

The GUI and CLI prefer `models/r35-balanced-v8` next to the executable. Older installations with only `models/r26-dual-v7` still work. To compare packs, select a folder under **Model pack** and rerun detection, or pass `--model` to the CLI. At sensitivity 50, v8 reduced unwanted marks on colour negatives but missed more fine dust on one sample. See the [model card](https://github.com/gradusnikov/film-dust/blob/v0.8.0/MODEL_CARD.md).

## Build from source

```sh
cargo build --release --bins
```

This builds both `target/release/film-dedust` (CLI) and `target/release/film-dedust-gui` (desktop GUI).

### Package for macOS

On Apple Silicon, pass the [v0.8.0 model pack](https://github.com/gradusnikov/film-dust/releases/tag/v0.8.0) directory (including `SHA256SUMS`) and the extracted [ONNX Runtime 1.23.2](https://github.com/microsoft/onnxruntime/releases/tag/v1.23.2) directory to the packaging script.

```sh
./scripts/package-macos.sh /path/to/r35-balanced-v8 /path/to/onnxruntime-osx-arm64-1.23.2
```

The script fetches and verifies `grouped-v1.zip` unless you pass the archive as a third argument. It writes a verified ZIP to `target/`. It signs locally by default. For distribution, set `SIGN_IDENTITY` to a Developer ID Application identity and `NOTARY_PROFILE` to a saved `notarytool` keychain profile. Only the latter enables submission to Apple.

The archive includes [Rawler](https://github.com/dnglab/dnglab) source under LGPL-2.1. To rebuild with a modified copy, extract the source, add a local `rawler` path override under `[patch.crates-io]` in `Cargo.toml`, and run `cargo build --release --bins` before repackaging.

## Desktop GUI

```sh
# Launch GUI (auto-discovers bundled models/r35-balanced-v8 and ONNX Runtime)
./target/release/film-dedust-gui

# Or launch with a scan pre-loaded
./target/release/film-dedust-gui scan.tif
```

### Preview shortcuts

| Keys | Actions |
| --- | --- |
| `1` / `2` / `3` | After / Before / Overlay |
| `Q` / `W` / `E` | Fit and recenter / 100% / 200% |
| `V` / `A` / `X` | Pan / Add dust / Erase false positives |

## Experimental highlight protection

Choose **r35-balanced-v8** as the model pack. In **AI Dust Removal → Highlight protection**, select **Balanced · 0.975** to protect more chain links, metallic highlights and bright edges, or **Conservative · 0.985** to remove more suspected dust. **Off** is the default and keeps v8 alone. Start with sensitivity 50, contrast filtering enabled and a two-pixel halo. Changes to the preset re-filter the loaded scan using its cached detector output and preserve manual brush edits. Batch processing uses the selected preset.

Both presets use one pair of ONNX files, `models/grouped-v1/encoder.onnx` and `models/grouped-v1/refiner.onnx`, next to the executable. The folder is a second stage and cannot be selected as the detector pack. The files are optional when protection is Off. In the CLI use `--refiner balanced` or `--refiner conservative`, optionally with `--refiner-dir PATH`. For example, from the Windows installation folder run

```powershell
.\film-dedust.exe --refiner balanced --mask-out review.png --out preview.jpg "scan.CR2"
```

The feature encoder sees a reduced grayscale positive and the local CNN examines the unhealed scan, mask geometry and edge continuity. The group rule can protect lower-scoring detections when at least four high-scoring components line up. Both settings can leave real dust or fibers behind. Inspect the mask overlay before saving. Very large scans are reduced further for the encoder to limit memory use.

Training feedback stores the selected refiner pack, cutoff and protected component count in `refiner` or null for Off. The original AI mask is the post-refinement mask before manual edits.

## Training feedback

In the GUI, use **Save training feedback (FP/FN)…** after reviewing the overlay. Keep the full-resolution RGB PNG and matching JSON together. The original scan stays unchanged. This export is separate from **Save mask**, which saves the corrected binary mask only.

Starting with 0.3.3, the JSON identifies the format as `film-dedust-feedback` version 2. Read the PNG as 8-bit RGB without colour conversion or resizing.

| Channel | Meaning | Pixel values |
|---|---|---|
| Red | Original AI mask at the applied sensitivity, contrast and dilation settings, before manual edits | 0 clean, 255 dust |
| Green | Corrected mask used for healing | 0 clean, 255 dust |
| Blue | Last brush action at this pixel | 0 untouched, 128 erase, 255 add |

Use red = 255 and green = 0 for an erased detection, and red = 0 and green = 255 for an added defect. The blue channel includes strokes that did not change the mask. Untouched regions may still contain mistakes. The JSON records the source filename (`source`), its absolute path (`source_path`), dimensions, model identifier and manifest hash, applied settings, original and corrected pixel counts, and the number of pixels brushed. The source path identifies the scan even when feedback is saved in a separate folder. Review it before sharing the JSON because it may contain private folder names. The GUI counters track changed pixels. Switching model folders only takes effect on the next detection.

## CLI Usage

```sh
# Convert + AI de-dust a single 16-bit linear scan (writes positive JPEG + before/after comparison)
./target/release/film-dedust \
  --model ~/film-dust-work/packs/r35-balanced-v8 \
  --runtime ~/film-dust-work/ort/libonnxruntime.so \
  --assume-linear-negative \
  --compare-out compare.jpg \
  --out positive.jpg \
  scan.tif

# Batch convert a folder of scans
./target/release/film-dedust \
  --model ~/film-dust-work/packs/r35-balanced-v8 \
  --runtime ~/film-dust-work/ort/libonnxruntime.so \
  --assume-linear-negative \
  --out positives/ \
  scans/*.tif

# De-dust only (write healed 16-bit linear negative TIFF for external converters)
./target/release/film-dedust \
  --model ~/film-dust-work/packs/r35-balanced-v8 \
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

### Healed negatives for other converters
`--no-invert` (and **Save healed neg…** in the GUI) writes the healed negative as a 16-bit TIFF of its linear samples with an embedded ICC profile: linear sRGB for colour, linear grey for black & white. The profile tells converters such as RAWmakase that the values are linear light; without it they read them as sRGB-encoded and darken the shadows before inverting. A camera RAW is scaled so its brightest channel's film base sits near 0.85, so the orange mask's red never clips. On a Sony A7 camera scan of a ColorChecker on Fuji 200, RAWmakase converted the healed TIFF with greys within 12% of neutral (5% on average), as it converts the original RAW.

//! `film-dedust`: standalone Rust CLI for AI film dust removal (using `film-dust`
//! ONNX packs + mask-aware contrast filter + Poisson grain-preserving healing) and
//! physically-based log-density negative-to-positive conversion.
use anyhow::{Context, Result, bail};
use clap::{Parser, ValueEnum};
use film_dedust::{
    default_model_dir, heal, mask_contrast, negative, raw_scan, refiner, write_linear_u16_tiff,
    write_mask_png, write_positive, write_side_by_side,
};
use film_dust::{DustModel, Pack, intensity, runtime, tiler};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum FilmArg {
    Auto,
    Color,
    Bw,
}

#[derive(Parser)]
#[command(
    name = "film-dedust",
    version,
    about = "AI film dust removal + negative-to-positive converter in Rust"
)]
struct Cli {
    /// Input negative scan(s) (16-bit linear TIFF, DNG, Canon CR2/CR3, NEF, ARW, RAF, etc.).
    #[arg(required = true)]
    inputs: Vec<PathBuf>,

    /// Output file (for a single input) or output directory (for batch mode).
    /// When omitted, writes `<stem>-dedust.jpg` (or `.tif` with `--no-invert`) beside each input.
    #[arg(short, long)]
    out: Option<PathBuf>,

    /// Path to a `film-dust` model pack folder (`dust-model.json` + `model.onnx`).
    /// Defaults to `<exe_dir>/models/r35-balanced-v8` when bundled. Older packs are also supported.
    #[arg(short, long)]
    model: Option<PathBuf>,

    /// Optional highlight protection for r35-balanced-v8, after mask dilation.
    #[arg(long, value_enum, default_value_t=refiner::Mode::Off, conflicts_with="no_dedust")]
    refiner: refiner::Mode,

    /// Override the grouped-v1 folder beside the bundled model packs.
    #[arg(long)]
    refiner_dir: Option<PathBuf>,

    /// Path to ONNX Runtime shared library (`libonnxruntime.so` / `.dll` / `.dylib`).
    #[arg(long)]
    runtime: Option<PathBuf>,

    /// ONNX Runtime intra-op CPU thread count.
    #[arg(long)]
    threads: Option<usize>,

    /// Dust sensitivity 0..=100 (50 = default conf >= 0.50, mask-aware contrast >= 4.0).
    #[arg(long, default_value_t = 50.0)]
    sensitivity: f32,

    /// Disable the local grain contrast filter (keep all pixels with conf >= threshold).
    #[arg(long)]
    no_filter: bool,

    /// Mask dilation radius in pixels before healing (covers soft dust halos).
    #[arg(long, default_value_t = 2)]
    dilate: usize,

    /// Skip AI dust removal and run negative conversion only.
    #[arg(long)]
    no_dedust: bool,

    /// Skip negative-to-positive inversion (write healed 16-bit linear negative TIFF,
    /// tagged with a linear sRGB or grey ICC profile for external converters).
    #[arg(long)]
    no_invert: bool,

    /// Film type for inversion (`auto`, `color`, or `bw`).
    #[arg(long, value_enum, default_value_t = FilmArg::Auto)]
    film: FilmArg,

    /// Exposure adjustment in stops.
    #[arg(long, default_value_t = 0.0)]
    exposure: f32,

    /// Print S-curve contrast (1.0 = natural paper curve).
    #[arg(long, default_value_t = 1.0)]
    contrast: f32,

    /// Accept non-SilverFast 16-bit linear TIFFs (e.g. RAWmakase Scanner, VueScan, camera scans).
    #[arg(long)]
    assume_linear_negative: bool,

    /// Optional path to save the binary dust mask (PNG).
    #[arg(long)]
    mask_out: Option<PathBuf>,

    /// Optional path to save a side-by-side before/after positive comparison (JPG/PNG).
    #[arg(long)]
    compare_out: Option<PathBuf>,

    /// JPEG quality when writing `.jpg`/`.jpeg` outputs.
    #[arg(long, default_value_t = 94)]
    jpeg_quality: u8,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if let Some(ref out) = cli.out
        && cli.inputs.len() > 1
        && out.extension().is_some()
    {
        bail!("--out must be a directory when converting multiple inputs");
    }

    let mut model = if !cli.no_dedust {
        let pack_dir = cli
            .model
            .clone()
            .or_else(default_model_dir)
            .context("--model <PACK_DIR> is required unless a bundled pack exists under <exe_dir>/models/r35-balanced-v8 or --no-dedust is passed")?;
        let pack = Pack::open(&pack_dir)
            .with_context(|| format!("opening model pack {}", pack_dir.display()))?;
        let rt_cands = runtime::process_candidates(cli.runtime.as_deref());
        let m = DustModel::load(pack, &rt_cands, cli.threads)
            .context("loading ONNX Runtime and dust model")?;
        Some(m)
    } else {
        None
    };

    if let Some(ref out) = cli.out {
        if cli.inputs.len() > 1 {
            std::fs::create_dir_all(out)?;
        } else if let Some(parent) = out.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
    }

    let mut stage = match model.as_ref() {
        Some(m) => cli.refiner.load_for(
            &m.pack().contract.id,
            cli.refiner_dir.as_deref(),
            &runtime::process_candidates(cli.runtime.as_deref()),
            cli.threads,
        )?,
        None => None,
    };
    for input in &cli.inputs {
        let ext = if cli.no_invert { "tif" } else { "jpg" };
        let stem = input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("output");
        let out_path = match &cli.out {
            Some(out) if cli.inputs.len() == 1 && out.extension().is_some() => out.clone(),
            Some(out) => out.join(format!("{stem}-dedust.{ext}")),
            None => input
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(format!("{stem}-dedust.{ext}")),
        };
        process_one(&cli, input, &out_path, model.as_mut(), stage.as_mut())?;
    }
    Ok(())
}

fn process_one(
    cli: &Cli,
    input: &Path,
    out_path: &Path,
    model: Option<&mut DustModel>,
    stage: Option<&mut refiner::Refiner>,
) -> Result<()> {
    let t_all = Instant::now();
    let scan = raw_scan::read_scan(input, cli.assume_linear_negative)?;
    let w = scan.width;
    let h = scan.height;
    let luma = scan.luma;
    let mut rgb = scan.raw_rgb;

    let before_rgb = cli.compare_out.is_some().then(|| rgb.clone());

    if let Some(m) = model {
        let t_inf = Instant::now();
        let channels = m.pack().contract.input.channels;
        let tiling = m.pack().contract.tiling;
        let model_in = match channels {
            3 => intensity::rgb_from_samples(&scan.samples, scan.channels)
                .context("building 3-channel RGB model input")?,
            _ => luma.clone(),
        };
        let conf = tiler::run_frame_channels(
            m,
            &model_in,
            channels,
            w,
            h,
            tiling,
            None,
            &mut |done, tot| {
                if done == 1 || done == tot || done % 20 == 0 {
                    eprintln!("  [{done}/{tot}] tiles...");
                }
            },
        )
        .context("running tiled ONNX inference")?;
        let dt_inf = t_inf.elapsed().as_secs_f32();

        let t_flt = Instant::now();
        let (thr, mc) = mask_contrast::operating_point(cli.sensitivity);
        let filtered = mask_contrast::filter_detections(
            &conf,
            &luma,
            w,
            h,
            thr,
            if cli.no_filter { None } else { Some(mc) },
        );
        let mut dilated = mask_contrast::dilate_mask(&filtered.mask, w, h, cli.dilate);
        if let Some(stage) = stage {
            let protected = stage.apply(cli.refiner, &scan.samples, (w, h), &mut dilated, None)?;
            eprintln!(
                "  {} · {protected} components protected",
                cli.refiner.label()
            );
        }
        let dt_flt = t_flt.elapsed().as_secs_f32();

        if let Some(ref mp) = cli.mask_out {
            write_mask_png(mp, &dilated, w, h)?;
        }

        let t_heal = Instant::now();
        let stats = heal::heal_rgb(&mut rgb, &dilated, w, h);
        let dt_heal = t_heal.elapsed().as_secs_f32();
        eprintln!(
            "{}: {}x{} ({}ch) | infer={:.1}s filter={:.2}s ({}/{} comps kept, mask-aware c>={:.1}) | heal={:.2}s ({} regions, {} donor / {} diffused, {} px)",
            input.file_name().unwrap_or_default().to_string_lossy(),
            w,
            h,
            scan.channels,
            dt_inf,
            dt_flt,
            filtered.kept_components,
            filtered.found_components,
            if cli.no_filter { 0.0 } else { mc },
            dt_heal,
            stats.regions,
            stats.donor_pieces,
            stats.diffused_pieces,
            stats.healed_pixels,
        );
    }

    if cli.no_invert {
        write_linear_u16_tiff(out_path, &rgb, w, h, scan.channels == 1)?;
    } else {
        let conv_opts = negative::ConvertOptions {
            film: match cli.film {
                FilmArg::Auto => negative::FilmMode::Auto,
                FilmArg::Color => negative::FilmMode::Color,
                FilmArg::Bw => negative::FilmMode::BlackWhite,
            },
            exposure: cli.exposure,
            contrast: cli.contrast,
            ..Default::default()
        };
        let (pos, rep) = negative::invert_negative(&rgb, w, h, conv_opts);
        write_positive(out_path, &pos, w, h, cli.jpeg_quality)?;
        eprintln!(
            "  converted ({}) base=[{:.3},{:.3},{:.3}] dmin=[{:.2},{:.2},{:.2}] dmax=[{:.2},{:.2},{:.2}] -> {} ({:.1}s total)",
            if rep.is_bw { "B&W" } else { "Color" },
            rep.base[0],
            rep.base[1],
            rep.base[2],
            rep.dmin[0],
            rep.dmin[1],
            rep.dmin[2],
            rep.dmax[0],
            rep.dmax[1],
            rep.dmax[2],
            out_path.display(),
            t_all.elapsed().as_secs_f32(),
        );

        if let (Some(cmp_path), Some(before)) = (&cli.compare_out, before_rgb) {
            let (pos_before, _) = negative::invert_negative(&before, w, h, conv_opts);
            write_side_by_side(cmp_path, &pos_before, &pos, w, h, cli.jpeg_quality)?;
            eprintln!("  wrote before/after comparison -> {}", cmp_path.display());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_aware_filter_keeps_large_dust_blob() {
        let (w, h) = (96, 96);
        let mut intensity: Vec<f32> = (0..w * h)
            .map(|i| {
                let x = (i % w) as f32;
                let y = (i / w) as f32;
                0.50 + 0.02 * (x * 1.7 + y * 2.3).sin() * (x * 0.9 - y * 1.3).cos()
            })
            .collect();
        let mut conf = vec![0.0f32; w * h];
        for y in 36..61 {
            for x in 36..61 {
                intensity[y * w + x] = 0.08;
                conf[y * w + x] = 0.99;
            }
        }
        let f = mask_contrast::filter_detections(&conf, &intensity, w, h, 0.50, Some(4.0));
        assert_eq!(f.kept_components, 1);
        assert!(f.mask[48 * w + 48]);
    }

    #[test]
    fn poisson_heal_removes_dark_blob_with_clean_donor() {
        let (w, h) = (96, 96);
        let mut rgb = vec![[0.50f32; 3]; w * h];
        let mut mask = vec![false; w * h];
        for y in 40..56 {
            for x in 40..56 {
                rgb[y * w + x] = [0.02; 3];
                mask[y * w + x] = true;
            }
        }
        let stats = heal::heal_rgb(&mut rgb, &mask, w, h);
        assert_eq!(stats.regions, 1);
        assert_eq!(stats.donor_pieces, 1);
        let center = rgb[48 * w + 48][0];
        assert!(
            (center - 0.50).abs() < 0.03,
            "healed center should match surrounding 0.50 film (got {center})"
        );
    }

    #[test]
    fn negative_conversion_inverts_bw_and_orange_mask_color() {
        let (w, h) = (64, 64);
        let mut rgb = vec![[0.0f32; 3]; w * h];
        for y in 0..h {
            let t = (y as f32) / (h as f32);
            let trans = 0.85 - 0.75 * t;
            for x in 0..w {
                rgb[y * w + x] = [0.80 * trans, 0.45 * trans, 0.25 * trans];
            }
        }
        let (pos, rep) = negative::invert_negative(&rgb, w, h, negative::ConvertOptions::default());
        assert!(!rep.is_bw);
        let top = pos[6 * w + 32];
        let bot = pos[58 * w + 32];
        assert!(bot[0] > top[0] + 0.5);
        assert!((bot[0] - bot[2]).abs() < 0.08);
    }
}

//! `film-dedust-gui`: Desktop UI for AI film dust removal and negative conversion,
//! styled after `rawmakase-scanner` (dark slate workspace, warm amber accent,
//! right controls sidebar, central zoomable/split preview canvas, bottom status bar).
#![cfg_attr(windows, windows_subsystem = "windows")]

use anyhow::{Context, Result};
use eframe::egui::{self, Color32, ColorImage, Pos2, Rect, RichText, Sense, Stroke, Vec2, vec2};
use film_dedust::{
    default_model_dir, feedback, heal, mask_contrast, negative, raw_scan, refiner,
    write_linear_u16_tiff, write_mask_png, write_positive,
};
use film_dust::{DustModel, Pack, intensity, runtime, tiler};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

const ACCENT: Color32 = Color32::from_rgb(255, 180, 103);
const MUTED: Color32 = Color32::from_rgb(168, 175, 184);
const PANEL_BG: Color32 = Color32::from_rgb(38, 40, 44);
const CANVAS_BG: Color32 = Color32::from_rgb(20, 21, 23);
const STATUS_BG: Color32 = Color32::from_gray(34);
const PREVIEW_MAX_EDGE: usize = 2048;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ViewMode {
    After,
    Before,
    Split,
    Overlay,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ZoomMode {
    Fit,
    OneToOne,
    TwoX,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MaskTool {
    Pan,
    Add,
    Erase,
    PickBase,
}

#[derive(Default)]
struct Progress {
    done: AtomicUsize,
    total: AtomicUsize,
    cancel: AtomicBool,
}

impl Progress {
    fn percent(&self) -> usize {
        let t = self.total.load(Ordering::Relaxed);
        if t == 0 {
            return 0;
        }
        (self.done.load(Ordering::Relaxed) * 100 / t).min(100)
    }
}

struct LoadedScan {
    path: PathBuf,
    w: usize,
    h: usize,
    channels: usize,
    samples: Arc<Vec<u16>>,
    luma: Arc<Vec<f32>>,
    raw_rgb: Arc<Vec<[f32; 3]>>,
}

struct DustResult {
    detection: feedback::Detection,
    counts: feedback::Counts,
    confidence: Arc<Vec<f32>>,
    base_mask: Arc<Vec<bool>>,
    user_edit: Vec<i8>, // 0 = untouched, +1 = user-added FN, -1 = user-erased FP
    mask: Arc<Vec<bool>>,
    healed_rgb: Arc<Vec<[f32; 3]>>,
    kept_components: usize,
    found_components: usize,
    heal_stats: heal::HealStats,
    infer_secs: Option<f32>,
    heal_secs: f32,
}

enum Event {
    Loaded(LoadedScan),
    Detected(DustResult),
    Rehealed {
        base_mask: Arc<Vec<bool>>,
        mask: Arc<Vec<bool>>,
        healed_rgb: Arc<Vec<[f32; 3]>>,
        kept_components: usize,
        found_components: usize,
        heal_stats: heal::HealStats,
        heal_secs: f32,
        detection: feedback::Detection,
    },
    Saved(String),
    BatchDone(String),
}

struct Work {
    rx: mpsc::Receiver<Result<Event>>,
    progress: Arc<Progress>,
    label: String,
}

struct App {
    model_dir: Option<PathBuf>,
    refiner: refiner::Mode,
    assume_linear: bool,
    sensitivity: f32,
    use_contrast_filter: bool,
    dilate: usize,

    invert: bool,
    film_mode: negative::FilmMode,
    exposure: f32,
    contrast: f32,
    picked_base: Option<[f32; 3]>,

    view_mode: ViewMode,
    split_pos: f32,
    zoom: ZoomMode,
    pan: Vec2,

    mask_tool: MaskTool,
    brush_radius: f32,
    last_brush_pos: Option<(f32, f32)>,
    stroke_dirty: bool,

    scan: Option<LoadedScan>,
    dust: Option<DustResult>,
    before_pos: Option<Vec<[f32; 3]>>,
    after_pos: Option<Vec<[f32; 3]>>,
    preview_dims: (usize, usize),
    texture: Option<egui::TextureHandle>,
    preview_dirty: bool,

    work: Option<Work>,
    status: String,
    error: bool,
}

impl App {
    fn new(initial_file: Option<PathBuf>) -> Self {
        let model_dir = default_model_dir();
        let status = match &model_dir {
            Some(d) => format!("Ready · model pack: {}", d.display()),
            None => {
                "Open a 16-bit linear negative scan (TIFF/DNG) and select a film-dust model pack."
                    .into()
            }
        };
        let mut app = Self {
            model_dir,
            refiner: refiner::Mode::Off,
            assume_linear: true,
            sensitivity: 50.0,
            use_contrast_filter: true,
            dilate: 2,
            invert: true,
            film_mode: negative::FilmMode::Auto,
            exposure: 0.0,
            contrast: 1.0,
            picked_base: None,
            view_mode: ViewMode::After,
            split_pos: 0.5,
            zoom: ZoomMode::Fit,
            pan: Vec2::ZERO,
            mask_tool: MaskTool::Pan,
            brush_radius: 28.0,
            last_brush_pos: None,
            stroke_dirty: false,
            scan: None,
            dust: None,
            before_pos: None,
            after_pos: None,
            preview_dims: (0, 0),
            texture: None,
            preview_dirty: false,
            work: None,
            status,
            error: false,
        };
        if let Some(p) = initial_file {
            app.load_file(p);
        }
        app
    }

    fn start(
        &mut self,
        label: String,
        action: impl FnOnce(Arc<Progress>) -> Result<Event> + Send + 'static,
    ) {
        let (tx, rx) = mpsc::channel();
        let progress = Arc::new(Progress::default());
        let wp = progress.clone();
        self.error = false;
        match std::thread::Builder::new()
            .name("film-dedust-worker".into())
            .spawn(move || {
                let _ = tx.send(action(wp));
            }) {
            Ok(_) => {
                self.work = Some(Work {
                    rx,
                    progress,
                    label,
                });
            }
            Err(e) => {
                self.status = format!("Could not start worker thread: {e}");
                self.error = true;
            }
        }
    }

    fn load_file(&mut self, path: PathBuf) {
        let assume = self.assume_linear;
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        self.start(format!("Loading {name}"), move |_| {
            // Resolve relative launch arguments before a save dialog can change the working directory.
            let path = std::path::absolute(path).context("resolving the scan path")?;
            let scan = raw_scan::read_scan(&path, assume)?;
            Ok(Event::Loaded(LoadedScan {
                path,
                w: scan.width,
                h: scan.height,
                channels: scan.channels,
                samples: Arc::new(scan.samples),
                luma: Arc::new(scan.luma),
                raw_rgb: Arc::new(scan.raw_rgb),
            }))
        });
    }

    fn run_detect(&mut self) {
        let Some(scan) = &self.scan else { return };
        let Some(model_dir) = self.model_dir.clone() else {
            self.status = "Choose a film-dust model pack folder first.".into();
            self.error = true;
            return;
        };
        let samples = scan.samples.clone();
        let luma = scan.luma.clone();
        let raw_rgb = scan.raw_rgb.clone();
        let w = scan.w;
        let h = scan.h;
        let channels = scan.channels;
        let sensitivity = self.sensitivity;
        let use_filter = self.use_contrast_filter;
        let dilate = self.dilate;
        let mode = self.refiner;

        self.start("Detecting & healing dust".into(), move |progress| {
            let t_inf = Instant::now();
            let pack = Pack::open(&model_dir)
                .with_context(|| format!("opening model pack {}", model_dir.display()))?;
            let mut detection = feedback::Detection {
                model_pack: pack.contract.id.clone(),
                manifest_sha256: pack.digest.clone(),
                sensitivity,
                contrast_filter: use_filter,
                dilation: dilate,
                refiner: mode,
                protected: 0,
            };
            let rt_cands = runtime::process_candidates(None);
            let mut model =
                DustModel::load(pack, &rt_cands, None).context("loading ONNX Runtime & model")?;
            let in_ch = model.pack().contract.input.channels;
            let tiling = model.pack().contract.tiling;
            let model_in = match in_ch {
                3 => intensity::rgb_from_samples(&samples, channels)
                    .context("building 3-ch RGB input")?,
                _ => (*luma).clone(),
            };
            let conf = tiler::run_frame_channels(
                &mut model,
                &model_in,
                in_ch,
                w,
                h,
                tiling,
                Some(&progress.cancel),
                &mut |done, total| {
                    progress.done.store(done, Ordering::Relaxed);
                    progress.total.store(total, Ordering::Relaxed);
                },
            )
            .context("running tiled ONNX inference")?;
            let infer_secs = t_inf.elapsed().as_secs_f32();
            if progress.cancel.load(Ordering::Relaxed) {
                anyhow::bail!("Detection cancelled");
            }

            let t_heal = Instant::now();
            let (thr, mc) = mask_contrast::operating_point(sensitivity);
            let filtered =
                mask_contrast::filter_detections(&conf, &luma, w, h, thr, use_filter.then_some(mc));
            let mut dilated = mask_contrast::dilate_mask(&filtered.mask, w, h, dilate);
            if let Some(mut stage) = mode.load_for(&detection.model_pack, None, &rt_cands, None)? {
                detection.protected =
                    stage.apply(mode, &samples, (w, h), &mut dilated, Some(&progress.cancel))?;
            }
            let dilated = Arc::new(dilated);
            let mut healed = (*raw_rgb).clone();
            let heal_stats = heal::heal_rgb(&mut healed, &dilated, w, h);
            let heal_secs = t_heal.elapsed().as_secs_f32();

            Ok(Event::Detected(DustResult {
                detection,
                counts: feedback::Counts::default(),
                confidence: Arc::new(conf),
                base_mask: dilated.clone(),
                user_edit: vec![0i8; w * h],
                mask: dilated,
                healed_rgb: Arc::new(healed),
                kept_components: filtered.kept_components,
                found_components: filtered.found_components,
                heal_stats,
                infer_secs: Some(infer_secs),
                heal_secs,
            }))
        });
    }

    fn run_reheal(&mut self) {
        let (Some(scan), Some(dust)) = (&self.scan, &self.dust) else {
            return;
        };
        let conf = dust.confidence.clone();
        let samples = scan.samples.clone();
        let luma = scan.luma.clone();
        let raw_rgb = scan.raw_rgb.clone();
        let user_edit = dust.user_edit.clone();
        let w = scan.w;
        let h = scan.h;
        let sensitivity = self.sensitivity;
        let use_filter = self.use_contrast_filter;
        let dilate = self.dilate;
        let mode = self.refiner;

        let mut detection = feedback::Detection {
            sensitivity,
            contrast_filter: use_filter,
            dilation: dilate,
            refiner: mode,
            protected: 0,
            ..dust.detection.clone()
        };
        self.start("Re-filtering & healing".into(), move |progress| {
            let t0 = Instant::now();
            let (thr, mc) = mask_contrast::operating_point(sensitivity);
            let filtered =
                mask_contrast::filter_detections(&conf, &luma, w, h, thr, use_filter.then_some(mc));
            let mut refined = mask_contrast::dilate_mask(&filtered.mask, w, h, dilate);
            if let Some(mut stage) = mode.load_for(
                &detection.model_pack,
                None,
                &runtime::process_candidates(None),
                None,
            )? {
                detection.protected =
                    stage.apply(mode, &samples, (w, h), &mut refined, Some(&progress.cancel))?;
            }
            let base_dilated = Arc::new(refined);
            let effective = Arc::new(combine_mask(&base_dilated, &user_edit));
            let mut healed = (*raw_rgb).clone();
            let heal_stats = heal::heal_rgb(&mut healed, &effective, w, h);
            Ok(Event::Rehealed {
                base_mask: base_dilated,
                mask: effective,
                healed_rgb: Arc::new(healed),
                kept_components: filtered.kept_components,
                found_components: filtered.found_components,
                heal_stats,
                heal_secs: t0.elapsed().as_secs_f32(),
                detection,
            })
        });
    }

    fn reheal_edited_mask(&mut self) {
        let (Some(scan), Some(dust)) = (&self.scan, &self.dust) else {
            return;
        };
        let raw_rgb = scan.raw_rgb.clone();
        let base_mask = dust.base_mask.clone();
        let effective = dust.mask.clone();
        let detection = dust.detection.clone();
        let kept = dust.kept_components;
        let found = dust.found_components;
        let (w, h) = (scan.w, scan.h);
        self.start("Re-healing edited mask".into(), move |_| {
            let t0 = Instant::now();
            let mut healed = (*raw_rgb).clone();
            let heal_stats = heal::heal_rgb(&mut healed, &effective, w, h);
            Ok(Event::Rehealed {
                base_mask,
                mask: effective,
                healed_rgb: Arc::new(healed),
                kept_components: kept,
                found_components: found,
                heal_stats,
                heal_secs: t0.elapsed().as_secs_f32(),
                detection,
            })
        });
    }

    fn save_feedback(&mut self, dest: PathBuf) {
        let (Some(scan), Some(dust)) = (&self.scan, &self.dust) else {
            return;
        };
        let base_mask = dust.base_mask.clone();
        let user_edit = dust.user_edit.clone();
        let (w, h) = (scan.w, scan.h);
        let source = scan.path.clone();
        let detection = dust.detection.clone();
        self.start(format!("Saving feedback {}", dest.display()), move |_| {
            let counts = feedback::save(&dest, &source, &detection, &base_mask, &user_edit, w, h)?;
            Ok(Event::Saved(format!(
                "Saved original mask, corrected mask and strokes to {} (−{} FP px, +{} FN px)",
                dest.display(),
                counts.erased,
                counts.added
            )))
        });
    }

    fn paint_stroke(&mut self, from: (f32, f32), to: (f32, f32), edit_val: i8) {
        let (Some(scan), Some(dust)) = (&self.scan, &mut self.dust) else {
            return;
        };
        let (w, h) = (scan.w, scan.h);
        let r = self.brush_radius.max(1.0);
        let r2 = r * r;
        let dx = to.0 - from.0;
        let dy = to.1 - from.1;
        let dist = dx.hypot(dy);
        let steps = ((dist / (r * 0.35).max(1.0)).ceil() as usize).max(1);
        let mask_mut = Arc::make_mut(&mut dust.mask);

        for s in 0..=steps {
            let t = s as f32 / steps as f32;
            let cx = from.0 + dx * t;
            let cy = from.1 + dy * t;
            let x0 = (cx - r).floor().max(0.0) as usize;
            let x1 = ((cx + r).ceil() as usize).min(w.saturating_sub(1));
            let y0 = (cy - r).floor().max(0.0) as usize;
            let y1 = ((cy + r).ceil() as usize).min(h.saturating_sub(1));
            for y in y0..=y1 {
                let ddy = y as f32 - cy;
                let row = y * w;
                for x in x0..=x1 {
                    let ddx = x as f32 - cx;
                    if ddx * ddx + ddy * ddy <= r2 {
                        let i = row + x;
                        dust.counts
                            .update(dust.base_mask[i], dust.user_edit[i], edit_val);
                        dust.user_edit[i] = edit_val;
                        mask_mut[i] = feedback::corrected(dust.base_mask[i], edit_val);
                    }
                }
            }
        }
        self.stroke_dirty = true;
        self.preview_dirty = true;
    }

    fn save_positive(&mut self, dest: PathBuf) {
        let Some(scan) = &self.scan else { return };
        let rgb = self
            .dust
            .as_ref()
            .map(|d| d.healed_rgb.clone())
            .unwrap_or_else(|| scan.raw_rgb.clone());
        let w = scan.w;
        let h = scan.h;
        let invert = self.invert;
        let opts = self.convert_opts();
        let gray = scan.channels == 1;

        self.start(format!("Saving {}", dest.display()), move |_| {
            if invert {
                let (pos, _) = negative::invert_negative(&rgb, w, h, opts);
                write_positive(&dest, &pos, w, h, 94)?;
            } else {
                write_linear_u16_tiff(&dest, &rgb, w, h, gray)?;
            }
            Ok(Event::Saved(format!("Saved {}", dest.display())))
        });
    }

    fn save_healed_negative(&mut self, dest: PathBuf) {
        let Some(scan) = &self.scan else { return };
        let rgb = self
            .dust
            .as_ref()
            .map(|d| d.healed_rgb.clone())
            .unwrap_or_else(|| scan.raw_rgb.clone());
        let w = scan.w;
        let h = scan.h;
        let gray = scan.channels == 1;
        self.start(format!("Saving {}", dest.display()), move |_| {
            write_linear_u16_tiff(&dest, &rgb, w, h, gray)?;
            Ok(Event::Saved(format!(
                "Saved healed negative {}",
                dest.display()
            )))
        });
    }

    fn save_mask(&mut self, dest: PathBuf) {
        let (Some(scan), Some(dust)) = (&self.scan, &self.dust) else {
            return;
        };
        let mask = dust.mask.clone();
        let (w, h) = (scan.w, scan.h);
        self.start(format!("Saving mask {}", dest.display()), move |_| {
            write_mask_png(&dest, &mask, w, h)?;
            Ok(Event::Saved(format!("Saved mask {}", dest.display())))
        });
    }

    fn run_batch(&mut self, in_dir: PathBuf, out_dir: PathBuf) {
        let Some(model_dir) = self.model_dir.clone() else {
            self.status = "Choose a film-dust model pack folder before batch processing.".into();
            self.error = true;
            return;
        };
        let assume = self.assume_linear;
        let sensitivity = self.sensitivity;
        let use_filter = self.use_contrast_filter;
        let dilate = self.dilate;
        let mode = self.refiner;
        let invert = self.invert;
        let opts = self.convert_opts();

        self.start("Batch processing folder".into(), move |progress| {
            let mut files: Vec<PathBuf> = std::fs::read_dir(&in_dir)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| raw_scan::is_supported_scan_file(p))
                .collect();
            files.sort();
            if files.is_empty() {
                anyhow::bail!(
                    "No supported TIFF / DNG / RAW scans found in {}",
                    in_dir.display()
                );
            }
            std::fs::create_dir_all(&out_dir)?;
            let pack = Pack::open(&model_dir)?;
            let rt_cands = runtime::process_candidates(None);
            let mut stage = mode.load_for(&pack.contract.id, None, &rt_cands, None)?;
            let mut model = DustModel::load(pack, &rt_cands, None)?;
            let in_ch = model.pack().contract.input.channels;
            let tiling = model.pack().contract.tiling;
            let (thr, mc) = mask_contrast::operating_point(sensitivity);

            progress.total.store(files.len(), Ordering::Relaxed);
            let mut processed = 0usize;
            for (idx, path) in files.iter().enumerate() {
                if progress.cancel.load(Ordering::Relaxed) {
                    return Ok(Event::BatchDone(format!(
                        "Batch cancelled after {processed}/{} scans",
                        files.len()
                    )));
                }
                let scan = raw_scan::read_scan(path, assume)?;
                let (w, h) = (scan.width, scan.height);
                let luma = scan.luma;
                let mut rgb = scan.raw_rgb;
                let model_in = match in_ch {
                    3 => intensity::rgb_from_samples(&scan.samples, scan.channels)
                        .context("rgb input")?,
                    _ => luma.clone(),
                };
                let conf = tiler::run_frame_channels(
                    &mut model,
                    &model_in,
                    in_ch,
                    w,
                    h,
                    tiling,
                    Some(&progress.cancel),
                    &mut |_, _| {},
                )?;
                let filtered = mask_contrast::filter_detections(
                    &conf,
                    &luma,
                    w,
                    h,
                    thr,
                    use_filter.then_some(mc),
                );
                let mut dilated = mask_contrast::dilate_mask(&filtered.mask, w, h, dilate);
                if let Some(stage) = &mut stage {
                    stage.apply(
                        mode,
                        &scan.samples,
                        (w, h),
                        &mut dilated,
                        Some(&progress.cancel),
                    )?;
                }
                heal::heal_rgb(&mut rgb, &dilated, w, h);

                let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("scan");
                if invert {
                    let dest = out_dir.join(format!("{stem}-dedust.jpg"));
                    let (pos, _) = negative::invert_negative(&rgb, w, h, opts);
                    write_positive(&dest, &pos, w, h, 94)?;
                } else {
                    let dest = out_dir.join(format!("{stem}-dedust.tif"));
                    write_linear_u16_tiff(&dest, &rgb, w, h, scan.channels == 1)?;
                }
                processed += 1;
                progress.done.store(idx + 1, Ordering::Relaxed);
            }
            Ok(Event::BatchDone(format!(
                "Batch finished: {processed} scan(s) written to {}",
                out_dir.display()
            )))
        });
    }

    fn convert_opts(&self) -> negative::ConvertOptions {
        negative::ConvertOptions {
            film: self.film_mode,
            exposure: self.exposure,
            contrast: self.contrast,
            film_base: self.picked_base,
            ..Default::default()
        }
    }

    fn rebuild_converted_buffers(&mut self) {
        let Some(scan) = &self.scan else {
            self.before_pos = None;
            self.after_pos = None;
            return;
        };
        let (pw, ph) = preview_size(scan.w, scan.h);
        self.preview_dims = (pw, ph);
        let raw_ds = downsample_rgb(&scan.raw_rgb, scan.w, scan.h, pw, ph);
        let opts = self.convert_opts();
        self.before_pos = Some(if self.invert {
            negative::invert_negative(&raw_ds, pw, ph, opts).0
        } else {
            raw_ds
                .iter()
                .map(|p| p.map(|v| v.powf(1.0 / 2.2)))
                .collect()
        });
        if let Some(dust) = &self.dust {
            let heal_ds = downsample_rgb(&dust.healed_rgb, scan.w, scan.h, pw, ph);
            self.after_pos = Some(if self.invert {
                negative::invert_negative(&heal_ds, pw, ph, opts).0
            } else {
                heal_ds
                    .iter()
                    .map(|p| p.map(|v| v.powf(1.0 / 2.2)))
                    .collect()
            });
        } else {
            self.after_pos = None;
        }
        self.preview_dirty = true;
    }

    fn handle_shortcut(&mut self, key: egui::Key) {
        use egui::Key;
        let previous = self.view_mode;
        match key {
            Key::Num1 => self.view_mode = ViewMode::After,
            Key::Num2 => self.view_mode = ViewMode::Before,
            Key::Num3 => self.view_mode = ViewMode::Overlay,
            Key::Q => {
                self.zoom = ZoomMode::Fit;
                self.pan = Vec2::ZERO;
            }
            Key::W => self.zoom = ZoomMode::OneToOne,
            Key::E => self.zoom = ZoomMode::TwoX,
            _ if self.work.is_some() => return,
            Key::B => {
                self.mask_tool = if self.mask_tool == MaskTool::PickBase {
                    MaskTool::Pan
                } else {
                    MaskTool::PickBase
                };
            }
            Key::V => self.mask_tool = MaskTool::Pan,
            Key::A | Key::X if self.dust.is_some() => {
                self.mask_tool = if key == Key::A {
                    MaskTool::Add
                } else {
                    MaskTool::Erase
                };
                self.view_mode = ViewMode::Overlay;
            }
            Key::OpenBracket if self.dust.is_some() => {
                self.brush_radius = (self.brush_radius * 0.8).clamp(4.0, 160.0);
            }
            Key::CloseBracket if self.dust.is_some() => {
                self.brush_radius = (self.brush_radius * 1.25).clamp(4.0, 160.0);
            }
            _ => return,
        }
        self.preview_dirty |= self.view_mode != previous;
    }

    fn refresh_texture(&mut self, ctx: &egui::Context) {
        let Some(before) = &self.before_pos else {
            self.texture = None;
            self.preview_dirty = false;
            return;
        };
        let (pw, ph) = self.preview_dims;
        let after = self.after_pos.as_ref();
        let split_x = ((pw as f32) * self.split_pos).round() as usize;

        let mut pixels = Vec::with_capacity(pw * ph * 4);
        match self.view_mode {
            ViewMode::Before => {
                for p in before {
                    push_rgba(&mut pixels, *p);
                }
            }
            ViewMode::After => {
                let src = after.unwrap_or(before);
                for p in src {
                    push_rgba(&mut pixels, *p);
                }
            }
            ViewMode::Split => {
                let right = after.unwrap_or(before);
                for y in 0..ph {
                    let row = y * pw;
                    for x in 0..pw {
                        let p = if x < split_x {
                            before[row + x]
                        } else {
                            right[row + x]
                        };
                        push_rgba(&mut pixels, p);
                    }
                }
            }
            ViewMode::Overlay => {
                let (scan_opt, dust_opt) = (&self.scan, &self.dust);
                if let (Some(scan), Some(dust)) = (scan_opt, dust_opt) {
                    let ov_ds = downsample_overlay(
                        &dust.base_mask,
                        &dust.user_edit,
                        scan.w,
                        scan.h,
                        pw,
                        ph,
                    );
                    for (i, &p) in before.iter().enumerate() {
                        let out = match ov_ds[i] {
                            1 => [0.25 * p[0] + 0.75, 0.25 * p[1] + 0.16, 0.25 * p[2] + 0.14], // AI dust (red)
                            2 => [0.22 * p[0] + 0.18, 0.22 * p[1] + 0.78, 0.22 * p[2] + 0.28], // User-added FN (green)
                            3 => [0.35 * p[0] + 0.12, 0.35 * p[1] + 0.62, 0.35 * p[2] + 0.72], // User-erased FP (cyan)
                            _ => p,
                        };
                        push_rgba(&mut pixels, out);
                    }
                } else {
                    for p in before {
                        push_rgba(&mut pixels, *p);
                    }
                }
            }
        }

        let image = ColorImage::from_rgba_unmultiplied([pw, ph], &pixels);
        self.texture = Some(ctx.load_texture("preview", image, egui::TextureOptions::LINEAR));
        self.preview_dirty = false;
    }

    fn poll_work(&mut self, ctx: &egui::Context) {
        let done = self.work.as_ref().and_then(|w| w.rx.try_recv().ok());
        let Some(result) = done else { return };
        self.work = None;
        match result {
            Ok(Event::Loaded(scan)) => {
                let name = scan
                    .path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                self.status = format!(
                    "Loaded {name} · {} × {} ({} ch)",
                    scan.w, scan.h, scan.channels
                );
                self.scan = Some(scan);
                self.dust = None;
                self.picked_base = None;
                if self.mask_tool == MaskTool::PickBase {
                    self.mask_tool = MaskTool::Pan;
                }
                self.zoom = ZoomMode::Fit;
                self.pan = Vec2::ZERO;
                self.rebuild_converted_buffers();
                self.refresh_texture(ctx);
            }
            Ok(Event::Detected(d)) => {
                self.status = format!(
                    "Detected {}/{} dust regions · healed {} ({} px) in {:.1}s + {:.2}s",
                    d.kept_components,
                    d.found_components,
                    d.heal_stats.regions,
                    d.heal_stats.healed_pixels,
                    d.infer_secs.unwrap_or(0.0),
                    d.heal_secs,
                );
                self.dust = Some(d);
                self.view_mode = ViewMode::After;
                self.rebuild_converted_buffers();
                self.refresh_texture(ctx);
            }
            Ok(Event::Rehealed {
                base_mask,
                mask,
                healed_rgb,
                kept_components,
                found_components,
                heal_stats,
                heal_secs,
                detection,
            }) => {
                if let Some(d) = &mut self.dust {
                    if !Arc::ptr_eq(&d.base_mask, &base_mask) {
                        d.counts = feedback::Counts::from_mask(&base_mask, &d.user_edit);
                    }
                    d.detection = detection;
                    d.base_mask = base_mask;
                    d.mask = mask;
                    d.healed_rgb = healed_rgb;
                    d.kept_components = kept_components;
                    d.found_components = found_components;
                    d.heal_stats = heal_stats;
                    d.heal_secs = heal_secs;
                }
                self.status = format!(
                    "Re-healed {}/{} regions ({} px) in {:.2}s",
                    kept_components, found_components, heal_stats.healed_pixels, heal_secs
                );
                self.rebuild_converted_buffers();
                self.refresh_texture(ctx);
            }
            Ok(Event::Saved(msg)) | Ok(Event::BatchDone(msg)) => {
                self.status = msg;
            }
            Err(e) => {
                if let Some(d) = &self.dust {
                    self.refiner = d.detection.refiner;
                }
                self.status = format!("{e:#}");
                self.error = true;
            }
        }
    }

    fn draw_controls(&mut self, ui: &mut egui::Ui) {
        let busy = self.work.is_some();

        ui.label(RichText::new("film-dedust").size(18.0).strong());
        ui.label(
            RichText::new("AI Film Dust Removal & Negative Converter")
                .color(MUTED)
                .size(12.0),
        );
        ui.add_space(10.0);

        // --- File section ---
        ui.add_enabled_ui(!busy, |ui| {
            ui.horizontal(|ui| {
                if ui
                    .add_sized([ui.available_width() * 0.56, 32.0], egui::Button::new("Open scan…"))
                    .clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .set_title("Open negative scan (TIFF, DNG, Canon CR2/CR3, Camera RAW)")
                        .add_filter("Negative scans & RAW", raw_scan::SUPPORTED_EXTENSIONS)
                        .pick_file()
                {
                    self.load_file(path);
                }
                if ui
                    .add_sized([ui.available_width(), 32.0], egui::Button::new("Batch folder…"))
                    .clicked()
                    && let Some(in_dir) = rfd::FileDialog::new()
                        .set_title("Select folder of negative scans")
                        .pick_folder()
                    && let Some(out_dir) = rfd::FileDialog::new()
                        .set_title("Select output folder for converted positives")
                        .pick_folder()
                {
                    self.run_batch(in_dir, out_dir);
                }
            });
            ui.add_space(4.0);
            ui.checkbox(&mut self.assume_linear, "Assume linear negative")
                .on_hover_text("Allow non-SilverFast 16-bit linear TIFFs (RAWmakase Scanner, VueScan, camera scans).");
        });

        ui.add_space(10.0);
        ui.separator();
        ui.add_space(6.0);

        // --- AI Dust Removal section ---
        ui.label(RichText::new("AI Dust Removal").strong());
        ui.add_space(4.0);
        ui.add_enabled_ui(!busy, |ui| {
            let model_label = self
                .model_dir
                .as_ref()
                .and_then(|p| p.file_name())
                .map(|n| format!("Model pack: {}", n.to_string_lossy()))
                .unwrap_or_else(|| "Choose model pack folder…".into());
            if ui
                .link(model_label)
                .on_hover_text(
                    self.model_dir
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_default(),
                )
                .clicked()
                && let Some(dir) = rfd::FileDialog::new()
                    .set_title("Choose film-dust model pack folder (containing dust-model.json)")
                    .pick_folder()
            {
                self.model_dir = Some(dir);
            }

            ui.add_space(6.0);
            let previous = self.refiner;
            ui.label("Highlight protection");
            egui::ComboBox::from_id_salt("grouped-refiner")
                .selected_text(self.refiner.label())
                .width(ui.available_width())
                .show_ui(ui, |ui| {
                    for mode in [refiner::Mode::Off, refiner::Mode::Balanced, refiner::Mode::Conservative] {
                        ui.selectable_value(&mut self.refiner, mode, mode.label());
                    }
                }).response.on_hover_text("Experimental with v8. Balanced keeps more reflections and can leave dust. Conservative removes more dust. Off uses the detector alone.");
            if self.refiner != refiner::Mode::Off {
                ui.small("Grouped v1 · tuned for sensitivity 50 and halo 2 px");
            }
            let (thr, mc) = mask_contrast::operating_point(self.sensitivity);
            ui.horizontal(|ui| {
                ui.label("Sensitivity");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!(
                            "{:.0} (p≥{thr:.2}, c≥{mc:.1})",
                            self.sensitivity
                        ))
                        .color(MUTED)
                        .size(11.0),
                    );
                });
            });
            let sens_r = ui.add(
                egui::Slider::new(&mut self.sensitivity, 0.0..=100.0)
                    .show_value(false)
                    .step_by(1.0),
            );
            let filt_r = ui
                .checkbox(&mut self.use_contrast_filter, "Mask-aware contrast filter")
                .on_hover_text("Excludes detected dust + 2 px halo when estimating local grain, keeping large dust blobs intact.");

            ui.horizontal(|ui| {
                ui.label("Halo dilation");
                ui.add(egui::Slider::new(&mut self.dilate, 0..=5).suffix(" px"));
            });

            if (sens_r.drag_stopped() || filt_r.changed() || self.refiner != previous) && self.dust.is_some() {
                self.run_reheal();
            }

            ui.add_space(8.0);
            let can_detect = self.scan.is_some() && self.model_dir.is_some();
            ui.add_enabled_ui(can_detect, |ui| {
                let cta_label = if self.dust.is_some() {
                    "Re-detect dust"
                } else {
                    "Detect & heal dust"
                };
                if ui
                    .add_sized(
                        [ui.available_width(), 38.0],
                        egui::Button::new(RichText::new(cta_label).color(Color32::BLACK).strong())
                            .fill(ACCENT),
                    )
                    .clicked()
                {
                    self.run_detect();
                }
                if self.dust.is_some() {
                    ui.add_space(4.0);
                    if ui
                        .add_sized([ui.available_width(), 30.0], egui::Button::new("Apply sensitivity / dilation"))
                        .on_hover_text("Uses the cached detector output and reruns the selected highlight protection before applying your edits.")
                        .clicked()
                    {
                        self.run_reheal();
                    }
                }
            });

            if let Some(d) = &self.dust {
                if d.detection.refiner != refiner::Mode::Off {
                    ui.small(format!("{} · {} protected", d.detection.refiner.label(), d.detection.protected));
                }
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!(
                        "{}/{} kept · {} healed ({} donor) · {} px",
                        d.kept_components,
                        d.found_components,
                        d.heal_stats.regions,
                        d.heal_stats.donor_pieces,
                        d.heal_stats.healed_pixels
                    ))
                    .color(MUTED)
                    .size(11.5),
                );
            }
        });

        // --- Mask Brush Tools section (Add missed dust / Erase false positives) ---
        if self.dust.is_some() {
            ui.add_space(10.0);
            ui.separator();
            ui.add_space(6.0);
            ui.label(RichText::new("Mask Brush (Add / Erase FP)").strong());
            ui.add_space(4.0);
            ui.add_enabled_ui(!busy, |ui| {
                ui.horizontal(|ui| {
                    let prev_tool = self.mask_tool;
                    ui.selectable_value(&mut self.mask_tool, MaskTool::Pan, "Pan (V)");
                    ui.selectable_value(&mut self.mask_tool, MaskTool::Add, "+ Add (A)");
                    ui.selectable_value(&mut self.mask_tool, MaskTool::Erase, "− Erase FP (X)");
                    if self.mask_tool != prev_tool
                        && self.mask_tool != MaskTool::Pan
                        && self.view_mode != ViewMode::Overlay
                    {
                        self.view_mode = ViewMode::Overlay;
                        self.preview_dirty = true;
                    }
                });
                ui.add(
                    egui::Slider::new(&mut self.brush_radius, 4.0..=160.0)
                        .text("Radius")
                        .suffix(" px")
                        .step_by(1.0),
                )
                .on_hover_text("Brush radius in scan pixels ([ / ] to adjust, Space+drag to pan).");

                let counts = self.dust.as_ref().map(|d| d.counts).unwrap_or_default();
                if counts.brushed > 0 {
                    let (added_px, erased_px) = (counts.added, counts.erased);
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("+{added_px} FN · −{erased_px} FP px"))
                                .color(ACCENT)
                                .size(11.5),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Clear edits").clicked() {
                                if let Some(d) = &mut self.dust {
                                    d.user_edit.fill(0);
                                    d.counts = feedback::Counts::default();
                                    d.mask = d.base_mask.clone();
                                }
                                self.reheal_edited_mask();
                            }
                        });
                    });
                } else {
                    ui.label(
                        RichText::new("Red: AI · Green: added · Cyan: erased FP")
                            .color(MUTED)
                            .size(11.0),
                    );
                }
            });
        }

        ui.add_space(10.0);
        ui.separator();
        ui.add_space(6.0);

        // --- Negative Conversion section ---
        ui.label(RichText::new("Negative Conversion").strong());
        ui.add_space(4.0);
        let mut conv_changed = false;
        conv_changed |= ui.checkbox(&mut self.invert, "Invert negative").changed();
        ui.add_enabled_ui(self.invert, |ui| {
            ui.horizontal(|ui| {
                ui.label("Film");
                conv_changed |= ui
                    .selectable_value(&mut self.film_mode, negative::FilmMode::Auto, "Auto")
                    .changed();
                conv_changed |= ui
                    .selectable_value(&mut self.film_mode, negative::FilmMode::Color, "Color")
                    .changed();
                conv_changed |= ui
                    .selectable_value(&mut self.film_mode, negative::FilmMode::BlackWhite, "B&W")
                    .changed();
            });
            conv_changed |= ui
                .add(
                    egui::Slider::new(&mut self.exposure, -3.0..=4.0)
                        .text("Exposure")
                        .suffix(" EV"),
                )
                .changed();
            conv_changed |= ui
                .add(egui::Slider::new(&mut self.contrast, 0.5..=1.8).text("Contrast"))
                .changed();

            ui.add_space(6.0);
            ui.add_enabled_ui(!busy && self.scan.is_some(), |ui| {
                ui.horizontal(|ui| {
                    let picking = self.mask_tool == MaskTool::PickBase;
                    let btn = if picking {
                        egui::Button::new(RichText::new("Click film border…").color(Color32::BLACK).strong())
                            .fill(ACCENT)
                    } else {
                        egui::Button::new("Pick film base (B)")
                    };
                    if ui
                        .add_sized([ui.available_width() * 0.68, 26.0], btn)
                        .on_hover_text("Click the clear film rebate/border on the scan to set the exact film base / orange mask.")
                        .clicked()
                    {
                        self.mask_tool = if picking { MaskTool::Pan } else { MaskTool::PickBase };
                    }
                    if ui
                        .add_enabled(self.picked_base.is_some(), egui::Button::new("Reset"))
                        .on_hover_text("Return to automatic film-base estimation.")
                        .clicked()
                    {
                        self.picked_base = None;
                        if self.mask_tool == MaskTool::PickBase {
                            self.mask_tool = MaskTool::Pan;
                        }
                        conv_changed = true;
                    }
                });
                if let Some(b) = self.picked_base {
                    ui.horizontal(|ui| {
                        let sw = Color32::from_rgb(
                            (b[0].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8,
                            (b[1].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8,
                            (b[2].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8,
                        );
                        let (r, _) = ui.allocate_exact_size(vec2(14.0, 14.0), Sense::hover());
                        ui.painter().rect_filled(r, 2.0, sw);
                        ui.label(
                            RichText::new(format!("Base [{:.3}, {:.3}, {:.3}]", b[0], b[1], b[2]))
                                .color(MUTED)
                                .size(11.0),
                        );
                    });
                }
            });
        });
        if conv_changed && self.scan.is_some() {
            self.rebuild_converted_buffers();
        }

        ui.add_space(10.0);
        ui.separator();
        ui.add_space(6.0);

        // --- Export section ---
        ui.label(RichText::new("Export").strong());
        ui.add_space(4.0);
        ui.add_enabled_ui(!busy && self.scan.is_some(), |ui| {
            let default_stem = self
                .scan
                .as_ref()
                .and_then(|s| s.path.file_stem())
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "scan".into());
            if ui
                .add_sized([ui.available_width(), 34.0], egui::Button::new("Save positive (JPG / PNG / TIF)…"))
                .clicked()
                && let Some(dest) = rfd::FileDialog::new()
                    .set_title("Save converted positive")
                    .set_file_name(format!("{default_stem}-dedust.jpg"))
                    .add_filter("JPEG", &["jpg", "jpeg"])
                    .add_filter("PNG", &["png"])
                    .add_filter("16-bit TIFF", &["tif", "tiff"])
                    .save_file()
            {
                self.save_positive(dest);
            }
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui
                    .add_sized([ui.available_width() * 0.58, 28.0], egui::Button::new("Save healed neg…"))
                    .on_hover_text("Write healed 16-bit linear negative TIFF (un-inverted), tagged linear for converters.")
                    .clicked()
                    && let Some(dest) = rfd::FileDialog::new()
                        .set_title("Save healed 16-bit linear negative")
                        .set_file_name(format!("{default_stem}-healed-neg.tif"))
                        .add_filter("16-bit TIFF", &["tif", "tiff"])
                        .save_file()
                {
                    self.save_healed_negative(dest);
                }
                ui.add_enabled_ui(self.dust.is_some(), |ui| {
                    if ui
                        .add_sized([ui.available_width(), 28.0], egui::Button::new("Save mask…"))
                        .clicked()
                        && let Some(dest) = rfd::FileDialog::new()
                            .set_title("Save binary dust mask")
                            .set_file_name(format!("{default_stem}-mask.png"))
                            .add_filter("PNG", &["png"])
                            .save_file()
                    {
                        self.save_mask(dest);
                    }
                });
            });
            ui.add_space(4.0);
            ui.add_enabled_ui(self.dust.is_some(), |ui| {
                if ui
                    .add_sized([ui.available_width(), 28.0], egui::Button::new("Save training feedback (FP/FN)…"))
                    .on_hover_text("Saves a full-resolution RGB PNG and JSON with the full source scan path. Red holds the original AI mask, green the corrected mask, and blue the last brush action.")
                    .clicked()
                    && let Some(dest) = rfd::FileDialog::new()
                        .set_title("Save training feedback mask (FP / FN)")
                        .set_file_name(format!("{default_stem}-feedback.png"))
                        .add_filter("PNG", &["png"])
                        .save_file()
                {
                    self.save_feedback(dest);
                }
            });
        });
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_work(ctx);

        // Handle drag-and-drop of TIFF / DNG files onto the window.
        let dropped: Option<PathBuf> =
            ctx.input(|i| i.raw.dropped_files.iter().find_map(|f| f.path.clone()));
        if let Some(path) = dropped
            && self.work.is_none()
        {
            self.load_file(path);
        }

        // Escape cancels active inference / batch job (or exits PickBase).
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            if let Some(w) = &self.work {
                w.progress.cancel.store(true, Ordering::Relaxed);
            } else if self.mask_tool == MaskTool::PickBase {
                self.mask_tool = MaskTool::Pan;
            }
        }
        if self.scan.is_some() && !ctx.wants_keyboard_input() {
            ctx.input(|i| {
                for event in &i.events {
                    if let egui::Event::Key {
                        key,
                        pressed: true,
                        modifiers,
                        repeat,
                        ..
                    } = event
                        && modifiers.is_none()
                        && (!repeat
                            || matches!(key, egui::Key::OpenBracket | egui::Key::CloseBracket))
                    {
                        self.handle_shortcut(*key);
                    }
                }
            });
        }

        if self.preview_dirty {
            self.refresh_texture(ctx);
        }

        // --- Bottom status bar (matching rawmakase-scanner) ---
        egui::TopBottomPanel::bottom("status")
            .resizable(false)
            .frame(egui::Frame::new().inner_margin(14).fill(STATUS_BG))
            .show(ctx, |ui| {
                if let Some(work) = &self.work {
                    let pct = work.progress.percent();
                    let done = work.progress.done.load(Ordering::Relaxed);
                    let total = work.progress.total.load(Ordering::Relaxed);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let stopping = work.progress.cancel.load(Ordering::Relaxed);
                        let label = if stopping { "Cancelling…" } else { "Cancel" };
                        let btn =
                            egui::Button::new(RichText::new(label).strong().color(Color32::BLACK))
                                .fill(ACCENT)
                                .min_size(vec2(96.0, 30.0));
                        if ui.add_enabled(!stopping, btn).clicked() {
                            work.progress.cancel.store(true, Ordering::Relaxed);
                        }
                        ui.allocate_ui_with_layout(
                            vec2(ui.available_width(), 30.0),
                            egui::Layout::left_to_right(egui::Align::Center),
                            |ui| {
                                ui.spinner();
                                if total > 0 {
                                    ui.label(format!("{} · {done}/{total} ({pct}%)", work.label));
                                } else {
                                    ui.label(&work.label);
                                }
                            },
                        );
                    });
                } else {
                    ui.colored_label(
                        if self.error {
                            ACCENT
                        } else {
                            Color32::LIGHT_GRAY
                        },
                        &self.status,
                    );
                }
            });

        // --- Right controls panel (matching rawmakase-scanner) ---
        egui::SidePanel::right("controls")
            .resizable(false)
            .exact_width(296.0)
            .frame(egui::Frame::new().inner_margin(18).fill(PANEL_BG))
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.draw_controls(ui));
            });

        // --- Central preview canvas ---
        egui::CentralPanel::default()
            .frame(egui::Frame::new().inner_margin(18).fill(CANVAS_BG))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Preview").size(16.0).strong());
                    if let Some(scan) = &self.scan {
                        let name = scan.path.file_name().unwrap_or_default().to_string_lossy();
                        ui.label(
                            RichText::new(format!("{name} · {}×{}", scan.w, scan.h))
                                .color(MUTED),
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let prev_view = self.view_mode;
                        ui.selectable_value(&mut self.view_mode, ViewMode::Overlay, "Overlay")
                            .on_hover_text("Overlay (3)");
                        ui.selectable_value(&mut self.view_mode, ViewMode::Split, "Split");
                        ui.selectable_value(&mut self.view_mode, ViewMode::Before, "Before")
                            .on_hover_text("Before (2)");
                        ui.selectable_value(&mut self.view_mode, ViewMode::After, "After")
                            .on_hover_text("After (1)");
                        if self.view_mode != prev_view {
                            self.preview_dirty = true;
                        }
                        ui.separator();
                        let prev_zoom = self.zoom;
                        ui.selectable_value(&mut self.zoom, ZoomMode::TwoX, "200%")
                            .on_hover_text("200% (E)");
                        ui.selectable_value(&mut self.zoom, ZoomMode::OneToOne, "100%")
                            .on_hover_text("100% (W)");
                        ui.selectable_value(&mut self.zoom, ZoomMode::Fit, "Fit")
                            .on_hover_text("Fit (Q)");
                        if self.zoom != prev_zoom && self.zoom == ZoomMode::Fit {
                            self.pan = Vec2::ZERO;
                        }
                    });
                });

                ui.add_space(10.0);
                let avail = ui.available_rect_before_wrap();
                let tex_info = self.texture.as_ref().map(|t| (t.id(), t.size_vec2()));
                if let Some((tex_id, dims)) = tex_info {
                    let fit_scale = (avail.size() / dims).min_elem();
                    let scale = match self.zoom {
                        ZoomMode::Fit => fit_scale,
                        ZoomMode::OneToOne => 1.0,
                        ZoomMode::TwoX => 2.0,
                    };
                    let drawn = dims * scale;
                    let response = ui.allocate_rect(avail, Sense::click_and_drag());
                    let img_rect = Rect::from_center_size(avail.center() + self.pan, drawn);
                    let space_held = ctx.input(|i| i.key_down(egui::Key::Space));
                    let middle_drag = ctx.input(|i| i.pointer.middle_down());
                    let picking_base = self.mask_tool == MaskTool::PickBase
                        && self.scan.is_some()
                        && self.work.is_none()
                        && !space_held
                        && !middle_drag;
                    let painting_tool = matches!(self.mask_tool, MaskTool::Add | MaskTool::Erase)
                        && self.dust.is_some()
                        && self.work.is_none()
                        && !space_held
                        && !middle_drag;

                    if picking_base {
                        if response.clicked()
                            && let Some(pos) = response.interact_pointer_pos()
                            && img_rect.contains(pos)
                            && let Some(scan) = &self.scan
                        {
                            let sx = (((pos.x - img_rect.left()) / img_rect.width()) * scan.w as f32)
                                .round()
                                .clamp(0.0, (scan.w - 1) as f32) as usize;
                            let sy = (((pos.y - img_rect.top()) / img_rect.height()) * scan.h as f32)
                                .round()
                                .clamp(0.0, (scan.h - 1) as f32) as usize;
                            let sampled = negative::sample_film_base(&scan.raw_rgb, scan.w, scan.h, sx, sy, 5);
                            self.picked_base = Some(sampled);
                            self.mask_tool = MaskTool::Pan;
                            self.status = format!(
                                "Picked film base at ({sx}, {sy}): [{:.3}, {:.3}, {:.3}]",
                                sampled[0], sampled[1], sampled[2]
                            );
                            self.rebuild_converted_buffers();
                        }
                    } else if painting_tool {
                        let primary_down = ctx.input(|i| i.pointer.primary_down());
                        let scan_dims = self.scan.as_ref().map(|s| (s.w, s.h));
                        if (response.is_pointer_button_down_on() || (primary_down && response.hovered()))
                            && let (Some(pos), Some((sw, sh))) = (response.interact_pointer_pos().or(response.hover_pos()), scan_dims)
                            && img_rect.contains(pos)
                        {
                            let sx = ((pos.x - img_rect.left()) / img_rect.width()) * sw as f32;
                            let sy = ((pos.y - img_rect.top()) / img_rect.height()) * sh as f32;
                            let from = self.last_brush_pos.unwrap_or((sx, sy));
                            let edit_val = if self.mask_tool == MaskTool::Add { 1 } else { -1 };
                            self.paint_stroke(from, (sx, sy), edit_val);
                            self.last_brush_pos = Some((sx, sy));
                        } else if !primary_down {
                            self.last_brush_pos = None;
                            if self.stroke_dirty {
                                self.stroke_dirty = false;
                                self.reheal_edited_mask();
                            }
                        }
                    } else if self.view_mode == ViewMode::Split && response.dragged() {
                        if let Some(pos) = response.interact_pointer_pos() {
                            let frac = ((pos.x - img_rect.left()) / img_rect.width()).clamp(0.05, 0.95);
                            if (frac - self.split_pos).abs() > 0.002 {
                                self.split_pos = frac;
                                self.preview_dirty = true;
                            }
                        }
                    } else if response.dragged() && (self.zoom != ZoomMode::Fit || middle_drag || space_held) {
                        self.pan += response.drag_delta();
                    }

                    let painter = ui.painter_at(avail);
                    painter.image(
                        tex_id,
                        img_rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                    if self.view_mode == ViewMode::Split {
                        let sx = img_rect.left() + img_rect.width() * self.split_pos;
                        painter.line_segment(
                            [Pos2::new(sx, img_rect.top()), Pos2::new(sx, img_rect.bottom())],
                            Stroke::new(2.0_f32, ACCENT),
                        );
                    }
                    if picking_base
                        && let Some(pos) = response.hover_pos()
                        && img_rect.contains(pos)
                    {
                        let r = 8.0_f32;
                        painter.rect_stroke(
                            Rect::from_center_size(pos, vec2(r * 2.0, r * 2.0)),
                            2.0,
                            Stroke::new(1.5_f32, ACCENT),
                            egui::StrokeKind::Outside,
                        );
                        painter.line_segment([Pos2::new(pos.x - 14.0, pos.y), Pos2::new(pos.x - r, pos.y)], Stroke::new(1.5_f32, ACCENT));
                        painter.line_segment([Pos2::new(pos.x + r, pos.y), Pos2::new(pos.x + 14.0, pos.y)], Stroke::new(1.5_f32, ACCENT));
                        painter.line_segment([Pos2::new(pos.x, pos.y - 14.0), Pos2::new(pos.x, pos.y - r)], Stroke::new(1.5_f32, ACCENT));
                        painter.line_segment([Pos2::new(pos.x, pos.y + r), Pos2::new(pos.x, pos.y + 14.0)], Stroke::new(1.5_f32, ACCENT));
                    } else if painting_tool
                        && let (Some(pos), Some(scan)) = (response.hover_pos(), &self.scan)
                        && img_rect.contains(pos)
                    {
                        let screen_r = (self.brush_radius / scan.w as f32) * img_rect.width();
                        let col = if self.mask_tool == MaskTool::Add {
                            Color32::from_rgb(90, 240, 120)
                        } else {
                            Color32::from_rgb(80, 210, 255)
                        };
                        painter.circle_stroke(pos, screen_r.max(2.0), Stroke::new(1.5_f32, col));
                    }
                } else {
                    let painter = ui.painter();
                    let size = (avail.width() / 1.5).min(avail.height()) * 0.80;
                    let outline =
                        Rect::from_center_size(avail.center(), vec2(size * 1.5, size));
                    painter.rect_stroke(
                        outline,
                        6.0,
                        Stroke::new(1.0_f32, Color32::from_gray(66)),
                        egui::StrokeKind::Inside,
                    );
                    painter.text(
                        avail.center(),
                        egui::Align2::CENTER_CENTER,
                        "Drop a negative scan (TIFF / DNG / Canon CR2 / Camera RAW) here\nor click \"Open scan…\" in the sidebar",
                        egui::FontId::proportional(15.0),
                        MUTED,
                    );
                }
            });

        if self.work.is_some() {
            ctx.request_repaint_after(Duration::from_millis(80));
        }
    }
}

fn preview_size(w: usize, h: usize) -> (usize, usize) {
    let long = w.max(h);
    if long <= PREVIEW_MAX_EDGE {
        return (w, h);
    }
    let scale = PREVIEW_MAX_EDGE as f32 / long as f32;
    (
        ((w as f32) * scale).round().max(1.0) as usize,
        ((h as f32) * scale).round().max(1.0) as usize,
    )
}

fn downsample_rgb(src: &[[f32; 3]], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<[f32; 3]> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let mut out = vec![[0.0f32; 3]; dw * dh];
    for dy in 0..dh {
        let sy0 = dy * sh / dh;
        let sy1 = ((dy + 1) * sh / dh).max(sy0 + 1).min(sh);
        for dx in 0..dw {
            let sx0 = dx * sw / dw;
            let sx1 = ((dx + 1) * sw / dw).max(sx0 + 1).min(sw);
            let mut acc = [0.0f32; 3];
            let mut cnt = 0.0f32;
            for sy in sy0..sy1 {
                let row = sy * sw;
                for sx in sx0..sx1 {
                    let p = src[row + sx];
                    acc[0] += p[0];
                    acc[1] += p[1];
                    acc[2] += p[2];
                    cnt += 1.0;
                }
            }
            let inv = 1.0 / cnt.max(1.0);
            out[dy * dw + dx] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
        }
    }
    out
}

fn combine_mask(base: &[bool], user_edit: &[i8]) -> Vec<bool> {
    base.iter()
        .zip(user_edit.iter())
        .map(|(&b, &e)| feedback::corrected(b, e))
        .collect()
}

/// Downsamples the mask + user edits into a 4-state overlay code per preview pixel:
/// `0` = clean, `1` = AI dust (red), `2` = user-added FN (green), `3` = user-erased FP (cyan).
fn downsample_overlay(
    base: &[bool],
    user_edit: &[i8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh];
    for dy in 0..dh {
        let sy0 = dy * sh / dh;
        let sy1 = ((dy + 1) * sh / dh).max(sy0 + 1).min(sh);
        for dx in 0..dw {
            let sx0 = dx * sw / dw;
            let sx1 = ((dx + 1) * sw / dw).max(sx0 + 1).min(sw);
            let mut code = 0u8;
            for sy in sy0..sy1 {
                let row = sy * sw;
                for sx in sx0..sx1 {
                    let i = row + sx;
                    let e = user_edit[i];
                    if e > 0 {
                        code = 2;
                        break;
                    } else if e < 0 && base[i] {
                        if code == 0 {
                            code = 3;
                        }
                    } else if e == 0 && base[i] && code != 2 {
                        code = 1;
                    }
                }
                if code == 2 {
                    break;
                }
            }
            out[dy * dw + dx] = code;
        }
    }
    out
}

#[inline]
fn push_rgba(dst: &mut Vec<u8>, p: [f32; 3]) {
    dst.push((p[0].clamp(0.0, 1.0) * 255.0).round() as u8);
    dst.push((p[1].clamp(0.0, 1.0) * 255.0).round() as u8);
    dst.push((p[2].clamp(0.0, 1.0) * 255.0).round() as u8);
    dst.push(255);
}

fn main() -> eframe::Result {
    let initial = std::env::args_os().nth(1).map(PathBuf::from);
    let viewport = egui::ViewportBuilder::default()
        .with_inner_size([1120.0, 720.0])
        .with_min_inner_size([820.0, 580.0])
        .with_drag_and_drop(true);
    eframe::run_native(
        "film-dedust",
        eframe::NativeOptions {
            viewport,
            ..Default::default()
        },
        Box::new(move |cc| {
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            Ok(Box::new(App::new(initial)))
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::Key;

    #[test]
    fn preview_keys_refresh_the_view_without_changing_zoom() {
        let mut app = App::new(None);
        app.zoom = ZoomMode::TwoX;
        for (key, view) in [
            (Key::Num2, ViewMode::Before),
            (Key::Num3, ViewMode::Overlay),
            (Key::Num1, ViewMode::After),
        ] {
            app.preview_dirty = false;
            app.handle_shortcut(key);
            assert_eq!(app.view_mode, view);
            assert!(app.preview_dirty);
            assert_eq!(app.zoom, ZoomMode::TwoX);
        }
    }

    #[test]
    fn zoom_keys_preserve_view_and_tool_and_fit_recenters() {
        let mut app = App::new(None);
        app.view_mode = ViewMode::Before;
        app.mask_tool = MaskTool::Add;
        let offset = vec2(20.0, -30.0);
        app.pan = offset;
        for (key, zoom) in [(Key::W, ZoomMode::OneToOne), (Key::E, ZoomMode::TwoX)] {
            app.handle_shortcut(key);
            assert_eq!(app.zoom, zoom);
            assert_eq!(app.pan, offset);
        }
        app.handle_shortcut(Key::Q);
        assert_eq!(app.zoom, ZoomMode::Fit);
        assert_eq!(app.pan, Vec2::ZERO);
        assert_eq!(app.mask_tool, MaskTool::Add);
        assert_eq!(app.view_mode, ViewMode::Before);
        assert!(!app.preview_dirty);
    }
}

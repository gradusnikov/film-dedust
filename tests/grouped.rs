//! Optional end-to-end parity test against an exported model and reference masks.
use film_dedust::refiner::{Mode, Refiner};
use std::path::PathBuf;
#[test]
#[ignore = "set GROUPED_FIXTURES to the exported pack and reference fixture directory"]
fn grouped_masks() -> anyhow::Result<()> {
    let dir = PathBuf::from(std::env::var("GROUPED_FIXTURES")?);
    let rt = film_dust::runtime::process_candidates(Some(&dir.join("libonnxruntime.so")));
    let mut model = Refiner::load(&dir.join("models/grouped-v1"), &rt, None)?;
    let mut lost = 0;
    for line in std::fs::read_to_string(dir.join("fixtures.tsv"))?.lines() {
        let cols: Vec<_> = line.split('\t').collect();
        let image = image::open(cols[1])?;
        let data = match image {
            image::DynamicImage::ImageLuma16(a) => a.into_raw(),
            image::DynamicImage::ImageRgb16(a) => a.into_raw(),
            _ => panic!("expected a linear TIFF"),
        };
        let raw = image::open(cols[2])?.into_luma8();
        let (w, h) = raw.dimensions();
        for (i, mode) in [Mode::Balanced, Mode::Conservative].into_iter().enumerate() {
            let mut mask: Vec<bool> = raw.as_raw().iter().map(|&x| x != 0).collect();
            let start = std::time::Instant::now();
            let count = model.apply(mode, &data, (w as usize, h as usize), &mut mask, None)?;
            let expected = image::open(cols[3 + i])?.into_luma8();
            assert_eq!(expected.dimensions(), (w, h));
            let diff = mask
                .iter()
                .zip(expected.as_raw())
                .filter(|(a, b)| **a != (**b != 0))
                .count();
            eprintln!(
                "{} {mode:?} {count} protected, {diff} differing pixels, {:?}",
                cols[0],
                start.elapsed()
            );
            if diff > 0 {
                film_dedust::write_mask_png(
                    &dir.join(format!("{}-{i}.png", cols[0])),
                    &mask,
                    w as usize,
                    h as usize,
                )?;
            }
            lost += diff;
        }
    }
    assert_eq!(lost, 0);
    Ok(())
}

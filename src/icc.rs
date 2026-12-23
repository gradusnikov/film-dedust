//! ICC profiles that say a healed negative's samples are linear light.
//!
//! A healed negative TIFF holds the scan's linear transmission, as decoded: a camera
//! RAW's linear sRGB (rawler's camera matrix and white balance, no sRGB curve), or a
//! scanner's linear samples, which converters take as linear sRGB too. Without a
//! profile a converter reads 16-bit TIFF samples as sRGB-encoded, which darkens the
//! shadows by its curve before it inverts them: RAWmakase converted such a file with
//! casts of up to 90% on a ColorChecker's greys. The profile says what they are.
//!
//! Minimal ICC v2 display profiles: the description, the D50 white, and for colour the
//! sRGB primaries adapted to D50 (Bradford) with a gamma 1.0 curve for each channel;
//! for black & white a gamma 1.0 grey curve.

/// D50, the profile connection space's white, as ICC writes it.
const D50: [f64; 3] = [0.9642, 1.0, 0.8249];

/// The sRGB primaries' colorants adapted to D50 (Bradford), as the sRGB profiles of
/// the ICC and most systems give them: red, green, blue.
const SRGB_D50: [[f64; 3]; 3] = [
    [0.4361, 0.2225, 0.0139],
    [0.3851, 0.7169, 0.0971],
    [0.1431, 0.0606, 0.7141],
];

/// The profile of a linear RGB healed negative: sRGB primaries, gamma 1.0.
pub fn linear_srgb() -> Vec<u8> {
    let curve = linear_curve();
    profile(
        b"RGB ",
        &[
            (*b"desc", description("Linear sRGB (film-dedust)")),
            (*b"cprt", text("No copyright, use freely")),
            (*b"wtpt", xyz(D50)),
            (*b"rXYZ", xyz(SRGB_D50[0])),
            (*b"gXYZ", xyz(SRGB_D50[1])),
            (*b"bXYZ", xyz(SRGB_D50[2])),
            (*b"rTRC", curve.clone()),
            (*b"gTRC", curve.clone()),
            (*b"bTRC", curve),
        ],
    )
}

/// The profile of a linear black & white healed negative: grey, gamma 1.0.
pub fn linear_gray() -> Vec<u8> {
    profile(
        b"GRAY",
        &[
            (*b"desc", description("Linear Gray (film-dedust)")),
            (*b"cprt", text("No copyright, use freely")),
            (*b"wtpt", xyz(D50)),
            (*b"kTRC", linear_curve()),
        ],
    )
}

/// A display ("mntr") profile of `space` with `tags`, each tag's data in the order
/// given and padded to four bytes.
fn profile(space: &[u8; 4], tags: &[([u8; 4], Vec<u8>)]) -> Vec<u8> {
    let table = 4 + 12 * tags.len();
    let mut data = Vec::new();
    let mut entries = Vec::with_capacity(tags.len());
    for (signature, bytes) in tags {
        let offset = 128 + table + data.len();
        entries.push((*signature, offset as u32, bytes.len() as u32));
        data.extend_from_slice(bytes);
        while data.len() % 4 != 0 {
            data.push(0);
        }
    }
    let size = 128 + table + data.len();
    let mut out = Vec::with_capacity(size);
    out.extend_from_slice(&(size as u32).to_be_bytes());
    out.extend_from_slice(&[0; 4]); // preferred CMM: none
    out.extend_from_slice(&[0x02, 0x10, 0, 0]); // version 2.1
    out.extend_from_slice(b"mntr");
    out.extend_from_slice(space);
    out.extend_from_slice(b"XYZ ");
    out.extend_from_slice(&[0; 12]); // creation date: none
    out.extend_from_slice(b"acsp");
    out.extend_from_slice(&[0; 4]); // platform
    out.extend_from_slice(&[0; 4]); // flags
    out.extend_from_slice(&[0; 4]); // device manufacturer
    out.extend_from_slice(&[0; 4]); // device model
    out.extend_from_slice(&[0; 8]); // device attributes
    out.extend_from_slice(&[0; 4]); // rendering intent: perceptual
    for v in D50 {
        out.extend_from_slice(&s15_fixed16(v));
    }
    out.extend_from_slice(&[0; 4]); // creator
    out.extend_from_slice(&[0; 16]); // profile ID: not computed
    out.extend_from_slice(&[0; 28]); // reserved
    debug_assert_eq!(out.len(), 128);
    out.extend_from_slice(&(tags.len() as u32).to_be_bytes());
    for (signature, offset, len) in entries {
        out.extend_from_slice(&signature);
        out.extend_from_slice(&offset.to_be_bytes());
        out.extend_from_slice(&len.to_be_bytes());
    }
    out.extend_from_slice(&data);
    out
}

fn s15_fixed16(v: f64) -> [u8; 4] {
    ((v * 65536.0).round() as i32).to_be_bytes()
}

fn xyz(v: [f64; 3]) -> Vec<u8> {
    let mut out = b"XYZ \0\0\0\0".to_vec();
    for c in v {
        out.extend_from_slice(&s15_fixed16(c));
    }
    out
}

/// A one-entry curve: gamma 1.0 (u8Fixed8 256), linear.
fn linear_curve() -> Vec<u8> {
    let mut out = b"curv\0\0\0\0".to_vec();
    out.extend_from_slice(&1u32.to_be_bytes());
    out.extend_from_slice(&256u16.to_be_bytes());
    out
}

fn text(s: &str) -> Vec<u8> {
    let mut out = b"text\0\0\0\0".to_vec();
    out.extend_from_slice(s.as_bytes());
    out.push(0);
    out
}

/// ICC v2's textDescriptionType: the ASCII description, no Unicode or ScriptCode one.
fn description(s: &str) -> Vec<u8> {
    let mut out = b"desc\0\0\0\0".to_vec();
    out.extend_from_slice(&(s.len() as u32 + 1).to_be_bytes());
    out.extend_from_slice(s.as_bytes());
    out.push(0);
    out.extend_from_slice(&[0; 4]); // Unicode language code
    out.extend_from_slice(&[0; 4]); // Unicode count
    out.extend_from_slice(&[0; 2]); // ScriptCode code
    out.push(0); // ScriptCode count
    out.extend_from_slice(&[0; 67]); // ScriptCode description
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tags of `p`, by signature, with their data, checked against its header.
    fn tags(p: &[u8]) -> Vec<([u8; 4], &[u8])> {
        let be = |at: usize| u32::from_be_bytes(p[at..at + 4].try_into().unwrap()) as usize;
        assert_eq!(be(0), p.len(), "declared size");
        assert_eq!(&p[36..40], b"acsp");
        assert_eq!(&p[20..24], b"XYZ ");
        (0..be(128))
            .map(|i| {
                let at = 132 + 12 * i;
                let (offset, len) = (be(at + 4), be(at + 8));
                assert_eq!(offset % 4, 0, "tag data is four-byte aligned");
                assert!(offset + len <= p.len());
                (p[at..at + 4].try_into().unwrap(), &p[offset..offset + len])
            })
            .collect()
    }

    /// The colour profile has the RGB tags a matrix/TRC profile needs, sRGB's colorants
    /// summing to the D50 white, and linear curves.
    #[test]
    fn the_linear_srgb_profile_is_a_matrix_profile_with_linear_curves() {
        let p = linear_srgb();
        assert_eq!(&p[16..20], b"RGB ");
        let t = tags(&p);
        let names: Vec<&[u8; 4]> = t.iter().map(|(s, _)| s).collect();
        for need in [
            b"desc", b"wtpt", b"rXYZ", b"gXYZ", b"bXYZ", b"rTRC", b"gTRC", b"bTRC",
        ] {
            assert!(names.contains(&need), "{}", String::from_utf8_lossy(need));
        }
        let fixed = |b: &[u8]| i32::from_be_bytes(b.try_into().unwrap()) as f64 / 65536.0;
        let colorant = |sig: &[u8; 4]| {
            let d = t.iter().find(|(s, _)| s == sig).unwrap().1;
            [fixed(&d[8..12]), fixed(&d[12..16]), fixed(&d[16..20])]
        };
        let (r, g, b) = (colorant(b"rXYZ"), colorant(b"gXYZ"), colorant(b"bXYZ"));
        for c in 0..3 {
            assert!((r[c] + g[c] + b[c] - D50[c]).abs() < 2e-3, "channel {c}");
        }
        for sig in [b"rTRC", b"gTRC", b"bTRC"] {
            let d = t.iter().find(|(s, _)| s == sig).unwrap().1;
            assert_eq!(d, [&b"curv\0\0\0\0"[..], &[0, 0, 0, 1, 1, 0]].concat());
        }
    }

    /// The grey profile has a linear grey curve.
    #[test]
    fn the_linear_gray_profile_has_a_linear_grey_curve() {
        let p = linear_gray();
        assert_eq!(&p[16..20], b"GRAY");
        let t = tags(&p);
        let k = t.iter().find(|(s, _)| s == b"kTRC").unwrap().1;
        assert_eq!(&k[8..14], &[0, 0, 0, 1, 1, 0]);
    }
}

#!/bin/bash
# Run from the project root on Apple Silicon. See README.md for inputs.
set -euo pipefail

model=${1:?Supply the r35-balanced-v8 model directory}
ort=${2:?Supply the extracted ONNX Runtime 1.23.2 macOS arm64 directory}
[[ $(uname -s) == Darwin && $(uname -m) == arm64 ]]
[[ $(cat "$ort/VERSION_NUMBER") == 1.23.2 ]]
version=$(awk -F '"' '/^version = / {print $2; exit}' Cargo.toml)
name="film-dedust-v$version-macos-arm64"
target=${CARGO_TARGET_DIR:-target}
cargo build --locked --release --bins
work=$(mktemp -d "$target/package-macos.XXXXXX")
trap 'rm -rf "$work"' EXIT
root="$work/$name"
app="$root/film-dedust.app"
bin="$app/Contents/MacOS"
resources="$app/Contents/Resources"
frameworks="$app/Contents/Frameworks"
pack="$resources/models/r35-balanced-v8"
mkdir -p "$bin" "$frameworks" "$pack" "$resources/notices"
cp "$target/release/"{film-dedust,film-dedust-gui} "$bin/"
cp -L "$ort/lib/libonnxruntime.dylib" "$frameworks/"
cp -X "$model/"{dust-model.json,model.onnx,SHA256SUMS} "$pack/"
(cd "$pack" && shasum -a 256 -c SHA256SUMS && shasum -a 256 -c <<'CHECKSUMS'
0af578d4500e38d3dd05c85298a27875ebeb0cd2d5bead349a00d4c85049a190  dust-model.json
cc800dc64b43312a8f31e89368c708805136e2b28443da5add10ab5d4a4581d2  model.onnx
CHECKSUMS
)
# Pin the shared refiner so subsequent builds use the same weights.
grouped=${3:-}
if [[ -z "$grouped" ]]; then
    grouped="$work/grouped-v1.zip"
    curl -fsSL --retry 3 https://github.com/gradusnikov/film-dedust/releases/download/v0.3.4/grouped-v1.zip -o "$grouped"
fi
echo "6c69be01d932d54099a6a2336e6d6bd281778c5ed7cf09c2bbe49b5a37dddc9b  $grouped" | shasum -a 256 -c -
unzip -q "$grouped" -d "$resources/models"
(cd "$resources/models/grouped-v1" && shasum -a 256 -c SHA256SUMS)
# Both binaries look up models relative to current_exe(). On macOS that
# preserves a CLI symlink's location, so launch the in-bundle path directly.
ln -s ../Resources/models "$bin/models"
cat > "$root/film-dedust" <<'LAUNCHER'
#!/bin/sh
exec "$(dirname "$0")/film-dedust.app/Contents/MacOS/film-dedust" "$@"
LAUNCHER
chmod +x "$root/film-dedust"
cp README.md LICENSE "$root/"
cp "$0" "$root/package-macos.sh"
cp LICENSE "$resources/"
cp "$ort/LICENSE" "$resources/notices/onnxruntime-LICENSE"
cp "$ort/ThirdPartyNotices.txt" "$resources/notices/onnxruntime-ThirdPartyNotices.txt"
cargo metadata --locked --format-version=1 --filter-platform aarch64-apple-darwin > "$work/metadata.json"
python3 - "$work/metadata.json" "$root" "$resources/notices" <<'PY'
import json, pathlib, shutil, sys
metadata, root, notices = map(pathlib.Path, sys.argv[1:])
packages = {p["name"]: pathlib.Path(p["manifest_path"]).parent
            for p in json.loads(metadata.read_text())["packages"]}
for name in ("film-dust", "rawler"):
    shutil.copyfile(packages[name] / "LICENSE", notices / (name + "-LICENSE"))
shutil.copyfile(packages["film-dust"] / "THIRD_PARTY_LICENSES.md", notices / "THIRD_PARTY_LICENSES.md")
rawler = packages["rawler"]
shutil.make_archive(str(root / rawler.name), "gztar", rawler.parent, rawler.name)
PY

# The 1.23.2 arm64 dylib targets 13.4, newer than the two Rust executables.
plist="$app/Contents/Info.plist"
plutil -create xml1 "$plist"
plutil -insert CFBundleIdentifier -string com.gradusnikov.film-dedust "$plist"
plutil -insert CFBundleName -string film-dedust "$plist"
plutil -insert CFBundleExecutable -string film-dedust-gui "$plist"
plutil -insert CFBundlePackageType -string APPL "$plist"
plutil -insert CFBundleShortVersionString -string "$version" "$plist"
plutil -insert CFBundleVersion -string "$version" "$plist"
plutil -insert LSMinimumSystemVersion -string 13.4 "$plist"
plutil -insert NSHighResolutionCapable -bool YES "$plist"
plutil -lint "$plist"

sign=(--force --sign "${SIGN_IDENTITY:--}")
if [[ -n ${SIGN_IDENTITY:-} ]]; then
    sign+=(--timestamp --options runtime)
else
    echo "This build has an ad hoc signature and has not been notarized by Apple." | tee "$root/SIGNING.txt"
    [[ -z ${NOTARY_PROFILE:-} ]] || { echo "Notarization requires SIGN_IDENTITY" >&2; exit 1; }
fi
codesign "${sign[@]}" "$frameworks/libonnxruntime.dylib"
codesign "${sign[@]}" "$bin/film-dedust"
codesign "${sign[@]}" "$app"
codesign --verify --deep --strict "$app"
if [[ -n ${NOTARY_PROFILE:-} ]]; then
    ditto -c -k --keepParent "$app" "$work/submit.zip"
    xcrun notarytool submit "$work/submit.zip" --keychain-profile "$NOTARY_PROFILE" --wait
    xcrun stapler staple "$app"
    xcrun stapler validate "$app"
    spctl --assess --type execute "$app"
fi
ditto -c -k --keepParent "$root" "$work/$name.zip"
ditto -x -k "$work/$name.zip" "$work/test"
codesign --verify --deep --strict "$work/test/$name/film-dedust.app"
if [[ -n ${NOTARY_PROFILE:-} ]]; then
    xcrun stapler validate "$work/test/$name/film-dedust.app"
fi
cli="$work/test/$name/film-dedust"
"$cli" --version
# Generate a small uncompressed 16-bit TIFF so this exercises runtime and
# model discovery through the launcher without needing a user's film scan.
python3 - "$work/test scan.tif" <<'PY'
import struct, sys
side = 512
size = side * side * 2
fields = [(256, side), (257, side), (258, 16), (259, 1), (262, 1),
          (273, 8 + 2 + 9 * 12 + 4), (277, 1), (278, side), (279, size)]
with open(sys.argv[1], "wb") as out:
    out.write(struct.pack("<2sHIH", b"II", 42, 8, len(fields)))
    for tag, value in fields:
        out.write(struct.pack("<HHII", tag, 4 if tag in (273, 279) else 3, 1, value))
    out.write(struct.pack("<I", 0))
    for y in range(side):
        out.write(struct.pack("<512H", *[3000 if (x-256)**2 + (y-256)**2 < 25
                                         else 16000 + 60*x for x in range(side)]))
PY
env -u FILM_DUST_ORT_LIB -u RAWMAKASE_ORT_LIB "$cli" --assume-linear-negative --refiner balanced \
    --out "$work/test.jpg" --mask-out "$work/mask.png" "$work/test scan.tif"
test -s "$work/test.jpg"
test -s "$work/mask.png"
mv "$work/$name.zip" "$target/$name.zip"
(cd "$target" && shasum -a 256 "$name.zip")

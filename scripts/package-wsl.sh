#!/bin/bash
# Builds and packages the Linux x86_64 and Windows x86_64 release archives from WSL:
# Linux with this machine's cargo, Windows with Windows' own cargo.exe. Run from the
# project root. See RELEASING.md for the inputs.
#
#   scripts/package-wsl.sh MODEL_DIR ORT_LINUX_DIR ORT_WINDOWS_DIR OUT_DIR [GROUPED_ZIP]
#
# MODEL_DIR        the r35-balanced-v8 pack (dust-model.json, model.onnx, SHA256SUMS)
# ORT_LINUX_DIR    extracted onnxruntime-linux-x64-1.23.2
# ORT_WINDOWS_DIR  extracted onnxruntime-win-x64-1.23.2
# OUT_DIR          where the archives go; on a Windows drive (/mnt/e/...) so that
#                  cargo.exe builds the Windows binaries there, not over \\wsl$
# GROUPED_ZIP      grouped-v1.zip; downloaded from the v0.3.4 release when omitted
set -euo pipefail

model=${1:?Supply the r35-balanced-v8 model directory}
ort_linux=${2:?Supply the extracted ONNX Runtime 1.23.2 linux-x64 directory}
ort_win=${3:?Supply the extracted ONNX Runtime 1.23.2 win-x64 directory}
out=${4:?Supply the output directory, on a Windows drive}
grouped=${5:-}
grep -qi microsoft /proc/version
# The Windows archive's files end their lines with CRLF.
[[ $(tr -d '\r' < "$ort_linux/VERSION_NUMBER") == 1.23.2 && $(tr -d '\r' < "$ort_win/VERSION_NUMBER") == 1.23.2 ]]
command -v powershell.exe >/dev/null
mkdir -p "$out"
out=$(cd "$out" && pwd)
win_out=$(wslpath -w "$out")

version=$(awk -F '"' '/^version = / {print $2; exit}' Cargo.toml)
target=${CARGO_TARGET_DIR:-target}
work=$(mktemp -d "$out/package-wsl.XXXXXX")
trap 'rm -rf "$work"' EXIT

# The release is built from what is committed, so both platforms build the same tree.
[[ -z $(git status --porcelain --untracked-files=no) ]] || { echo "Commit or stash changes first" >&2; exit 1; }
mkdir "$work/src" && git archive HEAD | tar -x -C "$work/src"

cargo build --locked --release --bins
win_target=${WIN_CARGO_TARGET_DIR:-$win_out\\target-windows}
powershell.exe -NoProfile -Command "
  \$env:CARGO_TARGET_DIR = '$win_target'
  Set-Location '$(wslpath -w "$work/src")'
  & \"\$env:USERPROFILE\\.cargo\\bin\\cargo.exe\" build --locked --release --bins 2>&1 | Select-Object -Last 3
  exit \$LASTEXITCODE"
win_release=$(wslpath "$win_target")/release

# What both archives share: the docs, the licences and notices, rawler's source
# (its licence asks for it), the detector and highlight protection.
common="$work/common"
mkdir -p "$common/notices" "$common/models/r35-balanced-v8"
cp README.md LICENSE "$common/"
cp "$ort_linux/LICENSE" "$common/notices/onnxruntime-LICENSE"
cp "$ort_linux/ThirdPartyNotices.txt" "$common/notices/onnxruntime-ThirdPartyNotices.txt"
pack="$common/models/r35-balanced-v8"
cp "$model/"{dust-model.json,model.onnx,SHA256SUMS} "$pack/"
(cd "$pack" && sha256sum -c --quiet SHA256SUMS && sha256sum -c --quiet <<'CHECKSUMS'
0af578d4500e38d3dd05c85298a27875ebeb0cd2d5bead349a00d4c85049a190  dust-model.json
cc800dc64b43312a8f31e89368c708805136e2b28443da5add10ab5d4a4581d2  model.onnx
CHECKSUMS
)
if [[ -z "$grouped" ]]; then
    grouped="$work/grouped-v1.zip"
    curl -fsSL --retry 3 https://github.com/gradusnikov/film-dedust/releases/download/v0.3.4/grouped-v1.zip -o "$grouped"
fi
echo "6c69be01d932d54099a6a2336e6d6bd281778c5ed7cf09c2bbe49b5a37dddc9b  $grouped" | sha256sum -c --quiet -
unzip -q "$grouped" -d "$common/models"
(cd "$common/models/grouped-v1" && sha256sum -c --quiet SHA256SUMS)
cargo metadata --locked --format-version=1 --filter-platform x86_64-unknown-linux-gnu > "$work/metadata.json"
python3 - "$work/metadata.json" "$common" <<'PY'
import json, pathlib, shutil, sys
metadata, root = map(pathlib.Path, sys.argv[1:])
packages = {p["name"]: pathlib.Path(p["manifest_path"]).parent
            for p in json.loads(metadata.read_text())["packages"]}
for name in ("film-dust", "rawler"):
    shutil.copyfile(packages[name] / "LICENSE", root / "notices" / (name + "-LICENSE"))
shutil.copyfile(packages["film-dust"] / "THIRD_PARTY_LICENSES.md", root / "notices" / "THIRD_PARTY_LICENSES.md")
rawler = packages["rawler"]
shutil.make_archive(str(root / rawler.name), "gztar", rawler.parent, rawler.name)
PY

linux="film-dedust-v$version-linux-x86_64"
windows="film-dedust-v$version-windows-x86_64"
cp -r "$common" "$work/$linux"
cp "$target/release/"{film-dedust,film-dedust-gui} "$work/$linux/"
cp -L "$ort_linux/lib/libonnxruntime.so.1.23.2" "$work/$linux/libonnxruntime.so"
cp -r "$common" "$work/$windows"
cp "$win_release/"{film-dedust.exe,film-dedust-gui.exe} "$work/$windows/"
cp "$ort_win/lib/onnxruntime.dll" "$work/$windows/"
(cd "$work" && tar czf "$linux.tar.gz" "$linux")
(cd "$work" && python3 -c "import shutil,sys; shutil.make_archive(sys.argv[1], 'zip', '.', sys.argv[1])" "$windows")

# Each archive, unpacked, finds its runtime and models and removes a speck from a
# small synthetic 16-bit scan, highlight protection included.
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
mkdir -p "$work/test"
tar xzf "$work/$linux.tar.gz" -C "$work/test"
python3 -c "import shutil,sys; shutil.unpack_archive(sys.argv[1], sys.argv[2])" "$work/$windows.zip" "$work/test"
"$work/test/$linux/film-dedust" --version
env -u FILM_DUST_ORT_LIB -u RAWMAKASE_ORT_LIB "$work/test/$linux/film-dedust" --assume-linear-negative \
    --refiner balanced --out "$work/linux.jpg" --mask-out "$work/linux-mask.png" "$work/test scan.tif"
"$work/test/$windows/film-dedust.exe" --version
"$work/test/$windows/film-dedust.exe" --assume-linear-negative --refiner balanced \
    --out "$(wslpath -w "$work/windows.jpg")" --mask-out "$(wslpath -w "$work/windows-mask.png")" \
    "$(wslpath -w "$work/test scan.tif")"
for f in linux.jpg linux-mask.png windows.jpg windows-mask.png; do test -s "$work/$f"; done

mv "$work/$linux.tar.gz" "$work/$windows.zip" "$out/"
(cd "$out" && sha256sum "$linux.tar.gz" "$windows.zip")

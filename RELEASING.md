# Releasing film-dedust

A release is a `vX.Y.Z` tag on `main` and a GitHub release with five assets:

| Asset | Built on | By |
| --- | --- | --- |
| `film-dedust-vX.Y.Z-linux-x86_64.tar.gz` | Windows with WSL | `scripts/package-wsl.sh` |
| `film-dedust-vX.Y.Z-windows-x86_64.zip` | Windows with WSL | `scripts/package-wsl.sh` |
| `film-dedust-vX.Y.Z-macos-arm64.zip` | a Mac with Apple Silicon | `scripts/package-macos.sh` |
| `grouped-v1.zip` | unchanged since v0.3.4 | copied from that release |
| `SHA256SUMS.txt` | | `sha256sum` of the other four |

Each platform archive holds the GUI, the CLI, ONNX Runtime 1.23.2, the
`r35-balanced-v8` detector, the `grouped-v1` highlight protection, the README, the
licence and the third-party notices (and rawler's source, which its licence asks for).
The scripts check every model file against a pinned checksum, then unpack the archive
they made and run its CLI on a small synthetic scan, so an archive that can't find
its runtime or models is never uploaded.

## Inputs

Get these once and keep them outside the repository:

- **The detector:** `r35-balanced-v8` from the
  [film-dust v0.8.0 release](https://github.com/gradusnikov/film-dust/releases/tag/v0.8.0),
  the folder with `dust-model.json`, `model.onnx` and `SHA256SUMS`.
- **ONNX Runtime 1.23.2** from
  [its release](https://github.com/microsoft/onnxruntime/releases/tag/v1.23.2), extracted:
  `onnxruntime-linux-x64-1.23.2.tgz` and `onnxruntime-win-x64-1.23.2.zip` for WSL,
  `onnxruntime-osx-arm64-1.23.2.tgz` for the Mac.
- **Highlight protection:** `grouped-v1.zip`, downloaded by the scripts from the v0.3.4
  release when not given, and checked against its pinned checksum.

## 1. Prepare `main`

1. Merge the release's changes into `main`.
2. Set the version in `Cargo.toml` and run `cargo build` so `Cargo.lock` follows.
3. Run `cargo test` and `cargo clippy --all-targets`.
4. Commit: `Release vX.Y.Z: <what changed>`.
5. Tag and push: `git tag vX.Y.Z && git push origin main vX.Y.Z`.

Both scripts build what is committed, so tag first and build from the tag.

## 2. Linux and Windows (WSL)

Needs Rust in WSL and in Windows (`%USERPROFILE%\.cargo\bin\cargo.exe`, with the
MSVC build tools), `zip`/`unzip`, `curl` and Python 3.

```sh
scripts/package-wsl.sh \
  /path/to/r35-balanced-v8 \
  /mnt/e/tmp/ort/onnxruntime-linux-x64-1.23.2 \
  /mnt/e/tmp/ort/onnxruntime-win-x64-1.23.2 \
  /mnt/e/tmp/release-vX.Y.Z
```

The output directory should be on a Windows drive: the script exports the commit
there and Windows' `cargo.exe` builds it in place (building over `\\wsl$` is slow).
Set `WIN_CARGO_TARGET_DIR` to a Windows path (`E:\film-dedust-build\target`) to reuse
an earlier Windows build. The script prints the two archives' SHA-256 sums.

## 3. macOS (Apple Silicon)

On a Mac with Apple Silicon and Rust, from a checkout of the tag:

```sh
git fetch --tags && git checkout vX.Y.Z
scripts/package-macos.sh /path/to/r35-balanced-v8 /path/to/onnxruntime-osx-arm64-1.23.2
```

It builds both binaries, assembles `film-dedust.app` (runtime in `Frameworks`, models
in `Resources`, a launcher for the CLI beside it), signs, zips, unpacks and tests the
result, and leaves `target/film-dedust-vX.Y.Z-macos-arm64.zip` with its SHA-256.

- **Ad hoc signature (the default):** the archive says so in `SIGNING.txt`, and the
  release notes must say Gatekeeper may block it.
- **Developer ID:** set `SIGN_IDENTITY` to the certificate's name, and `NOTARY_PROFILE`
  to a `notarytool` keychain profile to notarize and staple it as well.

If no Mac is at hand, publish the release without the macOS archive, say so in the
notes, and add the archive later with `gh release upload` (then regenerate
`SHA256SUMS.txt` and upload it with `--clobber`).

## 4. Publish

```sh
cd /mnt/e/tmp/release-vX.Y.Z
gh release download v0.3.4 -R gradusnikov/film-dedust -p grouped-v1.zip
sha256sum film-dedust-vX.Y.Z-*.{tar.gz,zip} grouped-v1.zip > SHA256SUMS.txt
gh release create vX.Y.Z -R gradusnikov/film-dedust \
  --title "film-dedust vX.Y.Z · <headline>" --notes-file notes.md \
  film-dedust-vX.Y.Z-* grouped-v1.zip SHA256SUMS.txt
```

The notes follow the earlier releases: what changed for users first, then a
**Downloads** section naming each platform's archive and how to open it, and the
`SHA256SUMS.txt` line.

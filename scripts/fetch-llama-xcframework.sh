#!/usr/bin/env bash
#
# Downloads the prebuilt llama.xcframework from this fork's GitHub releases and
# places it at vendor/llama.xcframework.
#
# No compilation - just download, verify and unzip. This works on any OS with
# bash + curl + unzip + a sha256 tool (including Windows/Git-Bash), since
# nothing is built locally.
#
# The framework module is named `llama` (matches `import llama` in Sources/App)
# and its modulemap auto-links Metal / Accelerate / Foundation / c++.
#
# LLAMA_TAG: a release tag (for example b13135), or `latest` (the default).
# `latest` resolves through the VERSION asset of the newest non-prerelease
# release, so no GitHub API call and no token are needed.
set -euo pipefail

LLAMA_REPO="${LLAMA_REPO:-xiguichen/llama.cpp}"
LLAMA_BASE_URL="${LLAMA_BASE_URL:-https://github.com}"
LLAMA_TAG="${LLAMA_TAG:-latest}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT_DIR/vendor/llama.xcframework"

if [ -d "$DEST" ]; then
  echo "==> vendor/llama.xcframework already present (llama.cpp $(cat "$ROOT_DIR/vendor/llama.tag" 2>/dev/null || echo 'tag unknown')), skipping download."
  echo "    Delete vendor/ to fetch another tag."
  exit 0
fi

if [ "$LLAMA_TAG" = "latest" ]; then
  if ! LLAMA_TAG="$(curl -fsSL --retry 3 "${LLAMA_BASE_URL}/${LLAMA_REPO}/releases/latest/download/VERSION")"; then
    echo "ERROR: could not read the latest release tag from ${LLAMA_REPO}" >&2
    echo "       Set LLAMA_TAG to a concrete release tag instead of 'latest'." >&2
    exit 1
  fi
  echo "==> Latest llama.cpp release: $LLAMA_TAG"
fi

ZIP_NAME="llama-${LLAMA_TAG}-xcframework.zip"
BASE_URL="${LLAMA_BASE_URL}/${LLAMA_REPO}/releases/download/${LLAMA_TAG}"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "==> Downloading ${BASE_URL}/${ZIP_NAME}"
if ! curl -fL --retry 3 -o "$TMP/$ZIP_NAME" "$BASE_URL/$ZIP_NAME"; then
  echo "ERROR: failed to download $BASE_URL/$ZIP_NAME" >&2
  echo "       Check that tag '$LLAMA_TAG' exists in $LLAMA_REPO and publishes the zip." >&2
  exit 1
fi

echo "==> Verifying SHA-256"
if ! curl -fL --retry 3 -o "$TMP/$ZIP_NAME.sha256" "$BASE_URL/$ZIP_NAME.sha256"; then
  echo "ERROR: failed to download $BASE_URL/$ZIP_NAME.sha256" >&2
  exit 1
fi
(
  cd "$TMP"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c "$ZIP_NAME.sha256"
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -c "$ZIP_NAME.sha256"
  else
    echo "ERROR: neither sha256sum nor shasum is available" >&2
    exit 1
  fi
)

echo "==> Unzipping"
unzip -q "$TMP/$ZIP_NAME" -d "$TMP/extract"

SRC="$TMP/extract/build-apple/llama.xcframework"
if [ ! -d "$SRC" ]; then
  # Fallback: locate the .xcframework wherever it landed in the archive.
  SRC="$(find "$TMP/extract" -maxdepth 3 -type d -name 'llama.xcframework' | head -n 1)"
fi
if [ -z "${SRC:-}" ] || [ ! -d "$SRC" ]; then
  echo "ERROR: llama.xcframework not found inside $ZIP_NAME" >&2
  exit 1
fi

echo "==> Installing to $DEST"
mkdir -p "$ROOT_DIR/vendor"
rm -rf "$DEST"
cp -R "$SRC" "$DEST"
# Kept outside the .xcframework so the bundle only holds Apple-defined files.
echo "$LLAMA_TAG" > "$ROOT_DIR/vendor/llama.tag"

echo "==> Done: $DEST (llama.cpp $LLAMA_TAG)"

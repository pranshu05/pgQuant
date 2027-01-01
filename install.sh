#!/bin/bash
set -e

# pgQuant installation script

REPO="pranshu05/pgQuant"
GH_API="https://api.github.com/repos/$REPO/releases/latest"

echo "Installing pgQuant..."

# Check pg_config
if ! command -v pg_config >/dev/null 2>&1; then
    echo "Error: pg_config not found. Please ensure PostgreSQL development packages are installed and pg_config is in your PATH."
    exit 1
fi

PG_VERSION=$(pg_config --version | awk '{print $2}' | cut -d. -f1)
echo "Detected PostgreSQL version: $PG_VERSION"

if [[ ! "$PG_VERSION" =~ ^(15|16|17|18)$ ]]; then
    echo "Error: pgQuant only supports PostgreSQL 15, 16, 17, and 18. Detected: $PG_VERSION"
    exit 1
fi

# Detect OS and Arch
OS=$(uname -s | tr '[:upper:]' '[:lower:]')
ARCH=$(uname -m)

if [ "$OS" != "linux" ]; then
    echo "Error: Pre-compiled binaries are currently only available for Linux."
    echo "Please build from source. See https://github.com/$REPO for instructions."
    exit 1
fi

if [[ "$ARCH" == "x86_64" || "$ARCH" == "amd64" ]]; then
    ARCH="amd64"
else
    echo "Error: Pre-compiled binaries are currently only available for amd64 architectures."
    echo "Please build from source. See https://github.com/$REPO for instructions."
    exit 1
fi

# Check required dependencies
for dependency in curl jq sha256sum unzip; do
    if ! command -v "$dependency" >/dev/null 2>&1; then
        echo "Error: Required dependency $dependency not found." >&2
        exit 1
    fi
done

# Fetch latest version
echo "Fetching latest release information..."

if ! LATEST_RELEASE=$(curl -fsSL "$GH_API"); then
    echo "Error: Failed to fetch release information." >&2
    exit 1
fi

if ! VERSION=$(jq -er '.tag_name | strings | select(length > 0)' <<< "$LATEST_RELEASE"); then
    echo "Error: Could not determine latest version from GitHub." >&2
    exit 1
fi

if [[ ! "$VERSION" =~ ^v[0-9][a-zA-Z0-9._-]*$ ]]; then
    echo "Error: Invalid release version." >&2
    exit 1
fi

echo "Latest version is $VERSION"

ASSET_NAME="pgquant-${VERSION}-pg${PG_VERSION}-${OS}-${ARCH}.zip"

# Match release assets by exact filename
get_asset_url() {
    jq -er --arg name "$1" '
        [.assets[] | select(.name == $name) | .browser_download_url]
        | select(length == 1)
        | .[0]
        | strings
        | select(startswith("https://"))
    ' <<< "$LATEST_RELEASE"
}

if ! DOWNLOAD_URL=$(get_asset_url "$ASSET_NAME"); then
    echo "Error: Could not find release asset $ASSET_NAME." >&2
    exit 1
fi

if ! CHECKSUM_URL=$(get_asset_url "SHA256SUMS"); then
    echo "Error: SHA256SUMS is missing from the release. Installation aborted." >&2
    exit 1
fi

# Create temporary directory and clean up on exit
TMP_DIR=$(mktemp -d)
trap 'rm -rf -- "$TMP_DIR"' EXIT

echo "Downloading $ASSET_NAME..."

if ! curl -fsSL "$DOWNLOAD_URL" -o "$TMP_DIR/$ASSET_NAME"; then
    echo "Error: Failed to download $ASSET_NAME." >&2
    exit 1
fi

echo "Downloading SHA256SUMS..."

if ! curl -fsSL "$CHECKSUM_URL" -o "$TMP_DIR/SHA256SUMS"; then
    echo "Error: Failed to download SHA256SUMS." >&2
    exit 1
fi

# Select only the checksum for the downloaded archive
if ! CHECKSUM=$(awk -v asset="$ASSET_NAME" '
    $2 == asset || $2 == "*" asset {
        count++
        hash = $1
    }
    END {
        if (count != 1 || length(hash) != 64 || hash ~ /[^0-9a-fA-F]/)
            exit 1
        print hash
    }
' "$TMP_DIR/SHA256SUMS"); then
    echo "Error: Missing, duplicate or invalid checksum for $ASSET_NAME." >&2
    exit 1
fi

echo "Verifying SHA-256 checksum..."

if ! (
    cd "$TMP_DIR" &&
    printf '%s  %s\n' "$CHECKSUM" "$ASSET_NAME" | sha256sum -c -
); then
    echo "Error: SHA-256 checksum verification failed. Installation aborted." >&2
    exit 1
fi

echo "Checksum verified successfully."

echo "Unzipping..."
unzip -q "$TMP_DIR/$ASSET_NAME" -d "$TMP_DIR/extracted"

PG_LIB=$(pg_config --pkglibdir)
PG_EXT=$(pg_config --sharedir)/extension

echo "Installing files to PostgreSQL directories (may prompt for sudo)..."
sudo cp "$TMP_DIR/extracted"/pgquant.so "$PG_LIB/"
sudo cp "$TMP_DIR/extracted"/pgquant.control "$PG_EXT/"
sudo cp "$TMP_DIR/extracted"/pgquant--*.sql "$PG_EXT/"

echo ""
echo "============================================================"
echo "pgQuant $VERSION successfully installed!"
echo "To enable it, connect to your database and run:"
echo ""
echo "    CREATE EXTENSION pgquant;"
echo "============================================================"

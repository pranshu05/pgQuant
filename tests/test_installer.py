import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


INSTALLER = Path(__file__).resolve().parents[1] / "install.sh"
ASSET = "pgquant-v1.0.0-pg17-linux-amd64.zip"


class InstallerTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()

        self.log = self.root / "commands.log"
        self.log.touch()

        self.archive = self.root / ASSET
        self.archive.write_bytes(b"test archive contents")

        self.digest = hashlib.sha256(
            self.archive.read_bytes()
        ).hexdigest()

        self.manifest = self.root / "SHA256SUMS"
        self.manifest.write_text(
            f"{self.digest}  {ASSET}\n"
        )

        self.release = self.root / "release.json"

        self.assets = [
            {
                "name": ASSET,
                "browser_download_url":
                    f"https://example.test/{ASSET}",
            },
            {
                "name": "SHA256SUMS",
                "browser_download_url":
                    "https://example.test/SHA256SUMS",
            },
        ]

        self.write_release()

        self.mock("uname", """
case "$1" in
    -s) echo Linux ;;
    -m) echo x86_64 ;;
    *) exit 1 ;;
esac
""")

        self.mock("pg_config", """
case "$1" in
    --version) echo "PostgreSQL 17.0" ;;
    --pkglibdir) echo "$FIXTURE_ROOT/lib" ;;
    --sharedir) echo "$FIXTURE_ROOT/share" ;;
    *) exit 1 ;;
esac
""")

        self.mock("curl", """
if [ "$1" != "-fsSL" ]; then
    exit 99
fi

url="$2"

case "$url" in
    */releases/latest)
        cat "$FIXTURE_ROOT/release.json"
        ;;
    https://example.test/*)
        name="${url##*/}"
        if [ "$name" = "$FAIL_ASSET" ]; then
            exit 22
        fi
        [ "$3" = "-o" ] || exit 99
        cp "$FIXTURE_ROOT/$name" "$4"
        ;;
    *)
        exit 22
        ;;
esac
""")

        self.mock("unzip", """
echo unzip >> "$COMMAND_LOG"
mkdir -p "$4"
touch "$4/pgquant.so"
touch "$4/pgquant.control"
touch "$4/pgquant--1.0.0.sql"
""")

        self.mock("sudo", """
echo sudo >> "$COMMAND_LOG"
exit 0
""")

        self.env = os.environ.copy()
        self.env.update({
            "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}",
            "FIXTURE_ROOT": str(self.root),
            "COMMAND_LOG": str(self.log),
            "FAIL_ASSET": "",
            "TMPDIR": str(self.root),
        })

    def mock(self, name, body):
        path = self.bin / name
        path.write_text("#!/bin/bash\nset -e\n" + body)
        path.chmod(0o755)

    def write_release(self):
        self.release.write_text(json.dumps({
            "tag_name": "v1.0.0",
            "assets": self.assets,
        }))

    def run_installer(self):
        return subprocess.run(
            ["bash", str(INSTALLER)],
            env=self.env,
            capture_output=True,
            text=True,
            timeout=15,
        )

    def assert_blocked(self, message):
        result = self.run_installer()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(message, result.stderr)
        self.assertEqual(self.log.read_text(), "")

    def test_valid_checksum(self):
        result = self.run_installer()
        self.assertEqual(
            result.returncode, 0,
            result.stdout + result.stderr
        )
        self.assertIn(
            "Checksum verified successfully",
            result.stdout
        )
        self.assertEqual(
            self.log.read_text().splitlines(),
            ["unzip", "sudo", "sudo", "sudo"]
        )

    def test_corrupted_archive(self):
        self.archive.write_bytes(b"corrupted contents")
        self.assert_blocked(
            "SHA-256 checksum verification failed"
        )

    def test_missing_manifest_asset(self):
        self.assets.pop()
        self.write_release()
        self.assert_blocked("SHA256SUMS is missing")

    def test_missing_checksum_entry(self):
        self.manifest.write_text(
            f"{self.digest}  unrelated.zip\n"
        )
        self.assert_blocked(
            "Missing, duplicate or invalid checksum"
        )

    def test_duplicate_checksum(self):
        self.manifest.write_text(
            f"{self.digest}  {ASSET}\n" * 2
        )
        self.assert_blocked(
            "Missing, duplicate or invalid checksum"
        )

    def test_invalid_checksum(self):
        self.manifest.write_text(
            f"invalid_hash  {ASSET}\n"
        )
        self.assert_blocked(
            "Missing, duplicate or invalid checksum"
        )

    def test_archive_download_failure(self):
        self.env["FAIL_ASSET"] = ASSET
        self.assert_blocked("Failed to download")

    def test_manifest_download_failure(self):
        self.env["FAIL_ASSET"] = "SHA256SUMS"
        self.assert_blocked(
            "Failed to download SHA256SUMS"
        )

    def test_inexact_asset_name(self):
        self.assets[0]["name"] = "fake-" + ASSET
        self.write_release()
        self.assert_blocked(
            "Could not find release asset"
        )

    def test_multiple_manifest_entries(self):
        self.manifest.write_text(
            f"{self.digest}  unrelated.zip\n"
            f"{self.digest}  {ASSET}\n"
        )
        result = self.run_installer()
        self.assertEqual(
            result.returncode, 0,
            result.stdout + result.stderr
        )


    def test_cleanup_after_success(self):
        before = set(self.root.iterdir())
        result = self.run_installer()

        self.assertEqual(
            result.returncode, 0,
            result.stdout + result.stderr
        )
        self.assertEqual(set(self.root.iterdir()), before)

    def test_cleanup_after_failure(self):
        self.archive.write_bytes(b"corrupted contents")
        before = set(self.root.iterdir())

        self.assert_blocked(
            "SHA-256 checksum verification failed"
        )

        self.assertEqual(set(self.root.iterdir()), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Download and verify the published model and Windows Slippi in a fresh checkout."""

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def download(url: str, archive: Path, digest: str) -> ZipFile:
    subprocess.run(["curl", "--retry", "3", "-fsSL", url, "-o", archive], check=True)
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {url}")
    return ZipFile(archive)


def main() -> None:
    for path in ("hal/play/o59", "Slippi", "Notices.txt"):
        if Path(path).exists():
            raise FileExistsError(path)
    with TemporaryDirectory() as folder:
        with download(
            "https://github.com/ericyuegu/hal/releases/download/v1.5.0/HAL.zip",
            Path(folder) / "mac.zip",
            "444d1e2d43b87d23348b29490910de5358e72648d3b42791cfa82349c1658db6",
        ) as archive:
            prefix = "HAL/HAL.app/Contents/Resources/"
            for item in archive.namelist():
                if item.startswith(prefix + "hal/play/o59/") and not item.endswith("/"):
                    target = Path(item.removeprefix(prefix))
                    target.parent.mkdir(exist_ok=True, parents=True)
                    with archive.open(item) as source, target.open("xb") as dest:
                        shutil.copyfileobj(source, dest)
            Path("Notices.txt").write_bytes(archive.read("HAL/Notices.txt"))
        release = "https://github.com/project-slippi/Ishiiruka/releases/download/v3.7.0/"
        if sys.platform == "win32":
            with download(
                release + "FM-Slippi-3.7.0-Win.zip",
                Path(folder) / "slippi.zip",
                "5bf5e9d4b55fa20080cb5819b6740fc77e465241883fa314e6f83d4be55a0124",
            ) as archive:
                archive.extractall("Slippi")
        else:
            path = Path("Slippi/Slippi_Online-x86_64.AppImage")
            path.parent.mkdir()
            subprocess.run(["curl", "--retry", "3", "-fsSL", release + path.name, "-o", path], check=True)
            with path.open("rb") as stream:
                if (
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    != "55d6cd6b10ede2736f8649514becf43049ce274cc85b7d3a314ec41a74f92daf"
                ):
                    raise ValueError("Unexpected Linux AppImage")
            path.chmod(0o755)


if __name__ == "__main__":
    main()

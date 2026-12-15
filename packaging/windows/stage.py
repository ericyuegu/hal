"""Download and verify the published model and Windows Slippi in a fresh checkout."""

import hashlib
import shutil
import subprocess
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
        with download(
            "https://github.com/project-slippi/Ishiiruka/releases/download/v3.6.4/FM-Slippi-3.6.4-Win.zip",
            Path(folder) / "slippi.zip",
            "873ee4c5752c425b02e73e7f6a09b1478b10dce61258bcdf20e14bd69de89e2f",
        ) as archive:
            archive.extractall("Slippi")


if __name__ == "__main__":
    main()

"""Get raw data into data/raw/<dataset>/ and the LogHub 2k samples into data/samples/<dataset>/.

Archives are looked up locally first (config.ARCHIVE_DIRS); only if missing are they downloaded from LogHub (Zenodo).
Windows is never extracted whole: the archive is read as a stream and we stop after WINDOWS_MAX_LINES lines.

    python -m logpulse.ingest.download --dataset all
"""
import argparse
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from logpulse.common.config import ARCHIVE_DIRS, DATASETS, RAW_DIR, SAMPLES_DIR, WINDOWS_MAX_LINES, raw
from logpulse.ingest.adapters import get_adapter

ZENODO = "https://zenodo.org/records/8196385/files/{}?download=1"
LOGHUB_2K = "https://raw.githubusercontent.com/logpai/loghub/master/{}/{}_2k.log{}"

# dataset -> (archive name, {member in archive: file name in data/raw/<dataset>/})
ARCHIVES = {
    "hdfs": ("HDFS_v1.zip", {"HDFS.log": "HDFS.log", "preprocessed/anomaly_label.csv": "anomaly_label.csv"}),
    "bgl": ("BGL.zip", {"BGL.log": "BGL.log"}),
    "windows": ("Windows.tar.gz", {"Windows.log": "Windows_first2M.log"}),
    "healthapp": ("HealthApp.tar.gz", {"HealthApp.log": "HealthApp.log"}),
    "openssh": ("SSH.tar.gz", {"SSH.log": "SSH.log"}),
    "proxifier": ("Proxifier.tar.gz", {"Proxifier.log": "Proxifier.log"}),
}
SAMPLE_NAMES = {"hdfs": "HDFS", "bgl": "BGL", "windows": "Windows", "healthapp": "HealthApp",
                "openssh": "OpenSSH", "proxifier": "Proxifier"}
INDEX_EVERY = 10_000   # line index: byte offset of every 10,000th line, for fast evidence lookup


def find_archive(name: str) -> Path | None:
    for d in ARCHIVE_DIRS:
        if (d / name).exists():
            return d / name
    return None


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url}")
    urllib.request.urlretrieve(url, dest)


def copy_stream(src, dest: Path, max_lines: int | None = None) -> int:
    """Copy a binary stream line by line; stop at max_lines. Returns lines written."""
    n = 0
    with open(dest, "wb") as out:
        for line in src:
            out.write(line)
            n += 1
            if max_lines and n >= max_lines:
                break
    return n


def build_line_index(path: Path) -> np.ndarray:
    """offsets[k] = byte offset of line k*INDEX_EVERY + 1 (lines are 1-based)."""
    offsets, pos, n = [0], 0, 0
    with open(path, "rb") as f:
        for line in f:
            pos += len(line)
            n += 1
            if n % INDEX_EVERY == 0:
                offsets.append(pos)
    idx = np.array(offsets, dtype=np.int64)
    np.save(path.with_suffix(".lineidx.npy"), idx)
    return idx


def prepare_raw(dataset: str) -> None:
    name, members = ARCHIVES[dataset]
    out_dir = raw(dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    if all((out_dir / f).exists() for f in members.values()):
        print(f"[{dataset}] raw files already in {out_dir}")
        return
    archive = find_archive(name)
    if archive is None:
        archive = RAW_DIR / name
        fetch(ZENODO.format(name), archive)
    t0 = time.time()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for member, target in members.items():
                with z.open(member) as src:
                    n = copy_stream(src, out_dir / target)
                print(f"[{dataset}] extracted {member}: {n:,} lines")
    else:
        max_lines = WINDOWS_MAX_LINES if dataset == "windows" else None
        with tarfile.open(archive, "r|gz") as tar:        # "r|gz" = pure stream, no seeking
            for member in tar:
                if member.name.split("/")[-1] in members:
                    target = members[member.name.split("/")[-1]]
                    n = copy_stream(tar.extractfile(member), out_dir / target, max_lines)
                    print(f"[{dataset}] extracted {member.name}: {n:,} lines"
                          + (f" (stopped at max_lines={max_lines:,})" if max_lines and n >= max_lines else ""))
                    break
    print(f"[{dataset}] done in {time.time() - t0:.0f}s")


def prepare_index(dataset: str) -> None:
    path = raw(dataset) / get_adapter(dataset).RAW_FILE
    if not path.with_suffix(".lineidx.npy").exists():
        build_line_index(path)


def prepare_sample(dataset: str) -> None:
    name = SAMPLE_NAMES[dataset]
    out = SAMPLES_DIR / dataset
    for suffix in ["", "_structured.csv"]:
        dest = out / f"{name}_2k.log{suffix}"
        if not dest.exists():
            fetch(LOGHUB_2K.format(name, name, suffix), dest)
    print(f"[{dataset}] 2k sample + ground truth in {out}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="all")
    p.add_argument("--samples-only", action="store_true")
    a = p.parse_args(argv)
    for ds in DATASETS if a.dataset == "all" else [a.dataset]:
        prepare_sample(ds)
        if not a.samples_only:
            prepare_raw(ds)
            prepare_index(ds)


if __name__ == "__main__":
    main()

"""TREC 2021/2022 trial collection: download the raw zips and parse trial XML ourselves.

Why not ir_datasets' parser? It drops the age limits and sex (key eligibility rules), and its
`if element:` checks are always False for text-only XML elements, so `condition` comes out
empty for every trial. Reading the raw ClinicalTrials.gov XML keeps everything we need.
"""

from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from trialmatch.config import DATA_DIR

RAW_DIR = DATA_DIR / "raw" / "trec2021"


@dataclass(frozen=True)
class CorpusPart:
    url: str
    size: int
    md5: str

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]


# ClinicalTrials.gov snapshot of 27 April 2021, used by TREC 2021 and 2022 (375,580 trials).
CORPUS_PARTS = [
    CorpusPart(
        "https://www.trec-cds.org/2021_data/ClinicalTrials.2021-04-27.part1.zip",
        382792518,
        "e12eb9a0d21452503b0ef8874c69f490",
    ),
    CorpusPart(
        "https://www.trec-cds.org/2021_data/ClinicalTrials.2021-04-27.part2.zip",
        378478271,
        "f6986125506434887a162f144ca4d9a2",
    ),
    CorpusPart(
        "https://www.trec-cds.org/2021_data/ClinicalTrials.2021-04-27.part3.zip",
        375998752,
        "9b7fb528b22edfcf4535154cc3d98111",
    ),
    CorpusPart(
        "https://www.trec-cds.org/2021_data/ClinicalTrials.2021-04-27.part4.zip",
        360825058,
        "4fd98d209e7b62cee87af211c0c281f6",
    ),
    CorpusPart(
        "https://www.trec-cds.org/2021_data/ClinicalTrials.2021-04-27.part5.zip",
        296625845,
        "a747f09ac5d4f3cd0cc75957ad9f32d8",
    ),
]

NCT_FILE_RE = re.compile(r"(NCT\d{8})\.xml$")

# Some servers reject the default "python-requests" identity (HTTP 406), so we identify
# like a normal browser download.
DOWNLOAD_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) trial-match-agent/0.1",
    "Accept": "*/*",
}


# ---------- download ----------


def md5_of(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        while block := f.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def download_part(part: CorpusPart, raw_dir: Path = RAW_DIR) -> Path:
    """Download one zip, resuming a partial download, and verify its MD5 checksum."""
    from tqdm import tqdm

    dest = raw_dir / part.filename
    if dest.exists() and dest.stat().st_size == part.size:
        return dest  # already complete (checksum verified when it was downloaded)

    raw_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".zip.partial")
    have = tmp.stat().st_size if tmp.exists() else 0
    headers = dict(DOWNLOAD_HEADERS)
    if have:
        headers["Range"] = f"bytes={have}-"

    with requests.get(part.url, headers=headers, stream=True, timeout=60) as response:
        response.raise_for_status()
        if have and response.status_code != 206:  # server ignored the resume request
            have = 0
        with (
            tmp.open("ab" if have else "wb") as f,
            tqdm(
                total=part.size, initial=have, unit="B", unit_scale=True, desc=part.filename
            ) as bar,
        ):
            for block in response.iter_content(chunk_size=1 << 20):
                f.write(block)
                bar.update(len(block))

    if md5_of(tmp) != part.md5:
        tmp.unlink()
        raise RuntimeError(f"checksum mismatch for {part.filename}; deleted, please re-run")
    tmp.replace(dest)
    return dest


# ---------- parse ----------


def _text(root: ET.Element, path: str) -> str:
    element = root.find(path)
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def _block(root: ET.Element, path: str) -> str:
    """Like _text, but keeps line breaks (needed to split criteria into items)."""
    element = root.find(path)
    return "".join(element.itertext()).strip("\n") if element is not None else ""


def _all(root: ET.Element, path: str) -> list[str]:
    return [" ".join("".join(e.itertext()).split()) for e in root.findall(path)]


AGE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(year|month|week|day|hour|minute)s?", re.I)
YEARS_PER_UNIT = {
    "year": 1.0,
    "month": 1 / 12,
    "week": 7 / 365.25,
    "day": 1 / 365.25,
    "hour": 1 / 8766,
    "minute": 1 / 525960,
}


def age_to_years(value: str | None) -> float | None:
    """'18 Years' -> 18.0, '6 Months' -> 0.5, 'N/A' or '' -> None (no limit)."""
    if not value:
        return None
    match = AGE_RE.search(value)
    if not match:
        return None
    return round(float(match.group(1)) * YEARS_PER_UNIT[match.group(2).lower()], 3)


def parse_trial_xml(xml_bytes: bytes) -> dict[str, Any]:
    root = ET.fromstring(xml_bytes)
    minimum_age = _text(root, "eligibility/minimum_age")
    maximum_age = _text(root, "eligibility/maximum_age")
    return {
        "nct_id": _text(root, "id_info/nct_id"),
        "brief_title": _text(root, "brief_title"),
        "official_title": _text(root, "official_title"),
        "overall_status": _text(root, "overall_status"),
        "study_type": _text(root, "study_type"),
        "phase": _text(root, "phase"),
        "conditions": _all(root, "condition"),
        "keywords": _all(root, "keyword"),
        "interventions": _all(root, "intervention/intervention_name"),
        "brief_summary": _text(root, "brief_summary/textblock"),
        "detailed_description": _text(root, "detailed_description/textblock"),
        "criteria_raw": _block(root, "eligibility/criteria/textblock"),
        "gender": _text(root, "eligibility/gender") or None,
        "minimum_age": minimum_age or None,
        "maximum_age": maximum_age or None,
        "min_age_years": age_to_years(minimum_age),
        "max_age_years": age_to_years(maximum_age),
        "healthy_volunteers": _text(root, "eligibility/healthy_volunteers") or None,
    }


def iter_trial_xml(zip_paths: Iterable[Path], wanted: set[str] | None) -> Iterator[bytes]:
    """Yield the XML of each trial in the zips, optionally only the NCT IDs in `wanted`."""
    for zip_path in zip_paths:
        with zipfile.ZipFile(zip_path) as archive:
            for name in archive.namelist():
                match = NCT_FILE_RE.search(name)
                if match and (wanted is None or match.group(1) in wanted):
                    yield archive.read(name)

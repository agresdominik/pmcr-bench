"""PMC Cloud Service (S3 bucket pmc-oa-opendata), read anonymously over HTTPS.

Layout since Aug 2026: one prefix per article version, e.g. PMC10009416.1/ holding
PMC10009416.1.xml (JATS), PMC10009416.1.json (metadata), the PDF and the media files.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
from lxml import etree

from ..http import get

BUCKET = "pmc-oa-opendata"
BASE = f"https://{BUCKET}.s3.amazonaws.com"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def s3_to_https(url: str) -> tuple[str, str | None]:
    """'s3://pmc-oa-opendata/KEY?md5=…' -> ('https://…/KEY', md5)."""
    parsed = urlparse(url)
    if parsed.scheme == "s3":
        key = parsed.path.lstrip("/")
        md5 = parse_qs(parsed.query).get("md5", [None])[0]
        return f"{BASE}/{key}", md5
    return url, None


def list_versions(client: httpx.Client, pmcid: str) -> list[int]:
    resp = get(client, f"{BASE}/", params={"list-type": "2", "prefix": f"{pmcid}.", "delimiter": "/"})
    resp.raise_for_status()
    root = etree.fromstring(resp.content)
    versions = []
    for p in root.findall(".//s3:CommonPrefixes/s3:Prefix", S3_NS):
        m = re.fullmatch(rf"{re.escape(pmcid)}\.(\d+)/", p.text or "")
        if m:
            versions.append(int(m.group(1)))
    return sorted(versions)


def metadata(client: httpx.Client, pmcid: str, version: int) -> dict:
    vid = f"{pmcid}.{version}"
    resp = get(client, f"{BASE}/{vid}/{vid}.json")
    resp.raise_for_status()
    return resp.json()


def download(client: httpx.Client, s3_url: str, dest: Path) -> Path:
    """Download (cached) and verify the MD5 given in the metadata URL."""
    url, md5 = s3_to_https(s3_url)
    if dest.exists() and (md5 is None or hashlib.md5(dest.read_bytes()).hexdigest() == md5):
        return dest
    resp = get(client, url)
    resp.raise_for_status()
    data = resp.content
    if md5 and hashlib.md5(data).hexdigest() != md5:
        raise ValueError(f"MD5 mismatch for {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def media_basename(s3_url: str) -> str:
    return urlparse(s3_url).path.rsplit("/", 1)[-1]


def match_media(href: str, media_urls: list[str]) -> str | None:
    """Find the media URL for a JATS <graphic xlink:href>, with or without extension."""
    if not href:
        return None
    base = href.rsplit("/", 1)[-1]
    by_name = {media_basename(u): u for u in media_urls}
    if base in by_name:
        return by_name[base]
    stem = base.rsplit(".", 1)[0] if "." in base else base
    image_ext = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".tif", ".tiff")
    for name, url in by_name.items():
        if name.rsplit(".", 1)[0] == stem and name.lower().endswith(image_ext):
            return url
    return None

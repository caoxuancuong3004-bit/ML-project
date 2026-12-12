"""12-d URL feature vector u (all zeros when no URL).

Owner: Cường | Task: M01 | Due: 01/12
Resources: data/resources/{official_domains,brands,shorteners,suspicious_tlds}.txt
Also used by Kiên's rules and char-SVM+URL baselines.

 1 URL present             7 suspicious TLD
 2 number of URLs          8 known shortener
 3 registered-domain len   9 official-domain match
 4 dots in host           10 brand inside a non-official domain
 5 hyphens in host        11 normalized edit distance to nearest official domain
 6 digits in host         12 IP-address host or "@" in URL

- Must catch URLs without a scheme (abc.vn-xyz.top/...). Refang first.
- tldextract offline: tldextract.TLDExtract(suffix_list_urls=()).
- Standardize with training-fold mean/std only (UrlScaler).

Aggregation when a message has several URLs: count/flag features take the max over URLs
(the most suspicious URL wins), `official_match` is 1 only if *every* URL is official, and
`edit_dist_official` takes the min (the closest look-alike).
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from src.common.io import read_lines
from src.common.paths import RESOURCES

N_URL_FEATURES = 12
FEATURE_NAMES: tuple[str, ...] = (
    "has_url", "n_urls", "domain_len", "n_dots", "n_hyphens", "n_digits",
    "suspicious_tld", "shortener", "official_match", "brand_in_nonofficial",
    "edit_dist_official", "ip_or_at",
)

# ------------------------------------------------------------------ regexes ----
_REFANG = [
    (re.compile(r"\[\s*\.\s*\]|\(\s*\.\s*\)|\{\s*\.\s*\}|\[dot\]|\(dot\)", re.I), "."),
    (re.compile(r"\[\s*:\s*\]"), ":"),
    (re.compile(r"\[\s*/\s*\]"), "/"),
    (re.compile(r"\bhxxp(s?)", re.I), r"http\1"),
]
_SCHEME_URL = re.compile(r"(?:https?|ftp)://[^\s<>\"']+", re.I)
_WWW_URL = re.compile(r"(?<![\w.@/-])www\.[^\s<>\"']+", re.I)
# bare host: labels of [a-z0-9-] separated by dots, ending in an alphabetic TLD; optional
# port and path. Validated afterwards against the public suffix list.
_BARE_URL = re.compile(
    r"(?<![\w.@/-])"
    r"((?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,24})"
    r"(?![\w-])(?![\w.+-]*@)"  # not the local part of an e-mail (nguyen.van.me@gmail.com)
    r"(?::\d{1,5})?(?:/[^\s<>\"']*)?",
    re.I,
)
_IP_URL = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?(?:/[^\s<>\"']*)?(?![\w.])")
_TRAILING = ".,;:!?)]}>\"'…"
_OPENING = {")": "(", "]": "[", "}": "{"}


def refang(text: str) -> str:
    """Undo defanging: `abc[.]vn` -> `abc.vn`, `hxxps` -> `https`."""
    for pat, rep in _REFANG:
        text = pat.sub(rep, text)
    return text


@lru_cache(maxsize=1)
def _tld_extractor():
    import tldextract

    return tldextract.TLDExtract(suffix_list_urls=())


def _strip_trailing(u: str) -> str:
    while u and u[-1] in _TRAILING:
        opening = _OPENING.get(u[-1])
        if opening and u.count(opening) >= u.count(u[-1]):
            break  # balanced bracket belongs to the URL, e.g. abc.vn/[OTP]
        u = u[:-1]
    return u


def url_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of every URL in `text` as written (no refanging), in order of appearance.
    Used by src.perturb to leave URLs untouched."""
    spans: list[tuple[int, int]] = []

    def add(start: int, raw: str) -> None:
        end = start + len(_strip_trailing(raw))
        if end > start and not any(start < e2 and s2 < end for s2, e2 in spans):
            spans.append((start, end))

    for pat in (_SCHEME_URL, _WWW_URL):
        for m in pat.finditer(text):
            add(m.start(), m.group(0))
    for m in _IP_URL.finditer(text):
        if _is_ip(m.group(0).split("/")[0].split(":")[0]):
            add(m.start(), m.group(0))
    ext = _tld_extractor()
    for m in _BARE_URL.finditer(text):
        r = ext(m.group(1).lower())
        if r.suffix and r.domain:  # real public suffix -> a URL, not "Tp.HCM" or "v.v"
            add(m.start(), m.group(0))
    return sorted(spans)


def extract_urls(text: str) -> list[str]:
    """All URLs in `text` (after refanging), in order of appearance, with or without scheme."""
    text = refang(text)
    return [text[s:e] for s, e in url_spans(text)]


# ------------------------------------------------------------------ resources --
@dataclass(frozen=True)
class UrlResources:
    official: tuple[str, ...]
    brands: tuple[str, ...]
    shorteners: frozenset[str]
    suspicious_tlds: frozenset[str]

    @classmethod
    def load(cls, root: str | Path = RESOURCES) -> UrlResources:
        root = Path(root)
        low = lambda name: [x.lower() for x in read_lines(root / name)]  # noqa: E731
        return cls(
            official=tuple(low("official_domains.txt")),
            brands=tuple(low("brands.txt")),
            shorteners=frozenset(low("shorteners.txt")),
            suspicious_tlds=frozenset(t.lstrip(".") for t in low("suspicious_tlds.txt")),
        )


@lru_cache(maxsize=1)
def default_resources() -> UrlResources:
    return UrlResources.load()


# ------------------------------------------------------------------ features ---
def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def _host(url: str) -> tuple[str, bool]:
    """(lower-cased host without port/userinfo, whether '@' appears in the authority).

    Parsed by hand: urllib raises ValueError on masked hosts such as `http://[NAME].vn`.
    """
    rest = re.sub(r"^[a-z][a-z0-9+.-]*://", "", url, flags=re.I)
    netloc = re.split(r"[/?#\\]", rest, maxsplit=1)[0]
    has_at = "@" in netloc
    host = netloc.rsplit("@", 1)[-1]
    ipv6 = re.match(r"\[([^\]]*)\]", host)
    if ipv6 and _is_ip(ipv6.group(1)):
        host = ipv6.group(0)
    else:  # drop the brackets of a mask tag, then the port
        host = re.sub(r"[\[\]]", "", host).split(":")[0]
    return host.lower().strip("."), has_at


def _host_matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def _single_url_features(url: str, res: UrlResources) -> dict[str, float]:
    from rapidfuzz.distance import Levenshtein

    host, has_at = _host(url)
    is_ip = _is_ip(host)
    if is_ip:
        reg, suffix = host, ""
    else:
        r = _tld_extractor()(host)
        reg = ".".join(p for p in (r.domain, r.suffix) if p)
        suffix = r.suffix
    official = (not is_ip) and any(_host_matches(host, d) for d in res.official)
    shortener = host in res.shorteners or reg in res.shorteners
    last_label = suffix.rsplit(".", 1)[-1] if suffix else ""
    flat = host.replace("-", "").replace(".", "")
    brand = (not official) and any(b in flat for b in res.brands)
    if official or not res.official:
        dist = 0.0
    else:
        dist = min(Levenshtein.normalized_distance(reg, d) for d in res.official)
    return {
        "domain_len": float(len(reg)),
        "n_dots": float(host.count(".")),
        "n_hyphens": float(host.count("-")),
        "n_digits": float(sum(c.isdigit() for c in host)),
        "suspicious_tld": float(last_label in res.suspicious_tlds),
        "shortener": float(shortener),
        "official_match": float(official),
        "brand_in_nonofficial": float(brand),
        "edit_dist_official": float(dist),
        "ip_or_at": float(is_ip or has_at),
    }


_MIN_AGG = {"official_match", "edit_dist_official"}


def url_features(text: str, resources: UrlResources | None = None) -> list[float]:
    """Raw (unstandardized) 12-d feature vector in FEATURE_NAMES order."""
    res = resources or default_resources()
    urls = extract_urls(text)
    if not urls:
        return [0.0] * N_URL_FEATURES
    per = [_single_url_features(u, res) for u in urls]
    out = {"has_url": 1.0, "n_urls": float(len(urls))}
    for k in FEATURE_NAMES[2:]:
        vals = [p[k] for p in per]
        out[k] = min(vals) if k in _MIN_AGG else max(vals)
    return [out[k] for k in FEATURE_NAMES]


def batch_url_features(texts, resources: UrlResources | None = None) -> list[list[float]]:
    return [url_features(t, resources) for t in texts]


class UrlScaler:
    """Standardize u with training-fold mean/std only (std = 0 -> 1)."""

    def __init__(self) -> None:
        self.mean: list[float] | None = None
        self.std: list[float] | None = None

    def fit(self, X) -> UrlScaler:
        import numpy as np

        X = np.asarray(X, dtype=float).reshape(-1, N_URL_FEATURES)
        self.mean = X.mean(axis=0).tolist()
        std = X.std(axis=0)
        self.std = np.where(std > 0, std, 1.0).tolist()
        return self

    def transform(self, X):
        import numpy as np

        if self.mean is None:
            raise RuntimeError("UrlScaler.fit() first (on the training fold only)")
        X = np.asarray(X, dtype=float).reshape(-1, N_URL_FEATURES)
        return (X - np.asarray(self.mean)) / np.asarray(self.std)

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def state_dict(self) -> dict:
        return {"mean": self.mean, "std": self.std}

    @classmethod
    def from_state_dict(cls, d: dict) -> UrlScaler:
        s = cls()
        s.mean, s.std = d["mean"], d["std"]
        return s

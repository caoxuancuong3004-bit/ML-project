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
- Standardize with training-fold mean/std only.
"""

from __future__ import annotations

N_URL_FEATURES = 12
FEATURE_NAMES: tuple[str, ...] = (
    "has_url", "n_urls", "domain_len", "n_dots", "n_hyphens", "n_digits",
    "suspicious_tld", "shortener", "official_match", "brand_in_nonofficial",
    "edit_dist_official", "ip_or_at",
)


def extract_urls(text: str) -> list[str]:
    raise NotImplementedError("M01")


def url_features(text: str) -> list[float]:
    raise NotImplementedError("M01")

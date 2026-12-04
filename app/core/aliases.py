import json
import re
from pathlib import Path
from typing import Dict, List


# ---------------------------------------------------------------------------
# Index universes
# ---------------------------------------------------------------------------

# IDX30 — snapshot 2026-08-03 (evaluasi mayor Jul 2026).
IDX30_TICKERS: List[str] = [
    "AADI", "ADMR", "ADRO", "AMRT", "ANTM", "ASII", "BBCA", "BBNI", "BBRI",
    "BMRI", "BRPT", "BUMI", "CPIN", "DEWA", "EMTK", "GOTO", "ICBP", "INCO",
    "INDF", "INKP", "JPFA", "KLBF", "MBMA", "MDKA", "MEDC", "PGAS", "PGEO",
    "TLKM", "UNTR", "UNVR",
]

# LQ45 — superset of IDX30 + 15 additional liquid names.
LQ45_TICKERS: List[str] = IDX30_TICKERS + [
    "AKRA", "AMMN", "BBTN", "CUAN", "ESSA", "EXCL", "HRTA", "INDY", "ISAT",
    "ITMG", "MAPI", "NCKL", "PTBA", "SCMA", "WIFI",
]

# Active universe used by the Stockbit scraper and inventory tooling. It stays
# at IDX30 so per-ticker scraping cost is bounded; the news tagger uses the
# wider NEWS_UNIVERSE_TICKERS below.
WATCH_TICKERS: List[str] = IDX30_TICKERS


# ---------------------------------------------------------------------------
# Full-universe aliases
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
UNIVERSE_MASTER_PATHS = (
    _PROJECT_ROOT / "ml" / "metadata" / "idx_universe_instruments.json",
    _PROJECT_ROOT / "ml" / "data" / "universe" / "idx_universe_instruments.json",
)
UNIVERSE_MASTER_PATH = UNIVERSE_MASTER_PATHS[0]

# Words that carry no identifying value inside a listed-company name.
_NAME_NOISE = {"pt", "tbk", "tbk.", "persero", "perseroan", "terbuka"}


def _clean_company_name(name: str) -> str:
    """Reduce an official company name to a matchable phrase.

    ``PT Bank Central Asia Tbk.`` becomes ``Bank Central Asia``. Names that
    collapse to a single token are discarded: a lone word such as ``Indonesia``
    would match unrelated articles.
    """
    text = re.sub(r"[.,()]", " ", str(name or ""))
    tokens = [token for token in text.split() if token.lower() not in _NAME_NOISE]
    if len(tokens) < 2:
        return ""
    cleaned = " ".join(tokens).strip()
    return cleaned if len(cleaned) >= 6 else ""


def _load_generated_aliases(path: Path = UNIVERSE_MASTER_PATH) -> Dict[str, List[str]]:
    """Build ticker -> alias lists from the full-universe instrument master.

    Returns an empty mapping when the file is absent so minimal installs keep
    working with the curated aliases only.
    """
    candidates = [path, *(p for p in UNIVERSE_MASTER_PATHS if p != path)]
    resolved = next((candidate for candidate in candidates if candidate.is_file()), None)
    if resolved is None:
        return {}
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}

    generated: Dict[str, List[str]] = {}
    seen_names: Dict[str, List[str]] = {}
    for instrument in payload.get("instruments") or []:
        ticker = str(instrument.get("ticker", "")).strip().upper()
        if not ticker:
            continue
        aliases = [ticker]
        company_name = _clean_company_name(instrument.get("company_name") or "")
        if company_name:
            aliases.append(company_name)
            seen_names.setdefault(company_name.lower(), []).append(ticker)
        generated[ticker] = aliases

    # Drop ambiguous company names shared by more than one ticker.
    ambiguous = {
        name for name, tickers in seen_names.items() if len(set(tickers)) > 1
    }
    if ambiguous:
        for ticker, aliases in generated.items():
            generated[ticker] = [
                alias for alias in aliases if alias.lower() not in ambiguous
            ]
    return generated


_GENERATED_ALIASES = _load_generated_aliases()


# ---------------------------------------------------------------------------
# Ticker aliases
# ---------------------------------------------------------------------------

TICKER_ALIASES: Dict[str, List[str]] = {
    # --- Banking ---
    "BBCA": ["BBCA", "BCA", "Bank Central Asia"],
    "BBRI": ["BBRI", "BRI", "Bank Rakyat Indonesia", "Holding UMi"],
    "BMRI": ["BMRI", "Bank Mandiri"],
    "BBNI": ["BBNI", "BNI", "Bank Negara Indonesia"],
    "BBTN": ["BBTN", "BTN", "Bank Tabungan Negara"],

    # --- Telco & tech ---
    "TLKM": ["TLKM", "Telkom Indonesia", "Telkomsel"],
    "ISAT": ["ISAT", "Indosat", "Indosat Ooredoo"],
    "EXCL": ["EXCL", "XL Axiata", "XL"],
    "GOTO": ["GOTO", "GoTo", "Gojek Tokopedia"],
    "EMTK": ["EMTK", "Elang Mahkota"],

    # --- Consumer & retail ---
    "ICBP": ["ICBP", "Indofood CBP"],
    "INDF": ["INDF", "Indofood Sukses Makmur"],
    "UNVR": ["UNVR", "Unilever Indonesia"],
    "AMRT": ["AMRT", "Alfamart", "Sumber Alfaria Trijaya"],
    "MAPI": ["MAPI", "Mitra Adiperkasa"],
    "CPIN": ["CPIN", "Charoen Pokphand"],
    "JPFA": ["JPFA", "Japfa Comfeed"],

    # --- Energy & mining ---
    "ADRO": ["ADRO", "Adaro", "Alamtri Resources"],
    "ADMR": ["ADMR", "Alamtri Minerals"],
    "ANTM": ["ANTM", "Aneka Tambang", "Antam"],
    "INCO": ["INCO", "Vale Indonesia"],
    "MDKA": ["MDKA", "Merdeka Copper Gold"],
    "MBMA": ["MBMA", "Merdeka Battery"],
    "MEDC": ["MEDC", "Medco Energi"],
    "ITMG": ["ITMG", "Indo Tambangraya"],
    "INDY": ["INDY", "Indika Energy"],
    "PTBA": ["PTBA", "Bukit Asam"],
    "BUMI": ["BUMI", "Bumi Resources"],
    "PGAS": ["PGAS", "Perusahaan Gas Negara", "PGN"],
    "PGEO": ["PGEO", "Pertamina Geothermal"],
    "DEWA": ["DEWA"],
    "AKRA": ["AKRA", "AKR Corporindo"],
    "AMMN": ["AMMN", "Amman Mineral"],

    # --- Industrials & materials ---
    "ASII": ["ASII", "Astra International"],
    "UNTR": ["UNTR", "United Tractors"],
    "BRPT": ["BRPT", "Barito Pacific"],
    "INKP": ["INKP", "Indah Kiat"],
    "SCMA": ["SCMA", "Semen Cibinong"],

    # --- Healthcare ---
    "KLBF": ["KLBF", "Kalbe Farma"],

    # --- Others (minimal aliases — lowercase-only tickers) ---
    "AADI": ["AADI"],
    "CUAN": ["CUAN"],
    "ESSA": ["ESSA"],
    "HRTA": ["HRTA"],
    "NCKL": ["NCKL"],
    "WIFI": ["WIFI"],
}


# Curated aliases win; generated company names are appended for every ticker.
for _ticker, _aliases in _GENERATED_ALIASES.items():
    _existing = TICKER_ALIASES.setdefault(_ticker, [_ticker])
    _existing_lower = {value.lower() for value in _existing}
    for _alias in _aliases:
        if _alias.lower() not in _existing_lower:
            _existing.append(_alias)
            _existing_lower.add(_alias.lower())

# Universe the news tagger scans by default: every instrument we can name.
NEWS_UNIVERSE_TICKERS: List[str] = sorted(TICKER_ALIASES)


def _compile_alias_patterns() -> Dict[str, List[re.Pattern[str]]]:
    """Precompile alias regexes once: the news universe has ~1000 tickers."""
    compiled: Dict[str, List[re.Pattern[str]]] = {}
    for ticker, aliases in TICKER_ALIASES.items():
        # The bare ticker is matched case-sensitively elsewhere; only the
        # descriptive aliases are compiled case-insensitively here.
        compiled[ticker] = [
            re.compile(r"\b" + re.escape(alias.lower()) + r"\b")
            for alias in aliases
            if alias.lower() != ticker.lower()
        ]
    return compiled


_ALIAS_PATTERNS: Dict[str, List[re.Pattern[str]]] = _compile_alias_patterns()


def _compile_ticker_patterns() -> Dict[str, re.Pattern[str]]:
    """Case-sensitive patterns for the literal, uppercase ticker codes."""
    return {
        ticker: re.compile(r"\b" + re.escape(ticker) + r"\b")
        for ticker in TICKER_ALIASES
    }


_TICKER_PATTERNS: Dict[str, re.Pattern[str]] = _compile_ticker_patterns()


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

def tag_tickers_in_text(
    text: str, watch_tickers: List[str] | None = None
) -> List[str]:
    """
    Detect which watch tickers are mentioned in a text via alias matching.

    Literal ticker codes (``BBCA``) are matched case-sensitively so ordinary
    lowercase Indonesian words that happen to be valid tickers (``laba``,
    ``naik``) do not produce false positives. Descriptive aliases (company
    names, ``BCA``) are matched case-insensitively.

    Args:
        text: Article title (or title + summary concatenated).
        watch_tickers: Subset of TICKER_ALIASES keys to check. If None,
            NEWS_UNIVERSE_TICKERS is used.

    Returns:
        Sorted list of matched ticker codes. Empty if no match.
    """
    if not text:
        return []

    candidates = (
        watch_tickers if watch_tickers is not None else NEWS_UNIVERSE_TICKERS
    )
    text_lower = text.lower()
    matched: List[str] = []

    for ticker in candidates:
        ticker_pattern = _TICKER_PATTERNS.get(ticker)
        if ticker_pattern is None:
            ticker_pattern = re.compile(r"\b" + re.escape(ticker) + r"\b")
        if ticker_pattern.search(text):
            matched.append(ticker)
            continue

        patterns = _ALIAS_PATTERNS.get(ticker)
        if patterns is None:
            patterns = [
                re.compile(r"\b" + re.escape(alias.lower()) + r"\b")
                for alias in TICKER_ALIASES.get(ticker, [ticker])
                if alias.lower() != ticker.lower()
            ]
        if any(pattern.search(text_lower) for pattern in patterns):
            matched.append(ticker)

    return sorted(matched)
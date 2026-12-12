"""Countries covered by the Adzuna API and the currency its salaries are quoted in."""
from __future__ import annotations

# code -> (name, ISO currency). Source: Adzuna developer docs (18 country sites).
SUPPORTED_COUNTRIES: dict[str, tuple[str, str]] = {
    "at": ("Austria", "EUR"),
    "au": ("Australia", "AUD"),
    "be": ("Belgium", "EUR"),
    "br": ("Brazil", "BRL"),
    "ca": ("Canada", "CAD"),
    "de": ("Germany", "EUR"),
    "es": ("Spain", "EUR"),
    "fr": ("France", "EUR"),
    "gb": ("United Kingdom", "GBP"),
    "in": ("India", "INR"),
    "it": ("Italy", "EUR"),
    "mx": ("Mexico", "MXN"),
    "nl": ("Netherlands", "EUR"),
    "nz": ("New Zealand", "NZD"),
    "pl": ("Poland", "PLN"),
    "sg": ("Singapore", "SGD"),
    "us": ("United States", "USD"),
    "za": ("South Africa", "ZAR"),
}


def country_name(code: str) -> str:
    return SUPPORTED_COUNTRIES.get(code.lower(), ("", ""))[0]


def country_currency(code: str) -> str:
    return SUPPORTED_COUNTRIES.get(code.lower(), ("", ""))[1]


def is_supported(code: str) -> bool:
    return (code or "").lower() in SUPPORTED_COUNTRIES


def countries_for_prompt() -> str:
    return ", ".join(f"{c} = {n}" for c, (n, _) in sorted(SUPPORTED_COUNTRIES.items()))

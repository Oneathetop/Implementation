import math
import re
import ipaddress
from difflib import SequenceMatcher
from urllib.parse import urlparse

import tldextract

SUSPICIOUS_KEYWORDS = {
    "login",
    "signin",
    "verify",
    "verification",
    "secure",
    "update",
    "account",
    "password",

    "payment",
    "pay",
    "wallet",
    "invoice",
    "billing",
    "refund",

    "bank",
    "banking",

    "confirm",
    "authenticate",
    "auth",
    "otp",
    "2fa",

    "reset",

    "gift",
    "reward",
    "bonus",
    "coupon",
    "promo",

    "delivery",
    "parcel",
    "shipment",
    "tracking",

    "support",
    "customer",
    "qr",
    "scan",
    "crypto",
}

URL_SHORTENERS = {
    "bit.ly",
    "tinyurl.com",
    "goo.gl",
    "t.co",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "rebrand.ly",
    "cutt.ly",
    "tiny.cc",
    "rb.gy",
    "shorturl.at",
}

SUSPICIOUS_TLDS = {
    "xyz",
    "top",
    "click",
    "work",
    "gq",
    "tk",
    "cf",
    "ml",
    "ga",
    "zip",
    "country",
}

BRAND_NAMES = [
    "paypal",
    "amazon",
    "apple",
    "google",
    "microsoft",
    "facebook",
    "instagram",
    "linkedin",
    "netflix",
    "steam",

    "visa",
    "mastercard",
    "stripe",
    "wise",
    "payoneer",

    "binance",
    "coinbase",

    "icloud",
    "office365",
    "outlook",

    "dhl",
    "fedex",
    "ups"
]

OFFICIAL_BRAND_DOMAINS = {
    "paypal": {"paypal.com"},
    "amazon": {"amazon.com", "amazon.co.uk", "amazon.de", "amazon.in"},
    "apple": {"apple.com"},
    "google": {"google.com"},
    "microsoft": {"microsoft.com"},
    "facebook": {"facebook.com"},
    "instagram": {"instagram.com"},
    "linkedin": {"linkedin.com"},
    "netflix": {"netflix.com"},
    "steam": {"steampowered.com", "steamcommunity.com"},
    "visa": {"visa.com"},
    "mastercard": {"mastercard.com"},
    "stripe": {"stripe.com"},
    "wise": {"wise.com"},
    "payoneer": {"payoneer.com"},
    "binance": {"binance.com"},
    "coinbase": {"coinbase.com"},
    "icloud": {"icloud.com"},
    "office365": {"office.com", "microsoft.com"},
    "outlook": {"outlook.com", "live.com"},
    "dhl": {"dhl.com"},
    "fedex": {"fedex.com"},
    "ups": {"ups.com"},
}

SUSPICIOUS_EXTENSIONS = {
    ".exe",
    ".apk",
    ".zip",
    ".rar",
    ".7z",
    ".jar",
    ".msi",
    ".bat",
    ".cmd",
    ".scr",
    ".js",
    ".vbs"
}

def extract_url_length(url):
    """
    Return the total length of the URL.
    """

    return len(url)

def extract_https(url):
    """
    Check whether the URL uses HTTPS.

    Returns
    -------
    int
        1 if HTTPS is used, otherwise 0.
    """

    return int(url.lower().startswith("https://"))

def extract_domain_length(parsed_url):
    """
    Return the length of the domain (netloc).
    """

    return len(parsed_url.netloc)

def extract_path_length(parsed_url):
    """
    Return the length of the URL path.
    """

    return len(parsed_url.path)

def extract_dot_count(url):
    """
    Count the number of dots in the URL.
    """

    return url.count(".")

def extract_digit_count(url):
    """
    Count numeric characters in the URL.
    """

    return sum(character.isdigit() for character in url)

def extract_hyphen_count(url):
    """
    Count hyphens in the URL.
    """

    return url.count("-")

def extract_special_character_count(url):
    """
    Count common special characters.
    """

    special_characters = "@?=&%_"

    return sum(url.count(character) for character in special_characters)

def extract_ip_address(parsed_url):
    """
    Check whether the URL uses an IP address instead of a domain.

    Returns
    -------
    int
        1 if the hostname is an IP address, otherwise 0.
    """

    hostname = parsed_url.hostname

    if hostname is None:
        return 0

    try:
        ipaddress.ip_address(hostname)
        return 1
    except ValueError:
        return 0

def extract_subdomain_count(parsed_url):
    """
    Count the number of subdomains.

    IP addresses are treated as having zero subdomains.

    Examples:
    google.com -> 0
    www.google.com -> 1
    login.mail.google.com -> 3
    """

    hostname = parsed_url.hostname

    if hostname is None:
        return 0
    
    # IP addresses do not have subdomains
    if extract_ip_address(parsed_url):
        return 0

    parts = hostname.split(".")

    if len(parts) <= 2:
        return 0

    return len(parts) - 2

def extract_keyword_count(url):
    """
    Count phishing-related keywords using token matching.
    """

    url = url.lower()

    # Split the URL into tokens
    tokens = re.split(r'[^a-zA-Z0-9]+', url)

    # Remove empty strings
    tokens = [token for token in tokens if token]

    matched = [
        keyword
        for keyword in SUSPICIOUS_KEYWORDS
        if keyword in tokens
    ]

    return len(matched)

def extract_url_shortener(parsed_url):
    """
    Check whether the URL belongs to a known URL shortening service.

    Returns
    -------
    int
        1 if the domain is a known URL shortener, otherwise 0.
    """

    hostname = parsed_url.hostname

    if hostname is None:
        return 0

    hostname = hostname.lower()

    return int(any(
        hostname == shortener or hostname.endswith("." + shortener)
        for shortener in URL_SHORTENERS
    ))

def extract_port_number(parsed_url):
    """
    Detect whether the URL explicitly specifies a port.

    Returns
    -------
    int
        1 if a port is explicitly specified, otherwise 0.
    """

    return int(parsed_url.port is not None)

def extract_query_parameter_count(parsed_url):
    """
    Count the number of query parameters in the URL.

    Example:
    ?id=1&token=abc

    returns 2
    """

    if not parsed_url.query:
        return 0

    return len(parsed_url.query.split("&"))

def extract_url_encoding_count(url):
    """
    Count URL-encoded character sequences.

    Examples:
    %20
    %2F
    %3A
    """

    return len(re.findall(r"%[0-9A-Fa-f]{2}", url))

def extract_entropy(url):
    """
    Calculate Shannon entropy of a URL.

    Higher entropy indicates a more random-looking URL.
    """

    if not url:
        return 0.0

    entropy = 0.0

    for character in set(url):
        probability = url.count(character) / len(url)
        entropy -= probability * math.log2(probability)

    return round(entropy, 4)

def extract_suspicious_tld(parsed_url):
    """
    Check whether the URL uses a suspicious top-level domain.

    Returns
    -------
    int
        1 if the TLD is in the suspicious list, otherwise 0.
    """

    hostname = parsed_url.hostname

    if hostname is None:
        return 0

    parts = hostname.lower().split(".")

    if len(parts) < 2:
        return 0

    tld = parts[-1]

    return int(tld in SUSPICIOUS_TLDS)

def extract_consecutive_special_character_count(url):
    """
    Count the maximum consecutive occurrence
    of suspicious special characters.
    """

    cleaned_url = re.sub(r"^https?://", "", url)

    matches = re.findall(r"[@?=&%_\-./]{2,}", cleaned_url)

    if not matches:
        return 0

    return max(len(match) for match in matches)

def extract_max_consecutive_digits(url):
    """
    Return the maximum number of consecutive digits
    appearing in the URL.
    """

    matches = re.findall(r"\d+", url)

    if not matches:
        return 0

    return max(len(match) for match in matches)

def extract_suspicious_character_ratio(url):
    """
    Return the ratio of suspicious characters to
    total URL length.
    """

    suspicious_characters = "@?=&%_-"

    count = sum(url.count(character) for character in suspicious_characters)

    if len(url) == 0:
        return 0.0

    return round(count / len(url), 4)

def _brand_matches_text(text):
    tokens = [
        token
        for token in re.split(r"[^a-zA-Z0-9]+", text.lower())
        if token
    ]

    return {
        brand
        for brand in BRAND_NAMES
        if brand in tokens
    }


def _root_domain(hostname):
    if not hostname:
        return ""

    extracted = tldextract.extract(hostname)

    if extracted.domain and extracted.suffix:
        return f"{extracted.domain}.{extracted.suffix}".lower()

    return extracted.domain.lower()


def extract_official_brand_domain(parsed_url):
    root_domain = _root_domain(parsed_url.hostname)

    return int(any(
        root_domain in domains
        for domains in OFFICIAL_BRAND_DOMAINS.values()
    ))


def extract_brand_in_hostname(parsed_url):
    hostname = parsed_url.hostname or ""
    return int(bool(_brand_matches_text(hostname)))


def extract_brand_in_path(parsed_url):
    return int(bool(_brand_matches_text(parsed_url.path)))


def extract_brand_in_query(parsed_url):
    return int(bool(_brand_matches_text(parsed_url.query)))


def extract_brand_domain_mismatch(parsed_url):
    hostname = parsed_url.hostname or ""
    root_domain = _root_domain(hostname)
    hostname_brands = _brand_matches_text(hostname)

    return int(any(
        root_domain not in OFFICIAL_BRAND_DOMAINS.get(brand, set())
        for brand in hostname_brands
    ))


def extract_brand_lookalike(parsed_url):
    root_label = _root_domain(parsed_url.hostname).split(".", 1)[0]

    for brand in BRAND_NAMES:
        if root_label == brand:
            continue

        if len(root_label) >= 4 and SequenceMatcher(
            None,
            root_label,
            brand,
        ).ratio() >= 0.8:
            return 1

    return 0

def extract_at_symbol_presence(url):
    """
    Detect whether the URL contains '@'.

    Returns
    -------
    int
        1 if '@' exists, otherwise 0.
    """

    return int("@" in url)

def extract_double_slash_in_path(parsed_url):
    """
    Detect whether the URL path contains a double slash.

    Returns
    -------
    int
        1 if the path contains "//", otherwise 0.
    """

    return int("//" in parsed_url.path)

def extract_slash_count(parsed_url):
    """
    Count the number of '/' characters in the URL path.
    """

    return parsed_url.path.count("/")

def find_suspicious_file_extension(parsed_url):
    """
    Return a suspicious file extension found at the end of the URL path.
    """

    path = parsed_url.path.lower()

    return next(
        (
            extension
            for extension in SUSPICIOUS_EXTENSIONS
            if path.endswith(extension)
        ),
        None,
    )

def extract_suspicious_file_extension(parsed_url):
    """
    Detect suspicious downloadable file extensions in the URL path.

    Returns
    -------
    int
        1 if a suspicious extension is present, otherwise 0.
    """

    return int(find_suspicious_file_extension(parsed_url) is not None)

def extract_fragment_presence(parsed_url):
    """
    Return 1 if the URL contains a fragment (#), otherwise 0.
    """

    return int(bool(parsed_url.fragment))

def extract_features(url):
    """
    Extract lexical features from a URL.
    """

    parsed = urlparse(url)

    features = {

        # URL Structure Features
        "url_length": extract_url_length(url),
        "domain_length": extract_domain_length(parsed),
        "path_length": extract_path_length(parsed),
        "slash_count": extract_slash_count(parsed),
        "double_slash_in_path": extract_double_slash_in_path(parsed),
        "suspicious_file_extension": extract_suspicious_file_extension(parsed),
        "subdomain_count": extract_subdomain_count(parsed),
        "query_parameter_count": extract_query_parameter_count(parsed),

        # Security Protocol Features
        "https": extract_https(url),
        "ip_address": extract_ip_address(parsed),

        # Character Count Features
        "dot_count": extract_dot_count(url),
        "digit_count": extract_digit_count(url),
        "max_consecutive_digits": extract_max_consecutive_digits(url),
        "hyphen_count": extract_hyphen_count(url),
        "special_character_count": extract_special_character_count(url),
        "at_symbol_presence": extract_at_symbol_presence(url),
        "suspicious_character_ratio": extract_suspicious_character_ratio(url),
        "url_encoding_count": extract_url_encoding_count(url),
        "entropy": extract_entropy(url),
        "consecutive_special_character_count": extract_consecutive_special_character_count(url),

        # Phishing Indicators
        "keyword_count": extract_keyword_count(url),
        "official_brand_domain": extract_official_brand_domain(parsed),
        "brand_in_hostname": extract_brand_in_hostname(parsed),
        "brand_in_path": extract_brand_in_path(parsed),
        "brand_in_query": extract_brand_in_query(parsed),
        "brand_domain_mismatch": extract_brand_domain_mismatch(parsed),
        "brand_lookalike": extract_brand_lookalike(parsed),
        "url_shortener": extract_url_shortener(parsed),
        "port_number": extract_port_number(parsed),
        "suspicious_tld": extract_suspicious_tld(parsed),
        "fragment_present": extract_fragment_presence(parsed),    
    }

    return features
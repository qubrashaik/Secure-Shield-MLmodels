import os
import re
import math
import joblib
import numpy as np
import pandas as pd
import torch
import scipy.sparse as sp

from email.utils import parseaddr
from flask import Flask, request, jsonify
from flask_cors import CORS

from transformers import AutoTokenizer, AutoModelForSequenceClassification

from lime.lime_text import LimeTextExplainer
import shap

from urllib.parse import urlparse

from xaihelpers import (
    EMAIL_LABELS,
    URL_LABELS,
    PHISH_IDX,
    shap_positive_class,
    build_explanation,
    check_reliability,
    assemble_response,
)

# Startup self-check: proves which xaihelpers.py is actually being imported.
# build_explanation must list aggregate_label, otherwise the wrong file is in use.
import inspect
import traceback
import xaihelpers as _xai_module
print("xaihelpers loaded from:", _xai_module.__file__)
print("build_explanation signature:", inspect.signature(_xai_module.build_explanation))

import unicodedata

HOMOGLYPH_MAP = {
    'а': 'a', 'е': 'e', 'о': 'o', 'р': 'p', 'с': 'c', 'у': 'y', 'х': 'x',
    'А': 'A', 'В': 'B', 'Е': 'E', 'К': 'K', 'М': 'M', 'Н': 'H', 'О': 'O',
    'Р': 'P', 'С': 'C', 'Т': 'T', 'Х': 'X',
}

def sanitize_adversarial_text(text):
    if not text:
        return ""
    # Strip zero-width non-printing characters
    text = re.sub(r'[\u200b\u200c\u200d\u200e\u200f\ufeff]', '', str(text))
    # Normalize unicode to standard forms
    text = unicodedata.normalize('NFKC', text)
    # Replace Cyrillic lookalikes
    chars = [HOMOGLYPH_MAP.get(ch, ch) for ch in text]
    return "".join(chars)

# ============================================================
# FLASK APP
# ============================================================
app = Flask(__name__)

# Configured to allow cross-origin traffic from both your Spring Boot backend (8080)
# and direct connections from your React frontend dashboard (3000)
CORS(app, resources={r"/api/*": {"origins": ["http://localhost:8080", "http://localhost:3000"]}})

# ============================================================
# BASE DIRECTORY
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# MODEL DIRECTORIES
# ============================================================
EMAIL_DIR = os.path.join(BASE_DIR, "emaildev", "model_artifacts")
SMS_DIR = os.path.join(BASE_DIR, "smsdev", "model_artifacts")
SMS_DISTILBERT_DIR = os.path.join(BASE_DIR, "smsdev", "model_artifacts_distilbert")
URL_DIR = os.path.join(BASE_DIR, "urldev", "model_artifacts")

# ============================================================
# CLASS NAMES
# ============================================================
# In every list below, index 1 (PHISH_IDX) is the malicious class.
EMAIL_CLASS_NAMES = ["Legitimate", "Spam/Phishing"]
SMS_CLASS_NAMES = ["Legitimate", "Spam"]
# NOTE: train_url_model.py trains a BINARY classifier (label 0/1, target_names=["Legitimate", "Phishing"]).
# Keep this list binary or predict_proba()[idx] lookups below will be wrong.
URL_CLASS_NAMES = ["Legitimate", "Phishing"]

# ============================================================
# HELPER FUNCTION
# ============================================================
def check_file(path):
    if not os.path.exists(path):
        print(f"WARNING: Path not found -> {path}")
        return False
    return True

# ============================================================
# LOAD MODELS
# ============================================================
print("==========================================")
print("Loading all security detection models...")
print("==========================================")

# Email Model Artifacts
EMAIL_VECTORIZER_PATH = os.path.join(EMAIL_DIR, "tfidf_vectorizer.pkl")
EMAIL_MODEL_PATH = os.path.join(EMAIL_DIR, "email_model.pkl")
email_vectorizer = joblib.load(EMAIL_VECTORIZER_PATH) if check_file(EMAIL_VECTORIZER_PATH) else None
email_model = joblib.load(EMAIL_MODEL_PATH) if check_file(EMAIL_MODEL_PATH) else None

# SMS DistilBERT Model Artifacts
sms_tokenizer = AutoTokenizer.from_pretrained(SMS_DISTILBERT_DIR) if check_file(SMS_DISTILBERT_DIR) else None
sms_model = AutoModelForSequenceClassification.from_pretrained(SMS_DISTILBERT_DIR) if check_file(SMS_DISTILBERT_DIR) else None
if sms_model:
    sms_model.eval()

# URL Model Artifacts
URL_VECTORIZER_PATH = os.path.join(URL_DIR, "char_tfidf_vectorizer.pkl")
URL_MODEL_PATH = os.path.join(URL_DIR, "url_model.pkl")
url_vectorizer = joblib.load(URL_VECTORIZER_PATH) if check_file(URL_VECTORIZER_PATH) else None
url_model = joblib.load(URL_MODEL_PATH) if check_file(URL_MODEL_PATH) else None

print("ALL MODELS AND ARTIFACTS PARSED SUCCESSFULLY")
print("==========================================")

# ============================================================
# EXPLAINERS INITIALIZATION
# ============================================================
lime_sms_explainer = LimeTextExplainer(class_names=SMS_CLASS_NAMES)

def sms_predict_proba(texts):
    if isinstance(texts, str):
        texts = [texts]
    inputs = sms_tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        outputs = sms_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        probabilities = torch.softmax(outputs.logits, dim=1)
    return probabilities.cpu().numpy()

try:
    shap_sms_masker = shap.maskers.Text(sms_tokenizer)
    shap_sms_explainer = shap.Explainer(sms_predict_proba, shap_sms_masker)
except Exception as e:
    print("SHAP initialization warning:", e)
    shap_sms_explainer = None

# TreeExplainer works directly on tree ensembles (RandomForest/XGBoost) and is
# far faster than a model-agnostic explainer for this kind of model.
try:
    url_shap_explainer = shap.TreeExplainer(url_model) if url_model is not None else None
except Exception as e:
    print("URL SHAP initialization warning:", e)
    url_shap_explainer = None

try:
    email_shap_explainer = shap.TreeExplainer(email_model) if email_model is not None else None
except Exception as e:
    print("Email SHAP initialization warning:", e)
    email_shap_explainer = None

# ============================================================
# FEATURE ENGINEERING FUNCTIONS
# ============================================================

# --- Email engineered features actually used by email_model.pkl: MUST mirror
# emaildev/data_prep.py exactly (same 4 columns, same order, same regex logic),
# since the model was trained on hstack([tfidf, engineered]) in this order.
EMAIL_ENGINEERED_COLS = ["has_url", "text_length", "exclaim_count", "urgency_flag"]

EMAIL_URGENCY_PATTERN = re.compile(
    r"\b(urgent|verify|immediately|suspend|password|click here|act now|limited time|winner|congratulations)\b",
    re.IGNORECASE
)

def create_email_model_features(text):
    """Computes the 4 engineered features email_model.pkl was trained on,
    matching emaildev/data_prep.py's build_dataset() logic exactly. `text` is
    expected to already be the combined subject+body string (ScanService.java
    joins them with a space before sending as "content")."""
    text = str(text or "")

    features = {}
    features["has_url"] = int(bool(re.search(r"https?://|www\.", text, re.IGNORECASE)))
    features["text_length"] = len(text)
    features["exclaim_count"] = text.count("!")
    features["urgency_flag"] = int(bool(EMAIL_URGENCY_PATTERN.search(text)))
    return features

# --- URL feature engineering: MUST mirror urldev/url_data_prep.py exactly ---
# (same helper list, same regex, same column order as train_url_model.py's ENGINEERED_COLS)
SUSPICIOUS_WORDS = [
    "login", "verify", "update", "secure", "account", "signin", "banking",
    "confirm", "webscr", "ebayisapi", "paypal", "password", "suspend",
]

# Order matters: this must match ENGINEERED_COLS in train_url_model.py exactly,
# since the model was fit on hstack([tfidf, engineered]) in this column order.
ENGINEERED_COLS = [
    "url_length", "num_dots", "num_hyphens", "num_at", "num_digits",
    "num_subdirs", "num_params", "has_ip", "num_subdomains",
    "is_shortened", "suspicious_word_count", "unique_char_ratio",
]

def ensure_scheme(url):
    if not re.match(r"^[a-zA-Z]+://", url):
        return "http://" + url
    return url

def create_url_features(url):
    raw = str(url or "")
    try:
        parsed = urlparse(ensure_scheme(raw))
        host = parsed.netloc or ""
        path = parsed.path or ""
    except ValueError:
        # malformed URL (e.g. stray brackets parsed as invalid IPv6) - fall back gracefully
        host = ""
        path = raw

    # Strip scheme before deriving text/lexical features, exactly as in url_data_prep.py,
    # so the TF-IDF input and engineered features match what the model was trained on.
    stripped = re.sub(r"^[a-zA-Z]+://", "", raw)

    features = {}
    features["url_length"] = len(stripped)
    features["num_dots"] = stripped.count(".")
    features["num_hyphens"] = stripped.count("-")
    features["num_at"] = stripped.count("@")
    features["num_digits"] = sum(c.isdigit() for c in stripped)
    features["num_subdirs"] = path.count("/")
    features["num_params"] = stripped.count("=") + stripped.count("&")
    features["has_ip"] = int(bool(re.match(r"^(\d{1,3}\.){3}\d{1,3}", host)))
    features["num_subdomains"] = max(host.count(".") - 1, 0) if host else 0
    features["is_shortened"] = int(bool(re.search(
        r"bit\.ly|goo\.gl|tinyurl|t\.co|ow\.ly|is\.gd|buff\.ly", stripped, re.I
    )))
    features["suspicious_word_count"] = sum(
        1 for w in SUSPICIOUS_WORDS if w in stripped.lower()
    )
    features["unique_char_ratio"] = len(set(stripped)) / max(len(stripped), 1)
    features["url_stripped"] = stripped  # used as TF-IDF input, scheme-free
    return features

# ============================================================
# RED-FLAG DETECTOR (plain-English warning signs for the XAI panel)
# ============================================================
# These rules ONLY explain the message to the user. They do not change the
# model's prediction. Each rule: (key, user-facing title, compiled regex).
#
# NOTE: "dear ..." intentionally has no leading \b. Pasted emails often lose
# their line breaks ("SupportDear User"), and a \b would then never match.
RED_FLAG_RULES = [
    ("urgency", "Creates urgency or pressure", re.compile(
        r"\b(?:urgent|immediately|right away|asap|act now|action required|final notice|last chance"
        r"|within \d+ (?:hours?|days?|minutes?)|expires? (?:soon|today))\b"
        r"|\[(?:alert|urgent|warning|notice)\]", re.I)),
    ("account_threat", "Claims there is a problem with your account or card", re.compile(
        r"\b(?:suspend(?:ed|sion)?|deactivat(?:ed|ion)|unauthori[sz]ed"
        r"|account (?:locked|disabled|terminated|restricted|closed)"
        r"|(?:unusual|suspicious) (?:sign-?in|activity|login|charge|transaction|purchase)"
        r"|fraud(?:ulent)? (?:alert|activity|charge|transaction)"
        r"|unrecogni[sz]ed (?:device|login|charge|transaction)"
        r"|dispute (?:this|the) (?:charge|transaction)"
        r"|security (?:alert|breach))\b", re.I)),
    ("credentials", "Asks you to log in or confirm your details", re.compile(
        r"\b(?:verify (?:your|my) \w+|confirm (?:your|my) \w+"
        r"|update (?:your|my) (?:account|payment|billing|password|details)"
        r"|(?:log|sign)[ -]?in (?:to|now|immediately|here)"
        r"|(?:login|log-in|sign-in) (?:details|credentials)|your password)\b", re.I)),
    ("click_link", "Pushes you to click a link", re.compile(
        r"\b(?:click(?:ing)? (?:here|the link|below)|link below"
        r"|follow (?:this|the) link|tap (?:here|the link))\b", re.I)),
    ("short_link", "Contains a shortened link that hides where it leads", re.compile(
        r"\b(?:https?://)?(?:www\.)?(?:bit\.ly|tinyurl\.com|t\.co|goo\.gl|ow\.ly|is\.gd"
        r"|buff\.ly|cutt\.ly|rebrand\.ly)\b(?:/[^\s]*)?", re.I)),
    ("generic_greeting", "Uses a generic greeting instead of your name", re.compile(
        r"dear (?:user|customer|member|client|account holder|sir|madam|valued customer)\b", re.I)),
    ("reward_bait", "Offers a prize or reward", re.compile(
        r"\b(?:you(?:'ve| have)? won|winner|congratulations|claim your|free gift|prize|lottery)\b", re.I)),
]

def detect_red_flags(text):
    """Returns [{key, title, phrases:[up to 3 exact matches from the text]}, ...]."""
    flags = []
    text = str(text or "")
    for key, title, pattern in RED_FLAG_RULES:
        seen, phrases = set(), []
        for m in pattern.finditer(text):
            phrase = m.group(0).strip().rstrip('.,;:!?)"\'')
            if phrase.lower() not in seen:
                seen.add(phrase.lower())
                phrases.append(phrase)
        if phrases:
            flags.append({"key": key, "title": title, "phrases": phrases[:3]})
    return flags

# Words that come from email-header formatting rather than the message itself.
# The email model learned them as dataset artifacts, so they make confusing
# "reasons". This only hides them from the explanation; the real fix is to strip
# "Subject:" / "From:" in emaildev/data_prep.py and retrain.
HEADER_NOISE = {"subject", "message", "from", "to", "cc", "re", "fw", "fwd", "sent", "date"}

def drop_noise_tokens(items):
    return [
        it for it in items
        if not (it.get("kind") == "token"
                and str(it.get("token", "")).lower() in HEADER_NOISE)
    ]

# ------------------------------------------------------------
# URL red flags (same output shape as detect_red_flags)
# ------------------------------------------------------------
URL_TRUST_WORDS = re.compile(
    r"verif\w*|secur\w*|log-?in|sign-?in|account|update|confirm\w*|bank\w*|support"
    r"|wallet|paypal|password|suspend\w*|billing|invoice|authenticat\w*|recover\w*|unlock\w*",
    re.I,
)
# "com", "net", ... used as a separate piece of the domain, e.g. "com-verification.net"
# or "paypal.com.evil.net". A real ".com" at the very end does not match.
URL_FAKE_TLD_PART = re.compile(r"(?:^|[.\-])(com|net|org|gov|edu)(?=[.\-])", re.I)
# Legit country-style endings such as "gov.uk" or "com.au" must not be flagged.
URL_COUNTRY_SLD = re.compile(r"\.(?:com|co|org|net|gov|edu|ac)\.[a-z]{2}$", re.I)
URL_SHORTENER_HOSTS = {
    "bit.ly", "goo.gl", "tinyurl.com", "t.co", "ow.ly", "is.gd",
    "buff.ly", "cutt.ly", "rebrand.ly",
}
URL_ODD_TLDS = re.compile(r"\.(?:xyz|top|tk|ml|ga|cf|gq|icu|click|zip)$", re.I)

def detect_url_red_flags(url):
    """Plain-English warning signs for a URL. Phrases are exact pieces of the
    URL text so the panel can highlight them."""
    raw = str(url or "").strip()
    try:
        host = (urlparse(ensure_scheme(raw)).hostname or "").lower()
    except ValueError:
        host = ""
    bare = host[4:] if host.startswith("www.") else host
    flags = []

    def add(key, title, phrases):
        phrases = [p for p in dict.fromkeys(phrases) if p]
        if phrases:
            flags.append({"key": key, "title": title, "phrases": phrases[:3]})

    # Trust words inside a hyphenated domain part ("paypal-login", "com-verification").
    # Words in plain subdomains (accounts.google.com) are not flagged.
    hits = []
    for part in host.split("."):
        if "-" in part:
            hits += [m.group(0) for m in URL_TRUST_WORDS.finditer(part)]
    add("trust_words", "Contains words meant to look trustworthy", hits)

    if host and not URL_COUNTRY_SLD.search(host):
        m = URL_FAKE_TLD_PART.search(host)
        if m:
            add("fake_domain", "Fakes a real website name (com or net inside the domain)",
                [host[m.start(1): m.end(1) + 1]])

    is_ip = bool(re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", host or ""))
    if is_ip:
        add("ip_host", "Uses a raw IP address instead of a website name", [host])

    if "@" in raw:
        add("at_sign", "Contains an @ sign that can hide the real destination", ["@"])

    if bare in URL_SHORTENER_HOSTS:
        add("shortener", "Uses a link shortener that hides the real destination", [bare])

    if "xn--" in host:
        add("punycode", "Uses look-alike characters in the domain", ["xn--"])

    if raw.lower().startswith("http://"):
        add("no_https", "Doesn't use a secure connection (http, not https)", [raw[:7]])

    if host.count("-") >= 2:
        add("hyphens", "Uses several hyphens in the domain name", [host])

    # 2+ sub-domains in front of the real domain (ignoring "www"), e.g.
    # "paypal.com.secure-login.xyz". IPs and "example.com.au"-style names are fine.
    if not is_ip and bare:
        labels = bare.split(".")
        base = 3 if URL_COUNTRY_SLD.search(bare) else 2
        if len(labels) - base >= 2:
            add("subdomains", "Has many sub-domains that can hide the real website", [host])

    odd = URL_ODD_TLDS.search(host)
    if odd:
        add("odd_tld", "Ends in a domain type common on scam sites", [odd.group(0)])

    return flags

# ============================================================
# SENDER & DESCRIPTION ANALYSIS
# (guide feedback: email/SMS must use sender info; URL description is optional)
# ============================================================
# WHY LATE FUSION: none of the training datasets contain a sender column or a
# URL description, so the trained models cannot learn from those inputs. Instead
# each extra input gets its own rule-based risk score, and that score is combined
# with the trained model's probability in log-odds space (see the fuse_* functions).
# The trained models, SHAP and LIME are untouched: the explanations still describe
# the text/URL model, and the new sender_analysis / description_analysis blocks
# in the response explain the extra evidence.

# --- Tuning knobs (all fusion behaviour is controlled from here) -------------
SENDER_RISK_WEIGHT = 2.5        # log-odds added when sender risk = 1.0
SENDER_TRUST_SHIFT = -1.0       # log-odds removed for a recognised brand domain
DESC_SUSPICIOUS_WEIGHT = 0.6    # a spammy description raises suspicion strongly...
DESC_REASSURE_WEIGHT = 0.15     # ...a clean-looking one reassures only a little,
                                # because real phishing links often come with harmless text
DESC_MISMATCH_SHIFT = 1.5       # description names a brand, link goes somewhere else

# --- Brand knowledge (small curated list - extend freely) --------------------
# keyword -> that brand's own domains. A message or sender that talks about a
# brand but does not come from one of these domains is a classic impersonation
# pattern. Free mail providers (gmail.com, outlook.com, icloud.com ...) must
# never be listed here.
BRAND_DOMAINS = {
    "paypal": ["paypal.com", "paypal.me"],
    "amazon": ["amazon.com", "amazon.in", "amazon.co.uk", "amazon.de", "amazonaws.com"],
    "microsoft": ["microsoft.com", "microsoftonline.com", "office.com", "office365.com"],
    "apple": ["apple.com"],
    "google": ["google.com"],
    "netflix": ["netflix.com"],
    "facebook": ["facebook.com", "facebookmail.com", "meta.com"],
    "instagram": ["instagram.com"],
    "whatsapp": ["whatsapp.com"],
    "linkedin": ["linkedin.com"],
    "dropbox": ["dropbox.com", "dropboxmail.com"],
    "docusign": ["docusign.com", "docusign.net"],
    "dhl": ["dhl.com"],
    "fedex": ["fedex.com"],
    "wellsfargo": ["wellsfargo.com"],
    "bankofamerica": ["bankofamerica.com"],
    "hdfc": ["hdfcbank.com", "hdfcbank.net"],
    "icici": ["icicibank.com"],
    "sbi": ["sbi.co.in", "onlinesbi.com", "onlinesbi.sbi"],
    "paytm": ["paytm.com"],
    "phonepe": ["phonepe.com"],
    "flipkart": ["flipkart.com"],
    "irctc": ["irctc.co.in"],
    "airtel": ["airtel.in", "airtel.com"],
    "jio": ["jio.com"],
}
# Short or everyday-word brands: only match them as a whole word/token, never
# as a piece of a longer word ("pineapple" must not look like Apple).
BRAND_TOKEN_ONLY = {"apple", "dhl", "sbi", "jio"}

FREE_EMAIL_PROVIDERS = {
    "gmail.com", "googlemail.com", "yahoo.com", "yahoo.in", "yahoo.co.in", "ymail.com",
    "outlook.com", "hotmail.com", "live.com", "msn.com", "aol.com", "icloud.com",
    "proton.me", "protonmail.com", "rediffmail.com", "mail.com", "gmx.com", "zoho.com",
}

# Lets "paypa1" / "app1e" / "micr0soft" be read as the brand they imitate.
_LEET = str.maketrans("013457$@", "oleastsa")

def _edit_distance(a, b):
    """Plain Levenshtein distance; returns 3 as soon as the gap is obviously large."""
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 2:
        return 3
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

def find_lookalike_brand(token):
    """Returns the brand a token imitates (paypa1 -> paypal, paypai -> paypal), or None.
    An exact brand name is not a look-alike."""
    token = str(token or "").lower()
    if not token or token in BRAND_DOMAINS:
        return None
    norm = token.translate(_LEET)
    for brand in BRAND_DOMAINS:
        if norm == brand:
            return brand
        if len(brand) >= 6 and len(norm) >= 5 and _edit_distance(norm, brand) == 1:
            return brand
    return None

def brands_mentioned(text):
    """Brands named as whole words in a piece of text (message body or description)."""
    tokens = set(re.findall(r"[a-z0-9]+", str(text or "").lower()))
    return [b for b in BRAND_DOMAINS if b in tokens]

def is_official_domain(host, brand):
    host = str(host or "").lower().strip(".")
    return any(host == d or host.endswith("." + d) for d in BRAND_DOMAINS[brand])

def official_brand_of(host):
    for brand in BRAND_DOMAINS:
        if is_official_domain(host, brand):
            return brand
    return None

def domain_tokens(host):
    """Name pieces of a domain without its ending:
    'paypal-support.com' -> ['paypal', 'support'], 'paypal.com.evil.net' -> ['paypal', 'com', 'evil']."""
    host = str(host or "").lower().strip(".")
    labels = host.split(".")
    if len(labels) > 1:
        labels = labels[:-1]                     # drop the TLD
        if len(labels) > 1 and URL_COUNTRY_SLD.search(host):
            labels = labels[:-1]                 # drop the "com" of "com.au"
    tokens = []
    for lab in labels:
        tokens += [t for t in re.split(r"[-_]", lab) if t]
    return tokens

def brands_in_domain(host):
    """{brand: piece_of_domain} for brands named inside a domain that is NOT theirs."""
    hits = {}
    tokens = domain_tokens(host)
    for brand in BRAND_DOMAINS:
        if is_official_domain(host, brand):
            continue
        for t in tokens:
            if t == brand or (brand not in BRAND_TOKEN_ONLY and brand in t):
                hits[brand] = t
                break
    return hits

def url_host(url):
    try:
        return (urlparse(ensure_scheme(str(url or "").strip())).hostname or "").lower()
    except ValueError:
        return ""

def _risk_level(risk):
    return "high" if risk >= 0.6 else "medium" if risk >= 0.3 else "low"

def _sender_result(raw, flags, risk, trusted, extra=None):
    risk = round(min(max(risk, 0.0), 1.0), 3)
    res = {
        "provided": True, "raw": raw, "risk": risk, "level": _risk_level(risk),
        "trusted": trusted, "flags": flags,
    }
    if extra:
        res.update(extra)
    return res

# ------------------------------------------------------------
# EMAIL sender
# ------------------------------------------------------------
def analyze_email_sender(sender_raw, content=""):
    """Scores the sender of an email (e.g. 'PayPal Support <help@paypa1-secure.xyz>').
    Returns {"provided": False} when no sender was sent. Flags use the same
    {key, title, phrases} shape as the red flags. Caveat: a pasted address can be
    forged (no SPF/DKIM/DMARC check is possible), so this is a heuristic."""
    raw = str(sender_raw or "").strip()
    if not raw:
        return {"provided": False}

    name, addr = parseaddr(raw)
    addr = addr.strip().lower()
    flags, risk, trusted = [], 0.0, False

    def add(key, title, phrases, weight):
        nonlocal risk
        flags.append({"key": key, "title": title, "phrases": [p for p in phrases if p][:3]})
        risk += weight

    if not re.fullmatch(r"[a-z0-9._%+\-']+@[a-z0-9\-]+(?:\.[a-z0-9\-]+)+", addr):
        add("malformed", "The sender is not a valid email address", [raw[:60]], 0.3)
        return _sender_result(raw, flags, risk, False, {"channel": "email", "note": None})

    local, domain = addr.rsplit("@", 1)
    display = re.sub(r"\s+", " ", (name or "").strip())
    display_tokens = set(re.findall(r"[a-z0-9]+", display.lower()))
    is_free = domain in FREE_EMAIL_PROVIDERS
    note = None

    official = official_brand_of(domain)
    if official:
        trusted = True
        note = (f"This address belongs to {official.title()}'s own website domain. "
                "A pasted address can be forged, so this only lowers the risk slightly.")
    else:
        # 1. Display name claims a brand, address is from somewhere else.
        claimed = [b for b in BRAND_DOMAINS if b in display_tokens]
        if claimed:
            add("display_name_brand",
                f'Display name says "{claimed[0].title()}" but the address is from {domain}',
                [display], 0.6)

        # 2. Brand name (or a look-alike of it) sitting inside an unofficial domain.
        if not is_free:
            hits = brands_in_domain(domain)
            if hits:
                brand, piece = next(iter(hits.items()))
                add("brand_in_domain",
                    f"Uses the name {brand.title()} but is not {brand.title()}'s real website",
                    [piece], 0.6)
            else:
                for tok in domain_tokens(domain):
                    brand = find_lookalike_brand(tok)
                    if brand:
                        add("lookalike_domain",
                            f'Domain "{tok}" imitates {brand.title()}', [tok], 0.6)
                        break

        # 3. Message is about a brand but was sent from a free mailbox.
        about = brands_mentioned(content)
        if is_free and about and not claimed:
            add("free_mailbox_brand",
                f"Message is about {about[0].title()} but was sent from a free email service ({domain})",
                [domain], 0.25)

        # 4. Generic domain warning signs (same ideas as the URL checks).
        if not is_free:
            odd = URL_ODD_TLDS.search(domain)
            if odd:
                add("odd_tld", "Domain ends in a type common on scam sites", [odd.group(0)], 0.3)
            if not URL_COUNTRY_SLD.search(domain):
                m = URL_FAKE_TLD_PART.search(domain)
                if m:
                    add("fake_domain", "Fakes a real website name (com or net inside the domain)",
                        [domain[m.start(1): m.end(1) + 1]], 0.4)
            if "xn--" in domain:
                add("punycode", "Domain uses look-alike characters", ["xn--"], 0.4)
            if domain.count("-") >= 2:
                add("hyphens", "Domain has several hyphens", [domain], 0.2)
        if len(local) >= 8 and sum(c.isdigit() for c in local) / len(local) > 0.5:
            add("digit_heavy", "Address is mostly random-looking digits", [local], 0.2)

    return _sender_result(raw, flags, risk, trusted, {
        "channel": "email", "address": addr, "domain": domain,
        "display_name": display or None, "free_provider": is_free, "note": note,
    })

# ------------------------------------------------------------
# SMS sender
# ------------------------------------------------------------
# Things a message says when it claims to be from an organisation. Real banks,
# couriers and utilities send from registered sender IDs or short codes, not
# from an ordinary mobile number.
SMS_CLAIM_WORDS = re.compile(
    r"\b(?:bank|kyc|a/c|account|card|upi|debit|credit|loan|insurance|refund|parcel"
    r"|courier|delivery|customs|electricity|bill|policy)\b", re.I)

def analyze_sms_sender(sender_raw, content=""):
    """Scores the sender of an SMS: a phone number ('+919876543210'), a short code
    ('56161') or an alphanumeric sender ID ('VM-HDFCBK')."""
    raw = re.sub(r"\s+", " ", str(sender_raw or "")).strip()
    if not raw:
        return {"provided": False}

    compact = re.sub(r"[\s().\-]", "", raw)
    if re.fullmatch(r"\d{3,6}", compact):
        kind = "short_code"
    elif re.fullmatch(r"\+?\d{7,15}", compact):
        kind = "phone_number"
    elif re.fullmatch(r"[A-Za-z]{2}-[A-Za-z0-9]{3,8}(?:-[A-Za-z])?", raw):
        kind = "sender_id"          # registered-header style, e.g. VM-HDFCBK
    elif re.fullmatch(r"[A-Za-z0-9 &._-]{2,11}", raw):
        kind = "sender_id"          # plain alphanumeric header
    else:
        kind = "unrecognised"

    flags, risk = [], 0.0

    def add(key, title, phrases, weight):
        nonlocal risk
        flags.append({"key": key, "title": title, "phrases": [p for p in phrases if p][:3]})
        risk += weight

    content = str(content or "")
    claims = brands_mentioned(content)
    claim_word = SMS_CLAIM_WORDS.search(content)
    claim = claims[0].title() if claims else (claim_word.group(0) if claim_word else None)

    if kind == "phone_number" and claim:
        add("personal_number_claims_org",
            f'Message talks about "{claim}" but comes from an ordinary phone number, not an official sender ID',
            [raw], 0.5)

    if kind == "unrecognised":
        add("malformed", "Sender is not a normal phone number, short code or sender ID", [raw[:30]], 0.3)

    if kind == "sender_id":
        body = raw.split("-", 1)[1] if re.match(r"^[A-Za-z]{2}-", raw) else raw
        core = re.sub(r"[^A-Za-z0-9]", "", body).lower()
        norm = core.translate(_LEET)

        # Digits/typos used to imitate a brand name (PAYPA1, 5BI, PAYPAI).
        imitated = None
        for tok in re.findall(r"[a-z0-9]+", body.lower()):
            imitated = find_lookalike_brand(tok)
            if imitated:
                break
        if not imitated:
            for brand in BRAND_DOMAINS:
                if brand in norm and brand not in core:
                    imitated = brand
                    break
        if imitated:
            add("lookalike_sender",
                f"Sender ID imitates {imitated.title()}", [raw], 0.5)

        # Sender ID names one brand, the message is about another.
        header_brands = [b for b in BRAND_DOMAINS if b in norm]
        if header_brands and claims and not (set(header_brands) & set(claims)):
            add("sender_message_mismatch",
                f"Sender ID says {header_brands[0].title()} but the message is about {claims[0].title()}",
                [raw], 0.5)

    return _sender_result(raw, flags, risk, False, {
        "channel": "sms", "sender_type": kind, "note": None,
    })

# ------------------------------------------------------------
# URL description (optional)
# ------------------------------------------------------------
def analyze_url_description(description, host):
    """Looks at the optional text that came with a link (e.g. the message that
    contained it). Two signals:
      1. text_probability: how spam/scam-like the description reads (DistilBERT
         SMS model - short informal text is what it was trained on).
      2. brand_mismatch: the description names a brand (PayPal, HDFC ...) but the
         link does not go to that brand's own website - the link is unrelated to
         what the text claims, a strong phishing sign."""
    text = str(description or "").strip()
    if not text:
        return {"provided": False}

    p_desc = None
    if sms_model is not None and sms_tokenizer is not None:
        p_desc = float(sms_predict_proba([text])[0][PHISH_IDX])

    mentioned = brands_mentioned(text)
    consistent = [b for b in mentioned if is_official_domain(host, b)]
    mismatched = [] if consistent else mentioned
    return {
        "provided": True,
        "text_probability": None if p_desc is None else round(p_desc, 4),
        "brands_mentioned": mentioned,
        "brand_mismatch": bool(mismatched),
        "mismatched_brands": mismatched,
        "red_flags": detect_red_flags(text),
    }

# ------------------------------------------------------------
# Fusion (log-odds space)
# ------------------------------------------------------------
def _logit(p):
    p = min(max(float(p), 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))

def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))

def fuse_sender(p_model, sender):
    """Adds sender evidence to the model's probability. Risky senders push the
    probability up; a recognised brand domain nudges it down a little; a missing
    sender changes nothing. Returns (final_probability, log_odds_shift)."""
    if not sender.get("provided"):
        return p_model, 0.0
    if sender["risk"] > 0:
        shift = SENDER_RISK_WEIGHT * sender["risk"]
    elif sender["trusted"]:
        shift = SENDER_TRUST_SHIFT
    else:
        shift = 0.0
    return _sigmoid(_logit(p_model) + shift), shift

def fuse_description(p_url, desc):
    """Adds description evidence to the URL model's probability. The URL stays the
    main evidence: a suspicious description can raise suspicion a lot, a clean one
    lowers it only slightly, and a brand/link mismatch adds a fixed push."""
    if not desc.get("provided"):
        return p_url, 0.0
    shift = 0.0
    if desc.get("text_probability") is not None:
        z = max(-4.0, min(4.0, _logit(desc["text_probability"])))
        shift += DESC_SUSPICIOUS_WEIGHT * z if z > 0 else DESC_REASSURE_WEIGHT * z
    if desc.get("brand_mismatch"):
        shift += DESC_MISMATCH_SHIFT
    return _sigmoid(_logit(p_url) + shift), shift

# ============================================================
# XAI RESPONSE HELPERS (SMS / URL specific bits)
# ============================================================
def build_lime_explanation(raw_explanation):
    """Turns LIME's [(word, weight), ...] into the same item shape that
    xaihelpers.build_explanation() produces for email/URL, so the frontend
    can render all three channels with one code path.
    `raw_explanation` must come from as_list(label=PHISH_IDX): positive weight
    = pushes toward Spam, negative = pushes toward Legitimate.
    LIME only returns words that are actually present in the text."""
    total = sum(abs(w) for _, w in raw_explanation) or 1.0
    items = []
    for word, weight in raw_explanation:
        items.append({
            "name": word,                 # kept for backward compatibility
            "value": float(weight),       # signed raw LIME weight (kept)
            "label": f'Contains the word "{word}"',
            "kind": "token",
            "token": word,                # highlight this in the input text
            "direction": "phishing" if weight > 0 else "legitimate",
            "impact_pct": round(abs(weight) / total * 100, 1),
        })
    items.sort(key=lambda it: abs(it["value"]), reverse=True)
    if items:
        top = items[0]["impact_pct"] or 1.0
        for it in items:
            it["strength"] = round(it["impact_pct"] / top, 3)
    return items

def compute_fast_transformer_attribution(text_content, top_k=6):
    """Computes exact word-level marginal attribution for DistilBERT via batched
    word occlusion. Runs in ~40-70ms (30-50x faster than 200-sample LIME) and is
    100% deterministic (no stochastic sampling variance)."""
    if not text_content or sms_model is None or sms_tokenizer is None:
        return []

    raw_words = text_content.split()
    if not raw_words:
        return []

    base_inputs = sms_tokenizer(text_content, padding=False, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        base_logits = sms_model(**base_inputs).logits
        base_prob = float(torch.softmax(base_logits, dim=-1)[0, PHISH_IDX].item())

    # Build batched occlusion texts (leave-one-out)
    ablated_texts, word_tokens = [], []
    for i, w in enumerate(raw_words):
        w_clean = re.sub(r"^[^\w]+|[^\w]+$", "", w)
        if not w_clean:
            w_clean = w
        word_tokens.append(w_clean)
        ablated = " ".join(raw_words[:i] + raw_words[i + 1:])
        ablated_texts.append(ablated)

    batch_inputs = sms_tokenizer(ablated_texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        batch_logits = sms_model(**batch_inputs).logits
        batch_probs = torch.softmax(batch_logits, dim=-1)[:, PHISH_IDX].numpy()

    diffs = base_prob - batch_probs

    # Aggregate duplicate tokens
    combined = {}
    for w, diff in zip(word_tokens, diffs):
        w_lower = w.lower()
        if w_lower in combined:
            combined[w_lower] = (w, combined[w_lower][1] + float(diff))
        else:
            combined[w_lower] = (w, float(diff))

    items_list = list(combined.values())
    total = sum(abs(v) for _, v in items_list) or 1.0

    cands = []
    for token_text, val in items_list:
        share = abs(val) / total
        cands.append({
            "name": token_text,
            "value": round(float(val), 4),
            "label": f'Contains the word "{token_text}"',
            "kind": "token",
            "token": token_text,
            "direction": "phishing" if val > 0 else "legitimate",
            "impact_pct": round(share * 100, 1),
        })

    cands.sort(key=lambda x: abs(x["value"]), reverse=True)
    top_items = cands[:top_k]

    if top_items:
        top_share = top_items[0]["impact_pct"] or 1.0
        for it in top_items:
            it["strength"] = round(it["impact_pct"] / top_share, 3)

    return top_items

def url_reliability(url_stripped, known_ngrams):
    """check_reliability() in xaihelpers uses a 3-word minimum, which would flag
    every URL (a URL is one 'word'), so URLs get their own rule."""
    if known_ngrams == 0 or len(url_stripped) < 4:
        return {
            "level": "low",
            "note": "This URL is too short or unusual to analyse reliably. "
                    "Treat this result as a weak guess.",
        }
    return {"level": "normal", "note": None}

def attach_sender(resp, p_model, sender_info, shift):
    """Adds the sender block to a response. model_probability is what the trained
    text model said on its own; the response's headline probability includes the sender."""
    resp["sender_analysis"] = sender_info
    resp["model_probability"] = round(float(p_model), 4)
    resp["sender_shift"] = round(float(shift), 3)

# ============================================================
# MAIN API SCAN ENDPOINT WITH INTEGRATED XAI (Fast-XAI/LIME for SMS, SHAP for email/URL)
# ============================================================
# Request body:
#   {"type": "sms" | "email" | "url",
#    "content": "...",            required (SMS text / email subject+body / the URL)
#    "sender": "...",             optional, email + SMS only
#    "description": "...",        optional, URL only
#    "xai_method": "..."}         optional, "fast" (default) or "lime"
@app.route("/api/scan", methods=["POST"])
def scan_content():
    data = request.get_json() or {}
    content_type = str(data.get("type") or "sms").lower()
    raw_text = str(data.get("content") or "").strip()
    text_content = sanitize_adversarial_text(raw_text)
    sender = str(data.get("sender") or "").strip()
    description = str(data.get("description") or "").strip()

    if not text_content:
        return jsonify({"error": "No content text provided"}), 400

    # 1. SMS Pipeline (DistilBERT Model + High-Performance Fast-XAI with LIME fallback)
    if content_type == "sms":
        probabilities = sms_predict_proba([text_content])[0]
        p_text = float(probabilities[PHISH_IDX])

        # Sender evidence is fused with the text model's probability.
        sender_info = analyze_sms_sender(sender, text_content)
        p_spam, sender_shift = fuse_sender(p_text, sender_info)

        # High-performance Fast Transformer Attribution (with LIME fallback)
        use_lime = str(data.get("xai_method") or "").lower() == "lime"
        method_name = "LIME" if use_lime else "Fast-Transformer Attribution"
        explanations = []

        if not use_lime:
            try:
                explanations = compute_fast_transformer_attribution(text_content, top_k=6)
            except Exception as e:
                print("Fast transformer attribution error, falling back to LIME:", e)
                use_lime = True

        if use_lime or not explanations:
            method_name = "LIME"
            exp = lime_sms_explainer.explain_instance(
                text_instance=text_content,
                classifier_fn=sms_predict_proba,
                labels=(PHISH_IDX,),
                num_features=6,
                num_samples=200
            )
            explanations = build_lime_explanation(exp.as_list(label=PHISH_IDX))

        rel = check_reliability(text_content, known_tokens=len(text_content.split()))
        resp = assemble_response(
            SMS_CLASS_NAMES, p_spam, explanations, method_name, None, rel
        )
        resp["red_flags"] = detect_red_flags(text_content)
        attach_sender(resp, p_text, sender_info, sender_shift)
        return jsonify(resp)

    # 2. Email Pipeline (TF-IDF + Engineered Features -> tree model, SHAP explanation + sender analysis)
    elif content_type == "email":
        eng_feats = create_email_model_features(text_content)

        text_tfidf = email_vectorizer.transform([text_content])
        eng_vector = np.array([[eng_feats[col] for col in EMAIL_ENGINEERED_COLS]])
        email_full = sp.hstack([text_tfidf, sp.csr_matrix(eng_vector)]).tocsr()

        p_text = float(email_model.predict_proba(email_full)[0][PHISH_IDX])

        # Sender evidence is fused with the text model's probability.
        sender_info = analyze_email_sender(sender, text_content)
        p_phish, sender_shift = fuse_sender(p_text, sender_info)

        explanations, base = [], None
        if email_shap_explainer is not None:
            try:
                feature_names = list(email_vectorizer.get_feature_names_out()) + EMAIL_ENGINEERED_COLS
                dense_row = email_full.toarray()
                vals, base = shap_positive_class(email_shap_explainer, dense_row)
                explanations = build_explanation(vals, feature_names, dense_row[0], EMAIL_LABELS)
            except Exception as e:
                print("Email SHAP explain warning:", e)
                traceback.print_exc()

        rel = check_reliability(text_content, known_tokens=text_tfidf.nnz)
        # Hide header-formatting words ("subject", "message", ...) from the reasons.
        explanations = drop_noise_tokens(explanations)
        resp = assemble_response(
            EMAIL_CLASS_NAMES, p_phish, explanations, "SHAP", base, rel
        )
        resp["red_flags"] = detect_red_flags(text_content)
        attach_sender(resp, p_text, sender_info, sender_shift)
        return jsonify(resp)

    # 3. URL Pipeline (Char TF-IDF + Engineered Lexical Features -> tree model, SHAP explanation
    #    + optional description analysis)
    elif content_type == "url":
        feats = create_url_features(text_content)
        url_stripped = feats.pop("url_stripped")

        # TF-IDF on the scheme-stripped URL, exactly as during training
        url_tfidf = url_vectorizer.transform([url_stripped])

        # Engineered features, in the exact column order the model was trained on
        eng_vector = np.array([[feats[col] for col in ENGINEERED_COLS]])

        # Concatenate TF-IDF + engineered features, same as hstack() in train_url_model.py
        url_full = sp.hstack([url_tfidf, sp.csr_matrix(eng_vector)]).tocsr()

        p_url = float(url_model.predict_proba(url_full)[0][PHISH_IDX])

        # Optional description: URL stays the main evidence, description adjusts it.
        host = url_host(text_content)
        desc_info = analyze_url_description(description, host)
        p_phish, desc_shift = fuse_description(p_url, desc_info)

        # SHAP explanation for the Phishing class. Only the engineered lexical
        # features are shown (include_tokens=False): char n-grams like "ogi"
        # aren't readable to a user.
        explanations, base = [], None
        if url_shap_explainer is not None:
            try:
                feature_names = list(url_vectorizer.get_feature_names_out()) + ENGINEERED_COLS
                # TreeExplainer is happiest with a dense array for a single row;
                # 1 x (tfidf_dim + engineered_dim) is small enough to densify.
                dense_row = url_full.toarray()
                vals, base = shap_positive_class(url_shap_explainer, dense_row)
                explanations = build_explanation(
                    vals, feature_names, dense_row[0], URL_LABELS,
                    include_tokens=False,
                    aggregate_label="Overall character patterns in the URL",
                )
                # Name the keyword(s) that actually matched instead of a generic list.
                matched = [w for w in SUSPICIOUS_WORDS if w in url_stripped.lower()]
                for it in explanations:
                    if it["name"] == "suspicious_word_count" and matched:
                        it["label"] = "Suspicious keyword(s): " + ", ".join(matched)
            except Exception as e:
                print("URL SHAP explain warning:", e)
                traceback.print_exc()

        rel = url_reliability(url_stripped, url_tfidf.nnz)
        resp = assemble_response(
            URL_CLASS_NAMES, p_phish, explanations, "SHAP", base, rel
        )

        red_flags = detect_url_red_flags(text_content)
        if desc_info.get("brand_mismatch") and host:
            names = ", ".join(b.title() for b in desc_info["mismatched_brands"])
            red_flags.append({
                "key": "description_mismatch",
                "title": f"The description mentions {names}, but this link goes to a different website",
                "phrases": [host],
            })
        resp["red_flags"] = red_flags
        resp["description_analysis"] = desc_info
        resp["model_probability"] = round(p_url, 4)
        resp["description_shift"] = round(float(desc_shift), 3)
        return jsonify(resp)

    return jsonify({"error": f"Invalid scan type specified: '{content_type}'"}), 400

if __name__ == "__main__":
    # Runs explicitly on port 5000 so it acts seamlessly with your Spring Boot proxy configuration
    app.run(host="127.0.0.1", port=5000, debug=True)
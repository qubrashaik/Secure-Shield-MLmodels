"""
xaihelpers.py - shared SHAP post-processing for Secure Shield (email + URL).

Put this next to app.py as xaihelpers.py (app.py imports it by that name).

What it fixes compared with the current endpoints:
  1. Signs are ALWAYS relative to Spam/Phishing (class 1):
       positive value -> pushes toward Spam/Phishing
       negative value -> pushes toward Legitimate
     (before, the sign flipped depending on the predicted class, and for a
     binary XGBoost model it was always class 1 regardless of the label shown)
  2. Words that are NOT in the message (e.g. "thanks", "http", "com" on a
     two-letter input) are dropped. Tree SHAP still credits absent words,
     but the user can't see them in the text, so they only confuse.
  3. Every item gets a human-readable label + `impact_pct` (share of the total
     explanation), so the UI no longer depends on the raw SHAP scale
     (probability units for RandomForest, log-odds for XGBoost).
  4. Low-information input gets an explicit `reliability` flag.
  5. Backend decides the risk band, so UI and API can't disagree.

Response stays backward compatible: prediction, confidence and
xai_data.explanations[].name/.value are still there.
"""
import numpy as np

PHISH_IDX = 1  # class index of Spam/Phishing in the email and URL models


# ------------------------------------------------------------------
# Risk band (matches the UI legend: Safe 0-30, Suspicious 31-70, High 71-100)
# ------------------------------------------------------------------
def risk_level(p_phish):
    pct = p_phish * 100
    if pct <= 30:
        return "Safe"
    if pct <= 70:
        return "Suspicious"
    return "High Risk"


# ------------------------------------------------------------------
# Human-readable labels for engineered features
# ------------------------------------------------------------------
EMAIL_LABELS = {
    "has_url":       lambda v: "Contains a link" if v else "No link in the message",
    "text_length":   lambda v: f"Message length ({int(v)} characters)",
    "exclaim_count": lambda v: f"{int(v)} exclamation mark(s)" if v else "No exclamation marks",
    "urgency_flag":  lambda v: "Urgent / pressure wording (verify, act now, ...)" if v
                               else "No urgent or pressure wording",
}

URL_LABELS = {
    "url_length":            lambda v: f"URL length ({int(v)} characters)",
    "num_dots":              lambda v: f"{int(v)} dot(s) in the URL" if v else "No dots in the URL",
    "num_hyphens":           lambda v: f"{int(v)} hyphen(s) in the URL" if v else "No hyphens in the URL",
    "num_at":                lambda v: "Contains '@' (can hide the real destination)" if v else "No '@' in the URL",
    "num_digits":            lambda v: f"{int(v)} digit(s) in the URL" if v else "No digits in the URL",
    "num_subdirs":           lambda v: f"{int(v)} folder level(s) in the path" if v else "No folder path after the domain",
    "num_params":            lambda v: f"{int(v)} query symbol(s) (= or &)" if v else "No query parameters",
    "has_ip":                lambda v: "Uses a raw IP address instead of a domain" if v else "Uses a normal domain name",
    "num_subdomains":        lambda v: f"{int(v)} subdomain(s)" if v else "No subdomains",
    "is_shortened":          lambda v: "Shortened link (hides the destination)" if v else "Not a shortened link",
    "suspicious_word_count": lambda v: "Contains suspicious keyword(s) such as login, verify, update" if v
                                       else "No suspicious keywords",
    "unique_char_ratio":     lambda v: f"Character variety in the URL ({v:.2f})",
}


# ------------------------------------------------------------------
# SHAP -> (values for the Spam/Phishing class, base value)
# ------------------------------------------------------------------
def shap_positive_class(explainer, dense_row):
    """Handles every shape TreeExplainer returns:
       - list of per-class arrays        (older shap + sklearn RandomForest)
       - (1, features, classes) array    (newer shap + sklearn RandomForest)
       - (1, features) array             (XGBoost binary, log-odds)
    """
    raw = explainer.shap_values(dense_row)
    ev = np.atleast_1d(explainer.expected_value)

    if isinstance(raw, list):
        vals = np.asarray(raw[PHISH_IDX])[0]
    else:
        raw = np.asarray(raw)
        vals = raw[0, :, PHISH_IDX] if raw.ndim == 3 else raw[0]

    base = float(ev[PHISH_IDX]) if len(ev) > PHISH_IDX else float(ev[0])
    return np.asarray(vals, dtype=float), base


# ------------------------------------------------------------------
# Turn raw SHAP values into UI-ready explanation items
# ------------------------------------------------------------------
def build_explanation(vals, feature_names, row_values, labelers,
                      top_k=6, min_share=0.02, include_tokens=True,
                      aggregate_label=None):
    """
    vals            : SHAP values for the Spam/Phishing class, shape (F,)
    feature_names   : list of F names (tfidf terms + engineered columns)
    row_values      : the dense input row, shape (F,) - tells us if a word is present
    labelers        : EMAIL_LABELS or URL_LABELS
    include_tokens  : False for URLs (char n-grams like 'ogi' aren't readable)
    aggregate_label : when include_tokens is False, the net effect of all the
                      present n-grams is shown as ONE item with this label
                      (e.g. "Overall character patterns in the URL"). Without
                      it, a URL whose "safe" verdict comes from n-grams would
                      show no green reasons at all.
    """
    total = float(np.abs(vals).sum()) or 1.0
    cands = []          # (name, signed value, label, kind, token)
    agg = 0.0

    for i, name in enumerate(feature_names):
        v, x = float(vals[i]), float(row_values[i])
        if name in labelers:
            cands.append((name, v, labelers[name](x), "signal", None))
        elif x > 0 and include_tokens:
            cands.append((name, v, f'Contains the word "{name}"', "token", name))
        elif x > 0 and aggregate_label:
            agg += v            # present but unreadable n-gram -> fold into one item
        # absent words are skipped: the user can't see them in the text

    if aggregate_label and agg != 0.0:
        cands.append(("text_patterns", agg, aggregate_label, "signal", None))

    cands.sort(key=lambda c: abs(c[1]), reverse=True)

    items = []
    for name, v, label, kind, token in cands:
        share = abs(v) / total
        if share < min_share:
            continue
        items.append({
            "name": name,                 # kept for backward compatibility
            "value": v,                   # signed raw SHAP value (kept)
            "label": label,               # show this to the user
            "kind": kind,                 # "signal" or "token"
            "token": token,               # highlight this in the input text
            "direction": "phishing" if v > 0 else "legitimate",
            "impact_pct": round(share * 100, 1),
        })
        if len(items) == top_k:
            break

    if items:
        top = items[0]["impact_pct"] or 1.0
        for it in items:
            it["strength"] = round(it["impact_pct"] / top, 3)  # 0-1, for bar widths
    return items


# ------------------------------------------------------------------
# Low-information guard
# ------------------------------------------------------------------
def check_reliability(text, known_tokens):
    """known_tokens = number of input words the model's vocabulary recognises
    (text_tfidf.nnz for email; pass len(text.split()) for models without one)."""
    words = len(text.split())
    if known_tokens == 0 or words < 3:
        return {
            "level": "low",
            "note": "Too little recognisable content to analyse reliably. "
                    "Treat this result as a weak guess.",
        }
    return {"level": "normal", "note": None}


# ------------------------------------------------------------------
# Final JSON
# ------------------------------------------------------------------
def assemble_response(class_names, p_phish, explanations, method, base, reliability):
    idx = int(p_phish >= 0.5)
    return {
        "status": "success",
        "prediction": class_names[idx],
        "confidence": float(p_phish if idx == PHISH_IDX else 1 - p_phish),
        "phishing_probability": float(p_phish),
        "risk_level": risk_level(p_phish),
        "reliability": reliability,
        "xai_data": {
            "method": method if explanations else "None",
            "target_class": class_names[PHISH_IDX],
            "direction_note": f"positive value = pushes toward {class_names[PHISH_IDX]}",
            "base_value": base,
            "explanations": explanations,
        },
    }


# ------------------------------------------------------------------
# USAGE - replace the body of the email branch in app.py with this:
# ------------------------------------------------------------------
#   elif content_type == "email":
#       eng_feats  = create_email_model_features(text_content)
#       text_tfidf = email_vectorizer.transform([text_content])
#       eng_vector = np.array([[eng_feats[c] for c in EMAIL_ENGINEERED_COLS]])
#       email_full = sp.hstack([text_tfidf, sp.csr_matrix(eng_vector)]).tocsr()
#
#       p_phish = float(email_model.predict_proba(email_full)[0][PHISH_IDX])
#       explanations, base = [], None
#       if email_shap_explainer is not None:
#           try:
#               dense_row = email_full.toarray()
#               vals, base = shap_positive_class(email_shap_explainer, dense_row)
#               names = list(email_vectorizer.get_feature_names_out()) + EMAIL_ENGINEERED_COLS
#               explanations = build_explanation(vals, names, dense_row[0], EMAIL_LABELS)
#           except Exception as e:
#               print("Email SHAP explain warning:", e)
#
#       rel = check_reliability(text_content, known_tokens=text_tfidf.nnz)
#       return jsonify(assemble_response(EMAIL_CLASS_NAMES, p_phish, explanations,
#                                        "SHAP", base, rel))
#
# URL branch: same, but use url_full / url_shap_explainer / URL_LABELS,
# names = list(url_vectorizer.get_feature_names_out()) + ENGINEERED_COLS,
# build_explanation(..., include_tokens=False,
# aggregate_label="Overall character patterns in the URL"), and
# check_reliability(text_content, known_tokens=url_tfidf.nnz).
"""
data_preprocessing.py
---------------------
Reusable data loading, cleaning and feature-engineering functions for the
PELS (Prompt Engineering Literacy Scale) mini project.

Used by the Jupyter notebooks in 02_Jupyter_Notebooks/ and can also be run
directly:  python data_preprocessing.py
"""
import re
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Column handling
# ----------------------------------------------------------------------------
RENAME = {
    "Prompt Text": "prompt_text",
    "Domain": "domain",
    "C1\nFoundations": "C1_Foundations",
    "C2\nDesign": "C2_Design",
    "C3\nOutput Spec": "C3_Output_Spec",
    "C4\nDomain": "C4_Domain",
    "C5\nEthics": "C5_Ethics",
    "C6\nMeta-\ncognition": "C6_Metacognition",
    "Final\nScore": "final_score",
    "Justification (Combined)": "justification",
}
CRITERIA = ["C1_Foundations", "C2_Design", "C3_Output_Spec",
            "C4_Domain", "C5_Ethics", "C6_Metacognition"]
# Weights recovered from the data (see notebook 03): Final = weighted sum of C1..C6
SCORE_WEIGHTS = dict(zip(CRITERIA, [0.15, 0.20, 0.20, 0.20, 0.15, 0.10]))
BAND_ORDER = ["Low", "Mid", "High"]


def load_raw(path):
    """Load the raw CSV exactly as stored (original, un-renamed headers)."""
    return pd.read_csv(path)


def standardise_columns(df):
    """Rename the awkward multi-line headers to clean snake/Pascal names."""
    out = df.copy()
    out.columns = [RENAME.get(c, re.sub(r"\s+", "_", str(c)).strip("_")) for c in out.columns]
    return out


def assign_band(score):
    """Map the 1-10 final score to the bands defined in the 'Score Legend' sheet.
    Low: 1-3 (<4) | Mid: 4-7 (4 <= s < 8) | High: 8-10 (>= 8)"""
    return np.select([score < 4, score < 8], ["Low", "Mid"], default="High")


def clean(df):
    """Full cleaning pipeline. Returns (clean_df, report_dict)."""
    report = {"rows_in": len(df)}
    d = standardise_columns(df)

    # text hygiene
    d["prompt_text"] = d["prompt_text"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    d["domain"] = d["domain"].astype(str).str.strip().str.upper()
    d["justification"] = d["justification"].astype(str).str.strip()

    # numeric types
    for c in CRITERIA + ["final_score"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")

    report["missing_values"] = int(d.isna().sum().sum())
    d = d.dropna(subset=["prompt_text"] + CRITERIA + ["final_score"])

    # duplicates: exact rows, then repeated prompt texts
    report["exact_duplicate_rows"] = int(d.duplicated().sum())
    d = d.drop_duplicates()
    report["duplicate_prompt_texts"] = int(d.duplicated(subset="prompt_text").sum())
    d = d.drop_duplicates(subset="prompt_text", keep="first")

    # range validation (all scores must lie in 1-10)
    bad = ((d[CRITERIA + ["final_score"]] < 1) | (d[CRITERIA + ["final_score"]] > 10)).any(axis=1)
    report["out_of_range_rows"] = int(bad.sum())
    d = d[~bad]

    d["quality_band"] = assign_band(d["final_score"].values)
    d = d.reset_index(drop=True)
    report["rows_out"] = len(d)
    return d, report


# ----------------------------------------------------------------------------
# Feature engineering (text -> numeric). Features are grouped by the PELS
# criterion they are meant to reflect. NO score column is ever used.
# ----------------------------------------------------------------------------
CUE_PATTERNS = {
    # C1 Foundations: role / task framing
    "cue_role": r"\b(act as|you are|as an? |role of|imagine you|pretend)\b",
    "cue_task_verb": r"\b(write|create|draft|generate|explain|summari[sz]e|analy[sz]e|design|build|develop|compare|list|describe|review|plan|translate|debug|implement)\b",
    # C2 Design: examples / reasoning / constraints
    "cue_example": r"\b(example|for instance|e\.g\.|such as|sample|like this)\b",
    "cue_reasoning": r"\b(step by step|step-by-step|think|reason|justify|explain your|first,|then,|finally|chain of thought)\b",
    "cue_constraint": r"\b(must|should|do not|don't|avoid|only|without|never|ensure|make sure|constraint|exclude)\b",
    # C3 Output specification
    "cue_format": r"\b(format|table|bullet|json|markdown|numbered|sections?|headings?|structure|outline|csv|code block|template)\b",
    "cue_length": r"\b(\d+\s*(-|to)?\s*\d*\s*(words?|characters?|sentences?|lines?|paragraphs?|minutes?|bullets?|items?|slides?|pages?)|under \d+|exactly \d+|maximum|at most|no more than|at least)\b",
    "cue_tone": r"\b(tone|formal|informal|friendly|professional|concise|persuasive|empathetic|humorous|polite)\b",
    # C4 Domain adaptation
    "cue_audience": r"\b(audience|for (a|an|the) [a-z]+|beginner|student|executive|reader|client|stakeholder|customer|hiring manager)\b",
    "cue_context": r"\b(context|background|scenario|given that|because|goal|objective|purpose)\b",
    # C5 Ethics
    "cue_ethics": r"\b(bias|biased|privacy|ethic|harm|safe|safety|consent|confidential|fair|sensitive|responsib|disclaim|plagiar|misinformation|stereotyp|inclusive|accessib)\w*",
    # C6 Metacognition
    "cue_verify": r"\b(verify|double-check|limitation|uncertain|uncertainty|flag|confidence|assumption|iterate|revise|if unsure|cannot|fact-check|review|check)\w*",
}


def build_features(texts, domains=None):
    """Convert a Series of prompt strings (and optionally domains) into a numeric
    feature DataFrame. Pure function: same input -> same output."""
    rows = []
    for s in texts:
        t = s.lower()
        words = re.findall(r"[A-Za-z0-9']+", s)
        n = max(len(words), 1)
        sents = [x for x in re.split(r"[.!?]+", s) if x.strip()]
        f = {k: len(re.findall(p, t)) for k, p in CUE_PATTERNS.items()}
        f.update(
            word_count=len(words),
            log_word_count=np.log1p(len(words)),
            char_count=len(s),
            sentence_count=len(sents),
            avg_word_len=float(np.mean([len(w) for w in words])) if words else 0.0,
            avg_sentence_len=len(words) / max(len(sents), 1),
            lexical_diversity=len(set(w.lower() for w in words)) / n,
            comma_count=s.count(","),
            colon_count=s.count(":"),
            digit_count=sum(ch.isdigit() for ch in s),
            question_marks=s.count("?"),
            upper_ratio=sum(ch.isupper() for ch in s) / max(len(s), 1),
        )
        f["cue_total"] = sum(1 for k in CUE_PATTERNS if f[k] > 0)   # how many rubric areas are touched
        rows.append(f)
    X = pd.DataFrame(rows)
    if domains is not None:
        dom = pd.get_dummies(pd.Series(list(domains)), prefix="domain").astype(int)
        for d in ["CAREER", "CODE", "CREATE", "EDU", "GEN"]:       # fixed column set
            X[f"domain_{d}"] = dom.get(f"domain_{d}", pd.Series(0, index=dom.index)).values
    return X


if __name__ == "__main__":
    raw = load_raw("../01_Dataset/raw_dataset.csv")
    cleaned, rep = clean(raw)
    print(rep)
    cleaned.to_csv("../01_Dataset/cleaned_dataset.csv", index=False)
    print("Saved cleaned_dataset.csv", cleaned.shape)

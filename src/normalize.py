from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

import requests


LOCAL_CONDITION_ALIASES: dict[str, tuple[str, str]] = {
    "pain": ("R52", "Pain, unspecified"),
    "anxiety": ("F419", "Anxiety disorder, unspecified"),
    "acne": ("L709", "Acne, unspecified"),
    "insomnia": ("G4700", "Insomnia, unspecified"),
    "weight loss": ("R634", "Abnormal weight loss"),
    "emergency contraception": ("Z30012", "Encounter for prescription of emergency contraception"),
    "chronic pain": ("G8929", "Other chronic pain"),
    "urinary tract infection": ("N390", "Urinary tract infection, site not specified"),
    "muscle spasm": ("M62838", "Other muscle spasm"),
    "erectile dysfunction": ("N521", "Erectile dysfunction due to diseases classified elsewhere"),
    "irritable bowel syndrome": ("K589", "Irritable bowel syndrome, unspecified"),
    "allergic rhinitis": ("J309", "Allergic rhinitis, unspecified"),
    "cough": ("R059", "Cough, unspecified"),
    "sinusitis": ("J329", "Chronic sinusitis, unspecified"),
    "hyperhidrosis": ("R61", "Generalized hyperhidrosis"),
    "hepatitis c": ("B182", "Chronic viral hepatitis C"),
    "restless legs syndrome": ("G2581", "Restless legs syndrome"),
    "psoriasis": ("L409", "Psoriasis, unspecified"),
    "schizophrenia": ("F209", "Schizophrenia, unspecified"),
    "endometriosis": ("N809", "Endometriosis, unspecified"),
    "benign prostatic hyperplasia": ("N401", "Benign prostatic hyperplasia with lower urinary tract symptoms"),
    "rosacea": ("L718", "Other rosacea"),
    "seizures": ("R569", "Unspecified convulsions"),
    "headache": ("R519", "Headache, unspecified"),
    "rheumatoid arthritis": ("M069", "Rheumatoid arthritis, unspecified"),
    "dermatitis atopic": ("L209", "Atopic dermatitis, unspecified"),
    "asthma": ("J45909", "Unspecified asthma, uncomplicated"),
    "type 2 diabetes mellitus": ("E119", "Type 2 diabetes mellitus without complications"),
    "hypertension": ("I10", "Essential (primary) hypertension"),
    "crohn's disease": ("K5090", "Crohn's disease, unspecified, without complications"),
    "diabetes mellitus": ("E119", "Type 2 diabetes mellitus without complications"),
    "psoriatic arthropathy": ("L4050", "Arthropathic psoriasis, unspecified"),
    "prostate cancer": ("C61", "Malignant neoplasm of prostate"),
    "pulmonary arterial hypertension": ("I2721", "Secondary pulmonary arterial hypertension"),
    "multiple sclerosis": ("G35D", "Multiple sclerosis, unspecified"),
    "chronic obstructive pulmonary disease": ("J449", "Chronic obstructive pulmonary disease, unspecified"),
    "parkinson's disease": ("G20C", "Parkinsonism, unspecified"),
    "epilepsy": ("G40909", "Epilepsy, unspecified, not intractable, without status epilepticus"),
    "seizure": ("R569", "Unspecified convulsions"),
    "systemic lupus erythematosus": ("M329", "Systemic lupus erythematosus, unspecified"),
    "atrial fibrillation": ("I4891", "Unspecified atrial fibrillation"),
    "ankylosing spondylitis": ("M459", "Ankylosing spondylitis of unspecified sites in spine"),
    "plasma cell myeloma": ("C9000", "Multiple myeloma not having achieved remission"),
    "colitis ulcerative": ("K5190", "Ulcerative colitis, unspecified, without complications"),
    "eczema": ("L309", "Dermatitis, unspecified"),
    "birth control": ("Z309", "Encounter for contraceptive management, unspecified"),
    "depression": ("F32A", "Depression, unspecified"),
    "major depressive disorde": ("F32A", "Depression, unspecified"),
    "bipolar disorde": ("F319", "Bipolar disorder, unspecified"),
    "obesity": ("E669", "Obesity, unspecified"),
    "adhd": ("F909", "Attention-deficit hyperactivity disorder, unspecified type"),
    "diabetes, type 2": ("E119", "Type 2 diabetes mellitus without complications"),
    "high blood pressure": ("I10", "Essential (primary) hypertension"),
    "vaginal yeast infection": ("B3731", "Acute candidiasis of vulva and vagina"),
    "abnormal uterine bleeding": ("N939", "Abnormal uterine and vaginal bleeding, unspecified"),
    "ibromyalgia": ("M797", "Fibromyalgia"),
    "migraine": ("G43909", "Migraine, unspecified, not intractable, without status migrainosus"),
    "anxiety and stress": ("F419", "Anxiety disorder, unspecified"),
    "panic disorde": ("F419", "Anxiety disorder, unspecified"),
    "generalized anxiety disorde": ("F419", "Anxiety disorder, unspecified"),
    "constipation": ("K5900", "Constipation, unspecified"),
    "osteoarthritis": ("M1990", "Unspecified osteoarthritis, unspecified site"),
    "rheumatoid arthritis": ("M069", "Rheumatoid arthritis, unspecified"),
    "bacterial infection": ("A499", "Bacterial infection, unspecified"),
    "gerd": ("K219", "Gastro-esophageal reflux disease without esophagitis"),
    "overactive bladde": ("N3281", "Overactive bladder"),
    "multiple sclerosis": ("G35", "Multiple sclerosis"),
    "hiv infection": ("B20", "Human immunodeficiency virus [HIV] disease"),
    "high cholesterol": ("E7800", "Pure hypercholesterolemia, unspecified"),
    "smoking cessation": ("Z716", "Tobacco abuse counseling"),
}

NON_DIAGNOSIS_TERMS = {
    "bowel preparation",
    "product used for unknown indication",
    "prophylaxis",
    "premedication",
    "ill-defined disorder",
    "immunosuppressant drug therapy",
    "weight control",
}

def normalize_medication_fallback(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def normalize_complaint(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def normalize_icd_code(value: str) -> str:
    return value.strip().upper()


def map_local_alias_text(raw_text: str) -> dict[str, object] | None:
    normalized = normalize_complaint(raw_text)
    if not normalized or normalized in NON_DIAGNOSIS_TERMS:
        return None
    value = LOCAL_CONDITION_ALIASES.get(normalized)
    if value is None:
        return None
    code, description = value
    return {
        "icd_10_code": code,
        "icd_10_description": description,
        "mapping_method": "local_alias",
        "mapping_confidence": 1.0,
    }


class SqliteKeyValueCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )

    def get(self, key: str) -> str | None:
        with sqlite3.connect(self.path) as conn:
            row = conn.execute("SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row[0])

    def set(self, key: str, value: str) -> None:
        with sqlite3.connect(self.path) as conn:
            conn.execute(
                "INSERT INTO kv(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )


class RxNormNormalizer:
    def __init__(self, cache: SqliteKeyValueCache, session: requests.Session | None = None) -> None:
        self.cache = cache
        self.session = session or requests.Session()

    def normalize(self, raw_name: str) -> str:
        normalized = normalize_medication_fallback(raw_name)
        if not normalized:
            return normalized
        cached = self.cache.get(normalized)
        if cached is not None:
            return cached
        try:
            response = self.session.get(
                "https://rxnav.nlm.nih.gov/REST/rxcui.json",
                params={"name": normalized, "search": 2},
                timeout=30,
            )
            response.raise_for_status()
            payload: dict[str, Any] = response.json()
            rxcui_list = payload.get("idGroup", {}).get("rxnormId", [])
            if not rxcui_list:
                self.cache.set(normalized, normalized)
                return normalized
            rxcui = rxcui_list[0]
            properties = self.session.get(
                f"https://rxnav.nlm.nih.gov/REST/rxcui/{rxcui}/properties.json",
                timeout=30,
            )
            properties.raise_for_status()
            preferred = (
                properties.json().get("properties", {}).get("name", normalized).strip().lower()
            )
        except requests.RequestException:
            preferred = normalized
        self.cache.set(normalized, preferred)
        return preferred


class NlmIcdMapper:
    def __init__(self, cache: SqliteKeyValueCache, session: requests.Session | None = None) -> None:
        self.cache = cache
        self.session = session or requests.Session()
        self.cache_prefix = "icdmap:v2:"

    def map_text(self, raw_text: str) -> dict[str, object] | None:
        normalized = normalize_complaint(raw_text)
        if not normalized:
            return None
        if normalized in NON_DIAGNOSIS_TERMS:
            return None
        local_result = map_local_alias_text(normalized)
        if local_result is not None:
            return local_result

        cache_key = f"{self.cache_prefix}{normalized}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            code, description, method, confidence = cached.split("\t")
            return {
                "icd_10_code": code,
                "icd_10_description": description,
                "mapping_method": method,
                "mapping_confidence": float(confidence),
            }
        try:
            response = self.session.get(
                "https://clinicaltables.nlm.nih.gov/api/icd10cm/v3/search",
                params={"sf": "code,name", "terms": normalized, "maxList": 5},
                timeout=30,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException:
            return None

        details = payload[3] if len(payload) > 3 else []
        if not details:
            return None
        best_code, best_description = details[0]
        normalized_description = normalize_complaint(best_description)
        if normalized == normalized_description:
            method = "nlm_exact"
            confidence = 1.0
        else:
            query_tokens = set(normalized.split())
            desc_tokens = set(normalized_description.split())
            overlap = len(query_tokens & desc_tokens)
            union = len(query_tokens | desc_tokens)
            confidence = overlap / max(union, 1)
            method = "nlm_fuzzy"
        result = {
            "icd_10_code": str(best_code),
            "icd_10_description": str(best_description),
            "mapping_method": method,
            "mapping_confidence": float(confidence),
        }
        self.cache.set(
            cache_key,
            "\t".join(
                [
                    str(result["icd_10_code"]),
                    str(result["icd_10_description"]),
                    str(result["mapping_method"]),
                    str(result["mapping_confidence"]),
                ]
            ),
        )
        return result

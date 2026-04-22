from __future__ import annotations

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

NHANES_URLS = {
    "2013-2014": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/RXQ_RX_H.XPT",
    "2015-2016": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/RXQ_RX_I.XPT",
    "2017-2018": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/RXQ_RX_J.XPT",
    "2017-2020": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_RXQ_RX.xpt",
}

UCI_URL = "https://archive.ics.uci.edu/static/public/462/drug+review+dataset+drugs+com.zip"
FAERS_YEARS = [2022, 2023, 2024]
ICD10_URL = (
    "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/ICD10CM/2025/"
    "icd10cm-codes-April-1-2025.txt"
)

RXNORM_CACHE_PATH = INTERIM_DIR / "rxnorm_cache.db"
NLM_ICD_CACHE_PATH = INTERIM_DIR / "nlm_icd_cache.db"


def build_paths(base_dir: Path) -> dict[str, Path]:
    data_dir = base_dir / "data"
    return {
        "base_dir": base_dir,
        "data_dir": data_dir,
        "raw_dir": data_dir / "raw",
        "interim_dir": data_dir / "interim",
        "processed_dir": data_dir / "processed",
        "docs_dir": base_dir / "docs",
        "src_dir": base_dir / "src",
        "tests_dir": base_dir / "tests",
    }

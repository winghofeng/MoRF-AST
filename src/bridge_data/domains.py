"""Target splits and paired context noise streams for Case 1."""

TARGET_DOMAINS = (
    "U0",
    "O_LH",
    "O_HF",
    "O_HD",
    "O_LD",
    "O_DS",
    "O_BA",
    "O_DSH",
    "O_LM",
    "C_REF",
    "C_MEAN",
    "C_COM",
    "C_LAT",
    "C_MIX",
)


def context_seed(domain: str) -> int:
    paired = "C_REF" if domain == "C_MEAN" else domain
    return 27000007 + 1000 * TARGET_DOMAINS.index(paired)

"""Word -> odor: a normalised word hashes to a fixed set of 3 glomeruli."""
import hashlib
import unicodedata

from flybrain.memory_config import MemoryConfig

MAX_LEN = 30
CODE_SIZE = 3


def _strippable(c: str) -> bool:
    return c.isspace() or unicodedata.category(c)[0] in ("P", "Z")


def normalize_word(s: str) -> str:
    s = unicodedata.normalize("NFC", unicodedata.normalize("NFC", s).lower())
    i, j = 0, len(s)
    while i < j and _strippable(s[i]):
        i += 1
    while j > i and _strippable(s[j - 1]):
        j -= 1
    s = s[i:j]
    if not 1 <= len(s) <= MAX_LEN:
        raise ValueError("invalid word")
    return s


def odor_code(word: str, pool: list[str]) -> list[str]:
    """3 sorted glomeruli for an already-normalised word.

    Ranks each glomerulus by sha256(word NUL glomerulus) and keeps the 3 smallest.
    Pure hashlib (no numpy RNG) so codes persisted in the vault never change.
    """
    def rank(g: str) -> bytes:
        return hashlib.sha256((word + "\x00" + g).encode("utf-8")).digest()

    return sorted(sorted(pool, key=rank)[:CODE_SIZE])


def odor_inputs(word: str, mcfg: MemoryConfig, rate_hz: float | None = None) -> dict[int, float]:
    """Poisson input on the uniglomerular PNs of the word's 3 glomeruli (spec §14.2).

    Glomeruli that share PNs (VM6l/m/v -> VM6_adPN) give each shared row the rate once.
    """
    rate = mcfg.params["odor_rate_hz"] if rate_hz is None else rate_hz
    code = odor_code(normalize_word(word), mcfg.glomeruli)
    return {int(r): float(rate) for g in code for r in mcfg.pn_rows[g]}

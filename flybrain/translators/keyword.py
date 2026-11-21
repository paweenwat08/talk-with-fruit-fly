"""Keyword translator: word lists from config/channels.yaml (`keywords: {en, th}`). Never raises.

English: whole word plus a simple plural (s/es), skipped if no/not/don't/without is within the
2 words before it in the same clause. Thai (no spaces between words): longest keyword first, each
match consumed so น้ำ can't fire inside น้ำตาล; `keyword_guards` (e.g. น้ำใจ) are consumed the same
way and map to nothing; skipped right after ไม่ / ไม่มี / ไม่ใช่. One intensity cue
(low / high, else med) applies to the whole message. Feelings in config/feelings.yaml may carry
keywords too (Good, Bad, Hunger). With no sense found, the message goes to hearing (a voice)."""
import re
import unicodedata

from flybrain import feelings
from flybrain.models import Config, StimulusPlan
from flybrain.translator import NO_CHANNEL

SOURCE = "keywords"
FIXED = f"{SOURCE} · fixed strength"  # how a keyword plan is labelled: it can't tell strength
EN_NEGATIONS = {"no", "not", "don't", "dont", "without"}
TH_NEGATIONS = ("ไม่มี", "ไม่ใช่", "ไม่")
EN_LOW, TH_LOW = ("a little", "a bit", "slightly"), ("นิดหน่อย", "นิด", "เล็กน้อย")
EN_HIGH, TH_HIGH = ("very", "lots", "a lot", "so much", "huge"), ("!!", "มาก", "เยอะ", "เต็ม")


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower().replace("’", "'")


def _has_word(text: str, phrase: str) -> bool:
    return re.search(rf"\b{re.escape(phrase)}\b", text) is not None


def _intensity(text: str) -> str:
    if any(_has_word(text, w) for w in EN_HIGH) or any(w in text for w in TH_HIGH):
        return "high"
    if any(_has_word(text, w) for w in EN_LOW) or any(w in text for w in TH_LOW):
        return "low"
    return "med"


def _english_hit(text: str, word: str) -> bool:
    for m in re.finditer(rf"\b{re.escape(word)}(?:s|es)?\b", text):
        clause = re.split(r"[,.;!?]", text[:m.start()])[-1]  # negation doesn't cross punctuation
        if not EN_NEGATIONS & set(re.findall(r"[a-z']+", clause)[-2:]):
            return True
    return False


def _thai_hits(text: str, words: list[tuple[str, str | None]]) -> set:
    hits, work = set(), text
    for word, cid in sorted(words, key=lambda p: -len(p[0])):
        i = work.find(word)
        while i != -1:
            if not text[:i].rstrip().endswith(TH_NEGATIONS):
                hits.add(cid)
            work = work[:i] + "\0" * len(word) + work[i + len(word):]
            i = work.find(word, i + len(word))
    return hits


MOOD = "feeling:"  # hit key for a feeling's own keywords (Good, Bad, Hunger), next to channel ids
HEARING = "hearing"


def translate(text: str, config: Config) -> StimulusPlan:
    """Channel keywords send their sense; feeling keywords (Good/Bad/Hunger) send their feeling's
    capped sense, if any. A message with no sense at all is still a voice: it goes to hearing."""
    text = _norm(text)
    thai = [(_norm(w), cid) for cid, ch in config.channels.items() for w in ch.keywords.get("th", [])]
    thai += [(_norm(w), MOOD + fid) for fid, f in config.feelings.items() for w in f.keywords.get("th", [])]
    guards = [(_norm(w), None) for w in config.keyword_guards.get("th", [])]
    hits = _thai_hits(text, thai + guards) - {None}
    english = [(cid, ch.keywords) for cid, ch in config.channels.items()]
    english += [(MOOD + fid, f.keywords) for fid, f in config.feelings.items()]
    for key, kw in english:
        if key not in hits and any(_english_hit(text, _norm(w)) for w in kw.get("en", [])):
            hits.add(key)
    level = _intensity(text)
    # a keyword can't tell strength: medium is the fixed 50%; "a little" / "lots of" use the chip values
    pct = feelings.KEYWORD_PERCENT if level == "med" else feelings.CHIP_PERCENT[level]
    channels = [(cid, level) for cid in config.channels if cid in hits]
    felt = [(fid, pct) for cid, _ in channels if (fid := feelings.for_channel(config, cid))]
    mood = [(fid, pct) for fid in config.feelings if MOOD + fid in hits]
    sent = {cid for cid, _ in channels}
    channels += [(cid, lv) for cid, lv in feelings.to_channels(mood, config) if cid not in sent]
    felt += mood
    if not channels and HEARING in config.channels:  # talking to the fly is sound at its antennae
        channels = [(HEARING, level)]
        felt += [(fid, pct)] if (fid := feelings.for_channel(config, HEARING)) else []
    if not channels and not felt:
        return StimulusPlan(channels=[], unmapped=NO_CHANNEL, source=SOURCE)
    return StimulusPlan(channels=channels, unmapped=None, source=FIXED, feelings=felt)

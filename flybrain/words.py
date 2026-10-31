"""Finding words in messages (any script) and listing a message's words.

Shared by the Lab (which learned words appear in a chat message) and chat (is the AI's suggested
word really in the message; which words can be taught)."""
import re
import unicodedata

from flybrain.odor import MAX_LEN

MAX_PICK = 12
MAX_WORD = MAX_LEN  # the Lab's word limit (flybrain.odor)

# Scripts written without spaces between words: a learned word in one of these is
# matched as a substring; any other word is matched as a whole word.
NO_SPACE_SCRIPTS = ("THAI", "LAO", "KHMER", "MYANMAR", "TIBETAN", "CJK", "HIRAGANA", "KATAKANA",
                     "HALFWIDTH KATAKANA", "BOPOMOFO", "YI ")


def _spaced_char(c: str) -> bool:
    """True for a letter/digit of a script that separates words with spaces."""
    if not (c.isalnum() or unicodedata.category(c).startswith("M")):
        return False
    name = unicodedata.name(c, "")
    return not name.startswith(NO_SPACE_SCRIPTS)


def norm_text(text: str) -> str:
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).lower())


def find(word: str, text: str) -> int:
    """Position of `word` in normalised `text`, or -1."""
    if not any(_spaced_char(c) for c in word):
        return text.find(word)
    m = re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", text)
    return m.start() if m else -1


def _tokens(text: str):
    """Runs of letters and combining marks (so Thai/Hindi vowel signs and tone marks stay in the word)."""
    run: list[str] = []
    for c in text:
        if unicodedata.category(c)[0] in "LM":
            run.append(c)
        elif run:
            yield "".join(run)
            run = []
    if run:
        yield "".join(run)


def pick_list(text: str) -> list[str]:
    """The message's words for the teach picker: letters and marks only (any script), 2 to MAX_WORD
    characters, each once (normalized), in message order, at most MAX_PICK."""
    out: list[str] = []
    for w in _tokens(norm_text(text)):
        if 2 <= len(w) <= MAX_WORD and w not in out:
            out.append(w)
            if len(out) == MAX_PICK:
                break
    return out

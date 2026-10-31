import unicodedata

from flybrain import words


def test_find_respects_word_boundaries():
    assert words.find("die", "a diet") == -1
    assert words.find("die", "friends die") == 8


def test_find_thai_substring():
    assert words.find("น้ำ", words.norm_text("ดื่มน้ำเย็น")) >= 0


def test_norm_text_case_and_nfc():
    decomposed = unicodedata.normalize("NFD", "Café")
    assert words.norm_text(decomposed) == "café"


def test_pick_list():
    text = "Unlimited food, but your friends DIE! die 42 🍬 a"
    assert words.pick_list(text) == ["unlimited", "food", "but", "your", "friends", "die"]


def test_pick_list_caps_at_12_and_40_chars():
    many = " ".join(f"w{c}x" for c in "abcdefghijklmnop").replace("w", "ww")
    assert len(words.pick_list(many)) == 12
    assert words.pick_list("a" * 41 + " ok") == ["ok"]


def test_pick_list_keeps_combining_marks():
    assert words.pick_list("ดื่มน้ำเย็น เพื่อนตาย") == ["ดื่มน้ำเย็น", "เพื่อนตาย"]
    assert words.pick_list("नमस्ते दोस्त") == ["नमस्ते", "दोस्त"]


def test_word_limit_is_the_labs():
    from flybrain import odor
    assert words.MAX_WORD == odor.MAX_LEN
    assert words.pick_list("a" * 31 + " ok") == ["ok"]

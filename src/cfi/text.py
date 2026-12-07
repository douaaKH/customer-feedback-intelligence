import re
import unicodedata

_DIACRITICS = re.compile("[\u064b-\u0652\u0670]")
_ALEF = re.compile("[أإآٱ]")
_TATWEEL = "\u0640"


def normalize(text: str) -> str:
    """Light Arabic normalization for comparing strings; never applied to stored text or model input.

    Unifies spelling variants that do not change meaning: presentation forms (NFKC), diacritics,
    tatweel, alef variants, ى / Persian ی → ي, ة → ه, and whitespace.
    """
    text = unicodedata.normalize("NFKC", text)
    text = _DIACRITICS.sub("", text.replace(_TATWEEL, ""))
    text = _ALEF.sub("ا", text)
    text = text.replace("ى", "ي").replace("ی", "ي").replace("ة", "ه")
    return " ".join(text.split())

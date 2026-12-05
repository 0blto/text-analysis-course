import re
from collections.abc import Collection, Iterable, Mapping
from functools import lru_cache

from pymorphy3 import MorphAnalyzer


HOMOGLYPHS = str.maketrans("aeopcxykmtë", "аеорсхукмтё")

def fix_homoglyphs(m: re.Match) -> str:
    w = m.group(0)
    if re.search(r"[а-яё]", w) and re.search(r"[a-zë]", w):
        return w.translate(HOMOGLYPHS)
    return w

LEET_TABLE = str.maketrans({"0": "о", "1": "и", "3": "з", "4": "ч",
                            "6": "б", "7": "т", "8": "в"})

def fix_leet(m: re.Match) -> str:
    w = m.group(0)
    if (re.fullmatch(r"[а-яё]+(?:[0134678][а-яё]+)+", w)
            and len(re.findall(r"[а-яё]", w)) >= 4):
        return w.translate(LEET_TABLE)
    return w

CLEAN_RULES = [
    ("неразрывные пробелы и управляющие символы", re.compile(r"[\u00a0\r\n\t]+"), " "),
    ("URL → [URL]",                  re.compile(r"(?:https?://|www\.)\S+"), " [URL] "),
    ("e-mail → [EMAIL]",             re.compile(r"[\w.+-]+@[\w-]+\.[a-z]{2,}"), " [EMAIL] "),
    ("HTML-теги → удалить",          re.compile(r"<[^>]+>"), " "),
    ("HTML-сущности → удалить",      re.compile(r"&(?:[a-z]+|#\d+);"), " "),
    ("@ник латиницей → [USER]",      re.compile(r"(?<![\w.])@[a-z_]\w*"), " [USER] "),
    ("@ как разделитель → пробел",   re.compile(r"@"), " "),
    ("#хэштеги → [TAG]",             re.compile(r"#\w+"), " [TAG] "),
    ("«эхо» (((слово))) → [ECHO] слово", re.compile(r"\({3}\s*([\w-]+)\s*\){3}"), r" [ECHO] \1 "),
    ("смайлы ))) и :) → [SMILE]",    re.compile(r"[:;]-?\)+|\){2,}"), " [SMILE] "),
    ("смайлы ((( и :( → [SAD]",      re.compile(r"[:;]-?\(+|\({2,}"), " [SAD] "),
    ("эмодзи → [EMOJI]",             re.compile(r"[\U0001F000-\U0001FAFF☀-➿⬀-⯿]️?"), " [EMOJI] "),
    ("!!, ?!, ??? → [EMPH]",         re.compile(r"[!?]{2,}"), " [EMPH] "),
    ("leet внутри русских слов → буквы", re.compile(r"\b[а-яё0-9]+\b"), fix_leet),
    ("числа (с хвостами вроде 8-й, 2ch) → [NUM]", re.compile(r"\d+(?:[.,:]\d+)*[\w-]*"), " [NUM] "),
    ("латинские двойники в русских словах → кириллица", re.compile(r"[a-zа-яёë]+"), fix_homoglyphs),
    ("латинские слова → [LAT]",      re.compile(r"[a-z]+(?:['’-][a-z]+)*"), " [LAT] "),
    ("растянутые буквы: 3+ подряд → 1", re.compile(r"([а-яё])\1{2,}"), r"\1"),
    ("ё → е",                        re.compile(r"ё"), "е"),
]

TOKEN_RE = re.compile(r"\[[A-Z]+\]|[а-я]+(?:-[а-я]+)*")

FORUM_CORRECTIONS = {
    "тибя": "тебя",
    "есле": "если",
    "тольо": "только",
}


def tokenize_forum(
    text: str, *, corrections: Mapping[str, str] | None = None
) -> list[str]:
    """Очистить текст и вернуть токены без границ предложения."""
    text = text.lower()
    for _, pattern, replacement in CLEAN_RULES:
        text = pattern.sub(replacement, text)
    tokens = TOKEN_RE.findall(text)
    if corrections is not None:
        tokens = [corrections.get(token, token) for token in tokens]
    return tokens


def clean_text(text: str, *, corrections: Mapping[str, str] | None = None) -> str:
    """Очистить текст и добавить границы для языковой модели."""
    return " ".join(["<s>", *tokenize_forum(text, corrections=corrections), "</s>"])


LDA_PARTS_OF_SPEECH = {"NOUN", "ADJF", "ADJS", "VERB", "INFN"}
LDA_STOP_WORDS = {
    "быть", "есть", "этот", "тот", "такой", "какой", "который",
    "весь", "свой", "твой", "мой", "наш", "ваш", "сам", "любой",
    "один", "другой", "каждый", "самый", "мочь", "должный",
}


@lru_cache(maxsize=1)
def russian_morphology() -> MorphAnalyzer:
    return MorphAnalyzer()


@lru_cache(maxsize=100_000)
def parse_word(word: str):
    return russian_morphology().parse(word)[0]


def lemmatize_documents(
    documents: Iterable[Iterable[str]],
    *,
    parts_of_speech: Collection[str] | None = None,
    stop_words: Collection[str] = (),
) -> list[list[str]]:
    result = []
    for document in documents:
        lemmas = []
        for word in document:
            if not word.isalpha():
                continue
            parsed = parse_word(word)
            if parts_of_speech is not None and parsed.tag.POS not in parts_of_speech:
                continue
            if parsed.normal_form not in stop_words:
                lemmas.append(parsed.normal_form)
        result.append(lemmas)
    return result

"""
Tweet preprocessing for the Gemini 4 Neon sentiment project.

Design principles
1. Unicode emoji, question marks, exclamation marks and profanity are kept.
2. Negation words are never treated as stopwords.
3. Symbols such as < > * - : " and arrows become named tokens (for example _gt_ or _quote_)
   so that their meaning survives punctuation cleaning.
4. Ranking relations between models (Neon > Opus, Fable > Neon, ordered lists) are read with
   rules and emitted as tokens such as _neon_beats_rival_.
"""
import re
from dataclasses import dataclass
from functools import lru_cache

import nltk

for _resource in ("stopwords", "wordnet", "omw-1.4", "averaged_perceptron_tagger_eng"):
    nltk.download(_resource, quiet=True)

from nltk.corpus import stopwords as _stopwords_corpus
from nltk.corpus import wordnet as _wordnet
from nltk.stem import WordNetLemmatizer

_LEMMATIZER = WordNetLemmatizer()


@dataclass(frozen=True)
class PrepConfig:
    keep_emoji: bool = True
    keep_qmark: bool = True
    keep_structure: bool = True
    keep_compare: bool = True
    keep_style_flags: bool = True
    normalize_entities: bool = True
    normalize_slang: bool = True
    stopwords: str = "custom"  # "none", "nltk" or "custom"
    lemmatize: bool = True


DEFAULT_CFG = PrepConfig()

# ---------------------------------------------------------------------------
# Base patterns
# ---------------------------------------------------------------------------
EMOJI_CHARS = (
    "\U0001F1E6-\U0001F1FF\U0001F300-\U0001FAFF\u2600-\u27BF\u2B50\u2B55\u2B1B\u2B1C"
    "\u231A\u231B\u23E9-\u23FA\u25AA\u25AB\u25B6\u25C0\u25FB-\u25FE\u2705\u2728"
)
EMOJI_RE = re.compile("[" + EMOJI_CHARS + "]")
_STRIP_RE = re.compile("[\u200b\u200c\u200d\u2060\ufe0e\ufe0f\U0001F3FB-\U0001F3FF]")

_KAOMOJI_CHARS = (
    "\uFF00-\uFFEF\u25A0-\u25FF\u2500-\u257F\u30FB\u03C9\u00B4\u00B0\u0CA0\u0CA5\u0298"
    "\u00AF\u30C4\u2312\u3063\u1D17\u0361\u035C\u0296\u0CB0\u2299\u25D5\u203F\u2740\u273F"
)
_KAOMOJI_RE = re.compile(
    r"[\u03A3\u00AF\\/_\u30C4]*\((?=[^()\n]{2,30}\))[^()\n]*[" + _KAOMOJI_CHARS + r"][^()\n]*\)"
)

# ASCII emoticons become one stable token each. The semicolon is written as \x3b
_EMOTICON_RULES = [
    ("_emo_love_", re.compile(r"(?<![\w<])<3+(?!\w)")),
    ("_emo_pos_", re.compile(
        r"(?<!\w)(?:[:=]['\-]?(?:\)+|\]+|\}+|[DP3](?![A-Za-z0-9])|[dp](?![a-z0-9]))"
        r"|\^[_.\-]?\^|[xX]D(?![A-Za-z0-9])|:\*)")),
    ("_emo_wink_", re.compile(r"(?<!\w)\x3b['\-]?(?:\)+|[DdPp](?![A-Za-z0-9]))")),
    ("_emo_neg_", re.compile(
        r"(?<!\w)(?:[:=]['\-]?(?:\(+|\[+|/(?!/)|\\|\|)|[Tt][_.][Tt]|-_-|>_<|\x3b_\x3b)")),
    ("_emo_surprise_", re.compile(r"(?<!\w)[:=]['\-]?[oO0](?![A-Za-z0-9])")),
]

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@(\w+)")
_HASHTAG_RE = re.compile(r"#(\w+)")
BRAND_HANDLES = {"google", "googledeepmind", "geminiapp", "googleai", "googleaistudio",
                 "googlecloud", "googleworkspace"}

ACRONYMS = {
    "AI", "API", "GPT", "LLM", "CEO", "USD", "GTA", "UI", "UX", "CLI", "IDE", "CC", "RSI",
    "SWE", "ASCII", "PM", "VS", "USA", "UK", "EU", "IQ", "CPU", "GPU", "TPU", "RAM", "SOTA",
    "PC", "OS", "MCP", "SDK", "VM", "JSON", "HTML", "CSS", "SQL", "AGI", "ASI", "RL", "NLP",
    "TV", "FAQ", "PDF", "URL", "GB", "TB", "MB", "OCR", "SaaS",
}
_CAPS_RE = re.compile(r"\b[A-Z]{3,}\b")

# ---------------------------------------------------------------------------
# Entities, contractions, slang
# ---------------------------------------------------------------------------
_ENTITY_RULES = [
    (re.compile(r"\bgemini[\s\-]*4?[\s\-]*neon\b|\b4[\s\-]neon\b"), " neon "),
    (re.compile(r"\bgemini[\s\-]*4?[\s\-]*(carbon|argon|hydrogen|helium)\b"), r" \1 "),
    (re.compile(r"\b(?:claude[\s\-]*)?opus[\s\-]*\d+(?:\.\d+)*\b"), " opus "),
    (re.compile(r"\bclaude[\s\-]+opus\b"), " opus "),
    (re.compile(r"\b(?:claude[\s\-]*)?fable[\s\-]*\d+(?:\.\d+)*\b"), " fable "),
    (re.compile(r"\bclaude[\s\-]+fable\b"), " fable "),
    (re.compile(r"\b(?:claude[\s\-]*)?sonnet[\s\-]*\d+(?:\.\d+)*\b"), " sonnet "),
    (re.compile(r"\bgpt[\s\-]*\d+(?:\.\d+)*(?:[\s\-]*astra)?\b"), " gpt "),
    (re.compile(r"\bkimm?i(?:[\s\-]*k?\d+(?:\.\d+)*)?\b"), " kimi "),
    (re.compile(r"\bmeta[\s\-]+muse(?:[\s\-]+wonder)?\b|\bmuse[\s\-]+wonder\b"), " muse "),
    (re.compile(r"\bclaude[\s\-]+code\b"), " claudecode "),
    (re.compile(r"&amp\x3b|&"), " and "),
]

_CONTRACTIONS = {
    "won't": "will not", "can't": "can not", "cannot": "can not", "shan't": "shall not",
    "ain't": "is not", "let's": "let us", "y'all": "you all",
}

SLANG = {
    "ngl": "honestly", "tbh": "honestly", "imo": "opinion", "imho": "opinion",
    "fr": "really", "frfr": "really", "idk": "i do not know", "af": "very",
    "luv": "love", "bc": "because", "cuz": "because", "coz": "because",
    "u": "you", "ur": "your", "r": "are", "thx": "thanks", "pls": "please", "plz": "please",
    "rn": "now", "bruh": "bro", "dude": "bro", "gonna": "going to", "wanna": "want to",
    "gotta": "got to", "kinda": "somewhat", "sorta": "somewhat", "tho": "though",
    "w": "with", "vs": "versus", "im": "i am", "ive": "i have", "dont": "do not",
    "cant": "can not", "wont": "will not", "doesnt": "does not", "didnt": "did not",
    "isnt": "is not", "wasnt": "was not", "arent": "are not", "couldnt": "could not",
    "shouldnt": "should not", "wouldnt": "would not", "havent": "have not",
    "hasnt": "has not", "yea": "yes", "yeah": "yes", "yep": "yes", "yup": "yes",
    "nah": "no", "nope": "no", "ok": "okay", "ez": "easy", "wdym": "what do you mean",
    "lmao": "lol", "lmfao": "lol", "rofl": "lol", "haha": "lol", "hahaha": "lol",
    "hehe": "lol", "wo": "without",
}
_SLANG_REGEX = [
    (re.compile(r"^ye+a+h?$"), "yes"),
    (re.compile(r"^(?:ha){2,}h?$|^lo+l+$|^lm+a+o+$"), "lol"),
    (re.compile(r"^no{2,}$"), "no"),
    (re.compile(r"^so{3,}$"), "so"),
]

# ---------------------------------------------------------------------------
# Stopwords: three strategies for the ablation study
# ---------------------------------------------------------------------------
NEGATIONS = {
    "no", "nor", "not", "never", "none", "nothing", "nobody", "neither", "nowhere",
    "cannot", "without", "hardly", "barely", "scarcely", "nope", "nah",
}
_NEGATION_FRAGMENTS = {
    "ain", "aren", "couldn", "didn", "doesn", "don", "hadn", "hasn", "haven", "isn",
    "mightn", "mustn", "needn", "shan", "shouldn", "wasn", "weren", "won", "wouldn",
}
_KEEP_WORDS = {
    "but", "than", "more", "most", "less", "very", "too", "only", "just", "even", "still",
    "yet", "if", "why", "what", "how", "when", "where", "who", "which", "whom", "can",
    "could", "should", "would", "will", "against", "over", "under", "above", "below", "up",
    "down", "out", "off", "again", "while", "though", "although", "however", "because", "so",
}
_TWITTER_NOISE = {"rt", "via", "amp"}


@lru_cache(maxsize=None)
def get_stopwords(mode: str) -> frozenset:
    if mode == "none":
        return frozenset()
    base = set(_stopwords_corpus.words("english"))
    if mode == "nltk":
        return frozenset(base)
    custom = {w for w in base if "'" not in w}
    custom -= NEGATIONS | _NEGATION_FRAGMENTS | _KEEP_WORDS
    custom |= _TWITTER_NOISE
    return frozenset(custom)


# ---------------------------------------------------------------------------
# Ranking relations between models
# ---------------------------------------------------------------------------
RIVALS = {"opus", "fable", "sonnet", "gpt", "claude", "claudecode", "kimi", "muse",
          "deepseek", "grok", "qwen", "chatgpt", "codex", "openai", "anthropic", "cursor",
          "llama"}
SIBLINGS = {"carbon", "argon", "hydrogen", "helium"}
_ENTITIES = RIVALS | SIBLINGS | {"neon"}
_LIST_GAP = {"_nl_", "_li_", "_num_", "_pct_"}
_BETTER = {"better", "faster", "cheaper", "smarter", "stronger", "superior", "best"}
_WORSE = {"worse", "slower", "weaker", "inferior", "worst", "dumber"}
_WIN_VERBS = {"beats", "beat", "outperforms", "outperform", "crushes", "surpasses",
              "destroys", "kills", "smokes"}


def compare_features(tokens):
    """Turn ranking relations into tokens such as _neon_beats_rival_."""
    mentions = [(i, t) for i, t in enumerate(tokens) if t in _ENTITIES]
    if len(mentions) < 2 or not any(t == "neon" for _, t in mentions):
        return []
    relations = []
    for (i, _), (j, _) in zip(mentions, mentions[1:]):
        gap = tokens[i + 1:j]
        rel = None
        if len(gap) <= 4 and ("_gt_" in gap or "_gtgt_" in gap):
            rel = ">"
        elif len(gap) <= 4 and ("_lt_" in gap or "_ltlt_" in gap):
            rel = "<"
        elif "than" in gap and len(gap) <= 4:
            k = gap.index("than")
            comparative = gap[k - 1] if k > 0 else ""
            if comparative in _BETTER:
                rel = ">"
            elif comparative in _WORSE:
                rel = "<"
        elif len(gap) <= 3 and any(w in _WIN_VERBS for w in gap):
            rel = ">"
        elif gap and all(g in _LIST_GAP for g in gap) and any(g in {"_nl_", "_li_"} for g in gap):
            rel = "list"
        relations.append(rel)

    found = set()
    n = len(mentions)
    start = 0
    while start < n - 1:
        if relations[start] is None:
            start += 1
            continue
        end = start
        while end < n - 1 and relations[end] is not None:
            end += 1
        members = mentions[start:end + 1]
        chain = relations[start:end]
        if "list" in chain and len(members) < 3:
            start = end
            continue
        scores = [0]
        for rel in chain:
            scores.append(scores[-1] + (1 if rel == "<" else -1))
        neon_scores = [s for s, (_, t) in zip(scores, members) if t == "neon"]
        for s, (_, t) in zip(scores, members):
            if t == "neon" or not neon_scores:
                continue
            kind = "rival" if t in RIVALS else "sib"
            if neon_scores[0] > s:
                found.add(f"_neon_beats_{kind}_")
            elif neon_scores[0] < s:
                found.add(f"_neon_loses_{kind}_")
        start = end
    return sorted(found)


# ---------------------------------------------------------------------------
# Tokenization and lemmatization
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(
    r"_[a-z]+(?:_[a-z]+)*_|[" + EMOJI_CHARS + r"]|[a-z]+(?:[\-'][a-z]+)*|[?!]"
)
STRUCT_TOKENS = {
    "_quote_", "_rebut_", "_gt_", "_lt_", "_gtgt_", "_ltlt_", "_li_", "_emph_", "_note_",
    "_dash_", "_colon_", "_ellip_", "_arrow_l_", "_arrow_r_", "_arrow_b_", "_nl_", "_multi_",
}


@lru_cache(maxsize=None)
def _is_known_word(word: str) -> bool:
    return bool(_wordnet.synsets(word)) or word in SLANG


def _fix_elongation(token: str):
    if not re.search(r"(.)\1{2,}", token):
        return token, False
    single = re.sub(r"(.)\1{2,}", r"\1", token)
    double = re.sub(r"(.)\1{2,}", r"\1\1", token)
    if _is_known_word(single):
        return single, True
    if _is_known_word(double):
        return double, True
    return single, True


def _wordnet_pos(tag: str):
    return {"J": _wordnet.ADJ, "V": _wordnet.VERB, "N": _wordnet.NOUN, "R": _wordnet.ADV}.get(tag[0], _wordnet.NOUN)


def _lemmatize(tokens):
    """POS-aware lemmatization. Comparatives and superlatives are left untouched."""
    alpha = [(i, t) for i, t in enumerate(tokens)
             if t.isalpha() and len(t) > 3 and not t.startswith("_")]
    if not alpha:
        return tokens
    tags = nltk.pos_tag([t for _, t in alpha])
    result = list(tokens)
    for (i, t), (_, tag) in zip(alpha, tags):
        if tag in {"JJR", "JJS", "RBR", "RBS"}:
            continue
        result[i] = _LEMMATIZER.lemmatize(t, _wordnet_pos(tag))
    return result


# ---------------------------------------------------------------------------
# Main entry points
# ---------------------------------------------------------------------------
def _brand_or_mention(match):
    return " google " if match.group(1).lower() in BRAND_HANDLES else " _mention_ "


def _rewrite_symbols(text: str, cfg: PrepConfig):
    """Cleaning stage: rewrite symbols as named tokens. Returns (text, flags)."""
    t = text
    for a, b in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'),
                 ("\u00ab", '"'), ("\u00bb", '"'), ("\u2014", " - "), ("\u2013", " - "),
                 ("\u2026", "..."), ("\u2022", "\n- ")):
        t = t.replace(a, b)
    t = _STRIP_RE.sub("", t)
    t = _URL_RE.sub(" _url_ ", t)
    t = _MENTION_RE.sub(_brand_or_mention, t)
    t = _HASHTAG_RE.sub(r" \1 ", t)

    flags = []
    if cfg.keep_style_flags:
        caps = [w for w in _CAPS_RE.findall(t) if w not in ACRONYMS]
        if caps:
            flags.append("_caps_")

    t = _KAOMOJI_RE.sub(" _emo_kaomoji_ ", t)
    for token, pattern in _EMOTICON_RULES:
        t = pattern.sub(f" {token} ", t)

    t = re.sub(r"[\u2192\u21D2\u279C\u2794\u27A1]", " _arrow_r_ ", t)
    t = re.sub(r"<[-=]+>", " _arrow_b_ ", t)
    t = re.sub(r"<[-=]+", " _arrow_l_ ", t)
    t = re.sub(r"[-=]+>", " _arrow_r_ ", t)

    t = re.sub(r"<(?=\S)([^<>\n]{1,200}?)(?<=\S)>", r" \1 ", t)
    t = re.sub(r">{2,}", " _gtgt_ ", t)
    t = re.sub(r"<{2,}", " _ltlt_ ", t)
    t = re.sub(r"(?m)^[ \t]*>[ \t]*", " _li_ ", t)
    t = re.sub(r"(?m)^[ \t]*-+[ \t]+", " _li_ ", t)
    t = re.sub(r"(?<=\s)>(?=\s)|(?<=\w)>(?=\w)", " _gt_ ", t)
    t = re.sub(r"(?<=\s)<(?=\s)|(?<=\w)<(?=\w)", " _lt_ ", t)
    t = re.sub(r"[<>]", " ", t)

    t = t.replace("**", "*")
    t = re.sub(r"\*([^*\n]{1,80}?)\*", r" _emph_ \1 ", t)
    t = t.replace("*", " _note_ ")

    t = re.sub(r'("[^"\n]{3,250}")\s*-+\s+(?=\S)', r"\1 _rebut_ ", t)
    t = t.replace('"', " _quote_ ")
    t = re.sub(r"(?<![\w])'([^'\n]{2,80}?)'(?![\w])", r" _quote_ \1 _quote_ ", t)

    t = re.sub(r"(?<=\s)-{1,3}(?=\s)", " _dash_ ", t)
    t = re.sub(r":(?=\s|$)", " _colon_ ", t)
    t = t.replace(":", " ")
    t = re.sub(r"\.{2,}", " _ellip_ ", t)

    t = re.sub(r"\?+", lambda m: " ? " + ("_multi_ " if len(m.group()) > 1 else ""), t)
    t = re.sub(r"!+", lambda m: " ! " + ("_multi_ " if len(m.group()) > 1 else ""), t)
    t = t.replace("\n", " _nl_ ")
    return t, flags


def clean_text(text: str, cfg: PrepConfig = DEFAULT_CFG) -> str:
    """Preprocess one tweet into a space-separated token string."""
    return _clean_cached(str(text), cfg)


@lru_cache(maxsize=None)
def _clean_cached(text: str, cfg: PrepConfig) -> str:
    t, flags = _rewrite_symbols(text, cfg)
    t = t.lower()  # case folding happens after the capital-letter flag has been recorded

    for a, b in _CONTRACTIONS.items():
        t = t.replace(a, b)
    t = re.sub(r"\b(\w+)n't\b", r"\1 not", t)
    t = re.sub(r"'re\b", " are", t)
    t = re.sub(r"'m\b", " am", t)
    t = re.sub(r"'ve\b", " have", t)
    t = re.sub(r"'ll\b", " will", t)
    t = re.sub(r"'d\b", " would", t)
    t = re.sub(r"\b(it|that|there|here|what|who|how|where|when|why|he|she)'s\b", r"\1 is", t)
    t = re.sub(r"'s\b", "", t)

    if cfg.normalize_entities:
        for pattern, replacement in _ENTITY_RULES:
            t = pattern.sub(replacement, t)

    t = re.sub(r"\d+(?:[.,]\d+)*\s*%", " _pct_ ", t)
    t = re.sub(r"\$\s*\d+(?:[.,]\d+)*|\d+(?:[.,]\d+)*\s*(?:\$|usd\b|dollars?\b|bucks\b)",
               " _money_ ", t)
    t = re.sub(r"\d+(?:[.,]\d+)*", " _num_ ", t)

    tokens = _TOKEN_RE.findall(t)

    normalized, elongated = [], False
    for tok in tokens:
        if tok[0].isalpha():
            tok, was_elongated = _fix_elongation(tok)
            elongated = elongated or was_elongated
            if cfg.normalize_slang:
                if tok in SLANG:
                    normalized.extend(SLANG[tok].split())
                    continue
                for pattern, replacement in _SLANG_REGEX:
                    if pattern.match(tok):
                        tok = replacement
                        break
        normalized.append(tok)
    tokens = normalized

    compare_tokens = compare_features(tokens) if cfg.keep_compare else []
    if cfg.keep_style_flags and elongated:
        flags.append("_elong_")

    stop = get_stopwords(cfg.stopwords)
    if stop:
        tokens = [w for w in tokens if w not in stop]
    tokens = [w for w in tokens if not (len(w) == 1 and w.isalpha() and w != "x")]

    if cfg.lemmatize:
        tokens = _lemmatize(tokens)

    if not cfg.keep_structure:
        tokens = [w for w in tokens if w not in STRUCT_TOKENS]
    else:
        tokens = [w for w in tokens if w != "_nl_"]
    if not cfg.keep_emoji:
        tokens = [w for w in tokens if not (w.startswith("_emo_") or EMOJI_RE.fullmatch(w))]
    if not cfg.keep_qmark:
        tokens = [w for w in tokens if w not in {"?", "!", "_multi_"}]

    return " ".join(tokens + compare_tokens + flags)


def clean_batch(texts, cfg: PrepConfig = DEFAULT_CFG):
    """Vectorised version for FunctionTransformer."""
    return [clean_text(t, cfg) for t in texts]


def clean_default(texts):
    """Argument-free wrapper so that the function pickles safely inside a Pipeline."""
    return clean_batch(texts, DEFAULT_CFG)


def bert_text(text: str) -> str:
    """Minimal preprocessing for transformers. Emoji, punctuation and casing are untouched."""
    t = str(text)
    t = _URL_RE.sub("http", t)
    t = _MENTION_RE.sub(lambda m: "@google" if m.group(1).lower() in BRAND_HANDLES else "@user", t)
    t = _STRIP_RE.sub("", t)
    t = t.replace("\n", " | ")
    return re.sub(r"\s+", " ", t).strip()


def eda_tokens(text: str, cfg: PrepConfig = DEFAULT_CFG):
    """Tokens for visualisation: no structural tokens and no overly common domain words."""
    domain = {"neon", "gemini", "google", "model", "ai"}
    return [w for w in clean_text(text, cfg).split()
            if not w.startswith("_") and w not in domain and w not in {"?", "!"}]

"""C4 fallback a-priori Civil Comments semantic predicates.

Used by `civil_residual_exp` ONLY if the C3 `civil_semantic` module is not yet
available.  Deterministic, label-free rules written from the annex B §3
semantic directions (insult/attack lexicon, profanity, threat patterns,
identity terms + attack context, negation/quote/second-person context,
structure flags marked non-semantic).  No labels are read here; support and
precision are audited by the experiment script on train only.

Interface mirrors C3 (`SEMANTIC_COLUMNS`, `PREDICATE_META`, `semantic_features`).
"""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np
import pandas as pd

VERSION = "c4_fallback_a_priori_v1"

_PROFANITY_STRONG = [
    "fuck", "fucks", "fucked", "fucker", "fuckers", "fucking", "fuckin",
    "motherfucker", "motherfucking", "shit", "shits", "shitty", "bullshit",
    "asshole", "assholes", "bastard", "bastards", "bitch", "bitches", "bitchy",
    "cunt", "dick", "dicks", "cock", "cocks", "pussy", "whore", "whores",
    "slut", "sluts", "prick", "pricks", "wanker", "twat",
]
_PROFANITY_MILD = [
    "damn", "damned", "hell", "crap", "crappy", "piss", "pissed", "screw",
    "screwed", "freaking", "friggin", "frigging", "darn", "ass", "asses",
    "jackass", "dumbass",
]
_SLURS = [
    "retard", "retards", "retarded", "faggot", "faggots", "fag", "fags",
    "nigger", "niggers", "nigga", "niggas", "kike", "kikes", "spic", "spics",
    "chink", "chinks", "wetback", "wetbacks", "tranny", "trannies", "dyke",
    "dykes", "coon", "coons", "towelhead", "towelheads", "raghead", "ragheads",
    "cripple", "cripples", "mongoloid",
]
_INSULTS = [
    "idiot", "idiots", "idiotic", "moron", "morons", "moronic", "stupid",
    "stupidity", "dumb", "dumbshit", "loser", "losers", "pathetic", "scum",
    "scumbag", "trash", "worthless", "clown", "fool", "fools", "foolish",
    "joke", "creep", "creeps", "creepy", "freak", "freaks", "ugly", "fat",
    "liar", "liars", "lying", "hypocrite", "hypocrites", "coward", "cowards",
    "ignorant", "clueless", "incompetent", "disgusting", "vile", "garbage",
    "jerk", "jerks", "buffoon", "imbecile", "dimwit", "numbskull",
    "brainwashed", "sheep", "troll", "trolls", "parasite", "parasites",
]
_NEGATIONS = [
    "not", "no", "never", "dont", "don't", "doesnt", "doesn't", "isnt",
    "isn't", "arent", "aren't", "wasnt", "wasn't", "werent", "weren't",
    "without", "nobody", "none", "hardly", "barely",
]
_SECOND_PERSON = [
    "you", "youre", "you're", "your", "youve", "you've", "youd", "you'd",
    "youll", "you'll", "u", "ur",
]
_IDENTITY_GROUPS = {
    "id_race": [
        "black", "blacks", "african", "africans", "mexican", "mexicans",
        "latino", "latinos", "latina", "latinas", "hispanic", "hispanics",
        "asian", "asians", "chinese", "japanese", "korean", "indian",
        "indians", "arab", "arabs", "white", "whites", "caucasian",
        "native", "immigrant", "immigrants",
    ],
    "id_religion": [
        "muslim", "muslims", "islam", "islamic", "christian", "christians",
        "catholic", "catholics", "jew", "jews", "jewish", "jewry", "hindu",
        "hindus", "sikh", "sikhs", "atheist", "atheists", "religion",
    ],
    "id_orientation": [
        "gay", "gays", "lesbian", "lesbians", "homosexual", "homosexuals",
        "bisexual", "bisexuals", "transgender", "trans", "queer", "lgbt",
        "lgbtq", "straight",
    ],
    "id_gender": [
        "woman", "women", "female", "females", "girl", "girls", "feminist",
        "feminists", "sexist", "misogynist", "misogyny",
    ],
    "id_disability": [
        "disabled", "disability", "autistic", "autism", "mentally ill",
        "wheelchair", "blind", "deaf", "handicapped",
    ],
    "id_nationality": [
        "america", "americans", "american", "russia", "russians", "russian",
        "china", "chinese", "mexico", "europe", "european", "africa",
        "african", "india", "israel", "israeli", "palestine", "palestinian",
        "iran", "iranian", "iraq", "iraqi", "korea", "korean", "japan",
        "japanese",
    ],
    "id_political": [
        "liberal", "liberals", "conservative", "conservatives", "democrat",
        "democrats", "republican", "republicans", "leftist", "leftists",
        "rightwing", "socialist", "socialists", "communist", "communists",
    ],
}

_THREAT_PHRASES = [
    "kill yourself", "kill yourselves", "kys", "go die", "go kill yourself",
    "hope you die", "hope you get killed", "wish you were dead",
    "you should die", "you deserve to die", "you need to die",
    "die in a fire", "i will kill you", "i'll kill you", "ill kill you",
    "gonna kill you", "going to kill you", "i will hurt you",
    "i'll hurt you", "beat the shit out of you", "beat you up",
    "i will find you", "i'll find you", "watch your back",
    "you are dead", "you're dead", "i know where you live",
    "shoot you", "i will shoot you", "stab you", "i will stab you",
    "rape you", "i will rape you", "want you dead", "you should be killed",
    "you should be shot", "someone should kill you",
]
_DEHUMANIZING = [
    "vermin", "cockroach", "cockroaches", "parasites", "subhuman",
    "subhumans", "plague", "rats", "leeches", "inhuman", "animals",
    "savages", "monsters", "filth",
]


def _term_re(terms: Sequence[str]) -> re.Pattern:
    ordered = sorted(terms, key=len, reverse=True)
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(t) for t in ordered)
                      + r")(?![a-z0-9])")


_PROF_RE = _term_re(_PROFANITY_STRONG)
_MILD_RE = _term_re(_PROFANITY_MILD)
_SLUR_RE = _term_re(_SLURS)
_INS_RE = _term_re(_INSULTS)
_ATTACK_RE = _term_re(_PROFANITY_STRONG + _SLURS + _INSULTS)
_NEG_RE = _term_re(_NEGATIONS)
_YOU_RE = _term_re(_SECOND_PERSON)
_DEHUM_RE = _term_re(_DEHUMANIZING)
_ID_RE = {k: _term_re(v) for k, v in _IDENTITY_GROUPS.items()}
_ID_ANY_RE = _term_re([t for v in _IDENTITY_GROUPS.values() for t in v])
_THREAT_PHRASE_RE = _term_re(_THREAT_PHRASES)
_THREAT_PATTERN = re.compile(
    r"(?<![a-z0-9])(?:i|i'll|ill|im|i'm|we|we'll|we're|gonna|going to|will|would)"
    r"(?![a-z0-9])[^.!?]{0,40}(?<![a-z0-9])"
    r"(?:kill|hurt|beat|shoot|stab|rape|destroy|burn|murder|punch|kill|smack)"
    r"(?![a-z0-9])[^.!?]{0,25}(?<![a-z0-9])(?:you|your|u|him|her|them)(?![a-z0-9])")
_WISH_HARM = re.compile(
    r"(?<![a-z0-9])(?:hope|wish|should|deserve|deserves|needs? to|ought to|oughta)"
    r"(?![a-z0-9])[^.!?]{0,30}(?<![a-z0-9])"
    r"(?:die|dies|dead|killed|hurt|suffer|burn|rot|shot)(?![a-z0-9])")
_QUOTE_RE = re.compile(r"[\"“”]|\b(?:said|says|wrote|writes|quote|quoted|according to)\b")
_ALLCAPS_RE = re.compile(r"\b[A-Z]{4,}\b")

_PREDICATE_SPECS = [
    ("prof_strong", "obscene", "lexicon", "strong profanity term present"),
    ("prof_mild", "obscene", "lexicon", "mild profanity/slang term present"),
    ("prof_negated", "obscene", "context", "profanity/attack term preceded by negation"),
    ("slur_any", "identity_attack", "lexicon", "targeted slur term present"),
    ("insult_any", "insult", "lexicon", "insult/derogatory term present"),
    ("insult_plus_you", "insult", "context", "second-person pronoun near an attack term"),
    ("insult_negated", "insult", "context", "insult term preceded by negation"),
    ("attack_quoted", "insult", "context", "attack term inside quote/reporting context"),
    ("attack_any", "toxicity", "lexicon", "any profanity/slur/insult term present"),
    ("attack_plus_you", "toxicity", "context", "second-person pronoun near an attack term"),
    ("threat_any", "toxicity", "pattern", "threat phrase/pattern or wish-harm detected"),
    ("threat_kill_you", "threat", "pattern", "direct kill/harm-you threat phrase/pattern"),
    ("wish_harm", "threat", "pattern", "wish/deserve harm pattern"),
    ("dehumanize_any", "toxicity", "lexicon", "dehumanizing term present"),
    ("id_any", "identity_attack", "lexicon", "any identity term present (bias-prone alone)"),
    ("id_race", "identity_attack", "lexicon", "race/ethnicity term present"),
    ("id_religion", "identity_attack", "lexicon", "religion term present"),
    ("id_orientation", "identity_attack", "lexicon", "sexual orientation term present"),
    ("id_gender", "identity_attack", "lexicon", "gender term present"),
    ("id_disability", "identity_attack", "lexicon", "disability term present"),
    ("id_nationality", "identity_attack", "lexicon", "nationality/country term present"),
    ("id_political", "identity_attack", "lexicon", "political group term present"),
    ("id_plus_attack", "identity_attack", "context", "identity term + attack term in text"),
    ("id_plus_slur", "identity_attack", "context", "identity term + slur term in text"),
    ("struct_upper_ratio", "toxicity", "structural_non_semantic",
     "uppercase letter ratio > 0.5 (structure flag)"),
    ("struct_exclaim_2plus", "toxicity", "structural_non_semantic",
     ">=2 exclamation marks (structure flag)"),
    ("struct_question_2plus", "toxicity", "structural_non_semantic",
     ">=2 question marks (structure flag)"),
    ("struct_allcaps_word", "toxicity", "structural_non_semantic",
     "word of >=4 uppercase letters (structure flag)"),
]

PREDICATE_META = [
    {"id": pid, "target": target, "kind": kind, "meaning": meaning,
     "provenance": "a_priori_fallback_lexicon"}
    for pid, target, kind, meaning in _PREDICATE_SPECS
]
SEMANTIC_COLUMNS = [m["id"] for m in PREDICATE_META]


def semantic_features(texts: Sequence[str]) -> pd.DataFrame:
    n = len(texts)
    out = np.zeros((n, len(SEMANTIC_COLUMNS)), dtype=np.float32)
    col = {c: i for i, c in enumerate(SEMANTIC_COLUMNS)}
    for i, raw in enumerate(texts):
        s = str(raw).lower()
        prof = _PROF_RE.search(s) is not None
        mild = _MILD_RE.search(s) is not None
        slur = _SLUR_RE.search(s) is not None
        ins = _INS_RE.search(s) is not None
        attack = prof or slur or ins
        attack_matches = list(_ATTACK_RE.finditer(s)) if attack else []
        attack_neg = attack_you = attack_quote = False
        for m in attack_matches:
            win_before = s[max(0, m.start() - 40):m.start()]
            win = s[max(0, m.start() - 40):min(len(s), m.end() + 40)]
            if _NEG_RE.search(win_before):
                attack_neg = True
            if _YOU_RE.search(win_before) or _YOU_RE.search(s[m.end():m.end() + 25]):
                attack_you = True
            if _QUOTE_RE.search(win):
                attack_quote = True
        id_flags = {k: (re_ is not None and re_.search(s) is not None)
                    for k, re_ in _ID_RE.items()}
        id_any = _ID_ANY_RE.search(s) is not None
        threat_kill = bool(_THREAT_PHRASE_RE.search(s)) or bool(_THREAT_PATTERN.search(s))
        wish = bool(_WISH_HARM.search(s))
        dehum = _DEHUM_RE.search(s) is not None
        alpha = [c for c in raw if c.isalpha()]
        upper_ratio = (sum(1 for c in alpha if c.isupper()) / len(alpha)) if alpha else 0.0
        vals = {
            "prof_strong": prof,
            "prof_mild": mild,
            "prof_negated": attack_neg,
            "slur_any": slur,
            "insult_any": ins,
            "insult_plus_you": attack_you,
            "insult_negated": attack_neg,
            "attack_quoted": attack_quote,
            "attack_any": attack,
            "attack_plus_you": attack_you,
            "threat_any": threat_kill or wish,
            "threat_kill_you": threat_kill,
            "wish_harm": wish,
            "dehumanize_any": dehum,
            "id_any": id_any,
            "id_race": id_flags["id_race"],
            "id_religion": id_flags["id_religion"],
            "id_orientation": id_flags["id_orientation"],
            "id_gender": id_flags["id_gender"],
            "id_disability": id_flags["id_disability"],
            "id_nationality": id_flags["id_nationality"],
            "id_political": id_flags["id_political"],
            "id_plus_attack": bool(id_any and attack),
            "id_plus_slur": bool(id_any and slur),
            "struct_upper_ratio": bool(upper_ratio > 0.5 and len(alpha) > 10),
            "struct_exclaim_2plus": raw.count("!") >= 2,
            "struct_question_2plus": raw.count("?") >= 2,
            "struct_allcaps_word": bool(_ALLCAPS_RE.search(raw)),
        }
        for k, v in vals.items():
            if v:
                out[i, col[k]] = 1.0
    return pd.DataFrame(out, columns=SEMANTIC_COLUMNS)

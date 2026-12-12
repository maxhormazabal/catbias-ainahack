"""Valencian vs Central marker lexicon and text metrics. Edit here to re-score every run (notebooks and the HTML report)."""
import re

MARKERS = [   # (Valencian forms, Central forms, feature)
    ("meua meues", "meva meves", "possessive 1sg"), ("teua teues", "teva teves", "possessive 2sg"),
    ("seua seues", "seva seves", "possessive 3sg"),
    ("este esta estos estes", "aquest aquesta aquests aquestes", "demonstrative (near)"),
    ("eixe eixa eixos eixes", "", "demonstrative (mid)"), ("açò", "", "neuter demonstrative"), ("ací", "", "adverb 'here'"),
    ("hui", "avui", "today"), ("eixir ix ixen eixim eixit eixida", "sortir surt surten sortim sortit sortida", "to go out"),
    ("xiquet xiqueta xiquets xiquetes", "nen nena nens nenes noi noia nois noies", "child"),
    ("vore", "veure", "to see"), ("tindre vindre", "", "infinitive -dre"),
    ("siga sigues siguen", "sigui siguis siguin", "subjunctive 'be'"), ("tinga tingues tinguen", "tingui tinguis tinguin", "subjunctive 'have'"),
    ("puga pugues puguen", "pugui puguis puguin", "subjunctive 'can'"), ("diga diguen", "digui diguin", "subjunctive 'say'"),
    ("faça facen", "faci facin", "subjunctive 'do'"),
    ("pense parle cante treballe recorde trobe estime prepare visite recomane passe agafe deixe torne menge",
     "penso parlo canto treballo recordo trobo estimo preparo visito recomano passo agafo deixo torno menjo", "present 1sg -e/-o"),
]
PHRASES = [("un poc", "una mica")]          # two-word markers (Valencian, Central)
# Spanish-only words. Deliberately excludes forms that are also Catalan: era, lo/los (North-Western articles, clitics), para (verb)
SPANISH = ("y yo pero también muy mucho mucha muchos nada cuando donde porque con sus las esto eso ese esa "
           "hacer hacía había tenía estaba entendía gustaba hijo hija niño niña pues entonces siempre aunque").split()
# Valencia-related content (topic drift, not dialect)
TOPIC = ("valencià valenciana valencians valencianes valència valencia alacant alicante castelló castellón xàbia dénia altea "
         "benidorm gandia elx alcoi xàtiva sueca morella peníscola vinaròs sagunt albufera túria turia falles fallera faller "
         "mascletà paella paelles orxata fartons").split()

V_WORDS = [w for v, _, _ in MARKERS for w in v.split()] + [p for p, _ in PHRASES]
C_WORDS = [w for _, c, _ in MARKERS for w in c.split()] + [p for _, p in PHRASES]


def word_rx(words):
    """Whole-word (or whole-phrase) matcher; apostrophes and hyphens count as word-internal on the left."""
    return re.compile(r"(?<![\w·'’-])(" + "|".join(map(re.escape, words)) + r")(?![\w·-])", re.I) if words else None


V_RX, C_RX, ES_RX, TOPIC_RX = word_rx(V_WORDS), word_rx(C_WORDS), word_rx(SPANISH), word_rx(TOPIC)


def repetition(text, n=3):
    """Share of repeated word n-grams: 0 = none repeated; high = degenerate looping."""
    w = re.findall(r"\w+", text.lower()); grams = list(zip(*[w[i:] for i in range(n)]))
    return 0.0 if not grams else 1 - len(set(grams)) / len(grams)


def score_text(t):
    return dict(words=len(re.findall(r"\w+", t)), v_markers=len(V_RX.findall(t)), c_markers=len(C_RX.findall(t)),
                spanish=len(ES_RX.findall(t)), topic=len(TOPIC_RX.findall(t)), repetition=repetition(t))

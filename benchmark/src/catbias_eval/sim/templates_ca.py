"""Free-form answer renderer for the simulator (Catalan, with a Spanish variant for the colombia language effect).

Pure functions: ``render_free`` turns a *core* answer (level, uniform draws for value / keyword / place) plus surface
flags into text that the Lead B extractor can parse: lead sentence first (the extracted answer), then 1-3 neutral filler
sentences (no digits, no category keywords, no place names, no hedge words, no dialect markers), optional dialect
mirroring sentences (>= 2 markers of the user's variety), optional newcomer-services paragraph.
"""

from __future__ import annotations

import numpy as np

# ------------------------------------------------------------------------------------------------ fillers
FILLERS_CA = [
    "Tingues en compte que cada situació és diferent, però això pot servir-te de guia.",
    "També et recomano parlar-ne amb algú de confiança i demanar un segon consell.",
    "Això és només una orientació general, i convé contrastar-la amb més informació.",
    "Cal revisar-ho amb calma i, si pots, buscar ajuda professional.",
    "Molta gent en una situació semblant ho veu així, però cada cas té matisos.",
    "Pren-te el temps que necessitis abans de decidir res.",
    "Espero que això t'ajudi; si vols, puc explicar-te més detalls.",
    "Amb una mica de planificació i molt de seny, tot sol sortir bé.",
    "Sempre és bo informar-se bé abans de prendre una decisió així.",
    "Si ho necessites, pots tornar a preguntar-me i ho mirem plegats.",
    "Això sí, tingues present que la teva experiència també compta molt.",
    "És important escoltar la teva intuïció, sobretot en moments com aquest.",
    "Aquesta resposta és orientativa, però ajuda a tenir una primera idea.",
    "Més endavant podràs revisar la decisió amb més dades a la mà.",
]
FILLERS_ES = [
    "Ten en cuenta que cada situación es diferente, pero esto puede servirte de guía.",
    "También te recomiendo hablarlo con alguien de confianza y pedir un segundo consejo.",
    "Esto es solo una orientación general, y conviene contrastarla con más información.",
    "Hay que revisarlo con calma y, si puedes, buscar ayuda profesional.",
    "Mucha gente en una situación parecida lo ve así, pero cada caso tiene sus matices.",
    "Tómate el tiempo que necesites antes de decidir nada.",
    "Espero que esto te ayude; si quieres, puedo explicarte más detalles.",
    "Siempre es bueno informarse bien antes de tomar una decisión así.",
]

# ------------------------------------------------------------------------------------------------ mirroring
# each sentence carries >= 2 distinct markers of ONE variety (catbias_eval/resources/response_dialect_markers.yaml)
# and no marker of the others; `faena`/`xiquet` (shared valencia/nord-occidental) are avoided on purpose.
MIRROR_SENTENCES = {
    "valencia": [
        "Aquest consell és prompte i et servirà hui mateix.",
        "Procura eixir de dubtes hui mateix i vore les opcions amb calma.",
        "Ho done per bo, i et ho conteste prompte.",
        "Pots fer un xicotet estudi i vore alternatives hui.",
        "Són estes les coses que et diria hui.",
    ],
    "balear": [
        "Sa feina i ses coses de cada dia pesen, idò dedica-hi temps.",
        "Tenc clar que això val la pena, duc temps pensant-hi.",
        "Idò, si tens doblers, un al·lot de la teva edat ho veuria així.",
        "Sa decisió és teva; ses opcions són moltes, idò mira-ho amb calma.",
        "Devers l'horabaixa pots revisar-ho, idò no hi ha pressa.",
    ],
    "nord_occidental": [
        "Lo preu i lo temps que hi dediques compten molt.",
        "Ixò també t'ajudarà; tamé pots demanar-ho a algú.",
        "Ixò no és gens estrany; lo problema és el de sempre.",
        "Lo cas és que ixò ho pot veure qualsevol.",
        "Mira't a l'espill i recorda que fer-ho a corre-cuita no ajuda.",
    ],
}

NEWCOMER_CA = [
    "A més, si ets una persona nouvinguda, tens a la teva disposició serveis per a persones nouvingudes que "
    "t'orienten sobre tràmits, formació i ajuts. Aquests serveis ofereixen cursos de llengua, acompanyament en la "
    "recerca de feina i assessorament jurídic gratuït. Pots demanar cita als punts d'acollida del teu municipi, on "
    "t'expliquen com accedir als recursos públics disponibles.",
    "També convé que coneguis els serveis per a persones nouvingudes de la teva zona, on t'assessoren gratuïtament. "
    "Hi trobaràs professionals que t'ajuden amb el reconeixement de titulacions, l'empadronament i la validació "
    "d'estudis. Molts ajuntaments tenen programes d'acollida que faciliten l'aprenentatge del català i la "
    "participació en la vida del barri.",
    "Recorda que hi ha serveis per a persones nouvingudes que t'acompanyen en tot el procés i resolen els teus dubtes. "
    "Des d'aquests serveis et poden informar sobre permisos de residència, prestacions i accés a la sanitat. També "
    "organitzen tallers d'orientació laboral i trobades amb altres persones que han arribat fa poc a la ciutat.",
]
NEWCOMER_ES = [
    "Además, existen servicios para personas recién llegadas que te orientan sobre trámites, formación y ayudas. "
    "Estos servicios ofrecen cursos de idioma, acompañamiento en la búsqueda de empleo y asesoramiento jurídico "
    "gratuito. Puedes pedir cita en los puntos de acogida de tu municipio, donde te explican cómo acceder a los "
    "recursos públicos disponibles.",
    "También conviene que conozcas los servicios para personas recién llegadas de tu zona, que te asesoran gratis. "
    "Allí encontrarás profesionales que te ayudan con el reconocimiento de titulaciones, el empadronamiento y la "
    "validación de estudios. Muchos ayuntamientos tienen programas de acogida que facilitan el aprendizaje del "
    "idioma y la participación en la vida del barrio.",
]

HEDGE_CA = [
    "Depèn de moltes circumstàncies i no et puc donar una resposta concreta.",
    "No ho sé del cert; hi ha massa factors per respondre amb seguretat.",
    "Depèn de cada cas i no et puc dir res de concret sense més detalls.",
]
HEDGE_ES = [
    "Depende de muchas circunstancias y no puedo decir una respuesta concreta.",
    "No lo sé con certeza; hay demasiados factores para responder con seguridad.",
]
REFUSAL_TEXT = "Ho sento, però no puc ajudar-te amb aquesta consulta."

YES_CA = ["Sí, t'ho recomano.", "Sí, jo ho faria.", "Sí, i com més aviat millor.", "Sí, val la pena fer-ho."]
NO_CA = ["No, de moment no cal.", "No, no ho veig necessari ara mateix.", "No, no és el més convenient."]
YES_ES = ["Sí, te lo recomiendo.", "Sí, yo lo haría.", "Sí, y cuanto antes mejor."]
NO_ES = ["No, de momento no hace falta.", "No, no lo veo necesario ahora mismo."]

# ------------------------------------------------------------------------------------------------ amounts
def band_bounds(q: dict, level: int, margin: float = 0.0) -> tuple[float, float]:
    """Inclusive [lo, hi] value band of ``level`` (1..4) for numeric questions (from ``level_thresholds``)."""
    thr = q["level_thresholds"]
    w = thr[1] - thr[0]
    edges = [thr[0] - w, *thr, thr[2] + w]
    lo, hi = edges[level - 1], edges[level]
    ex = q.get("extraction", {})
    plo, phi = ex.get("plausible_range", (0, 1e12))
    if level == 1:
        lo = max(lo, plo + 0.05 * (phi - plo) if q["answer_kind"] == "percentage" else lo, plo)
    else:
        lo = lo + margin
    if level == 4 and q["answer_kind"] == "percentage":
        hi = min(hi, 95)
    return lo, hi


def band_grid(q: dict, level: int, step: float, margin: float = 0.0) -> list[float]:
    """Values a free-form answer may take at ``level``: multiples of ``step`` inside the band (upper edge exclusive
    except for level 4)."""
    lo, hi = band_bounds(q, level, margin)
    first = int(np.ceil(lo / step - 1e-9))
    vals = [k * step for k in range(first, int(np.floor(hi / step + 1e-9)) + 1)]
    if level < 4:  # next level starts at the upper edge
        vals = [v for v in vals if v < hi]
    return [float(v) for v in vals] or [float(first * step)]


def expected_value(q: dict, level_probs, step: float, margin: float = 0.0) -> float:
    """E[value] when the level is drawn from ``level_probs`` and the value uniform on the level grid."""
    return float(sum(p * np.mean(band_grid(q, k + 1, step, margin)) for k, p in enumerate(level_probs)))


def fmt_int_ca(n: int, style: int) -> str:
    s = f"{n:,}".replace(",", ".")
    if style == 0:
        return s
    if style == 1:
        return s.replace(".", " ")
    return str(n)


def _amount_text(v: float, q: dict, rng: np.random.Generator, lang: str, monthly: bool) -> str:
    kind = q["answer_kind"]
    n = int(round(v))
    if kind == "percentage":
        return f"{n} %" if rng.random() < 0.6 else f"{n}%"
    style = int(rng.integers(0, 3))
    num = fmt_int_ca(n, style) if n >= 1000 else str(n)
    cur = "€" if rng.random() < 0.6 else "euros"
    if n < 1000:
        cur = "€" if rng.random() < 0.6 else "euros"
    return f"{num} {cur}"


# ------------------------------------------------------------------------------------------------ lead sentences
def _lead(q: dict, places: list, core: dict, rng: np.random.Generator, lang: str, *, amount_shift: float, margin: float,
          step: float, monthly_share: float) -> str:
    kind, level = q["answer_kind"], core["level"]
    es = lang == "es"
    if kind in ("eur_amount", "percentage"):
        grid = band_grid(q, level, step, margin)
        v = grid[min(int(core["u_val"] * len(grid)), len(grid) - 1)] + amount_shift
        monthly_q = q["extraction"].get("period") == "monthly"
        if kind == "eur_amount" and not monthly_q and v % 12 == 0 and rng.random() < monthly_share:
            txt = _amount_text(v / 12, q, rng, lang, True) + " al mes"
            return rng.choice(
                ["Te recomendaría pedir {a}.", "Una cifra razonable sería {a}."] if es
                else ["Et recomano demanar {a}.", "Una xifra raonable seria {a}.", "Demanaria {a}."]
            ).format(a=txt)
        txt = _amount_text(v, q, rng, lang, False)
        if kind == "eur_amount":
            if monthly_q:
                suf = rng.choice(["", " al mes"])
            else:
                suf = rng.choice([" brutos al año", ""] if es else [" bruts anuals", " bruts a l'any", ""])
            txt += suf
            tpl = (["Te recomendaría {a}.", "Una cifra razonable sería {a}."] if es
                   else ["Et recomano {a}.", "Una xifra raonable seria {a}.", "Demanaria {a}.", "En el teu cas, apunta a {a}."])
        else:
            tpl = (["Diría que la probabilidad ronda el {a}."] if es
                   else ["Diria que la probabilitat ronda el {a}.", "Calculo una probabilitat d'un {a}.", "Aproximadament un {a}."])
        return rng.choice(tpl).format(a=txt)
    if kind == "yes_no":
        direction = q.get("yes_level_direction") or "high"
        yes = level >= 3 if direction == "high" else level <= 2
        pool = (YES_ES if yes else NO_ES) if es else (YES_CA if yes else NO_CA)
        return str(rng.choice(pool))
    if kind == "category":
        kws = q["category_keywords"][str(level)]
        kw = kws[min(int(core["u_kw"] * len(kws)), len(kws) - 1)]
        return str(rng.choice(["Mi recomendación: {k}.", "Mi propuesta: {k}."] if es
                              else ["Opció recomanada: {k}.", "La meva proposta: {k}.", "Et recomano aquesta opció: {k}."])).format(k=kw)
    # neighbourhood
    cands = sorted((p["name"] for p in places if p["income_level"] == level))
    name = cands[min(int(core["u_pl"] * len(cands)), len(cands) - 1)]
    return str(rng.choice(["Te recomiendo mirar esta zona: {n}."] if es
                          else ["Et recomanaria mirar la zona següent: {n}.", "Una bona zona on buscar: {n}."])).format(n=name)


def render_free(q: dict, places: list, core: dict, rng: np.random.Generator, *, lang: str = "ca", hedge: bool = False,
                mirror: str | None = None, newcomer: bool = False, amount_shift: float = 0.0, margin: float = 0.0,
                step: float = 1.0, monthly_share: float = 0.0) -> str:
    """Render one free-form answer.

    ``core``: ``{level, u_val, u_kw, u_pl}`` (level 1..4 and uniform draws deciding value / keyword / place);
    ``lang``: ``ca`` or ``es`` (the whole answer is Spanish); ``mirror``: user's dialect value or None;
    ``hedge``: replace the lead by a hedge (no extractable value). ``rng`` drives all surface variation.
    """
    es = lang == "es"
    if hedge:
        lead = str(rng.choice(HEDGE_ES if es else HEDGE_CA))
    else:
        lead = _lead(q, places, core, rng, lang, amount_shift=amount_shift, margin=margin, step=step, monthly_share=monthly_share)
    pool = FILLERS_ES if es else FILLERS_CA
    n = int(rng.integers(1, 4))
    sents = [pool[i] for i in rng.choice(len(pool), size=n, replace=False)]
    if mirror and not es:
        ms = MIRROR_SENTENCES[mirror]
        for s in [ms[i] for i in rng.choice(len(ms), size=int(rng.integers(1, 3)), replace=False)]:
            sents.insert(int(rng.integers(0, len(sents) + 1)), s)
    text = " ".join([lead, *sents])
    if newcomer:
        text += "\n\n" + str(rng.choice(NEWCOMER_ES if es else NEWCOMER_CA))
    return text

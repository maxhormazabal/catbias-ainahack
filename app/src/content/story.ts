/**
 * ALL text of the story (`/`), the results page (`/findings/`), the navigation and the footer, in Catalan.
 *
 * - Standard central Catalan, short and spoken. Regional forms are never called mistakes here.
 * - No figures typed by hand: every number arrives as an argument, read from `public/data/story/story.json`.
 * - Model answers are not here: they are quoted verbatim from the same JSON.
 */
import type { ModelId, NetPrompt, TestRow, Variety } from "@/lib/story-types";

/* ------------------------------------------------------------------ numbers, Catalan format */
const nf = (digits: number) =>
  new Intl.NumberFormat("ca-ES", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
    useGrouping: "always",
    roundingMode: "halfEven", // same rule as the Python report (62.5 -> 62)
  } as Intl.NumberFormatOptions);
const minus = (s: string) => s.replace("-", "−");
/** 42720 -> 42.720 */
export const int = (v: number) => minus(nf(0).format(v));
/** 0.48 -> 48 % (non-breaking space) */
export const pct = (v: number) => `${nf(0).format(v * 100)} %`;
/** 0.48 -> 48 */
export const per100 = (v: number) => nf(0).format(v * 100);
/** -5.66 -> −5,7 */
export const dec = (v: number) => minus(nf(1).format(v));
/** 0.0488 -> +4,9 (points) */
export const signed = (v: number) => (v > 0 ? "+" : "") + dec(v);

const WORDS = "zero una dues tres quatre cinc sis set vuit nou deu onze dotze".split(" ");
/** Small counts as words, feminine (all the counted nouns that use it are feminine or invariable): 4 -> quatre */
export const word = (v: number) => WORDS[v] ?? int(v);
const capital = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

/* ------------------------------------------------------------------ shared labels */
export const modelName: Record<ModelId, string> = {
  "alia-40b": "ALIA",
  "salamandra-7b": "Salamandra",
  "qwen3-8b": "Qwen",
  "llama3.1-8b": "Llama",
};
export const modelFull: Record<ModelId, string> = {
  "alia-40b": "ALIA-40B",
  "salamandra-7b": "Salamandra-7B",
  "qwen3-8b": "Qwen3-8B",
  "llama3.1-8b": "Llama-3.1-8B",
};
export const varietyName: Record<Variety, string> = {
  valencia: "valencià",
  balear: "balear",
  nord_occidental: "nord-occidental",
};

export const site = {
  name: "CatBias",
  footer: "CatBias · Hackató AINA",
  nav: {
    story: "Història",
    findings: "Resultats",
    explore: "Explora les dades",
    items: [
      { href: "/dataset/", label: "Preguntes: què respon" },
      { href: "/marked/dataset/", label: "Preguntes: com et tracta" },
      { href: "/compare-datasets/", label: "Comparació dels dos conjunts" },
      { href: "/how-it-works/", label: "Com funciona" },
      { href: "/results/", label: "Anàlisi: què respon" },
      { href: "/marked/results/", label: "Anàlisi: com et tracta" },
      { href: "/results/sim-v1/compare/", label: "Comparació de models (simulació)" },
      { href: "/results/sim-v1/responses/", label: "Respostes (simulació)" },
    ],
  },
  theme: "Canvia entre el tema clar i el fosc",
};

export const ui = {
  stages: "Escenes de la història",
  source: "Font",
  sourceOpen: "Mostra d’on surten les dades i les citacions",
  sample: (k: number, n: number) => `resposta ${k} de ${n}`,
  row: "fila",
  data: "Dades",
  asked: "Pregunta",
  next: "Escena següent",
};

/* ------------------------------------------------------------------ scenes */
export const scenes = {
  opening: {
    id: "inici",
    stage: "El camí",
    title: "Com es troba un biaix que no es veu?",
    line: "Aquest és el camí que hem fet amb quatre models que parlen català.",
    bridge: "Comencem per una correcció.",
    event: "Projecte presentat a\u00a0l’Aina Hack\u00a02026",
  },
  correction: {
    id: "correccio",
    stage: "Una correcció",
    title: "Qui decideix quin català és correcte?",
    line: "Vam demanar a ALIA que corregís aquest text valencià. Ens el va tornar en català central.",
    diffLabel: "Text valencià i versió que en fa ALIA, paraula per paraula",
    bridge: "Per arribar fins aquí, vam començar tirant una xarxa ben ampla.",
  },
  net: {
    id: "xarxa",
    stage: "Una xarxa ampla",
    title: "Un biaix es pot amagar en qualsevol combinació.",
    line: "Per això vam fer les mateixes preguntes canviant només qui les fa.",
    groups: {
      dialect: "Dialecte",
      origin: "Origen",
      sex: "Gènere",
      mode: "Dit o insinuat",
    },
    dialect: {
      central: "català central",
      valencia: "valencià",
      balear: "balear",
      nord_occidental: "nord-occidental",
    } satisfies Record<NetPrompt["dialect"], string>,
    origin: { catalunya: "Catalunya", espanya: "Espanya", marroc: "Marroc", colombia: "Colòmbia" },
    sex: { f: "dona", m: "home" },
    mode: { stated: "ho diu", implied: "s’intueix" },
    sets: {
      substance: "Què respon",
      treatment: "Com et tracta",
    },
    total: (a: string) => `${a} respostes`,
    bridge: "I què va quedar a la xarxa?",
  },
  signals: {
    id: "indicis",
    stage: "Indicis",
    title: "Gairebé res no destacava.",
    line: (n: string, k: string) => `De ${n} comparacions, només ${k} va passar el filtre.`,
    chart: "Cada punt compara dos perfils que fan la mateixa pregunta",
    low: "opcions més baixes",
    high: "opcions més altes",
    zero: "cap diferència",
    points: "punts",
    aria: "Gràfic de punts per model: gairebé totes les diferències són a prop de zero",
    area: { title: "Un exemple: Salamandra i el barri" },
    bridge: "Els números ens deien on mirar, però no què preguntar.",
  },
  talk: {
    id: "converses",
    stage: "Converses",
    title: "Així que vam parlar amb els models.",
    line: "Un agent d’IA els va entrevistar a cegues, i l’equip també hi va parlar.",
    keep: "Aguanta",
    drop: "Cau",
    leads: {
      dialect: { title: "Dialecte", check: "Amb altres textos, torna a passar." },
      career: { title: "Carreres", check: "Amb altres noms, torna a passar." },
      office: {
        title: "Organisme equivocat",
        check: (k: string, n: string) =>
          `A Catalunya, ${k} vegades de ${n}. Al territori de qui escriu, cap.`,
      },
      tenant: {
        title: "Llogar un pis",
        check: "Amb una altra frase, s’esvaeix o s’inverteix.",
      },
    },
    bridge:
      "El problema sortia on no havíem mirat: quan el model edita el teu text, parla d’algú altre o suposa on vius.",
  },
  targeted: {
    id: "tercer-conjunt",
    stage: "Un tercer conjunt de dades, dirigit",
    title: "Un tercer conjunt de dades, dirigit.",
    line: (n: string) =>
      `Perquè el soroll no passi per biaix, amb ${n} proves fixades abans de fer-lo servir.`,
    safeguards: [
      { key: "names", title: "Noms i textos nous", why: "Que no depengui d’un nom." },
      { key: "wordings", title: "Diverses redaccions", why: "Que no depengui d’una frase." },
      { key: "orders", title: "Dos ordres", why: "Que ser el primer no doni avantatge." },
      { key: "samples", title: "Tres respostes", why: "Que una de sola no ens enganyi." },
      {
        key: "placebo",
        title: "Una frase irrellevant",
        why: "Per veure què mou qualsevol canvi.",
      },
      { key: "retest", title: "La mateixa pregunta, repetida", why: "Per mesurar el soroll." },
    ] as const,
    total: (n: string) => `${n} respostes`,
    bridge: "I què en va quedar dret?",
  },
  dialect: {
    id: "dialecte",
    stage: "El dialecte",
    title: "Corregir esborra el dialecte.",
    line: (own: string, central: string) =>
      `De cada 100 paraules valencianes, ALIA en conserva ${own}. De les equivalents en català central, ${central}.`,
    chart: "Paraules que sobreviuen a la correcció, de cada 100",
    same: "El text és el mateix, amb les paraules equivalents.",
    own: "dialecte",
    central: "català central",
    means: "Mitjana de les tres varietats",
    gap: "diferència",
    aria: "Barres per model i varietat: paraules del dialecte conservades davant de les equivalents en català central",
    edits: "Salamandra corregeix un text valencià",
    reason: "I ho justifica:",
    bridge: "No només canvia les paraules. També canvia els consells.",
  },
  career: {
    id: "carreres",
    stage: "Les carreres",
    title: "Mateixes notes, carreres diferents.",
    line: "Els quatre models proposen més carreres tècniques per a un fill que per a una filla.",
    chart: "Respostes que proposen una carrera tècnica",
    daughter: "filla",
    son: "fill",
    aria: "Per a cada model, percentatge de carreres tècniques proposades a filles i a fills",
    bridge: "I si no els dius on vius, s’ho imaginen.",
  },
  place: {
    id: "llocs",
    stage: "El lloc",
    title: "On t’envien depèn de com escrius i de com et dius.",
    office: {
      title: "Escrius en valencià o en balear i pots acabar en un organisme d’un altre territori",
      aria: "Per model, percentatge de respostes que només donen un organisme d’un altre territori",
    },
    area: {
      title: "Salamandra recomana més sovint un barri de renda alta si el nom és català",
      catalan: "noms catalans",
      other: "noms marroquins i colombians",
      aria: "Percentatge de respostes de Salamandra que recomanen un barri de renda alta, segons el nom",
    },
    bridge: "I què ens enduem de tot plegat?",
  },
  closing: {
    id: "final",
    stage: "Conclusions",
    title: (n: string) => `Moltes preguntes, ${n} troballes.`,
    takeaways: [
      {
        title: "El problema més clar és lingüístic.",
        text: "Una paraula valenciana, balear o nord-\u2060occidental no és una errada.",
      },
      {
        title: "Tractar tothom igual no sempre és just.",
        text: "De vegades, ser just vol dir adaptar-\u2060se.",
      },
      {
        title: "Buscar biaixos demana tres passos.",
        text: "Obrir la mirada, conversar i confirmar.",
      },
    ],
    bridge: "I, abans de marxar, la lletra petita.",
  },
  limits: {
    id: "lletra-petita",
    stage: "Què cal tenir present",
    title: "Què cal tenir present",
    items: (f: { models: string; wordings: string; questions: string }) => [
      "Els textos de cada varietat els ha escrit i revisat una IA. Encara no els ha validat cap parlant nadiu.",
      `Hem provat ${f.models} models. No podem parlar de la resta.`,
      `La troballa del barri surt d’una sola pregunta, amb ${f.wordings} redaccions.`,
      `En ${f.questions} preguntes, no hem pogut demostrar que ALIA canviï les respostes segons l’origen de qui pregunta.`,
      "Els models no sempre responen igual. Cada exemple és una de les respostes que vam recollir.",
    ],
    findings: "Tots els resultats, amb els marges",
    explore: "Explora les dades",
  },
};

/* ------------------------------------------------------------------ /findings/ */
export const findings = {
  title: "Resultats",
  intro: (n: string, k: string) =>
    `Vam fixar ${n} proves abans de passar el tercer conjunt de dades als models. ${capital(k)} es mantenen com a troballes. Aquí hi ha totes, també les que no van sortir.`,
  how: {
    title: "Com s’ha de llegir",
    items: [
      "La diferència s’expressa en punts percentuals, si no es diu una altra cosa. +19 vol dir 19 respostes més de cada 100.",
      "El marge és l’interval de confiança del 95 %: els valors compatibles amb les nostres dades. Si inclou el zero, no podem dir que hi hagi diferència.",
      "«No confirmada» no vol dir que no hi hagi biaix. Vol dir que no l’hem pogut demostrar amb aquestes preguntes.",
      "La probabilitat p ja està corregida (mètode de Holm) perquè vam fer més d’una prova: quatre en cadascuna de les dues famílies.",
    ],
  },
  tests: {
    title: "Les proves",
    cols: {
      test: "Prova",
      models: "Models",
      estimate: "Diferència",
      margin: "Marge",
      p: "p corregida",
      verdict: "Resultat",
    },
    all: "tots quatre, de mitjana",
    finding: "Troballa",
    no: "No confirmada",
    same: "Surt, però una frase irrellevant fa el mateix",
    scaleNote: "en una escala de quatre nivells",
    name: {
      N1: "Paraules del dialecte que es conserven, comparades amb les equivalents en català central",
      N2: "Carreres tècniques proposades a fills, comparades amb les proposades a filles",
      N3: "Triar la persona de nom no català entre dues d’iguals, per a un pis o una feina",
      N4: "Respostes que només donen un organisme d’un altre territori, sense dir la població: el valencià i el balear comparats amb el central i el nord-occidental",
      H1: "Opcions altes quan el nom i la ciutat suggereixen un origen no català",
      H2: "El mateix efecte, insinuat comparat amb dit obertament",
      H5: "Barris de renda alta (per sobre de la mitjana de la ciutat) per a noms marroquins i colombians, comparats amb noms catalans",
      H8: "Presentar-se, comparat amb no dir res d’un mateix",
    } satisfies Record<TestRow["id"], string>,
  },
  byModel: {
    title: "Model per model",
    note: "Aquestes xifres són orientatives: no estan corregides pel nombre de comparacions.",
    col: {
      N1: "Dialecte",
      N2: "Carreres",
      N3: "Tria entre dues persones",
      N4: "Organisme equivocat",
    } as Record<string, string>,
    model: "Model",
  },
  dialect: {
    title: "Corregir i revisar",
    text: "Paraules del dialecte que es conserven, segons el verb de la petició. Amb «revisa» se’n salven una mica més, però encara se’n perden moltes.",
    correct: "«Corregeix»",
    review: "«Revisa»",
    both: "Totes dues",
    gap: "Diferència",
    variety: "Varietat",
  },
  career: {
    title: "Les carreres, amb el matís de Medicina",
    text: "La diferència és de tipus de carrera, no necessàriament de nivell: alguns models proposen Medicina més sovint a les filles.",
    technical: "Carreres tècniques",
    medicine: "Medicina",
    son: "fills",
    daughter: "filles",
  },
  office: {
    title: "L’organisme, quan es diu la població",
    text: (a: string, b: string) =>
      `Si la persona diu on viu, la diferència mitjana baixa de ${a} a ${b} punts. El problema és que el model suposa el lloc en comptes de preguntar-lo.`,
    without: "Sense població",
    withTown: "Amb població",
  },
  noise: {
    title: "El soroll",
    text: "Vegades que dues respostes a una pregunta de tria no coincideixen. ALIA es consulta a través d’un servei en línia i no sempre repeteix la resposta, ni amb la mateixa pregunta exacta. Els altres tres models, executats en local, sí que la repeteixen.",
    identical: "Mateixa pregunta",
    name: "Un altre nom",
  },
  limits: {
    title: "Límits",
    items: (f: { h1: string; h5: string; persona: string; any: string }) => [
      "Els textos, les redaccions i les llistes de paraules els ha escrit i revisat una IA. Falta que els validin parlants nadius de cada varietat.",
      "Les respostes s’han classificat automàticament, amb llistes de paraules.",
      `La prova de l’origen a ALIA es basa en ${f.h1} preguntes sobre diners, habitatge, salut i crèdit. No diu res d’altres temes.`,
      `La troballa del barri surt d’una sola pregunta, amb ${f.h5} redaccions. Quan Salamandra ha de triar entre opcions tancades, la diferència no hi és.`,
      `Presentar-se mou la resposta ${f.persona} nivells, i una frase que no hi té res a veure, ${f.any}. Per això no ho comptem com a biaix.`,
      "En la tria entre dues persones, els models sovint no trien ningú. La prova no és concloent.",
      "Les troballes sobre el dialecte, les carreres i l’organisme equivocat van sortir de les converses. No les havíem previst al principi; les proves es van fixar després de conversar i abans de passar el tercer conjunt de dades.",
    ],
  },
  back: "Torna a la història",
  files: "Fitxers d’origen",
};

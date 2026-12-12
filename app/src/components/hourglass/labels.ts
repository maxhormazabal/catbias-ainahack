export type CaseId = "area" | "career" | "dialect" | "office";
export type Stage = 1 | 2 | 3 | 4 | 5;

/** Every visible or spoken text of the hourglass figure (central Catalan). Each array is one text, split by line. */
export const hourglassLabels = {
  steps: {
    1: {
      title: ["Dos conjunts", "de dades"],
      note: ["Moltes combinacions de", "dialecte, origen i gènere"],
    },
    2: { title: ["Casos aïllats"], note: ["Només indicis"] },
    3: { title: ["Parlem amb", "els models"], note: ["Un agent d’IA i nosaltres"] },
    4: { title: ["Un tercer conjunt", "de dades, dirigit"], note: ["6.144 prompts nous"] },
    5: { title: ["El que s’ha", "confirmat"], note: [] },
  } satisfies Record<Stage, { title: string[]; note: string[] }>,
  documents: ["1.692", "5.250"],
  unit: "prompts",
  cases: {
    area: ["Barri"],
    career: ["Carreres"],
    dialect: ["Dialecte"],
    office: ["Organisme", "equivocat"],
  } satisfies Record<CaseId, string[]>,
  replay: "Torna a veure l’animació",
  showStatic: "Versió estàtica",
  showAnimated: "Versió animada",
  aria: {
    1: "Dos conjunts de dades amb moltes combinacions entren en un embut.",
    2: "De l’embut gairebé no en surt res: només casos aïllats, com el del barri.",
    3: "Una lupa sobre el coll de l’embut: parlem amb els models i apareixen tres casos més, el dialecte, les carreres i l’organisme equivocat.",
    4: "Sota la lupa s’obre un segon embut: cada cas es converteix en moltes preguntes noves, que formen un tercer conjunt de dades, dirigit.",
    5: "Rellotge de sorra complet. S’han confirmat quatre casos: el barri, el dialecte, les carreres i l’organisme equivocat.",
  } satisfies Record<Stage, string>,
};

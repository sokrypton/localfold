/**
 * The confidence card: pLDDT, pTM, ipTM and the ranking score, by element id.
 *
 * Moved out of app/app.js, index.html's driver, when a second page shared it;
 * that page is gone and app.js is its one caller.
 *
 * 🔴 A MISSING ELEMENT IS NOT AN ERROR. The card is optional furniture - a
 * page that has no #metricIptm simply does not show ipTM - so every lookup is
 * guarded rather than asserted.
 *
 * @param {{meanPlddt?: number, ptm?: number, iptm?: number,
 *          multimerScore?: number}} [confidence] absent hides the card
 */
export function updateScoresCard(confidence) {
  const box = document.getElementById("predictionScoresBox");
  if (!box) return;
  if (!confidence) {
    box.style.display = "none";
    return;
  }
  box.style.display = "flex";
  // (null is no number either: a result's JSON writes an absent score as null, and Number(null) read it as 0.00 -
  // localfold #30; blank strings and booleans similarly coerce to 0/1 under Number())
  const real = (value) =>
    (typeof value === "number" || (typeof value === "string" && value.trim() !== "")) &&
    Number.isFinite(Number(value));
  const set = (id, value, digits) => {
    const node = document.getElementById(id);
    if (node) node.textContent = real(value) ? Number(value).toFixed(digits) : "-";
  };
  // A cell that has no number hides rather than showing a dash: a monomer has
  // no interface, and "ipTM -" reads as a measurement that failed.
  const cell = (id, shown) => {
    const node = document.getElementById(id);
    if (node) node.style.display = shown ? "flex" : "none";
  };
  set("metricMeanPlddt", confidence.meanPlddt, 1);
  set("metricPtm", confidence.ptm, 2);

  cell("metricIptmCell", real(confidence.iptm));
  if (real(confidence.iptm)) set("metricIptm", confidence.iptm, 2);

  // AlphaFold-Multimer's ranking score, which is what orders a set of
  // predictions rather than describing one.
  const ranking = real(confidence.multimerScore)
    ? confidence.multimerScore
    : (real(confidence.iptm) && real(confidence.ptm)
      ? 0.8 * Number(confidence.iptm) + 0.2 * Number(confidence.ptm)
      : undefined);
  cell("metricMultimerCell", real(ranking));
  if (real(ranking)) set("metricMultimer", ranking, 2);
}

/**
 * Keep the card on whatever frame the play bar is showing.
 *
 * 🔴 py2Dmol HAS NO FRAME-CHANGE CALLBACK, so this polls - which is what
 * app/app.js already does for the same reason and at the same interval. The
 * play button runs its own loop and the slider moves under the mouse; neither
 * announces itself, and a card that only updated when the page changed the
 * frame would freeze the moment a reader touched the bar.
 *
 * @param {() => {renderer: object|undefined, object: string|undefined}} source
 *   read fresh each tick: the viewer is rebuilt between runs.
 * @param {number} [interval]
 * @returns {() => void} stops the poll
 */
export function followActiveFrame(source, interval = 50) {
  let lastData;
  let lastIndex;
  let lastConfidence;
  const timer = setInterval(() => {
    try {
      const { renderer, object } = source();
      const data = renderer?.objectsData?.[object];
      const index = data?.currentFrame ?? renderer?.currentFrame;
      if (index == null || Number.isNaN(index)) {
        lastData = undefined;
        lastIndex = undefined;
        lastConfidence = undefined;
        return;
      }
      const confidence = data?.frames?.[index]?.confidence;
      if (data === lastData && index === lastIndex && confidence === lastConfidence) return;
      updateScoresCard(confidence);
      lastData = data;
      lastIndex = index;
      lastConfidence = confidence;
    } catch { /* a viewer mid-rebuild is not worth a message every 50 ms */ }
  }, interval);
  return () => clearInterval(timer);
}

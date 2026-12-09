/**
 * Helico's contact map: a three-state tokens x tokens matrix - 0 UNKNOWN, 1 NO CONTACT, 2 CONTACT - that the trunk
 * adds into z_init through Helico's contact table (`contact_conditioning/weights`). colabfold-cpp's
 * featurise/helico_contacts.h is the twin, sentence for sentence. As Helico's own inference.py contacts_from_pairs
 * builds it:
 *   - an unlisted pair is UNKNOWN, never ABSENT: a top-k list cannot tell "not a contact" from "did not make the cut",
 *     and the model was trained on that semantics;
 *   - a pair closer than 6 in sequence within one chain is DROPPED: pyconfind filters those out of the truth, so the
 *     model never saw one asserted;
 *   - a pair is symmetric, (i, j) and (j, i) the same state.
 * The file is either
 *   - cf-mfold's contacts.json (MarinFold's record: "pairs" ranked, 1-based, highest first), of which the first `top`
 *     pairs are taken as CONTACT - by default L, the polymer residues (the top-L list Helico's benchmark conditions on;
 *     the whole ranked list would assert every pair), or
 *   - text, a pair a line: `i j` on the first chain, or `A:i B:j` across chains (A the first polymer chain, B the
 *     second, ...), optionally followed by `present`/`absent` (or 2/1; default present). Every line is taken unless
 *     `top` cuts it. `#` starts a comment.
 * Residues are numbered 1.. within their chain. A residue the model atomises (a modified one) takes its first token.
 */

export const HELICO_MIN_SEPARATION = 6;   // helico.contacts.MIN_SEQ_SEPARATION

function isJson(text) {
  const first = text.search(/[^ \t\r\n]/);
  return first >= 0 && text[first] === "{";
}

/** The file's pairs: [{chainA, resA, chainB, resB, state}], in order. */
export function readContactFile(path, text) {
  const out = [];
  if (isJson(text)) {
    const doc = JSON.parse(text);
    if (!Array.isArray(doc?.pairs)) throw new Error(`${path}: a JSON contact file wants a "pairs" list (cf-mfold's contacts.json)`);
    for (const p of doc.pairs) {
      if (!Array.isArray(p) || p.length < 2 || typeof p[0] !== "number" || typeof p[1] !== "number") {
        throw new Error(`${path}: every entry of "pairs" is [i, j]`);
      }
      out.push({ chainA: 0, resA: Math.trunc(p[0]), chainB: 0, resB: Math.trunc(p[1]), state: 2 });
    }
    return out;
  }
  const lines = text.split("\n");
  lines.forEach((raw, index) => {
    const lineNo = index + 1;
    const hash = raw.indexOf("#");
    const fields = (hash >= 0 ? raw.slice(0, hash) : raw).split(/\s+/).filter((x) => x !== "");
    if (fields.length === 0) return;
    if (fields.length !== 2 && fields.length !== 3) throw new Error(`${path}:${lineNo}: want \`i j [present|absent]\``);
    const residue = (field) => {
      const colon = field.indexOf(":");
      let chain = 0, number = field;
      if (colon >= 0) {
        const id = field.slice(0, colon);
        if (id.length !== 1 || id < "A" || id > "Z") {
          throw new Error(`${path}:${lineNo}: a chain is one letter A.. (the polymer chains in order), not ${id}`);
        }
        chain = id.charCodeAt(0) - 65;
        number = field.slice(colon + 1);
      }
      if (!/^[+-]?\d+$/.test(number)) throw new Error(`${path}:${lineNo}: not a residue number: ${field}`);
      return [chain, Number.parseInt(number, 10)];
    };
    const [chainA, resA] = residue(fields[0]);
    const [chainB, resB] = residue(fields[1]);
    let state = 2;
    if (fields.length === 3) {
      if (fields[2] === "present" || fields[2] === "2") state = 2;
      else if (fields[2] === "absent" || fields[2] === "1") state = 1;
      else throw new Error(`${path}:${lineNo}: a state is present or absent, not ${fields[2]}`);
    }
    out.push({ chainA, resA, chainB, resB, state });
  });
  return out;
}

/**
 * Sets batch.contactState (tokens x tokens, Float32Array) and returns a one-line account of what was kept.
 * `top` is the --contacts-top string ("" when not given).
 */
export function helicoContactState(batch, path, text, top = "") {
  const pairs = readContactFile(path, text);
  // each polymer chain's first global residue (residueOfToken counts polymer residues in chain order)
  const start = [];
  let residues = 0;
  for (const chain of batch.chains) { start.push(residues); residues += chain.length; }
  const tokenOf = new Int32Array(residues).fill(-1);
  for (let t = 0; t < batch.tokens; t += 1) {
    const r = batch.residueOfToken[t];
    if (r >= 0 && r < residues && tokenOf[r] < 0) tokenOf[r] = t;
  }
  let count = pairs.length;
  if (top !== "" && top !== undefined && top !== null) {
    if (!/^\d+$/.test(String(top))) throw new Error(`--contacts-top=${top}: want a count of pairs`);
    count = Math.min(count, Number.parseInt(String(top), 10));
  } else if (isJson(text)) {
    count = Math.min(count, residues);   // a ranked list: its top L
  }
  const T = batch.tokens;
  const state = new Float32Array(T * T);
  let kept = 0, close = 0, outside = 0, present = 0;
  for (let k = 0; k < count; k += 1) {
    const p = pairs[k];
    const token = (chain, res) => (chain < 0 || chain >= batch.chains.length || res < 1 || res > batch.chains[chain].length
      ? -1 : tokenOf[start[chain] + res - 1]);
    const ti = token(p.chainA, p.resA), tj = token(p.chainB, p.resB);
    if (ti < 0 || tj < 0) { outside += 1; continue; }
    if (p.chainA === p.chainB && Math.abs(p.resA - p.resB) < HELICO_MIN_SEPARATION) { close += 1; continue; }
    state[ti * T + tj] = p.state;
    state[tj * T + ti] = p.state;
    kept += 1;
    if (p.state === 2) present += 1;
  }
  if (outside) throw new Error(`${path}: ${outside} pair(s) name a residue the input does not have`);
  batch.contactState = state;
  let said = `contacts: ${kept} pairs from ${path} (${present} present, ${kept - present} absent`;
  if (close) said += `; ${close} closer than ${HELICO_MIN_SEPARATION} in sequence dropped`;
  return `${said}), every other pair unknown`;
}

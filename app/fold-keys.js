/**
 * Pure cache-key and template-source helpers shared by app/app.js and the test suite.
 */

/**
 * Canonical per-chain modification key entries for ESMFold2's trunk cache.
 * Includes the normalised chain so moving a modification across chains misses the cache.
 *
 * @param {Array<{ chain?: number | string, code?: string, position: number }>} [modifications]
 * @returns {string[]}
 */
export function esmfold2ModificationKeys(modifications) {
  return (modifications ?? []).map((one) => {
    const chain = typeof one.chain === "string"
      ? one.chain.trim().toUpperCase()
      : (one.chain ?? 0);
    const code = String(one.code ?? "").trim().toUpperCase();
    return `${chain}:${code}@${one.position}`;
  }).sort();
}

/**
 * Shared fields preserved on every reconstructed template source, including any explicit
 * queryIndices/templateIndices `mapping` (even an empty `[]` mapping).
 *
 * @param {Record<string, unknown>} template
 * @returns {Record<string, unknown>}
 */
export function templateSourceCommon(template) {
  return {
    chain: template.chain,
    spanChains: template.spanChains === true,
    origin: template.origin,
    ...(template.mapping == null ? {} : { mapping: template.mapping }),
    ...(template.minConfidence == null ? {} : { minConfidence: template.minConfidence }),
  };
}

/**
 * Serializable AF3 trunk-cache key entry for one template source, including `mapping` and `minConfidence`.
 *
 * @param {Record<string, unknown>} template
 * @param {(text: string) => unknown} hash
 */
export function af3TemplateKeyEntry(template, hash) {
  return [
    template.chain,
    template.kind ?? null,
    template.source ?? null,
    template.chainId ?? null,
    template.spanChains === true,
    template.text === undefined ? null : hash(template.text),
    template.mapping == null ? null : template.mapping,
    template.minConfidence ?? 0,
  ];
}

/**
 * Deterministic AF2 template cache key text covering structure text, chain selection, `mapping` and `minConfidence`.
 *
 * @param {Array<Record<string, unknown>>} templateSources
 * @returns {string}
 */
export function af2TemplateKeyText(templateSources) {
  return templateSources.map((source) =>
    `${source.chain ?? ""}\u0000${source.text}\u0000${source.chainId ?? ""}`
    + `\u0000${source.mapping == null ? "auto" : JSON.stringify(source.mapping)}`
    + `\u0000${source.minConfidence ?? 0}`).join("\u0001");
}

import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';

const htmlPath = path.resolve(path.dirname(new URL(import.meta.url).pathname), '../index.html');
const html = fs.readFileSync(htmlPath, 'utf8');

// Verify mandatory safety notice & zero hardcoded API keys
assert.ok(html.includes('安全提醒：任何蘑菇辨識結果都唔可以當食用依據。'), 'Mandatory Cantonese safety warning must be present');
assert.ok(!/sk-[a-zA-Z0-9]{20,}/.test(html), 'No hardcoded DeepSeek/OpenAI API keys allowed');

const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1]);
const mainScript = scripts[scripts.length - 1];

const sandbox = { window: { addEventListener: () => {} }, document: {}, navigator: {} };
const fn = new Function(
  'window',
  'document',
  'navigator',
  mainScript +
    '\nreturn { SPECIES_DB, l2Normalize, cosineSimilarity, softmaxWithScale, fp16ToFloat32, fuseScores, decideSafetyVerdict, learnAdaptiveWeights, checkMorphologicalTriad };'
);
const api = fn(sandbox.window, sandbox.document, sandbox.navigator);
const spMap = Object.fromEntries(api.SPECIES_DB.map((s) => [s.id, s]));

// Core math tests
assert.ok(api.SPECIES_DB.length >= 36, `Expected >= 36 species, got ${api.SPECIES_DB.length}`);
const unit = api.l2Normalize([3, 4]);
assert.ok(Math.abs(Math.hypot(unit[0], unit[1]) - 1.0) < 1e-5, 'l2Normalize unit length');
assert.ok(api.l2Normalize([0, 0, 0]).every((x) => x === 0), 'l2Normalize zero guard');
assert.ok(Math.abs(api.cosineSimilarity([1, 0], [1, 0]) - 1.0) < 1e-5, 'cosineSimilarity identical');
assert.ok(Math.abs(api.cosineSimilarity([1, 0], [0, 1])) < 1e-5, 'cosineSimilarity orthogonal');
assert.ok(Math.abs(api.fp16ToFloat32(0x3c00) - 1.0) < 1e-4, 'fp16ToFloat32(1.0)');
assert.ok(Math.abs(api.fp16ToFloat32(0xb800) + 0.5) < 1e-4, 'fp16ToFloat32(-0.5)');

const probs = api.softmaxWithScale([0.32, 0.28, 0.25], 100);
assert.ok(Math.abs(probs.reduce((a, b) => a + b, 0) - 1.0) < 1e-5, 'softmax sums to 1');
assert.ok(probs[0] > probs[1] && probs[1] > probs[2], 'softmax preserves order');

// Danger-first safety tests
const vDeadly = api.decideSafetyVerdict(
  [
    { id: 'volvariella_volvacea', toxicity: 'edible', prob: 0.62 },
    { id: 'amanita_exitialis', toxicity: 'deadly', prob: 0.22 },
  ],
  spMap
);
assert.equal(vDeadly.severity, 'deadly', 'Deadly candidate in Top-5 must escalate severity to deadly');
assert.ok(vDeadly.lookalikeRisks.some((x) => x.id === 'amanita_exitialis'), 'Straw mushroom must trigger Amanita exitialis lookalike alert');

const vUnc = api.decideSafetyVerdict(
  [
    { id: 'lentinula_edodes', toxicity: 'edible', prob: 0.50 },
    { id: 'boletus_edulis', toxicity: 'edible', prob: 0.44 },
  ],
  spMap
);
assert.equal(vUnc.isUncertain, true, 'Narrow margin must trigger uncertainty');
assert.equal(vUnc.severity, 'uncertain', 'Uncertain edible must downgrade to uncertain');

// Morphological lethal triad check
assert.equal(api.checkMorphologicalTriad({ gills: 'white_gills', volva: 'both' }), true, 'White gills + ring/volva must trigger lethal Amanita triad warning');
assert.equal(api.checkMorphologicalTriad({ gills: 'pores', volva: 'none' }), false, 'Pores + no volva should not trigger Amanita triad');

// Few-shot fusion test
const fused = api.fuseScores(
  [
    { id: 'a', rawScore: 0.5, prob: 0.5 },
    { id: 'b', rawScore: 0.5, prob: 0.5 },
  ],
  { b: 0.99 },
  0.4
);
assert.equal(fused[0].id, 'b', 'Few-shot match should boost matched species to rank 1');

console.log(`ALL ${12} AUTOMATED TESTS PASSED! (Species DB: ${api.SPECIES_DB.length})`);

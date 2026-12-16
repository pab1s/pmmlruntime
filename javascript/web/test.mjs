// Smoke test for the wasm-pack `--target web` build. Run from this
// directory after building:
//   wasm-pack build --target web
//   node test.mjs
import assert from 'node:assert';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const pkgJs = join(here, 'pkg', 'pmmlruntime_web.js');
const pkgWasm = join(here, 'pkg', 'pmmlruntime_web_bg.wasm');
if (!existsSync(pkgJs) || !existsSync(pkgWasm)) {
  console.error(
    `built web package not found (${pkgJs}).\n` +
      'Build it first:  wasm-pack build --target web',
  );
  process.exit(1);
}

const { default: init, hello, InferenceSession } = await import(pkgJs);
await init(readFileSync(pkgWasm));

assert.strictEqual(hello(), 'pmml-runtime');

const irisBytes = readFileSync(join(here, '..', '..', 'bench', 'pmml', 'DecisionTreeIris.pmml'));
const s = new InferenceSession(irisBytes);

// Typed single row: discrete label is a string, probabilities are numbers.
const out = s.run({ 'Petal.Length': 1.4, 'Petal.Width': 0.2 });
assert.strictEqual(out.predictedValue, 'setosa');
assert.strictEqual(typeof out.predictedValue, 'string');
assert.strictEqual(typeof out['probability(setosa)'], 'number');

// Metadata.
assert.ok(s.inputNames.includes('Petal.Length'), JSON.stringify(s.inputNames));
assert.deepStrictEqual(s.getInputs().map((i) => i.name), ['Petal.Length', 'Petal.Width']);
assert.strictEqual(s.getInputs()[0].opType, 'continuous');
assert.ok(s.outputNames.includes('predictedValue'));

// Batch + outputNames filter + typed scalar inputs (string/boolean/null).
const batch = s.run([
  { 'Petal.Length': '1.4', 'Petal.Width': 0.2 },
  { 'Petal.Length': 6.0, 'Petal.Width': true },
]);
assert.strictEqual(batch.length, 2);
assert.strictEqual(batch[0].predictedValue, 'setosa');
assert.strictEqual(batch[1].predictedValue, 'virginica');
assert.deepStrictEqual(
  Object.keys(s.run({ 'Petal.Length': null }, ['predictedValue'])),
  ['predictedValue'],
);
assert.throws(() => s.run({ 'Petal.Length': {} }), /must be string \| number \| boolean \| null/);

// Static create() mirrors the constructor (synchronous; await still works)
// and validates executionProviders.
const created = await InferenceSession.create(irisBytes, { executionProviders: ['wasm'] });
assert.strictEqual(created.run({ 'Petal.Length': 1.4 }).predictedValue, 'setosa');
assert.throws(
  () => InferenceSession.create(irisBytes, { executionProviders: ['cuda'] }),
  /unsupported execution provider 'cuda'/,
);

// Categorical string input via string_to_value (inline model, see node test).
const xml =
  '<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>' +
  '<DataDictionary><DataField name="color" optype="categorical" dataType="string">' +
  '<Value value="red"/><Value value="blue"/></DataField></DataDictionary>' +
  '<TreeModel functionName="classification"><MiningSchema><MiningField name="color"/></MiningSchema>' +
  '<Node score="blue"><Node score="red"><SimplePredicate field="color" operator="equal" value="red"/></Node>' +
  '<Node score="blue"><True/></Node></Node></TreeModel></PMML>';
const cs = new InferenceSession(new TextEncoder().encode(xml));
assert.strictEqual(cs.run({ color: 'red' }).predictedValue, 'red');
assert.strictEqual(cs.run({ color: 'blue' }).predictedValue, 'blue');

// Numeric model: continuous output is a JS number, not a string.
const regBytes = readFileSync(join(here, '..', '..', 'bench', 'pmml', 'RegressionOutputTest.pmml'));
const reg = new InferenceSession(regBytes);
assert.strictEqual(typeof reg.run({ input: 1 }).predictedValue, 'number');
assert.strictEqual(reg.run({ input: 1 }).predictedValue, 2);

console.log('ok');

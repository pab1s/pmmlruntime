const assert = require('node:assert');
const fs = require('node:fs');
const path = require('node:path');
const { hello, InferenceSession } = require('./index.js');

const bench = path.join(__dirname, '..', '..', 'bench', 'pmml');
const irisPath = path.join(bench, 'DecisionTreeIris.pmml');

async function main() {
  assert.strictEqual(hello(), 'pmml-runtime');

  // Single row, typed outputs: discrete label stays a string.
  const s = new InferenceSession(irisPath);
  const out = s.run({ 'Petal.Length': 1.4, 'Petal.Width': 0.2 });
  assert.strictEqual(out.predictedValue, 'setosa');
  assert.strictEqual(typeof out.predictedValue, 'string');
  // Continuous outputs come back as numbers, never stringified.
  assert.strictEqual(typeof out['probability(setosa)'], 'number');

  // Metadata: active inputs only (target `Species` excluded).
  assert.ok(s.inputNames.includes('Petal.Length'), JSON.stringify(s.inputNames));
  assert.ok(!s.inputNames.includes('Species'));
  const inputs = s.getInputs();
  assert.deepStrictEqual(
    inputs.map((i) => i.name),
    ['Petal.Length', 'Petal.Width'],
  );
  assert.strictEqual(inputs[0].type, 'double');
  assert.strictEqual(inputs[0].opType, 'continuous');
  assert.ok(s.outputNames.includes('predictedValue'));
  assert.ok(s.getOutputs().some((o) => o.name === 'probability(setosa)'));

  // outputNames filters the returned keys.
  const filtered = s.run({ 'Petal.Length': 1.4, 'Petal.Width': 0.2 }, ['predictedValue']);
  assert.deepStrictEqual(Object.keys(filtered), ['predictedValue']);

  // Batch: array in -> array out, length preserved, per-row typed.
  const batch = s.run([
    { 'Petal.Length': 1.4, 'Petal.Width': 0.2 },
    { 'Petal.Length': 6.0, 'Petal.Width': 2.0 },
  ]);
  assert.strictEqual(batch.length, 2);
  assert.strictEqual(batch[0].predictedValue, 'setosa');
  assert.strictEqual(batch[1].predictedValue, 'virginica');

  // Typed inputs: numeric strings go through string_to_value, boolean is
  // 1/0 continuous, null is missing (still scored, key present).
  assert.strictEqual(
    s.run({ 'Petal.Length': '1.4', 'Petal.Width': '0.2' }).predictedValue,
    'setosa',
  );
  assert.strictEqual(
    s.run({ 'Petal.Length': true, 'Petal.Width': 0.2 }).predictedValue,
    'setosa',
  );
  assert.ok('predictedValue' in s.run({ 'Petal.Length': null, 'Petal.Width': 0.2 }));
  assert.throws(() => s.run({ 'Petal.Length': {} }), /must be string \| number \| boolean \| null/);

  // Bytes constructors: Buffer and plain Uint8Array both accepted.
  const bytes = fs.readFileSync(irisPath);
  assert.strictEqual(
    new InferenceSession(bytes).run({ 'Petal.Length': 1.4 }).predictedValue,
    'setosa',
  );
  assert.strictEqual(
    new InferenceSession(new Uint8Array(bytes)).run({ 'Petal.Length': 1.4 }).predictedValue,
    'setosa',
  );

  // Async-style factory + executionProviders validation.
  const created = await InferenceSession.create(irisPath, { executionProviders: ['cpu'] });
  assert.strictEqual(created.run({ 'Petal.Length': 1.4 }).predictedValue, 'setosa');
  await assert.rejects(
    async () => {
      await InferenceSession.create(irisPath, { executionProviders: ['cuda'] });
    },
    /unsupported execution provider 'cuda'/,
  );
  assert.throws(
    () => new InferenceSession(irisPath, { executionProviders: ['tpu'] }),
    /unsupported execution provider 'tpu'/,
  );

  // Categorical string input -> string_to_value interning (inline model so
  // the expected scores are obvious: red when color == "red", else blue).
  const xml =
    '<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header/>' +
    '<DataDictionary><DataField name="color" optype="categorical" dataType="string">' +
    '<Value value="red"/><Value value="blue"/></DataField></DataDictionary>' +
    '<TreeModel functionName="classification"><MiningSchema><MiningField name="color"/></MiningSchema>' +
    '<Node score="blue"><Node score="red"><SimplePredicate field="color" operator="equal" value="red"/></Node>' +
    '<Node score="blue"><True/></Node></Node></TreeModel></PMML>';
  const cs = new InferenceSession(Buffer.from(xml));
  assert.strictEqual(cs.run({ color: 'red' }).predictedValue, 'red');
  assert.strictEqual(cs.run({ color: 'blue' }).predictedValue, 'blue');
  assert.strictEqual(cs.run({}).predictedValue, 'blue'); // missing -> fallback branch

  // Numeric model: continuous outputs are JS numbers (not "2" strings).
  // (GradientBoosterTest.pmml in this repo is a classification MiningModel —
  // its predictedValue is the string "event" — so the typeof-number check
  // uses the regression fixture RegressionOutputTest.pmml.)
  const gb = new InferenceSession(path.join(bench, 'GradientBoosterTest.pmml'));
  const gbOut = gb.run({ x: 1 });
  assert.strictEqual(gbOut.predictedValue, 'event');
  assert.strictEqual(typeof gbOut.predictedValue, 'string');

  const reg = new InferenceSession(path.join(bench, 'RegressionOutputTest.pmml'));
  const regOut = reg.run({ input: 1 });
  assert.strictEqual(typeof regOut.predictedValue, 'number');
  assert.strictEqual(regOut.predictedValue, 2);

  console.log('ok');
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});

// Type definitions for pmmlruntime-node (hand-written; keep in sync with
// src/lib.rs — `napi build` regenerates this file from the Rust signatures
// plus the #[napi(ts_arg_type = ...)] overrides noted there).

/** A typed scalar field value. `null` means missing. */
export type Value = string | number | boolean | null;

export interface SessionOptions {
  /**
   * Execution providers to enable. Only `"cpu"` and `"wasm"` exist; any
   * other entry is rejected at session creation.
   */
  executionProviders?: Array<"cpu" | "wasm">;
}

/** One active input (`getInputs`) or declared output (`getOutputs`). */
export interface NodeInfo {
  name: string;
  /** PMML `dataType` string, e.g. `"double"`, `"string"` (or `"unknown"`). */
  type: string;
  /** PMML `opType` string, e.g. `"continuous"`, `"categorical"` (or `"unknown"`). */
  opType: string;
}

export declare class InferenceSession {
  constructor(pathOrBytes: string | Uint8Array, options?: SessionOptions);

  /**
   * ORT-JS-style factory. Typed as returning a Promise to match the
   * ORT JavaScript shape (`await InferenceSession.create(...)` works).
   */
  static create(
    pathOrBytes: string | Uint8Array,
    options?: SessionOptions,
  ): Promise<InferenceSession>;

  /**
   * Score a single row: `{ "Petal.Length": 1.4 }` ->
   * `{ predictedValue: "setosa", ... }`. Outputs are typed:
   * continuous -> `number`, discrete -> `string`, missing -> `null`.
   */
  run(
    input: Record<string, Value>,
    outputNames?: string[],
  ): Record<string, Value>;
  /** Score a batch of rows, returning one output object per input row. */
  run(
    input: Array<Record<string, Value>>,
    outputNames?: string[],
  ): Array<Record<string, Value>>;

  getInputs(): NodeInfo[];
  getOutputs(): NodeInfo[];

  readonly inputNames: string[];
  readonly outputNames: string[];
}

export declare function hello(): string;

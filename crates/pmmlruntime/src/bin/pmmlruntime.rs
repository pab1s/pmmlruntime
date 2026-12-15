//! `pmmlruntime` command-line interface.
//!
//! Subcommands:
//!
//! - `score <model> [input] [--output out] [--format csv|jsonl]`
//! - `info <model>`
//! - `validate <model>`
//!
//! CSV scoring mirrors `examples/score_file.rs`: input is parsed with
//! `session::arrow::csv_str_to_record_batch`, output keys are sorted, and
//! `Discrete` values are resolved through `ir.symbol_names`.
//! JSONL scoring uses one JSON object per line in both directions
//! (numbers become `Continuous`, strings go through
//! `Session::string_to_value`, `null` becomes `Missing`, `Missing` outputs
//! become `null`).
//!
//! Exit codes: `0` success, `2` usage error, `1` runtime error
//! (`PmmlError` or I/O / parse failure; the message is printed to stderr).
//!
//! INTEGRATION-TODO (frozen Phase-1 core contract, built in parallel):
//! `info` currently derives model type and input/output names from
//! `session.ir`; repoint it at `Session::inputs()` / `outputs()` /
//! `model_metadata()` once that contract lands, and resolve `Discrete`
//! outputs via `Session::symbol_name` instead of `ir.symbol_names`.

use std::collections::{BTreeSet, HashMap};
use std::io::{Read, Write};
use std::process::ExitCode;

use pmmlruntime::ir::{MiningSchemaIr, ModelIr, OutputFieldIr};
use pmmlruntime::session::batch::Batch;
use pmmlruntime::session::{PmmlEnv, Session, SessionOptions};
use pmmlruntime::{PmmlError, Value};

const EXIT_OK: u8 = 0;
const EXIT_RUNTIME: u8 = 1;
const EXIT_USAGE: u8 = 2;

const HELP: &str = "\
pmmlruntime — PMML 4.4 scoring CLI

Usage:
  pmmlruntime score <model.pmml> [input] [--output <file>] [--format csv|jsonl]
  pmmlruntime info <model.pmml>
  pmmlruntime validate <model.pmml>
  pmmlruntime --help

Subcommands:
  score <model> [input]      Score rows from `input` (CSV with header, or
                             JSONL with --format jsonl). `-` reads stdin.
                             With no input, scores a single demo row (first
                             active field = 1.0, others missing), mirroring
                             examples/score_file.rs. Output goes to stdout
                             unless --output/-o is given; `-` means stdout.
                             --format csv (default) writes CSV with sorted
                             keys; --format jsonl writes one JSON object
                             per line. `--json` is an alias for jsonl.
  info <model>               Print model type and input/output field names.
  validate <model>           Load the model only; exit 0 if it loads.

Exit codes:
  0  success
  2  usage error (bad or missing arguments)
  1  runtime error (PmmlError / I/O / parse failure; see stderr)
";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Csv,
    Jsonl,
}

enum CliError {
    Usage(String),
    Runtime(String),
}

impl CliError {
    fn usage(msg: impl Into<String>) -> Self {
        Self::Usage(msg.into())
    }
    fn runtime(msg: impl Into<String>) -> Self {
        Self::Runtime(msg.into())
    }
}

impl From<PmmlError> for CliError {
    fn from(err: PmmlError) -> Self {
        Self::Runtime(err.to_string())
    }
}

impl From<std::io::Error> for CliError {
    fn from(err: std::io::Error) -> Self {
        Self::Runtime(err.to_string())
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::from(EXIT_OK),
        Err(CliError::Usage(msg)) => {
            eprintln!("error: {msg}\n\n{HELP}");
            ExitCode::from(EXIT_USAGE)
        }
        Err(CliError::Runtime(msg)) => {
            eprintln!("error: {msg}");
            ExitCode::from(EXIT_RUNTIME)
        }
    }
}

fn run(args: &[String]) -> Result<(), CliError> {
    let Some(cmd) = args.first().map(String::as_str) else {
        return Err(CliError::usage("missing subcommand"));
    };
    match cmd {
        "--help" | "-h" | "help" => {
            print!("{HELP}");
            Ok(())
        }
        "score" => cmd_score(&args[1..]),
        "info" => cmd_info(&args[1..], false),
        "validate" => cmd_info(&args[1..], true),
        other => Err(CliError::usage(format!("unknown subcommand: {other}"))),
    }
}

fn load_session(model: &str) -> Result<Session, CliError> {
    let env = PmmlEnv::new();
    Ok(Session::from_file(&env, model, SessionOptions::default())?)
}

fn cmd_info(args: &[String], validate_only: bool) -> Result<(), CliError> {
    let cmd = if validate_only { "validate" } else { "info" };
    // --help for a subcommand prints usage and succeeds.
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{HELP}");
        return Ok(());
    }
    let model = parse_single_model(args, cmd)?;
    let sess = load_session(&model)?;
    if validate_only {
        println!("valid: {model}");
        return Ok(());
    }
    // INTEGRATION-TODO: repoint at Session::inputs()/outputs()/model_metadata()
    // once the frozen Phase-1 contract lands; derive from `sess.ir` for now.
    let (mining_schema, output_fields) = model_parts(&sess.ir.model);
    println!("model_type: {}", model_type_name(&sess.ir.model));
    println!("inputs:");
    for fid in &mining_schema.active_fields {
        if let Some(name) = sess.ir.field_names.get(fid) {
            println!("  {name}");
        }
    }
    println!("outputs:");
    for name in output_names(&sess, mining_schema, output_fields) {
        println!("  {name}");
    }
    Ok(())
}

fn parse_single_model(args: &[String], cmd: &str) -> Result<String, CliError> {
    let mut positionals: Vec<&String> = Vec::new();
    for arg in args {
        if arg.starts_with('-') && arg != "-" {
            return Err(CliError::usage(format!("{cmd}: unknown option: {arg}")));
        }
        positionals.push(arg);
    }
    match positionals.as_slice() {
        [model] => Ok((*model).clone()),
        [] => Err(CliError::usage(format!("{cmd}: missing <model>"))),
        _ => Err(CliError::usage(format!(
            "{cmd}: expected exactly one <model> argument"
        ))),
    }
}

fn model_type_name(model: &ModelIr) -> &'static str {
    match model {
        ModelIr::Tree(_) => "TreeModel",
        ModelIr::Regression(_) => "RegressionModel",
        ModelIr::Mining(_) => "MiningModel",
        ModelIr::GeneralRegression(_) => "GeneralRegressionModel",
        ModelIr::Scorecard(_) => "Scorecard",
        ModelIr::Clustering(_) => "ClusteringModel",
        ModelIr::NaiveBayes(_) => "NaiveBayesModel",
        ModelIr::NearestNeighbor(_) => "NearestNeighborModel",
        ModelIr::SupportVectorMachine(_) => "SupportVectorMachineModel",
        ModelIr::NeuralNetwork(_) => "NeuralNetwork",
        ModelIr::Association(_) => "AssociationModel",
        ModelIr::RuleSet(_) => "RuleSetModel",
        ModelIr::AnomalyDetection(_) => "AnomalyDetectionModel",
        ModelIr::Baseline(_) => "BaselineModel",
        ModelIr::GaussianProcess(_) => "GaussianProcessModel",
        ModelIr::Text(_) => "TextModel",
        ModelIr::TimeSeries(_) => "TimeSeriesModel",
        ModelIr::Sequence(_) => "SequenceModel",
        ModelIr::BayesianNetwork(_) => "BayesianNetworkModel",
    }
}

fn model_parts(model: &ModelIr) -> (&MiningSchemaIr, &[OutputFieldIr]) {
    match model {
        ModelIr::Tree(m) => (&m.mining_schema, &m.output),
        ModelIr::Regression(m) => (&m.mining_schema, &m.output),
        ModelIr::Mining(m) => (&m.mining_schema, &m.output),
        ModelIr::Scorecard(m) => (&m.mining_schema, &m.output),
        ModelIr::Clustering(m) => (&m.mining_schema, &m.output),
        ModelIr::NaiveBayes(m) => (&m.mining_schema, &m.output),
        ModelIr::NearestNeighbor(m) => (&m.mining_schema, &m.output),
        ModelIr::SupportVectorMachine(m) => (&m.mining_schema, &m.output),
        ModelIr::NeuralNetwork(m) => (&m.mining_schema, &m.output),
        ModelIr::GeneralRegression(m) => (&m.mining_schema, &m.output),
        ModelIr::Association(m) => (&m.mining_schema, &m.output),
        ModelIr::RuleSet(m) => (&m.mining_schema, &m.output),
        ModelIr::AnomalyDetection(m) => (&m.mining_schema, &m.output),
        ModelIr::Baseline(m) => (&m.mining_schema, &m.output),
        ModelIr::TimeSeries(m) => (&m.mining_schema, &m.output),
        ModelIr::GaussianProcess(m) => (&m.mining_schema, &m.output),
        ModelIr::Text(m) => (&m.mining_schema, &m.output),
        ModelIr::Sequence(m) => (&m.mining_schema, &m.output),
        ModelIr::BayesianNetwork(m) => (&m.mining_schema, &m.output),
    }
}

fn output_names(
    sess: &Session,
    mining_schema: &MiningSchemaIr,
    output_fields: &[OutputFieldIr],
) -> Vec<String> {
    let mut names: Vec<String> = vec!["predictedValue".to_string()];
    if let Some(fid) = &mining_schema.target_field {
        if let Some(name) = sess.ir.field_names.get(fid) {
            if !names.contains(name) {
                names.push(name.clone());
            }
        }
    }
    for field in output_fields {
        if !names.contains(&field.name) {
            names.push(field.name.clone());
        }
    }
    names
}

struct ScoreArgs {
    model: String,
    input: Option<String>,
    output: Option<String>,
    format: Format,
}

fn parse_score_args(args: &[String]) -> Result<ScoreArgs, CliError> {
    let mut positionals: Vec<String> = Vec::new();
    let mut output: Option<String> = None;
    let mut format = Format::Csv;
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if arg == "--output" || arg == "-o" {
            i += 1;
            let Some(value) = args.get(i) else {
                return Err(CliError::usage("--output requires a value"));
            };
            output = Some(value.clone());
        } else if let Some(value) = arg.strip_prefix("--output=") {
            output = Some(value.to_string());
        } else if let Some(value) = arg.strip_prefix("-o=") {
            output = Some(value.to_string());
        } else if arg.len() > 2 && arg.starts_with("-o") && !arg.starts_with("--") {
            output = Some(arg[2..].to_string());
        } else if arg == "--format" {
            i += 1;
            let Some(value) = args.get(i) else {
                return Err(CliError::usage("--format requires a value"));
            };
            format = parse_format(value)?;
        } else if let Some(value) = arg.strip_prefix("--format=") {
            format = parse_format(value)?;
        } else if arg == "--json" {
            format = Format::Jsonl;
        } else if arg.starts_with('-') && arg != "-" {
            return Err(CliError::usage(format!("score: unknown option: {arg}")));
        } else {
            positionals.push(arg.clone());
        }
        i += 1;
    }
    match positionals.as_slice() {
        [model] => Ok(ScoreArgs {
            model: model.clone(),
            input: None,
            output,
            format,
        }),
        [model, input] => Ok(ScoreArgs {
            model: model.clone(),
            input: Some(input.clone()),
            output,
            format,
        }),
        [] => Err(CliError::usage("score: missing <model>")),
        _ => Err(CliError::usage(
            "score: expected <model> [input] [--output out] [--format csv|jsonl]",
        )),
    }
}

fn parse_format(value: &str) -> Result<Format, CliError> {
    match value {
        "csv" => Ok(Format::Csv),
        "jsonl" => Ok(Format::Jsonl),
        other => Err(CliError::usage(format!(
            "--format: expected csv or jsonl, got {other}"
        ))),
    }
}

fn cmd_score(args: &[String]) -> Result<(), CliError> {
    // `score --help` prints usage and succeeds instead of exiting 2.
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{HELP}");
        return Ok(());
    }
    let opts = parse_score_args(args)?;
    let sess = load_session(&opts.model)?;
    let rows = score_rows(&sess, &opts)?;
    let text = render_output(&sess, &rows, opts.format);
    write_output(opts.output.as_deref(), &text)
}

fn score_rows(sess: &Session, opts: &ScoreArgs) -> Result<Vec<HashMap<String, Value>>, CliError> {
    match (&opts.input, opts.format) {
        (None, _) => {
            // Single demo row, mirroring examples/score_file.rs: first
            // active field = 1.0, everything else missing.
            let mut row: HashMap<String, Value> = HashMap::new();
            let (mining_schema, _) = model_parts(&sess.ir.model);
            if let Some(fid) = mining_schema.active_fields.first() {
                if let Some(name) = sess.ir.field_names.get(fid) {
                    row.insert(name.clone(), Value::Continuous(1.0));
                }
            }
            let rows = vec![row];
            Ok(sess.run(&rows as &dyn Batch)?.into_rows())
        }
        (Some(input), Format::Csv) => {
            let csv = read_input(input)?;
            let batch = pmmlruntime::session::arrow::csv_str_to_record_batch(&csv, None, true)
                .map_err(CliError::runtime)?;
            Ok(sess.run(&batch as &dyn Batch)?.into_rows())
        }
        (Some(input), Format::Jsonl) => {
            let text = read_input(input)?;
            let rows = parse_jsonl(sess, &text)?;
            Ok(sess.run(&rows as &dyn Batch)?.into_rows())
        }
    }
}

fn read_input(input: &str) -> Result<String, CliError> {
    if input == "-" {
        let mut buf = String::new();
        std::io::stdin().read_to_string(&mut buf)?;
        Ok(buf)
    } else {
        Ok(std::fs::read_to_string(input)?)
    }
}

fn json_to_value(sess: &Session, field: &str, v: &serde_json::Value) -> Result<Value, CliError> {
    match v {
        serde_json::Value::Null => Ok(Value::Missing),
        serde_json::Value::Bool(b) => Ok(sess.string_to_value(field, &b.to_string())),
        serde_json::Value::Number(n) => n
            .as_f64()
            .map(Value::Continuous)
            .ok_or_else(|| CliError::runtime(format!("field {field}: invalid number {n}"))),
        serde_json::Value::String(s) => Ok(sess.string_to_value(field, s)),
        other => Err(CliError::runtime(format!(
            "field {field}: unsupported JSON value {other}"
        ))),
    }
}

fn parse_jsonl(sess: &Session, text: &str) -> Result<Vec<HashMap<String, Value>>, CliError> {
    let mut rows: Vec<HashMap<String, Value>> = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let parsed: serde_json::Value = serde_json::from_str(line)
            .map_err(|e| CliError::runtime(format!("line {}: invalid JSON: {e}", idx + 1)))?;
        let serde_json::Value::Object(map) = parsed else {
            return Err(CliError::runtime(format!(
                "line {}: expected a JSON object",
                idx + 1
            )));
        };
        let mut row: HashMap<String, Value> = HashMap::with_capacity(map.len());
        for (field, value) in &map {
            row.insert(field.clone(), json_to_value(sess, field, value)?);
        }
        rows.push(row);
    }
    Ok(rows)
}

fn resolve_discrete(sess: &Session, sid: pmmlruntime::SymbolId) -> String {
    sess.ir
        .symbol_names
        .get(&sid)
        .cloned()
        .unwrap_or_else(|| format!("Symbol({})", sid.0))
}

fn value_to_csv(sess: &Session, value: Option<&Value>) -> String {
    match value {
        Some(Value::Continuous(f)) => f.to_string(),
        Some(Value::Discrete(sid)) => resolve_discrete(sess, *sid),
        _ => String::new(),
    }
}

fn value_to_json(sess: &Session, value: Option<&Value>) -> serde_json::Value {
    match value {
        Some(Value::Continuous(f)) => serde_json::Number::from_f64(*f)
            .map_or(serde_json::Value::Null, serde_json::Value::Number),
        Some(Value::Discrete(sid)) => serde_json::Value::String(resolve_discrete(sess, *sid)),
        _ => serde_json::Value::Null,
    }
}

fn csv_escape(cell: &str) -> String {
    if cell.contains(',') || cell.contains('"') || cell.contains('\n') || cell.contains('\r') {
        format!("\"{}\"", cell.replace('"', "\"\""))
    } else {
        cell.to_string()
    }
}

fn sorted_keys(rows: &[HashMap<String, Value>]) -> Vec<String> {
    let mut keys: BTreeSet<String> = BTreeSet::new();
    for row in rows {
        keys.extend(row.keys().cloned());
    }
    keys.into_iter().collect()
}

fn render_output(sess: &Session, rows: &[HashMap<String, Value>], format: Format) -> String {
    match format {
        Format::Csv => render_csv(sess, rows),
        Format::Jsonl => render_jsonl(sess, rows),
    }
}

fn render_csv(sess: &Session, rows: &[HashMap<String, Value>]) -> String {
    let header = sorted_keys(rows);
    let mut out = String::new();
    out.push_str(
        &header
            .iter()
            .map(|k| csv_escape(k))
            .collect::<Vec<_>>()
            .join(","),
    );
    out.push('\n');
    for row in rows {
        let cells: Vec<String> = header
            .iter()
            .map(|k| csv_escape(&value_to_csv(sess, row.get(k))))
            .collect();
        out.push_str(&cells.join(","));
        out.push('\n');
    }
    out
}

fn render_jsonl(sess: &Session, rows: &[HashMap<String, Value>]) -> String {
    let header = sorted_keys(rows);
    let mut out = String::new();
    for row in rows {
        let mut obj = serde_json::Map::with_capacity(header.len());
        for key in &header {
            obj.insert(key.clone(), value_to_json(sess, row.get(key)));
        }
        out.push_str(&serde_json::Value::Object(obj).to_string());
        out.push('\n');
    }
    out
}

fn write_output(output: Option<&str>, text: &str) -> Result<(), CliError> {
    match output {
        None | Some("-") => {
            let mut stdout = std::io::stdout().lock();
            stdout.write_all(text.as_bytes())?;
            stdout.flush()?;
            Ok(())
        }
        Some(path) => {
            let mut file = std::fs::File::create(path)?;
            file.write_all(text.as_bytes())?;
            Ok(())
        }
    }
}

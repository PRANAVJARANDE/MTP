import fs from "node:fs/promises";
import path from "node:path";
import { Workbook, SpreadsheetFile } from "@oai/artifact-tool";

const [input, output, renderFlag] = process.argv.slice(2);
if (!input || !output) throw new Error("Pass report_data.json and an output .xlsx path");
const data = JSON.parse(await fs.readFile(input, "utf8"));
const cfg = data.manifest.config;
const runStatus = data.run_status?.state;
const conditionStatus = state => state.completed_rounds === cfg.num_rounds ? "Completed"
  : runStatus === "stopped" ? "Stopped" : runStatus === "failed" ? "Failed" : "In progress";
const workbook = Workbook.create();
const names = ["Comparison", "Rounds", "Client rounds", "Proofs", "Class results", "Partitions", "Method"];
const sheets = Object.fromEntries(names.map(name => [name, workbook.worksheets.add(name)]));
const colors = { navy: "#233B53", blue: "#3066BE", orange: "#CF6A32", gray: "#5E6B78" };
const letter = index => { let result = ""; for (index++; index; index = Math.floor((index - 1) / 26)) result = String.fromCharCode(65 + (index - 1) % 26) + result; return result; };
function literal(value) {
  if (value == null) return null;
  if (typeof value === "object") return JSON.stringify(value);
  return typeof value === "string" && /^[=+@]/.test(value) ? "'" + value : value;
}
function formatSheet(sheet, rows, columns) {
  sheet.showGridLines = false;
  const range = sheet.getRange(`A1:${letter(columns - 1)}${Math.max(rows, 2)}`);
  range.format.font = { name: "Arial", size: 10, color: "#203246" };
  range.format.columnWidth = 18;
  range.format.rowHeight = 22;
  range.format.verticalAlignment = "center";
}
function heading(sheet, address) {
  const range = sheet.getRange(address);
  range.format.fill = colors.navy;
  range.format.font = { name: "Arial", size: 10, bold: true, color: "#FFFFFF" };
  range.format.wrapText = true;
  range.format.rowHeight = 42;
  range.format.horizontalAlignment = "center";
}
function table(name, headers, rows) {
  const sheet = sheets[name];
  const end = rows.length + 1;
  formatSheet(sheet, end, headers.length);
  sheet.getRange(`A1:${letter(headers.length - 1)}${end}`).values = [headers, ...rows].map(row => row.map(literal));
  heading(sheet, `A1:${letter(headers.length - 1)}1`);
  if (rows.length) sheet.tables.add(`A1:${letter(headers.length - 1)}${end}`, true, name.replaceAll(" ", "") + "Data");
  sheet.freezePanes.freezeRows(1);
  return sheet;
}
function numberFormat(sheet, columns, end, format) {
  if (end < 2) return;
  for (const column of columns) sheet.getRange(`${column}2:${column}${end}`).setNumberFormat(format);
}

const roundRecords = Object.values(data.states).flatMap(state => state.rounds);
const roundFields = ["condition", "round", "validation_accuracy", "validation_loss", "test_accuracy", "test_loss",
  "audit_count", "proof_count", "proof_bytes", "training_seconds", "calibration_seconds", "feature_seconds",
  "commitment_seconds", "generation_seconds", "setup_seconds", "proving_seconds", "verification_seconds",
  "wall_seconds", "communication_bytes", "mean_distance", "mean_raw_score", "mean_priority", "selected_clients"];
const roundSheet = table("Rounds", ["Condition", "Round", "Validation accuracy", "Validation loss", "Test accuracy", "Test loss",
  "Clients audited", "Proofs generated", "Proof bytes", "Image SGD (s)", "Calibration including commitments (s)", "Feature statistics (s)",
  "Image commitments (s)", "Generation wall (s)", "Setup included in generation (s)", "Native proving (s)", "Verification wall (s)",
  "Round wall (s)", "Additional statistics JSON bytes", "Mean update distance", "Mean raw EMA score", "Mean threshold score", "Audited client IDs"],
  roundRecords.map(record => roundFields.map(field => record[field])));
numberFormat(roundSheet, ["B", "G", "H", "I", "S"], roundRecords.length + 1, "#,##0");
numberFormat(roundSheet, ["C", "E"], roundRecords.length + 1, "0.0%");
numberFormat(roundSheet, ["D", "F", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "T", "U", "V"], roundRecords.length + 1, "0.000");

const clientRecords = Object.values(data.states).flatMap(state => state.clients);
const clientFields = ["condition", "round", "client_id", "sample_count", "distance", "cosine", "update_norm",
  "raw_anomaly_score", "verification_multiplier", "threshold_score", "proof_requested", "raw_threshold_exceeded",
  "audit_streak", "proof_count", "proving_seconds", "calibration_applied", "calibration_steps", "actually_malicious"];
const clientSheet = table("Client rounds", ["Condition", "Round", "Client ID", "Training images", "Update distance", "Cosine similarity", "Update norm",
  "Raw EMA anomaly score", "Verification multiplier", "Threshold score", "Proof requested (1 or 0)", "Raw score meets threshold",
  "Consecutive audited rounds", "Proof count", "Native proving (s)", "Calibration applied", "Calibration steps", "Simulated malicious client"],
  clientRecords.map(record => clientFields.map(field => field === "proof_requested" ? Number(record[field]) : record[field])));
numberFormat(clientSheet, ["B", "C", "D", "M", "N", "Q"], clientRecords.length + 1, "#,##0");
numberFormat(clientSheet, ["E", "F", "G", "H", "I", "J", "O"], clientRecords.length + 1, "0.000");

const proofs = Object.values(data.states).flatMap(state => state.proofs);
const proofFields = ["condition", "round", "client_id", "stage", "passed", "audited_steps", "generation_seconds", "setup_seconds",
  "proving_seconds", "verification_seconds", "proof_bytes", "constraints", "layers", "sample_ids", "step_indices", "profile"];
const proofSheet = table("Proofs", ["Condition", "Round", "Client ID", "Training stage", "Verified", "Sampled steps", "Generation wall (s)",
  "Setup included in generation (s)", "Native proving (s)", "Verification wall (s)", "Compressed proof bytes", "Primary constraints",
  "Selected layers", "Sample IDs", "Step indices", "Circuit profile"], proofs.map(record => proofFields.map(field => record[field])));
numberFormat(proofSheet, ["B", "C", "F", "K", "L"], proofs.length + 1, "#,##0");
numberFormat(proofSheet, ["G", "H", "I", "J"], proofs.length + 1, "0.000");
proofSheet.getRange(`P1:P${Math.max(2, proofs.length + 1)}`).format.columnWidth = 45;

const classRows = [];
for (const [condition, state] of Object.entries(data.states)) {
  if (state.test) for (const row of state.test.per_class) classRows.push([condition, row.class_id,
    data.manifest.class_names[row.class_id], row.support, row.precision, row.recall, row.f1]);
}
const classSheet = table("Class results", ["Condition", "Class ID", "Class", "Test images", "Precision", "Recall", "F1"], classRows);
numberFormat(classSheet, ["B", "D"], classRows.length + 1, "#,##0");
numberFormat(classSheet, ["E", "F", "G"], classRows.length + 1, "0.0%");
if (!classRows.length) classSheet.getRange("A3").values = [["Final test results will appear after each condition completes."]];
classSheet.getRange("A3").format.columnWidth = 28;

const partitionRows = data.manifest.clients.map(client => [client.client_id, client.sample_count,
  client.label_entropy, client.dominant_class_share, ...client.class_counts, client.indices_sha256]);
const partitionSheet = table("Partitions", ["Client ID", "Training images", "Normalized label entropy", "Dominant class share",
  ...data.manifest.class_names, "Archive indices SHA256"], partitionRows);
numberFormat(partitionSheet, ["A", "B", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N"], 9, "#,##0");
numberFormat(partitionSheet, ["C", "D"], 9, "0.0%");
partitionSheet.getRange("O1:O9").format.columnWidth = 72;

const methodRows = [
  ["Configured rounds per condition", cfg.num_rounds], ["Clients", cfg.num_clients],
  ["Training images", data.manifest.training_images], ["Validation images", data.manifest.validation_images],
  ["Test images", data.manifest.test_images], ["Seed", cfg.seed], ["Dirichlet alpha", cfg.dirichlet_alpha],
  ["Proof threshold", cfg.proof_threshold], ["Inclusive direction", cfg.threshold_direction],
  ["Verification history applied", cfg.threshold_use_verification_history], ["Pass multiplier", cfg.pass_probability_decay],
  ["Anomaly decay", cfg.anomaly_decay], ["Samples per proof", cfg.proof_sample_count],
  ["Evaluation interval (rounds)", cfg.evaluation_interval],
  ["Calibration features per class", cfg.synthetic_samples_per_class], ["Initial model SHA256", data.manifest.initial_model_sha256],
  ["Saved initial model source", cfg.initial_model_path ?? "Generated from the recorded seed"],
  ["Shared data and initialization SHA256", data.manifest.pairing_sha256],
  ["Initialization check", Object.values(data.states).every(s => s.initial_model_sha256)
    ? Object.values(data.states).every(s => s.initial_model_sha256 === data.manifest.initial_model_sha256) ? "Matching" : "Mismatch"
    : "Pending"],
  ["Dataset source", data.manifest.dataset_source], ["Archive MD5", data.manifest.archive_md5],
  ["Measurements directory", data.source_directory], ["Threshold definition", cfg.threshold_use_verification_history ? "EMA anomaly score multiplied by successful-verification discount" : "Raw EMA anomaly score"],
  ["Anomaly formula", `Distance divided by the round maximum plus (1 - cosine similarity)/2. EMA retains ${cfg.anomaly_decay} of the previous score.`],
  ["Proof scope", data.manifest.proof_scope],
  ["Study scope", "One paired seed and all honest clients. Detection of malicious clients and statistical significance are unmeasured."],
  ["Selection history", cfg.threshold_use_verification_history
    ? "The permanent pass discount can suppress future audits. Raw scores are recorded separately to expose this effect."
    : "Threshold decisions use the raw EMA score. The successful-verification multiplier is recorded separately."],
  ["Communication measure", "Additional prototype/statistic JSON payload size. Model and commitment transport is excluded."],
  ["Comparison horizon", "Headline differences use rounds completed by both conditions."],
  ["Execution", data.manifest.execution ?? "Independent model states with matching initialization and data"],
  ["Distribution", "Dirichlet allocation changes class proportions and client image counts. Both conditions share exactly the same allocation."],
  ["Synthetic feature range", "Gaussian draws are rounded to Q65536 and clipped to [-64, 64)."],
  ["Timing scope", "Summed round times exclude initial dataset registration, Excel export and interrupted attempts. Setup is shown separately from native proving."],
  ...data.manifest.adaptations.map((text, index) => [`Implementation detail ${index + 1}`, text]),
  ...data.manifest.sources.map(source => [source.title, `${source.url}${source.section ? "  " + source.section : ""}`]),
];
const methodSheet = table("Method", ["Setting or source", "Value"], methodRows);
methodSheet.getRange(`A1:A${methodRows.length + 1}`).format.columnWidth = 44;
methodSheet.getRange(`B1:B${methodRows.length + 1}`).format.columnWidth = 115;
methodSheet.getRange(`B2:B${methodRows.length + 1}`).format.wrapText = true;
methodSheet.getRange(`B2:B${methodRows.length + 1}`).format.rowHeight = 42;

const summary = sheets.Comparison;
formatSheet(summary, 66, 15);
summary.tabColor = colors.navy;
summary.getRange("B2").values = [["Non-IID calibration comparison"]];
summary.getRange("B2").format.font = { name: "Arial", size: 15, bold: true, color: colors.navy };
summary.getRange("B4:E7").values = [
  ["Condition", "Completed rounds", "Configured rounds", "Run status"],
  ["baseline", data.states.baseline.completed_rounds, cfg.num_rounds, conditionStatus(data.states.baseline)],
  ["calibrated", data.states.calibrated.completed_rounds, cfg.num_rounds, conditionStatus(data.states.calibrated)],
  ["Rounds compared", data.common_rounds, null, data.complete ? "Final paired results" : runStatus === "stopped" ? "Stopped run" : "Interim results"],
];
heading(summary, "B4:E4");
summary.getRange("B4:B7").format.columnWidth = 37;
summary.getRange("C4:E7").format.columnWidth = 22;
summary.getRange("B8").values = [[`All clients with ${cfg.threshold_use_verification_history ? "discounted" : "raw EMA"} score ${cfg.threshold_direction === "above" ? ">=" : "<="} ${cfg.proof_threshold} submit proofs.`]];
summary.getRange("B8").format.font = { name: "Arial", size: 10, italic: true, color: colors.gray };
summary.getRange("B9:E9").values = [["Metric", "baseline", "calibrated", "Calibrated minus baseline"]];
heading(summary, "B9:E9");
const common = data.common_rounds;
const roundEnd = Math.max(2, roundRecords.length + 1);
const clientEnd = Math.max(2, clientRecords.length + 1);
const roundsRange = column => `'Rounds'!$${column}$2:$${column}$${roundEnd}`;
const clientRange = column => `'Client rounds'!$${column}$2:$${column}$${clientEnd}`;
const metrics = [
  ["Clients audited", "G", "sum", "#,##0"], ["Proofs generated", "H", "sum", "#,##0"],
  ["Proof bytes", "I", "sum", "#,##0"], ["Native proving time (s)", "P", "sum", "#,##0.0"],
  ["Setup time (s)", "O", "sum", "#,##0.0"], ["Total round time (s)", "R", "sum", "#,##0.0"],
  ["Mean update distance", "T", "mean", "0.000"], ["Mean raw EMA score", "U", "mean", "0.000"],
  ["Calibration stage time (s)", "K", "sum", "#,##0.0"],
];
for (let i = 0; i < metrics.length; i++) {
  const [label, sourceColumn, operation, format] = metrics[i];
  const row = i + 10;
  summary.getRange(`B${row}`).values = [[label]];
  for (const [column, mode] of [["C", "baseline"], ["D", "calibrated"]]) {
    const formula = operation === "sum"
      ? `=SUMIFS(${roundsRange(sourceColumn)},${roundsRange("A")},"${mode}",${roundsRange("B")},">0",${roundsRange("B")},"<="&$C$7)`
      : `=IF($C$7=0,"",AVERAGEIFS(${roundsRange(sourceColumn)},${roundsRange("A")},"${mode}",${roundsRange("B")},">0",${roundsRange("B")},"<="&$C$7))`;
    summary.getRange(`${column}${row}`).formulas = [[formula]];
  }
  summary.getRange(`E${row}`).formulas = [[`=IF($C$7=0,"",D${row}-C${row})`]];
  summary.getRange(`C${row}:E${row}`).setNumberFormat(format);
}
summary.getRange("B21:E21").values = [["Client ID", "baseline audits", "calibrated audits", "Difference"]];
heading(summary, "B21:E21");
for (let client = 0; client < 8; client++) {
  const row = client + 22;
  summary.getRange(`B${row}`).values = [[client]];
  for (const [column, mode] of [["C", "baseline"], ["D", "calibrated"]]) {
    summary.getRange(`${column}${row}`).formulas = [[`=COUNTIFS(${clientRange("A")},"${mode}",${clientRange("C")},B${row},${clientRange("B")},"<="&$C$7,${clientRange("K")},1)`]];
  }
  summary.getRange(`E${row}`).formulas = [[`=IF($C$7=0,"",D${row}-C${row})`]];
}
summary.getRange("B31:E33").values = [["Final test accuracy", null, null, null], ["Final test macro F1", null, null, null], ["Highest client audit count", null, null, null]];
for (const [column, condition] of [["C", "baseline"], ["D", "calibrated"]]) {
  const test = data.states[condition].test;
  summary.getRange(`${column}31:${column}32`).values = [[test?.accuracy ?? null], [test?.macro_f1 ?? null]];
  summary.getRange(`${column}33`).formulas = [[`=MAX(${column}22:${column}29)`]];
}
summary.getRange("C31:E32").setNumberFormat("0.0%");
summary.getRange("E31").formulas = [["=IF(AND(ISNUMBER(C31),ISNUMBER(D31)),D31-C31,\"\")"]];
summary.getRange("E32").formulas = [["=IF(AND(ISNUMBER(C32),ISNUMBER(D32)),D32-C32,\"\")"]];
summary.getRange("E33").formulas = [["=IF($C$7=0,\"\",D33-C33)"]];
summary.getRange("B34").values = [["Longest audit streak (rounds)"]];
for (const [column, condition] of [["C", "baseline"], ["D", "calibrated"]]) {
  const streaks = data.states[condition].clients.filter(row => row.round <= common).map(row => row.audit_streak);
  summary.getRange(`${column}34`).values = [[streaks.length ? Math.max(...streaks) : null]];
}

const chartRows = [];
for (let round = 0; round <= cfg.num_rounds; round++) {
  const baseline = data.states.baseline.rounds.find(r => r.round === round);
  const calibrated = data.states.calibrated.rounds.find(r => r.round === round);
  if (baseline?.validation_accuracy != null || calibrated?.validation_accuracy != null) chartRows.push([round, baseline?.validation_accuracy ?? null, calibrated?.validation_accuracy ?? null]);
}
const chartStart = 43;
summary.getRange(`B${chartStart}:D${chartStart + chartRows.length}`).values = [["Round", "baseline accuracy", "calibrated accuracy"], ...chartRows];
heading(summary, `B${chartStart}:D${chartStart}`);
summary.getRange(`C${chartStart+1}:D${chartStart+chartRows.length}`).setNumberFormat("0.0%");
const accuracyChart = summary.charts.add(chartRows.length > 1 ? "line" : "bar", summary.getRange(`B${chartStart}:D${chartStart + chartRows.length}`));
accuracyChart.title = chartRows.length > 1 ? "Validation accuracy across rounds" : "Initial validation accuracy";
accuracyChart.setPosition("G4", "P18");
accuracyChart.yAxis = { numberFormatCode: "0%", numberFormatSourceLinked: false };
const auditChart = summary.charts.add("bar", summary.getRange("B21:D29"));
auditChart.title = "Audit requests per client at matched rounds";
auditChart.setPosition("G21", "P35");
for (const chart of [accuracyChart, auditChart]) {
  if (chart.series.items[0]) chart.series.items[0].fill = colors.blue;
  if (chart.series.items[1]) chart.series.items[1].fill = colors.orange;
}
accuracyChart.series.items.forEach((series, i) => {
  if (chartRows.length > 1) series.line = { fill: i === 0 ? colors.blue : colors.orange, style: i === 0 ? "dashed" : "solid", width: 2 };
});

const insights = [];
if (common === 0) {
  insights.push("A paired difference will be calculated after both conditions finish at least one round.");
} else {
  const totals = condition => {
    const r = data.states[condition].rounds.filter(row => row.round > 0 && row.round <= common);
    const clients = data.states[condition].clients.filter(row => row.round <= common);
    const perClient = Array.from({length: 8}, (_, id) => clients.filter(row => row.client_id === id && row.proof_requested).length);
    return { audits: r.reduce((a,b) => a+b.audit_count, 0), proofs: r.reduce((a,b) => a+b.proof_count, 0),
      distance: r.reduce((a,b) => a+b.mean_distance, 0) / r.length,
      maximumAudits: Math.max(...perClient), longestStreak: Math.max(0, ...clients.map(row => row.audit_streak)) };
  };
  const baseline = totals("baseline"), calibrated = totals("calibrated");
  insights.push(`Across ${common} matched rounds, baseline requested ${baseline.audits} client audits and calibration requested ${calibrated.audits}.`);
  insights.push(`Calibration changed mean update distance from ${baseline.distance.toFixed(3)} to ${calibrated.distance.toFixed(3)}.`);
  const calibrationProofs = data.states.calibrated.proofs.filter(proof => proof.round <= common && proof.stage === "calibration").length;
  insights.push(`The baseline generated ${baseline.proofs} proofs. Calibration generated ${calibrated.proofs}, including ${calibrationProofs} proofs for its additional updates.`);
  if (data.states.baseline.test && data.states.calibrated.test) {
    const delta = 100 * (data.states.calibrated.test.accuracy - data.states.baseline.test.accuracy);
    insights.push(`Final test accuracy changed by ${delta.toFixed(2)} percentage points. Peak client audit counts were ${baseline.maximumAudits} and ${calibrated.maximumAudits}.`);
  } else {
    insights.push(`The longest audit streak was ${baseline.longestStreak} ${baseline.longestStreak === 1 ? "round" : "rounds"} for baseline and ${calibrated.longestStreak} ${calibrated.longestStreak === 1 ? "round" : "rounds"} for calibration.`);
  }
}
insights.push("All eight clients train honestly. Free-rider detection performance requires a separate attack experiment.");
insights.push("This is one paired seed. Differences describe this run and have no estimated variation across seeds.");
summary.getRange("B36").values = [["Measured observations"]];
summary.getRange("B36").format.font = { name: "Arial", size: 11, bold: true, color: colors.navy };
insights.forEach((text, i) => {
  summary.getRange(`B${37+i}`).values = [[text]];
  summary.getRange(`B${37+i}:P${37+i}`).format.wrapText = false;
});

workbook.recalculate();
const scalar = address => Number(summary.getRange(address).values[0][0]);
for (const [column, condition] of [["C", "baseline"], ["D", "calibrated"]]) {
  const matching = data.states[condition].rounds.filter(row => row.round > 0 && row.round <= common);
  for (const [row, field] of [[10, "audit_count"], [11, "proof_count"], [12, "proof_bytes"]]) {
    const expected = matching.reduce((sum, record) => sum + record[field], 0);
    if (scalar(`${column}${row}`) !== expected) throw new Error(`Workbook total ${column}${row} does not reconcile with measured ${field}`);
  }
}
if (common > 0) {
  const index = clientRecords.findIndex(row => row.round <= common);
  const record = clientRecords[index];
  const inputCell = clientSheet.getRange(`K${index + 2}`);
  const resultCell = `${record.condition === "baseline" ? "C" : "D"}${22 + record.client_id}`;
  const before = scalar(resultCell);
  try {
    inputCell.values = [[record.proof_requested ? 0 : 1]];
    workbook.recalculate();
    if (scalar(resultCell) !== before + (record.proof_requested ? -1 : 1)) throw new Error("Audit count did not recalculate after changing its source observation: " + JSON.stringify({before, after:scalar(resultCell), input:inputCell.values, result:summary.getRange(resultCell).values}));
  } finally {
    inputCell.values = [[Number(record.proof_requested)]];
    workbook.recalculate();
  }
}
const check = await workbook.inspect({ kind: "region", sheetId: "Comparison", range: "B9:E18", maxChars: 2500, tableMaxRows: 10, tableMaxCols: 4 });
const errors = await workbook.inspect({ kind: "match", searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!", options: { useRegex: true, maxResults: 20 }, maxChars: 2000 });
await fs.mkdir(path.dirname(output), { recursive: true });
await fs.writeFile(path.join(path.dirname(output), "workbook_checks.json"), JSON.stringify({ summary: check.ndjson, errors: errors.ndjson, commonRounds: common, insights }, null, 2));
if (renderFlag === "--render") {
  for (const [sheetName, range] of [["Comparison", "B2:P42"], ["Rounds", "A1:L12"], ["Client rounds", "A1:L12"],
    ["Proofs", "A1:L10"], ["Class results", "A1:G12"], ["Partitions", "A1:N9"], ["Method", "A1:B12"]]) {
    const preview = await workbook.render({ sheetName, range, scale: 1.5, format: "png" });
    await fs.writeFile(path.join(path.dirname(output), `preview_${sheetName.replaceAll(" ", "_")}.png`), new Uint8Array(await preview.arrayBuffer()));
  }
}
const file = await SpreadsheetFile.exportXlsx(workbook);
const temporary = output + ".tmp.xlsx";
await file.save(temporary);
await fs.rename(temporary, output);
console.log(JSON.stringify({ workbook: output, commonRounds: common, complete: data.complete }));

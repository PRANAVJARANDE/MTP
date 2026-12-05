// Reusable measured-data Excel report, authored with the bundled artifact tool.
import fs from "node:fs/promises";
import path from "node:path";
import { Workbook, SpreadsheetFile } from "@oai/artifact-tool";

const [input, target, renderFlag] = process.argv.slice(2);
if (!input || !target) throw new Error("Usage: build_cifar_report.mjs report_data.json output.xlsx [--render]");
const data = JSON.parse(await fs.readFile(input, "utf8"));
const wb = Workbook.create();
const names = ["Summary", "Rounds", "Proofs", "Layers", "Evaluation", "Classes", "Confusion", "Clients", "Method", "Validation"];
const sheets = Object.fromEntries(names.map(name => [name, wb.worksheets.add(name)]));
const navy = "#16324F", teal = "#007F86", muted = "#52657B";
const col = n => { let s = ""; for (n++; n; n = Math.floor((n-1)/26)) s = String.fromCharCode(65+(n-1)%26)+s; return s; };
const literal = value => value == null ? null : typeof value === "object" ? JSON.stringify(value) :
  typeof value === "string" && /^[=+@]/.test(value) ? "'"+value : value;
function base(sheet, rows, columns) {
  sheet.showGridLines = false;
  const range = sheet.getRange(`A1:${col(columns-1)}${Math.max(rows, 2)}`);
  range.format.font = { name: "Arial", size: 10, color: "#182B40" };
  range.format.rowHeight = 21;
  range.format.columnWidth = 17;
  range.format.verticalAlignment = "center";
  sheet.freezePanes.freezeRows(1);
}
function header(sheet, address) {
  const r = sheet.getRange(address);
  r.format.fill = navy;
  r.format.font = { name: "Arial", size: 10, bold: true, color: "#FFFFFF" };
  r.format.wrapText = true;
  r.format.rowHeight = 44;
}
function table(name, headers, rows, widths={}) {
  const s = sheets[name], last = col(headers.length-1), end = rows.length+1;
  base(s, end, headers.length);
  s.getRange(`A1:${last}${end}`).values = [headers, ...rows].map(row => row.map(literal));
  if (rows.length) s.tables.add(`A1:${last}${end}`, true, `${name}Data`);
  header(s, `A1:${last}1`);
  for (const [column, width] of Object.entries(widths)) s.getRange(`${column}1:${column}${end}`).format.columnWidth = width;
  if (rows.length) s.getRange(`A2:${last}${end}`).format.numberFormat = "0.000";
  return s;
}
function fmt(s, columns, end, format) {
  if (end<2) return;
  for (const c of columns) s.getRange(`${c}2:${c}${end}`).format.numberFormat = format;
}
const number = (value, scale=1) => typeof value === "number" ? value/scale : null;
const join = value => Array.isArray(value) ? value.join(", ") : null;
const config = data.manifest.config;
const architecture = data.manifest.architecture;
const arithmetic = data.numerical_profile;
const activation = `LeakyReLU slope 1/${arithmetic.negative_slope_denominator}, derivative 0 at zero`;
const shortActivation = `LeakyReLU (1/${arithmetic.negative_slope_denominator})`;
const rounds = [...data.rounds].sort((a,b) => a.mode.localeCompare(b.mode) || a.seed-b.seed || a.round-b.round);
const roundHeaders = ["Mode", "Seed", "Round", "Test accuracy", "Test loss (MSE/2)", "Wall (s)", "Training (s)",
  "Commitments (s)", "Replay (s)", "Proof generation wall (s)", "Setup included in generation (s)", "Verification (s)",
  "Evaluation (s)", "Valid proofs", "Proof bytes", "Audits", "Aggregated clients", "Rejected clients",
  "Selected client IDs", "Rejected client IDs", "Reformed client IDs", "Python CPU (s)", "Native CPU (s)",
  "Python peak to date (MiB)", "Native peak to date (MiB)", "Started (UTC)", "Finished (UTC)",
  "Diagnostic images","All-zero feature images","Feature nonzero fraction","Diagnostic predicted classes",
  "Validation accuracy","Validation loss","Accepted server step fraction","Validation backtracking",
  "Initial client draw weights","Anomaly scores","Client layer importance"];
const roundRows = rounds.map(r => [r.mode,r.seed,r.round,r.test_accuracy,r.test_loss,r.wall_seconds,r.training_seconds,
  r.commitment_seconds,r.replay_seconds,r.proof_generation_seconds,r.proof_setup_seconds,r.verification_seconds,
  r.evaluation_seconds,r.proof_count,r.proof_bytes,r.audit_count,r.accepted_clients.length,r.rejected_clients.length,
  join(r.selected_clients),join(r.rejected_clients),join(r.reformed_clients),r.python_cpu_seconds,r.native_cpu_seconds,
  number(r.python_peak_rss_bytes_to_date,1048576),number(r.native_peak_rss_bytes_to_date,1048576),r.started_utc,r.finished_utc,
  r.image_count,r.all_zero_feature_images,r.feature_nonzero_fraction,join(r.predicted_classes),
  r.validation_accuracy,r.validation_loss,r.step_fraction,r.backtracking,r.sampling_weights,r.anomaly_scores,r.layer_importance]);
const rs=table("Rounds",roundHeaders,roundRows,{A:23,S:27,T:27,U:27,Z:31,AA:31});
fmt(rs,["B","C","N","O","P","Q","R"],roundRows.length+1,"0");
fmt(rs,["D"],roundRows.length+1,"0.0%");
fmt(rs,["Z","AA"],roundRows.length+1,"yyyy-mm-dd hh:mm:ss");
fmt(rs,["AB","AC"],roundRows.length+1,"0");fmt(rs,["AD"],roundRows.length+1,"0.0%");
fmt(rs,["AF","AH"],roundRows.length+1,"0.0%");

const audits=[...data.audits].sort((a,b)=>a.mode.localeCompare(b.mode)||a.seed-b.seed||a.round-b.round||a.client_id-b.client_id);
const auditRows=audits.map(a=>[a.mode,a.seed,a.round,a.client_id,a.accepted,
  a.sampling_probability,a.client_sample_count,a.local_training_steps,a.proof_steps,a.proof_generation_seconds,
  a.native_prove_seconds,a.proof_setup_seconds,a.verification_seconds,a.proof_bytes,a.proof_artifact_bytes,
  a.constraints || null,join(a.sample_ids),join(a.step_indices),join(a.selected_layers),a.proof_profile,a.error,
  a.layer_importance,a.anomaly_score,a.sampling_interpretation,a.assumed_bad_sample_fraction,a.conditional_miss_bound]);
const ps=table("Proofs",["Mode","Seed","Round","Client ID","Proof accepted",
  "Initial draw weight","Client images","Local SGD steps","Audited steps","Generation wall (s)","Native proving (s)",
  "Setup included in generation (s)","Verification (s)","Compressed proof bytes","Proof JSON bytes","Primary constraints",
  "Sample IDs (client local)","Step indices","Checked layers","Circuit profile","Rejection reason",
  "Layer importance","Anomaly score","Sampling interpretation","Assumed bad-step fraction","Conditional miss bound"],auditRows,
  {A:23,Q:25,R:25,S:25,T:39,U:64});
fmt(ps,["B","C","D","G","H","I","N","O","P"],auditRows.length+1,"0");
fmt(ps,["F"],auditRows.length+1,"0.0%");
const layerRows=[];
for(const r of rounds){
  const currentAudits=audits.filter(a=>a.seed===r.seed&&a.mode===r.mode&&a.round===r.round);
  const scores=r.layer_importance ?? Object.fromEntries(currentAudits.map(a=>[a.client_id,a.layer_importance]));
  for(const [client,importance] of Object.entries(scores))for(const [layer,score] of Object.entries(importance)){
    const audit=currentAudits.find(a=>a.client_id===Number(client));
    layerRows.push([r.mode,r.seed,r.round,Number(client),layer,score,score>config.layer_threshold,Boolean(audit?.selected_layers?.includes(layer)),Boolean(audit)]);
  }
}
const ls=table("Layers",["Mode","Seed","Round","Client ID","Layer","Importance","Above threshold","Proven layer update","Client audited"],layerRows,{A:23,E:20});
fmt(ls,["B","C","D"],layerRows.length+1,"0");fmt(ls,["F"],layerRows.length+1,"0.0%");

const evaluations=data.evaluations ?? [];
const evalRows=evaluations.map(e=>[e.mode,e.seed,e.split,e.sample_count,e.loss,e.accuracy,e.balanced_accuracy,
  e.macro_precision,e.macro_recall,e.macro_f1,e.weighted_f1]);
const es=table("Evaluation",["Mode","Seed","Split","Images","Final loss (MSE/2)","Accuracy","Balanced accuracy",
  "Macro precision","Macro recall","Macro F1","Weighted F1"],evalRows,{A:23});
fmt(es,["B","D"],evalRows.length+1,"0");fmt(es,["F","G","H","I","J","K"],evalRows.length+1,"0.0%");
const cs=table("Classes",["Mode","Seed","Split","Class ID","Class","True support","Predicted count","Precision","Recall","F1"],
  data.classes.map(c=>[c.mode,c.seed,c.split,c.class_id,c.class_name,c.support,c.predicted_count,c.precision,c.recall,c.f1]),{A:23});
fmt(cs,["B","D","F","G"],data.classes.length+1,"0");fmt(cs,["H","I","J"],data.classes.length+1,"0.0%");

// Confusion matrices retain class names, true-row / prediction-column orientation, and count totals.
const conf=sheets.Confusion;
base(conf,Math.max(16,evaluations.length*15+1),12);
conf.getRange("A1:L1").merge();conf.getRange("A1").values=[["CONFUSION MATRICES — true class in rows; predicted class in columns"]];
header(conf,"A1:L1");
for(let g=0;g<evaluations.length;g++) {
  const e=evaluations[g], top=3+g*15;
  const classNames=Array.from({length:10},(_,i)=>data.classes.find(c=>c.mode===e.mode&&c.seed===e.seed&&c.split===e.split&&c.class_id===i)?.class_name ?? String(i));
  conf.getRange(`A${top}:L${top}`).merge();conf.getRange(`A${top}`).values=[[`${e.mode} | seed ${e.seed} | ${e.split}`]];
  conf.getRange(`A${top}:L${top}`).format.fill="#E7EEF4";
  conf.getRange(`A${top+1}:L${top+1}`).values=[["True / Predicted",...classNames,"True total"]];
  header(conf,`A${top+1}:L${top+1}`);
  const matrix=classNames.map((name,i)=>[name,...Array.from({length:10},(_,j)=>data.confusion.find(c=>c.mode===e.mode&&c.seed===e.seed&&c.split===e.split&&c.actual_class===i&&c.predicted_class===j)?.count ?? 0),null]);
  conf.getRange(`A${top+2}:L${top+11}`).values=matrix;
  conf.getRange(`B${top+2}:L${top+12}`).format.numberFormat="0";
  conf.getRange(`B${top+2}:K${top+11}`).conditionalFormats.add("colorScale",{colors:["#F4FAFC","#007F86"],thresholds:["min","max"]});
  for(let i=0;i<10;i++) conf.getRange(`L${top+2+i}`).formulas=[[`=SUM(B${top+2+i}:K${top+2+i})`]];
  conf.getRange(`A${top+12}`).values=[["Predicted total"]];
  conf.getRange(`B${top+12}:L${top+12}`).formulas=[Array.from({length:11},(_,i)=>`=SUM(${col(i+1)}${top+2}:${col(i+1)}${top+11})`)];
}
conf.getRange(`A1:A${Math.max(16,evaluations.length*15+1)}`).format.columnWidth=23;
conf.getRange(`B1:L${Math.max(16,evaluations.length*15+1)}`).format.columnWidth=13;

const clientRows=data.clients.map(c=>[c.mode,c.seed,c.client_id,c.sample_count,...Array.from({length:10},(_,i)=>c[`class_${i}`])]);
const cl=table("Clients",["Mode","Seed","Client ID","Images",...Array.from({length:10},(_,i)=>`Class ${i} images`)],clientRows,{A:23});
fmt(cl,["B","C","D",...Array.from({length:10},(_,i)=>col(i+4))],clientRows.length+1,"0");

const methods=[
  ["Run","Status",data.completed?"All configured experiments completed":"Partial report; experiment incomplete"],
  ["Run","Created UTC",data.created_utc],
  ["Run","Circuit profile",data.manifest.profile],
  ["Model","Parameters",architecture.parameters],
  ["Model","Architecture",`VGG11 depth: conv widths ${architecture.channels.join(',')}; max pool after conv1,2,4,6,8; dense 4→16→16→10; ${shortActivation}`],
  ["Arithmetic","Numerical profile",`Q${arithmetic.scale} fixed point; straight-through rescale derivative; SGD batch 1, learning rate 1/${arithmetic.learning_rate_denominator}`],
  ["Arithmetic","Activation convention",activation],
  ["Dataset","Preprocessing",data.manifest.preprocessing],
  ["Dataset","Archive MD5",data.manifest.archive_md5],
  ["Dataset","Subset SHA256",data.manifest.subset_sha256],
  ["Proof","Public artifacts","Verifier-owned request and compressed proof only; private images, salts and witness stay local"],
  ["Metrics","Accuracy definition","Correct predictions / images; best accuracy includes untrained round 0"],
  ["Metrics","Macro metrics","Unweighted mean over all ten classes; undefined class precision/recall/F1 = 0"],
  ["Metrics","Audit scope","Selected client steps and layer updates only; empirical attack detection rates are not measured"],
  ["Metrics","Memory","Peak working set to date per process, not isolated round memory; blank = unavailable"],
  ["Metrics","Time","Round wall excludes learning preflight, registration and final classification/export; setup is INCLUDED in generation wall"],
  ["Metrics","Proof bytes","Binary compressed proof bytes; JSON artifact bytes are listed separately"],
  ...Object.entries(config).map(([k,v])=>["Configuration",k,literal(v)]),
  ...Object.entries(data.learning_preflight ?? {}).map(([k,v])=>["Learning preflight",k,literal(v)]),
  ...Object.entries(data.environment).map(([k,v])=>["Environment",k,literal(v)]),
  ...(data.run_timing?.sessions ?? []).flatMap((s,i)=>Object.entries(s).map(([k,v])=>["Session timing",`Session ${i+1}: ${k}`,k.endsWith("_utc") ? "'"+v : literal(v)])),
  ...(data.run_timing?.note ? [["Session timing","Coverage",data.run_timing.note]] : []),
  ...data.scope.map((s,i)=>["Scope",String(i+1),s]),
  ...data.sources.map(s=>["Source",s.name,`${s.source}; ${s.sections}`])];
const ms=table("Method",["Category","Item","Value / interpretation"],methods,{A:20,B:34,C:110});
ms.getRange(`A2:C${methods.length+1}`).format.numberFormat="General";
ms.getRange("C3").format.numberFormat="yyyy-mm-dd hh:mm:ss";
ms.getRange(`C2:C${methods.length+1}`).format.wrapText=true;
ms.getRange(`A2:C${methods.length+1}`).format.rowHeight=38;
methods.forEach((row,i)=>{if(row[0]==="Learning preflight"&&row[1].endsWith("accuracy"))ms.getRange(`C${i+2}`).format.numberFormat="0.0%";});

const validationRows=data.validation.map(v=>["Cryptographic test",v.test,v.status]);
for(const [k,v] of Object.entries(data.validation_measurements ?? {})) {
  if(v && typeof v === "object") for(const [sub,val] of Object.entries(v)) validationRows.push(["Two-step timing fixture",`${k}.${sub}`,val]);
  else validationRows.push(["Validation environment",k,v]);
}
validationRows.push(["Scope","Benchmark data","The two-step proof benchmark uses real CIFAR samples and runs separately from the federated experiment"]);
const vs=table("Validation",["Category","Test / measurement","Measured result"],validationRows,{A:29,B:78,C:67});
vs.getRange(`A2:C${validationRows.length+1}`).format.numberFormat="General";
vs.getRange(`B2:C${validationRows.length+1}`).format.wrapText=true;
vs.getRange(`A2:C${validationRows.length+1}`).format.rowHeight=34;

const sm=sheets.Summary;
base(sm,75,17);sm.freezePanes.freezeRows(5);
sm.getRange("A1:L1").merge();sm.getRange("A1").values=[[`CIFAR-10 • ${config.num_rounds} FEDERATED ROUNDS • CPU`]];
sm.getRange("A1:L1").format.font={name:"Arial",size:16,bold:true,color:navy};
sm.getRange("A1:L1").format.rowHeight=32;
sm.getRange("A2:L2").merge();sm.getRange("A2").values=[[data.completed?"Completed measured experiment; one row per mode and seed":"PARTIAL: configured experiments have not all completed"]];
sm.getRange("A2:L2").format.font={name:"Arial",size:10,color:muted};
sm.getRange("A3:L3").merge();sm.getRange("A3").values=[["Compact VGG11, 1,166 parameters | sampled training ZK proofs | Nova/Spartan | single federated mode"]];
sm.getRange("A3:L3").format.wrapText=true;sm.getRange("A3:L3").format.rowHeight=32;
const groups=[];
for(let i=0;i<rounds.length;i++) {
  const r=rounds[i];let g=groups.find(g=>g.mode===r.mode&&g.seed===r.seed);
  if(!g){g={mode:r.mode,seed:r.seed,start:i+2,end:i+2,final:r};groups.push(g);}g.end=i+2;g.final=r;
}
sm.getRange("A5:L5").values=[["Mode / seed","Rounds done","Final accuracy","Best accuracy","Final macro F1","Final loss",
  "Round wall (h)","Training (h)","Proving wall (h)","Valid proofs","Proof volume (MiB)","Mean verify (s/audit)"]];header(sm,"A5:L5");
groups.forEach((g,i)=>{
  const row=6+i, a=g.start,b=g.end, eIndex=evaluations.findIndex(e=>e.mode===g.mode&&e.seed===g.seed&&e.split==="test");
  sm.getRange(`A${row}:L${row}`).values=[[`${g.mode} / ${g.seed}`,g.final.round,null,null,null,null,null,null,null,null,null,null]];
  sm.getRange(`C${row}:L${row}`).formulas=[[
    `=Rounds!D${b}`,`=MAX(Rounds!D${a}:D${b})`,eIndex>=0?`=Evaluation!J${eIndex+2}`:'="pending"',
    `=Rounds!E${b}`,`=SUM(Rounds!F${a}:F${b})/3600`,`=SUM(Rounds!G${a}:G${b})/3600`,
    `=SUM(Rounds!J${a}:J${b})/3600`,`=SUM(Rounds!N${a}:N${b})`,`=SUM(Rounds!O${a}:O${b})/1048576`,
    `=IF(SUM(Rounds!P${a}:P${b})=0,"n/a",SUM(Rounds!L${a}:L${b})/SUM(Rounds!P${a}:P${b}))`]];
});
sm.getRange(`C6:E${Math.max(6,5+groups.length)}`).format.numberFormat="0.0%";
sm.getRange(`F6:L${Math.max(6,5+groups.length)}`).format.numberFormat="0.000";
sm.getRange(`J6:J${Math.max(6,5+groups.length)}`).format.numberFormat="0";
sm.getRange("A1:A75").format.columnWidth=27;
sm.getRange("B1:L75").format.columnWidth=15;
sm.getRange("A11:F11").values=[["ZK audit outcomes","Accepted proofs","Rejected proofs","Folded steps","Audits","Audit scope"]];header(sm,"A11:F11");
sm.getRange("A12:F12").values=[["zkvfl",audits.filter(a=>a.accepted).length,audits.filter(a=>!a.accepted).length,audits.reduce((n,a)=>n+(a.proof_steps??0),0),audits.length,"Sampled SGD/layers"]];
sm.getRange("H11:L11").merge();sm.getRange("H11").values=[["Read these results with their limits"]];header(sm,"H11:L11");
sm.getRange("H12:L14").merge();sm.getRange("H12").values=[["Proofs check sampled training steps and selected layers. Test accuracy is measured and may fluctuate. Validation backtracking can retain the previous model. One seed provides no cross-run confidence interval."]];
sm.getRange("H12:L14").format.wrapText=true;sm.getRange("H12:L14").format.font={name:"Arial",size:10,color:muted};

// Formula-backed chart helper, outside the visible summary panel.
sm.getRange(`N16:${col(13+groups.length)}16`).values=[["Round",...groups.map(g=>`${g.mode} / ${g.seed}`)]];
for(let r=0;r<=config.num_rounds;r++){
  const row=17+r;sm.getRange(`N${row}`).values=[[r]];
  groups.forEach((g,i)=>{
    const index=rounds.findIndex(x=>x.mode===g.mode&&x.seed===g.seed&&x.round===r);
    if(index>=0)sm.getRange(`${col(14+i)}${row}`).formulas=[[`=Rounds!D${index+2}`]];
  });
}
if(groups.length){
  const chart=sm.charts.add("line",sm.getRange(`N16:${col(13+groups.length)}${17+config.num_rounds}`));
  chart.title="Measured test accuracy by federated round";chart.setPosition("A16","L33");
  chart.yAxis={numberFormatCode:"0.0%",numberFormatSourceLinked:false};
}
sm.getRange("A35:L35").merge();sm.getRange("A35").values=[["Round 0 is untrained. Round totals exclude learning preflight, registration, final diagnostics and report export. Setup is included in proving wall time."]];
sm.getRange("A35:L35").format.wrapText=true;sm.getRange("A35:L35").format.rowHeight=34;
sm.getRange("A36:L36").merge();sm.getRange("A36").values=[["Raw data: Rounds and Proofs. Classification: Evaluation, Classes, Confusion. Data partition: Clients. Protocol and sources: Method. Tests: Validation."]];
sm.getRange("A36:L36").format.wrapText=true;sm.getRange("A36:L36").format.rowHeight=34;
const collapsed=groups.flatMap(g=>{
  const counts=data.classes.filter(c=>c.mode===g.mode&&c.seed===g.seed&&c.split==="test"&&c.predicted_count>0);
  return counts.length===1 ? [`${g.mode} / ${g.seed}: ${counts[0].class_name} (${counts[0].predicted_count} images)`] : [];
});
if(collapsed.length){
  sm.getRange("A38:L38").merge();sm.getRange("A38").values=[["Observed single-class prediction collapse — "+collapsed.join("; ")]];
  sm.getRange("A38:L38").format.wrapText=true;sm.getRange("A38:L38").format.rowHeight=38;
  sm.getRange("A38:L38").format.font={name:"Arial",size:10,bold:true,color:"#94482A"};
}

// Final single-mode resource totals link directly to measured source tables.
// Session elapsed time is an observed input in Method, including the original
// report export. CPU totals cover rounds only; process peaks are not additive.
if(data.run_timing?.sessions?.length===1 && groups.length===1){
  const lastRound=roundRows.length+1,lastProof=auditRows.length+1;
  const elapsedRow=methods.findIndex(r=>r[0]==="Session timing"&&r[1]==="Session 1: wall_seconds")+2;
  const epochRow=methods.findIndex(r=>r[0]==="Configuration"&&r[1]==="local_epochs")+2;
  sm.getRange("A40:F40").merge();sm.getRange("A40").values=[["MEASURED RUN COSTS"]];header(sm,"A40:F40");
  sm.getRange("H40:L40").merge();sm.getRange("H40").values=[["CPU AND AUDIT TOTALS"]];header(sm,"H40:L40");
  const costs=[
    ["Full worker elapsed",`=Method!C${elapsedRow}`,"s"],
    ["Local training",`=SUM(Rounds!G2:G${lastRound})`,"s"],
    ["Round commitments",`=SUM(Rounds!H2:H${lastRound})`,"s"],
    ["Witness replay",`=SUM(Rounds!I2:I${lastRound})`,"s"],
    ["Proof generation (includes setup)",`=SUM(Rounds!J2:J${lastRound})`,"s"],
    ["Native proving (excludes setup)",`=SUM(Proofs!K2:K${lastProof})`,"s"],
    ["Setup",`=SUM(Proofs!L2:L${lastProof})`,"s"],
    ["Verification wall",`=SUM(Proofs!M2:M${lastProof})`,"s"],
    ["Round evaluation",`=SUM(Rounds!M2:M${lastRound})`,"s"]
  ];
  const totals=[
    ["Python CPU, rounds",`=SUM(Rounds!V2:V${lastRound})/3600`,"h"],
    ["Native CPU, rounds",`=SUM(Rounds!W2:W${lastRound})/3600`,"h"],
    ["Python peak working set",`=MAX(Rounds!X2:X${lastRound})`,"MiB"],
    ["Native peak working set",`=MAX(Rounds!Y2:Y${lastRound})`,"MiB"],
    ["Accepted client audits","=B12","count"],
    ["Recursively folded steps","=D12","count"],
    ["Local SGD steps",`=SUM(Clients!D2:D${clientRows.length+1})*B6*Method!C${epochRow}`,"count"],
    ["Sampled step share","=K46/K47","fraction"]
  ];
  for(let i=0;i<costs.length;i++){
    const row=41+i;sm.getRange(`A${row}:C${row}`).merge();sm.getRange(`A${row}`).values=[[costs[i][0]]];
    sm.getRange(`D${row}:E${row}`).merge();sm.getRange(`D${row}`).formulas=[[costs[i][1]]];sm.getRange(`F${row}`).values=[[costs[i][2]]];
  }
  for(let i=0;i<totals.length;i++){
    const row=41+i;sm.getRange(`H${row}:J${row}`).merge();sm.getRange(`H${row}`).values=[[totals[i][0]]];
    sm.getRange(`K${row}`).formulas=[[totals[i][1]]];sm.getRange(`L${row}`).values=[[totals[i][2]]];
  }
  sm.getRange("D41:E49").format.numberFormat="#,##0.00";
  sm.getRange("K41:K44").format.numberFormat="#,##0.00";
  sm.getRange("K45:K47").format.numberFormat="#,##0";
  sm.getRange("K48").format.numberFormat="0.00%";
  sm.getRange("A51:L51").merge();sm.getRange("A51").values=[["CPU totals cover completed rounds; process memory peaks may occur at different times. Setup is already included in proof-generation wall time."]];
  sm.getRange("A51:L51").format.wrapText=true;sm.getRange("A51:L51").format.rowHeight=34;
}

wb.recalculate();
const inspection=await wb.inspect({kind:"region",sheetId:"Summary",range:"A5:L12",maxChars:6000,tableMaxRows:9,tableMaxCols:12});
const errors=[];
for(const name of names){
  const s=sheets[name], values=s.getUsedRange().values;
  for(let r=0;r<values.length;r++)for(let c=0;c<values[r].length;c++)
    if(typeof values[r][c]==="string"&&/^#(REF!|DIV\/0!|VALUE!|NAME\?|NUM!|N\/A|SPILL!|CALC!)/.test(values[r][c]))errors.push(`${name}!${col(c)}${r+1}: ${values[r][c]}`);
}
if(errors.length)throw new Error(`Workbook formula errors: ${errors.join("; ")}`);
await fs.mkdir(path.dirname(target),{recursive:true});
const previews=[];
if(renderFlag==="--render"){
  const previewDir=path.join(path.dirname(target),"report_previews");await fs.mkdir(previewDir,{recursive:true});
  const ranges={Summary:data.run_timing?.sessions?.length?"A1:L51":"A1:L38",Rounds:"A1:M12",Proofs:"A1:L12",Layers:"A1:I14",Evaluation:"A1:K10",Classes:"A1:J14",Confusion:"A1:L15",Clients:"A1:N12",Method:"A1:C17",Validation:"A1:C12"};
  for(const name of names){
    const preview=await wb.render({sheetName:name,range:ranges[name],scale:1,format:"png"});
    const output=path.join(previewDir,`${name}.png`);await fs.writeFile(output,new Uint8Array(await preview.arrayBuffer()));previews.push(output);
  }
}
const output=await SpreadsheetFile.exportXlsx(wb);await output.save(target);
await fs.writeFile(path.join(path.dirname(target),"report_verification.json"),JSON.stringify({
  formula_errors:errors,sheets:names,round_rows:roundRows.length,audit_rows:auditRows.length,completed:data.completed,
  summary_inspection:inspection,previews,created_utc:new Date().toISOString()},null,2));
console.log(JSON.stringify({workbook:target,round_rows:roundRows.length,audit_rows:auditRows.length,formula_errors:errors.length,previews:previews.length}));

import fs from "node:fs/promises";
import path from "node:path";
import { Workbook, SpreadsheetFile } from "@oai/artifact-tool";
const [input,output]=process.argv.slice(2);
const data=JSON.parse(await fs.readFile(input,"utf8"));
if(data.rounds.length!==3 || data.proofs.length!==18 || data.security_checks.some(c=>!c.rejected) || data.proofs.some(p=>!p.passed)) throw new Error("All matched trials and security checks must finish first.");
const wb=Workbook.create(), summary=wb.worksheets.add("Comparison"), raw=wb.worksheets.add("Measurements");
const font="Helvetica Neue", proofEnd=7+data.proofs.length, trainingHeader=proofEnd+4;
const checkHeader=trainingHeader+data.training_rounds.length+4, checkEnd=checkHeader+data.security_checks.length;
function base(sheet,title,end,rows) {
 sheet.showGridLines=false; const r=sheet.getRange(`A1:${end}${rows}`);
 r.format.font={name:font,size:10,color:"#202020"};r.format.verticalAlignment="center";r.format.columnWidth=20;r.format.rowHeight=14;
 sheet.getRange(`A1:A${rows}`).format.columnWidth=2.83203125;
 sheet.getRange("B2").values=[[title]];sheet.getRange("B2").format.font={name:font,size:14,color:"#233B50"};sheet.getRange("B2").format.rowHeight=22;
 sheet.getRange(`B2:${end}2`).format.borders={bottom:{style:"thin",color:"#A9BCC5"}};
 sheet.getRange("B3").values=[[sheet.name]];sheet.getRange(`C5:${end}${rows}`).format.horizontalAlignment="right";
}
function header(sheet,address,values) {
 const r=sheet.getRange(address);r.values=[values];r.format.fill="#F2F2F2";r.format.font.bold=true;r.format.horizontalAlignment="center";r.format.wrapText=true;r.format.rowHeight=14;
}
base(summary,"Proof cost with calibration every round","H",33);
base(raw,"Measured proof and training observations","N",checkEnd+2);
summary.getRange("B5").values=[["Three matched continuation rounds per test. Positive savings mean less proving time."]];
raw.getRange("B5").values=[["Source: native proof measurements on identical CIFAR-10 model trajectories and sampled-step schedules."]];
header(raw,"B7:N7",["Trial","Method","Stage","Setup (s)","Proving (s)","Generation (s)","Verification (s)","Proof bytes","Constraints","Audited steps","Passed (1/0)","Source round","Image audit layers"]);
const layerNames=["conv1","conv2","conv3","conv4","conv5","conv6","conv7","conv8","fc1","fc2","fc3"];
raw.getRange(`B8:N${proofEnd}`).values=data.proofs.map(p=>[p.trial,p.method,p.stage,p.setup_seconds,p.proving_seconds,p.generation_seconds,p.verification_seconds,p.proof_bytes,p.constraints,p.audited_steps,Number(p.passed),p.source_round,p.image_layers.map((v,i)=>v?layerNames[i]:null).filter(Boolean).join(", ")]);
raw.getRange(`E8:H${proofEnd}`).setNumberFormat("0.0");raw.getRange(`I8:M${proofEnd}`).setNumberFormat("#,##0");
raw.getRange(`B8:B${proofEnd}`).format.horizontalAlignment="right";raw.getRange(`C8:D${proofEnd}`).format.horizontalAlignment="left";
raw.getRange(`B1:B${checkEnd+2}`).format.columnWidth=18;raw.getRange(`C1:C${checkEnd+2}`).format.columnWidth=22;
raw.getRange(`D1:D${checkEnd+2}`).format.columnWidth=36;raw.getRange(`N1:N${checkEnd+2}`).format.columnWidth=22;
raw.freezePanes.freezeRows(7);
header(raw,`B${trainingHeader}:H${trainingHeader}`,["Test","Trial","Source round","Training (s)","Validation accuracy","Validation loss","Calibrated clients"]);
raw.getRange(`B${trainingHeader+1}:H${trainingHeader+data.training_rounds.length}`).values=data.training_rounds.map(r=>[r.test,r.trial,r.source_round,r.training_seconds,r.validation_accuracy,r.validation_loss,r.calibration_clients]);
raw.getRange(`E${trainingHeader+1}:E${trainingHeader+6}`).setNumberFormat("0.0");raw.getRange(`F${trainingHeader+1}:F${trainingHeader+6}`).setNumberFormat("0.00%");raw.getRange(`G${trainingHeader+1}:G${trainingHeader+6}`).setNumberFormat("0.000000");
header(raw,`B${checkHeader}:E${checkHeader}`,["Trial","Method","Tampering test","Rejected (1/0)"]);
raw.getRange(`B${checkHeader+1}:E${checkEnd}`).values=data.security_checks.map(c=>[c.trial??1,c.method,c.test,Number(c.rejected)]);
raw.getRange(`C${checkHeader+1}:D${checkEnd}`).format.horizontalAlignment="left";
summary.getRange("B1:B33").format.columnWidth=30;summary.getRange("C1:C33").format.columnWidth=14;
const headers=["Method","Proofs","Proving (s)","Calibration only (s)","Generation (s)","Proof bytes","Proving savings"];
header(summary,"B7:H7",headers);header(summary,"B13:H13",headers);
const sum=(col,method)=>`SUMIFS(Measurements!$${col}$8:$${col}$${proofEnd},Measurements!$C$8:$C$${proofEnd},"${method}")`;
const count=method=>`COUNTIFS(Measurements!$C$8:$C$${proofEnd},"${method}")`;
const head=method=>`SUMIFS(Measurements!$F$8:$F$${proofEnd},Measurements!$C$8:$C$${proofEnd},"${method}",Measurements!$D$8:$D$${proofEnd},"calibration")`;
for(const [row,method,label] of [[8,"separate","Original two proofs"],[9,"joint","Combined proof"]]) {
 summary.getRange(`B${row}`).values=[[label]];
 summary.getRange(`C${row}:H${row}`).formulas=[[`=${count(method)}`,`=${sum("F",method)}`,method==="joint"?'="n.a."':`=${head(method)}`,`=${sum("G",method)}`,`=${sum("I",method)}`,`=IFERROR(1-D${row}/$D$8,"n.a.")`]];
}
summary.getRange("E9").values=[["n.a."]];
summary.getRange("B12").values=[["Paired calibration comparison with a shared image proof"]];summary.getRange("B12").format.font.bold=true;
for(const [row,method,label] of [[14,"compact_control","Original calibration"],[15,"compact_separate","Cheaper calibration"]]) {
 summary.getRange(`B${row}`).values=[[label]];
 summary.getRange(`C${row}:H${row}`).formulas=[[`=${count("shared_image")}+${count(method)}`,`=${sum("F","shared_image")}+${sum("F",method)}`,`=${sum("F",method)}`,`=${sum("G","shared_image")}+${sum("G",method)}`,`=${sum("I","shared_image")}+${sum("I",method)}`,`=IFERROR(1-D${row}/$D$14,"n.a.")`]];
}
for(const r of [8,9,14,15]) {summary.getRange(`D${r}:F${r}`).setNumberFormat("#,##0.0");summary.getRange(`G${r}`).setNumberFormat("#,##0");summary.getRange(`H${r}`).setNumberFormat("0.0%");}
summary.getRange("B17").formulas=[['=IF(D15<D14,"Cheaper calibration reduced proving time in the paired test.","Cheaper calibration did not reduce proving time in the paired test.")']];
header(summary,"B19:F19",["Trial","Original head (s)","Cheaper head (s)","Head savings","Validation accuracy"]);
for(let i=0;i<3;i++) {
 const r=20+i;summary.getRange(`B${r}`).values=[[i+1]];
 const per=method=>`SUMIFS(Measurements!$F$8:$F$${proofEnd},Measurements!$B$8:$B$${proofEnd},$B${r},Measurements!$C$8:$C$${proofEnd},"${method}")`;
 summary.getRange(`C${r}:F${r}`).formulas=[[`=${per("compact_control")}`,`=${per("compact_separate")}`,`=IFERROR(1-D${r}/C${r},"n.a.")`,`=Measurements!F${trainingHeader+1+i}`]];
}
summary.getRange("B20:B22").format.horizontalAlignment="right";summary.getRange("C20:D22").setNumberFormat("0.0");summary.getRange("E20:E22").setNumberFormat("0.0%");summary.getRange("F20:F22").setNumberFormat("0.00%");
const notes=[
 [24,"Proving excludes setup. Generation includes setup. Calibration-only time cannot be isolated in a combined proof."],
 [25,"The paired test shares one image proof between the original and cheaper calibration-proof alternatives."],
 [26,"All methods check the same two image steps and two calibration steps. Client 5 is audited for timing."],
 [27,"All eight honest clients train and calibrate every round. No periodic calibration is used."],
 [28,"45,000 training images and 5,000 validation images. Strong non-IID data, alpha 0.1 and seed 7."],
 [29,"Three continuation rounds from saved round 10. Identical model hashes and accuracy were verified after each round."],
 [30,`${data.security_checks.length} tampering checks rejected the changes. All ${data.proofs.length} real proofs verified.`],
 [31,"These tests isolate proof costs. They do not establish full baseline-versus-calibration runtime savings."],
 [32,"One seed and three continuation rounds do not estimate variation across seeds or convergence."],
 [33,"Sampled-step proofs do not establish class-statistic provenance or the correctness of every training step."]
];
for(const [r,text] of notes)summary.getRange(`B${r}`).values=[[text]];
for(const r of [5,12,17,...notes.map(n=>n[0])])summary.getRange(`B${r}:H${r}`).format.horizontalAlignment="left";
for(const r of [7,13,19])summary.getRange(`A${r}`).values=[["x"]];for(const r of [7,trainingHeader,checkHeader])raw.getRange(`A${r}`).values=[["x"]];
wb.recalculate();const scalar=address=>summary.getRange(address).values[0][0];
const total=method=>data.proofs.filter(p=>p.method===method).reduce((s,p)=>s+p.proving_seconds,0);
const totals=[total("separate"),total("joint"),total("shared_image")+total("compact_control"),total("shared_image")+total("compact_separate")];
for(const [i,r] of [8,9,14,15].entries())if(Math.abs(Number(scalar(`D${r}`))-totals[i])>1e-6)throw new Error("Source costs did not reconcile.");
const original=raw.getRange("F8").values[0][0],before=Number(scalar("D8")),independent=scalar("D15"),accuracy=scalar("F20");
raw.getRange("F8").values=[[original+10]];wb.recalculate();
if(Math.abs(Number(scalar("D8"))-before-10)>1e-6||scalar("D15")!==independent||scalar("F20")!==accuracy)throw new Error("Mutation did not recalculate.");
raw.getRange("F8").values=[[original]];
const controls=data.proofs.map((p,i)=>({p,i})).filter(x=>x.p.method==="separate");for(const {i}of controls)raw.getRange(`F${i+8}`).values=[[0]];wb.recalculate();
if(scalar("H9")!=="n.a."||scalar("D15")!==independent)throw new Error("Zero-denominator handling failed.");
for(const {p,i}of controls)raw.getRange(`F${i+8}`).values=[[p.proving_seconds]];wb.recalculate();
const errors=await wb.inspect({kind:"match",searchTerm:"#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",options:{useRegex:true,maxResults:20},maxChars:1500});
if(/#REF!|#DIV\/0!|#VALUE!|#NAME\?|#N\/A|#NUM!|#NULL!|#SPILL!|#CALC!/.test(errors.ndjson))throw new Error("Formula errors: "+errors.ndjson);
const result=await wb.inspect({kind:"region",sheetId:"Comparison",range:"B7:H15",maxChars:3500,tableMaxRows:9,tableMaxCols:7});
await fs.mkdir(path.dirname(output),{recursive:true});await fs.writeFile(path.join(path.dirname(output),"excel_checks.json"),JSON.stringify({errors:errors.ndjson,summary:result.ndjson,independentTotals:totals},null,2));
for(const [name,range]of [["Comparison","A1:H33"],["Measurements",`A1:N${checkEnd}`]]){const preview=await wb.render({sheetName:name,range,scale:1.3,format:"png"});await fs.writeFile(path.join(path.dirname(output),`preview_${name}.png`),new Uint8Array(await preview.arrayBuffer()));}
const file=await SpreadsheetFile.exportXlsx(wb);await file.save(output);
console.log(JSON.stringify({output,totals,jointSavings:1-totals[1]/totals[0],compactSavings:1-totals[3]/totals[2]}));

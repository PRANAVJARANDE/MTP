import fs from 'node:fs/promises';
import path from 'node:path';
import { Workbook, SpreadsheetFile } from '@oai/artifact-tool';

const [input, output, render] = process.argv.slice(2);
const data = JSON.parse(await fs.readFile(input, 'utf8'));
const wb = Workbook.create();
const names = ['Summary', 'Accuracy curves', 'Client summary', 'Rounds', 'Client rounds', 'Partitions', 'Assumptions', 'Class results'];
const sheets = Object.fromEntries(names.map(n => [n, wb.worksheets.add(n)]));
const col = i => {let s=''; for(i++;i;i=Math.floor((i-1)/26))s=String.fromCharCode(65+(i-1)%26)+s;return s;};
const literal = v => v == null ? null : typeof v === 'object' ? JSON.stringify(v) : v;
function table(name, headers, rows, title, note='') {
  const s=sheets[name], end=Math.max(8,rows.length+7), last=col(headers.length);
  s.showGridLines=false;
  s.getRange(`B2:${last}${end}`).format.font={name:'Helvetica Neue',size:10,color:'#233B50'};
  s.getRange(`B2:${last}${end}`).format.verticalAlignment='center';
  s.getRange(`B2:${last}${end}`).format.rowHeight=14;
  s.getRange(`B2:${last}${end}`).format.columnWidth=19;
  s.getRange(`B2:${last}2`).format.borders={bottom:{style:'thin',color:'#CBD5E1'}};
  s.getRange('B2').values=[[title]];
  s.getRange('B2').format.font={name:'Helvetica Neue',size:14,bold:true};
  s.getRange('B3').values=[[name]];
  s.getRange('B5').values=[[note]];
  s.getRange('B5').format.font={italic:true,size:10};
  s.getRange(`B7:${last}7`).values=[headers];
  s.getRange(`B7:${last}7`).format={fill:'#F2F2F2',horizontalAlignment:'center',wrapText:true,rowHeight:30,
    font:{name:'Helvetica Neue',size:10,bold:true,color:'#233B50'}};
  if(rows.length) s.getRange(`B8:${last}${end}`).values=rows.map(r=>r.map(literal));
  s.getRange(`C8:${last}${end}`).format.horizontalAlignment='right';
  s.getRange('A:A').format.columnWidth=2.83203125;
  if(rows.length>15){s.freezePanes.freezeRows(7);s.freezePanes.freezeColumns(3);}
  return s;
}

const assumptions = [
 ['Image proof minimum (simulated seconds)',75],['Image proof maximum (simulated seconds)',105],
 ['Extra calibration proof minimum (simulated seconds)',20],['Extra calibration proof maximum (simulated seconds)',35],
 ['Proof-cost draws','Seeded independent uniforms per round/client; common image draw across approaches'],
 ['Proof execution','Not executed. Simulated cost is not measured computation or elapsed time.'],
 ['Anomaly initialization',data.settings.anomaly_initialization],['Anomaly EMA decay',.7],['Selection threshold (inclusive >=)',1],
 ['Selection rule','Threshold selection, not a fixed-size random client sample'],
 ['Training images',data.settings.training_samples],['Validation images',data.settings.validation_samples],
 ['Test images',data.settings.test_samples],['Clients',10],['Rounds per condition',data.settings.rounds],
 ['Seed',7],['Data sampling',data.settings.sampling],
 ['Stability criterion','After 30 rounds: last 10 validation accuracies span <=2 points; loss span <=2% of mean'],
 ['Measured accuracy','Raw validation accuracy every round. Test accuracy at initialization and final round.'],
 ['Study scope','One seed, all honest clients. No attack-detection or cryptographic verification claims.'],
 ['Initial SGD learning rate',1/(data.settings.learning_denominator??128)],
 ['Current SGD learning rate',1/(data.settings.continuation_learning_denominator??data.settings.learning_denominator??128)],
 ['Optimizer scope','Image and calibration use the same current step. Any continuation change is recorded in each round and optimizer_continuations.json.'],
 ['Bounded training',Boolean(data.settings.bounded_training)],
 ['Numeric policy',data.settings.bounded_training?'Weights capped at +/-8; hidden activations and backpropagated gradients at +/-64. Wider checked intermediates. Proof protocol unchanged; proofs disabled.':'Original activation bounds'],
];
const ass=table('Assumptions',['Setting','Value'],assumptions,'Protocol and simulated proof-cost assumptions');
ass.getRange('B:B').format.columnWidth=54;ass.getRange('C:C').format.columnWidth=110;
ass.getRange('C8:C11').format.fill='#FFF2CC';
ass.getRange('C8:C11').setNumberFormat('0.0');
for(const row of [12,13,14,17,24,25,26,27,30,32]){
  ass.getRange(`C${row}`).format.horizontalAlignment='left';
  ass.getRange(`C${row}`).format.wrapText=true;
  ass.getRange(`C${row}`).format.rowHeight=28;
}

const rounds=[],clients=[],roundIndex=new Map(),classRows=[];
for(const state of data.conditions){
  for(const r of state.rounds){
    roundIndex.set(`${state.distribution}/${state.condition}/${r.round}`,rounds.length+8);
    rounds.push([state.distribution,state.condition,r.round,r.validation_accuracy,r.validation_loss,r.test_accuracy,
      r.selected_count??0,r.wall_seconds,r.training_seconds,r.calibration_seconds,r.commitment_seconds,
      r.simulated_proof_seconds??0,r.mean_priority,r.proof_count??0,r.proof_execution??'not_executed',
      r.validation_accuracy_change_pp??null,r.validation_accuracy_std_last10_pp??null,r.learning_rate_denominator??128,
      r.activation_clip_count??null,r.parameter_projection_count??null]);
  }
  for(const r of state.clients)clients.push([state.distribution,state.condition,r.round,r.client_id,r.sample_count,
    r.instant_anomaly_score??null,r.ema_anomaly_score??r.raw_anomaly_score,r.threshold_score,Number(r.proof_requested),
    r.distance,r.cosine,Number(r.calibration_applied),r.simulated_image_draw??null,r.simulated_calibration_draw??null,
    r.simulated_image_proof_seconds??0,r.simulated_calibration_proof_seconds??0,r.simulated_proof_seconds??0]);
  for(const c of state.test?.per_class??[])classRows.push([state.distribution,state.condition,c.class_id,c.support,c.precision,c.recall,c.f1]);
}
const rs=table('Rounds',['Distribution','Approach','Round','Validation accuracy','Validation loss','Test accuracy',
  'Selected clients','Measured round (s)','Image training (s)','Calibration (s)','Commitments (s)',
  'Simulated proof (s)','Mean threshold score','Proofs executed','Proof execution','Accuracy change (pts)','Last 10 accuracy SD (pts)','SGD denominator','Activation clips','Weight projections'],rounds,'Per-round measured results and simulated proof cost',
  'Accuracy is measured. Simulated proof seconds are a reproducible hypothetical scenario.');
const re=Math.max(8,rounds.length+7);
rs.getRange(`E8:E${re}`).setNumberFormat('0.00%');rs.getRange(`G8:G${re}`).setNumberFormat('0.00%');
rs.getRange(`F8:F${re}`).setNumberFormat('0.0000');rs.getRange(`I8:N${re}`).setNumberFormat('0.00');
rs.getRange('B:B').format.columnWidth=25;rs.getRange('P:P').format.columnWidth=22;

const cs=table('Client rounds',['Distribution','Approach','Round','Client','Images','Instant anomaly','EMA anomaly',
  'Threshold score','Selected (0/1)','Distance','Cosine','Calibration (0/1)','Image draw (0-1)','Calibration draw (0-1)',
  'Simulated image (s)','Simulated calibration (s)','Simulated total (s)'],clients,'Client anomaly scores and threshold selections',
  'Selection is measured from honest-client updates; proof execution and verification are disabled.');
const ce=Math.max(8,clients.length+7);
cs.getRange(`G8:I${ce}`).setNumberFormat('0.0000');cs.getRange(`J8:J${ce}`).setNumberFormat('0');cs.getRange(`K8:L${ce}`).setNumberFormat('0.0000');
cs.getRange(`N8:R${ce}`).setNumberFormat('0.00');cs.getRange('B:B').format.columnWidth=25;
// Scenario costs depend on editable assumptions and recorded random draws.
if(clients.length){
  const formulas=clients.map((r,i)=>{const n=i+8;return [
    `=IF(J${n}=1,Assumptions!$C$8+N${n}*(Assumptions!$C$9-Assumptions!$C$8),0)`,
    `=IF(AND(J${n}=1,M${n}=1),Assumptions!$C$10+O${n}*(Assumptions!$C$11-Assumptions!$C$10),0)`,
    `=SUM(P${n}:Q${n})`];});
  cs.getRange(`P8:R${ce}`).formulas=formulas;
}

const clientSummary=[];
for(const state of data.conditions)for(let c=0;c<10;c++)clientSummary.push([state.distribution,state.condition,c,null,null,null,null]);
const csum=table('Client summary',['Distribution','Approach','Client','Client-rounds','Selections','Selection rate','Simulated proof (s)'],
  clientSummary,'Honest-client proof-selection burden');
for(let i=0;i<clientSummary.length;i++){
  const n=i+8;
  const conditions=`'Client rounds'!$B$8:$B$${ce},B${n},'Client rounds'!$C$8:$C$${ce},C${n},'Client rounds'!$E$8:$E$${ce},D${n}`;
  csum.getRange(`E${n}:H${n}`).formulas=[[
    `=COUNTIFS(${conditions})`,`=SUMIFS('Client rounds'!$J$8:$J$${ce},${conditions})`,
    `=IFERROR(F${n}/E${n},"n.a.")`,`=SUMIFS('Client rounds'!$R$8:$R$${ce},${conditions})`]];
}
csum.getRange(`G8:G${clientSummary.length+7}`).setNumberFormat('0.0%');
csum.getRange(`H8:H${clientSummary.length+7}`).setNumberFormat('0.0');csum.getRange('B:B').format.columnWidth=25;

const summaryRows=data.conditions.map(s=>[s.distribution,s.condition,s.completed_rounds,
  s.rounds.at(-1)?.validation_accuracy??null,s.test?.accuracy??null,null,null,null,null,s.convergence?.status??'Not started']);
const sum=table('Summary',['Distribution','Approach','Rounds saved','Latest validation','Final test','Selections',
  'Selection rate','Measured rounds (s)','Simulated proof (s)','Stability'],summaryRows,'MNIST learning and honest-client audit burden',
  'Proofs are not executed. Simulated times are excluded from measured runtime.');
sum.getRange('B:B').format.columnWidth=25;sum.getRange('K:K').format.columnWidth=24;
if(data.run_status?.state==='failed')sum.getRange('B6').values=[['Study stopped. Training incomplete; saved measurements are retained.']];
for(let i=0;i<summaryRows.length;i++){
  const n=i+8, s=data.conditions[i], cond=`Rounds!$B$8:$B$${re},B${n},Rounds!$C$8:$C$${re},C${n}`;
  const start=8+i*10,end=start+9;
  sum.getRange(`G${n}:J${n}`).formulas=[[
    `=SUM('Client summary'!F${start}:F${end})`,`=IFERROR(G${n}/(D${n}*Assumptions!$C$21),"n.a.")`,
    `=SUMIFS(Rounds!$I$8:$I$${re},${cond})`,`=SUM('Client summary'!H${start}:H${end})`]];
}
sum.getRange('E8:F13').setNumberFormat('0.00%');sum.getRange('H8:H13').setNumberFormat('0.0%');
sum.getRange('I8:J13').setNumberFormat('#,##0.0');

const curveRows=[];
for(let r=0;r<=data.settings.rounds;r++)curveRows.push([r,...data.conditions.map(()=>null)]);
const curves=table('Accuracy curves',['Round',...data.conditions.map(s=>`${s.distribution} ${s.condition}`)],curveRows,
  'Raw validation accuracy by round','No smoothing or artificial accuracy fluctuations. Empty cells are unfinished rounds.');
const curveEnd=curveRows.length+7;
for(let j=0;j<data.conditions.length;j++){
  const state=data.conditions[j], letter=col(j+2);
  const formulas=curveRows.map(([r])=>{const src=roundIndex.get(`${state.distribution}/${state.condition}/${r}`);return [src?`=Rounds!E${src}`:'=""'];});
  curves.getRange(`${letter}8:${letter}${curveEnd}`).formulas=formulas;
}
curves.getRange(`C8:H${curveEnd}`).setNumberFormat('0.0%');
curves.getRange('B2:T2').format.borders={bottom:{style:'thin',color:'#CBD5E1'}};
curves.getRange('C7:H7').format.rowHeight=42;
for(let d=0;d<data.settings.distributions.length;d++){
  const paired=data.conditions.slice(d*2,d*2+2);
  if(!paired.some(s=>s.rounds.length))continue;
  const chartEnd=Math.max(...paired.map(s=>s.completed_rounds))+8;
  const chart=curves.charts.add('line',[curves.getRange(`B7:B${chartEnd}`),curves.getRange(`${col(2+d*2)}7:${col(3+d*2)}${chartEnd}`)]);
  chart.title=data.settings.distributions[d]+' validation accuracy';chart.titleTextStyle.fontSize=12;chart.titleTextStyle.typeface='Helvetica Neue';
  chart.setPosition(`J${6+d*19}`,`T${23+d*19}`);
  chart.legend={position:'top',textStyle:{typeface:'Helvetica Neue',fontSize:10}};
  chart.xAxis={axisType:'textAxis',textStyle:{typeface:'Helvetica Neue',fontSize:10},majorGridlines:null,minorGridlines:null};
  chart.yAxis={numberFormatCode:'0%',numberFormatSourceLinked:false,textStyle:{typeface:'Helvetica Neue',fontSize:10}};
  chart.series.items.forEach((series,i)=>{series.line={fill:i?'#336B87':'#233B50',style:i?'dashed':'solid',width:2};});
}
const partitions=data.partitions.map(p=>[p.distribution,p.client_id,p.sample_count,p.label_entropy,p.dominant_class_share,...p.class_counts]);
const ps=table('Partitions',['Distribution','Client','Images','Label entropy','Dominant share',...Array.from({length:10},(_,i)=>'Digit '+i)],
  partitions,'Client training-label distributions');ps.getRange('B:B').format.columnWidth=25;
ps.getRange(`E8:F${Math.max(8,partitions.length+7)}`).setNumberFormat('0.000');
const classes=table('Class results',['Distribution','Approach','Digit','Test support','Precision','Recall','F1'],classRows,
  'Final test classification metrics','Populated only after a condition finishes all configured rounds.');
classes.getRange(`F8:H${Math.max(8,classRows.length+7)}`).setNumberFormat('0.0%');classes.getRange('B:B').format.columnWidth=25;

wb.recalculate();
// Independent reconciliation of selected client-rounds and simulated costs.
for(let i=0;i<data.conditions.length;i++){
  const state=data.conditions[i], n=i+8, expected=state.clients.filter(r=>r.proof_requested).length;
  if(Number(sum.getRange(`G${n}`).values[0][0])!==expected)throw new Error('Selection count mismatch: '+state.distribution+'/'+state.condition);
  const expectedCost=state.clients.reduce((a,r)=>a+(r.simulated_proof_seconds??0),0);
  if(Math.abs(Number(sum.getRange(`J${n}`).values[0][0])-expectedCost)>1e-6)throw new Error('Simulated cost mismatch');
}
if(clients.some(r=>r[8])){
  const before=Number(sum.getRange('J8').values[0][0]),cell=ass.getRange('C8');
  cell.values=[[76]];wb.recalculate();
  const expectedDelta=data.conditions[0].clients.filter(r=>r.proof_requested).reduce((a,r)=>a+1-r.simulated_image_draw,0);
  if(Math.abs(Number(sum.getRange('J8').values[0][0])-before-expectedDelta)>1e-6)throw new Error('Scenario driver did not recalculate');
  cell.values=[[75]];wb.recalculate();
}
const check=await wb.inspect({kind:'region',sheetId:'Summary',range:'B7:K13',maxChars:2600,tableMaxRows:7,tableMaxCols:10});
const errors=await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:20},maxChars:1500});
await fs.writeFile(path.join(path.dirname(output),'workbook_checks.json'),JSON.stringify({summary:check.ndjson,errors:errors.ndjson,roundRows:rounds.length,clientRows:clients.length},null,2));
if(render==='--render'){
  for(const [name,range] of [['Summary','B2:K14'],['Accuracy curves','B2:T24'],['Client summary','B2:H15'],['Rounds','B2:J13'],
    ['Client rounds','B2:J13'],['Partitions','B2:P13'],['Assumptions','B2:C16'],['Class results','B2:H13']]){
    const blob=await wb.render({sheetName:name,range,scale:1.5,format:'png'});
    await fs.writeFile(path.join(path.dirname(output),'preview_'+name.replaceAll(' ','_')+'.png'),new Uint8Array(await blob.arrayBuffer()));
  }
}
const xlsx=await SpreadsheetFile.exportXlsx(wb);
await xlsx.save(output+'.tmp.xlsx');await fs.rename(output+'.tmp.xlsx',output);
console.log(JSON.stringify({workbook:output,roundRows:rounds.length,clientRows:clients.length}));

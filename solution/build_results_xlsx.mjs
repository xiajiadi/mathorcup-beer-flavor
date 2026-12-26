// AI辅助：OpenAI Codex（GPT-6.1-sol，OpenAI，2026-10-27）；实际范围见论文AI标记；详情由队伍另行汇总。
// AI-assisted workbook authoring. Scientific values are supplied by export_results.py.
// Native renderer is intentionally not invoked: this Windows runtime has a verified
// renderer-teardown fault. Files are independently recalculated and viewed in Excel.
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
let sdk;
try{sdk=await import('@oai/artifact-tool');}catch{
  const dependencyRoot=process.env.MATHORCUP_NODE_MODULES||path.join(os.homedir(),'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules');
  const resolver=createRequire(path.join(dependencyRoot,'_resolver.cjs'));
  sdk=await import(pathToFileURL(resolver.resolve('@oai/artifact-tool')).href);
}
const {Workbook,SpreadsheetFile,FileBlob}=sdk;
const payload=JSON.parse(await fs.readFile(process.argv[2],'utf8'));
const wb=payload.template?await SpreadsheetFile.importXlsx(await FileBlob.load(payload.template)):Workbook.create();
const col=index=>{let s='';for(let n=index+1;n>0;n=Math.floor((n-1)/26))s=String.fromCharCode(65+(n-1)%26)+s;return s;};
for(const spec of payload.sheets){
  const name=payload.kind==='cards'?'填表说明':spec.name;
  wb.worksheets.add(name);
}
for(const spec of payload.sheets){
  const sheet=wb.worksheets.getItem(payload.kind==='cards'?'填表说明':spec.name);
  sheet.showGridLines=false;sheet.tabColor='#24557A';
  const count=spec.headers.length,last=col(count-1),end=spec.rows.length+4;
  sheet.getRange('A1').values=[[spec.title]];
  sheet.getRange('A2').values=[[spec.notes||'详见论文及支撑材料；空值表示该统计量不可估计或不适用。']];
  sheet.getRange(`A4:${last}4`).values=[spec.headers];
  if(spec.rows.length)sheet.getRange(`A5:${last}${end}`).values=spec.rows;
  sheet.getRange(`A1:${last}${Math.max(end,4)}`).format.font={name:'Microsoft YaHei',size:10,color:'#243D4D'};
  sheet.getRange('A1').format.font={name:'Microsoft YaHei',size:15,bold:true,color:'#24557A'};
  sheet.getRange('A1').format.rowHeight=30;
  sheet.getRange('A2').format.font={name:'Microsoft YaHei',size:10,color:'#60747D'};
  sheet.getRange('A2').format.rowHeight=28;
  sheet.getRange(`A4:${last}4`).format={fill:'#24557A',font:{name:'Microsoft YaHei',size:10,bold:true,color:'#FFFFFF'},wrapText:true,rowHeight:44};
  sheet.getRange(`A4:${last}${Math.max(end,4)}`).format.columnWidth=17;
  if(count>=2)sheet.getRange(`B4:B${Math.max(end,4)}`).format.columnWidth=27;
  for(let j=0;j<count;j++){
    const key=spec.headers[j],address=`${col(j)}5:${col(j)}${Math.max(end,5)}`;
    if(['target','field_name','feature','compound','display_name'].includes(key))sheet.getRange(`${col(j)}4:${col(j)}${Math.max(end,4)}`).format.columnWidth=key==='compound'||key==='display_name'?39:29;
    if(/^(source|interpretation|rule|reason|status|proxy|scope)$/.test(key)){
      sheet.getRange(`${col(j)}4:${col(j)}${Math.max(end,4)}`).format.columnWidth=43;
      sheet.getRange(address).format.wrapText=true;
    }
    const numeric=spec.rows.some(row=>typeof row[j]==='number');
    if(numeric){
      const integer=/^(beer|sample|fold|replicate|rank|rank_shap_oof|observed_consensus_grade|oof_grade|fullfit_grade|n_beers|n_targets|n_generated|n_real|n_oof|n_source|n_shared)$/.test(key)||/_grade_/.test(key);
      sheet.getRange(address).setNumberFormat(integer?'0':'0.0000');
      if(/frequency|coverage|rate|fraction/.test(key))sheet.getRange(address).setNumberFormat('0.0%');
      if((spec.name.includes('完整化学谱')&&!integer)||/source_value|after_value|delta_raw|threshold/.test(key))sheet.getRange(address).setNumberFormat('General');
    }
  }
  if(spec.name==='说明'||payload.kind==='cards'){
    sheet.getRange(`A4:A${end}`).format.columnWidth=23;
    sheet.getRange(`B4:B${end}`).format.columnWidth=94;
    sheet.getRange(`A5:B${end}`).format.wrapText=true;
    sheet.getRange(`A5:B${end}`).format.rowHeight=40;
  }
  for(const [address,formulas] of Object.entries(spec.formulas||{})){
    sheet.getRange(address).formulas=formulas;
    sheet.getRange(address).setNumberFormat('0');
  }
  sheet.freezePanes.freezeRows(4);sheet.freezePanes.freezeColumns(Math.min(count,2));
}
if(payload.kind==='cards'){
  for(const c of payload.changes){
    const sh=wb.worksheets.getItem(c.sheet);sh.getRange(c.cell).values=[[c.value]];
    if(c.target)sh.getRange(c.cell).format.font={name:'Microsoft YaHei',size:11,bold:true,color:'#24557A'};
  }
  for(const c of payload.corrections)wb.worksheets.getItem(c.sheet).getRange(c.cell).formulas=[[c.formula]];
}
wb.recalculate();
const exported=await SpreadsheetFile.exportXlsx(wb);await exported.save(payload.output);
console.log(JSON.stringify({kind:payload.kind,output:payload.output,sheets:payload.sheets.length,completed:true}));

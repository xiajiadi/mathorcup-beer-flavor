// AI辅助：OpenAI Codex（GPT-6.1-sol，OpenAI，2026-10-27）；实际范围见论文AI标记；详情由队伍另行汇总。
// Editable Word source. AI-assisted; all numerical content comes from paper_blocks.json.
import fs from 'node:fs/promises';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import os from 'node:os';
const here=path.dirname(fileURLToPath(import.meta.url));
let require=createRequire(import.meta.url);
let docx;
try{docx=require('docx');}catch{
  const dependencyRoot=process.env.MATHORCUP_NODE_MODULES||path.join(os.homedir(),'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules');
  require=createRequire(path.join(dependencyRoot,'_resolver.cjs'));
  docx=require('docx');
}
const {Document,Packer,Paragraph,TextRun,ImageRun,HeadingLevel,AlignmentType,
  Table,TableRow,TableCell,WidthType,BorderStyle,Footer,PageNumber,SectionType,
  TableOfContents,Math:WordMath,MathRun,MathFraction,
  MathSubScript,MathSuperScript,MathSubSuperScript,SimpleField,
  PositionalTab,PositionalTabAlignment,PositionalTabRelativeTo,PositionalTabLeader,
  XmlComponent,createMathAccentCharacter,createMathBase}=docx;
const option=(name,fallback)=>process.argv.includes(name)?process.argv[process.argv.indexOf(name)+1]:fallback;
const blocks=JSON.parse(await fs.readFile(option('--input',path.join(here,'paper','paper_blocks.json')),'utf8'));
const BODY_WIDTH=9070;
const font={ascii:'Times New Roman',hAnsi:'Times New Roman',eastAsia:'宋体',cs:'Times New Roman'};
const headingFont={ascii:'Times New Roman',hAnsi:'Times New Roman',eastAsia:'黑体',cs:'Times New Roman'};
const text=(s,opt={})=>new TextRun({text:String(s),font,size:21,...opt});
const para=(s,opt={})=>new Paragraph({children:[text(s)],spacing:{after:100,line:300},...opt});
class MathAccentProperties extends XmlComponent{
  constructor(accent){super('m:accPr');this.addChildElement(createMathAccentCharacter({accent}));}
}
class MathAccentElement extends XmlComponent{
  constructor(accent,children){super('m:acc');this.addChildElement(new MathAccentProperties(accent));this.addChildElement(createMathBase({children}));}
}
const symbolMap={alpha:'α',beta:'β',gamma:'γ',delta:'δ',Delta:'Δ',epsilon:'ε',theta:'θ',kappa:'κ',lambda:'λ',mu:'μ',pi:'π',rho:'ρ',sigma:'σ',Sigma:'Σ',tau:'τ',phi:'φ',Phi:'Φ',psi:'ψ',omega:'ω',in:'∈',ge:'≥',le:'≤',neq:'≠',cap:'∩',cup:'∪',cdot:'·',times:'×',pm:'±',infty:'∞',sum:'∑',prod:'∏',min:'min',max:'max',log:'log',ln:'ln',mathrm:'',mathbf:'',mathbb:'',operatorname:'',lceil:'⌈',rceil:'⌉',lfloor:'⌊',rfloor:'⌋',ldots:'…',vert:'|'};
// Keep the source equations editable as OMML; this supports the commands used
// by the paper and leaves unknown commands visible instead of dropping them.
function editableMath(source){
  const s=String(source||''); let i=0;
  const group=()=>{while(/\s/.test(s[i]||''))i++;if(s[i]==='{'){i++;const x=seq('}');if(s[i]==='}')i++;return x;}return atom();};
  const atom=()=>{
    if(i>=s.length)return [new MathRun('')];
    if(s[i]==='{')return group();
    if(s[i]==='\\'){
      i++;if(s[i]==='|'){i++;return [new MathRun('‖')];}const m=s.slice(i).match(/^[A-Za-z]+/);if(!m){return [new MathRun(s[i++]||'\\')];}
      const name=m[0];i+=name.length;
      if(name==='frac'){const n=group(),d=group();return [new MathFraction({numerator:n,denominator:d})];}
      if(name==='left'||name==='right')return [];
      if(['mathrm','mathbf','mathbb','operatorname','text'].includes(name))return group();
      if(['hat','tilde','bar'].includes(name)){const g=group();return [new MathAccentElement(({hat:'\u0302',tilde:'\u0303',bar:'\u0305'})[name],g)];}
      return [new MathRun(symbolMap[name]??`\\${name}`)];
    }
    if(s[i]===' '){while(s[i]===' ')i++;return [new MathRun(' ')];}
    return [new MathRun(s[i++])];
  };
  const seq=(stop)=>{
    const out=[];
    while(i<s.length&&s[i]!==stop){
      if(s.startsWith('\\qquad',i)){i+=6;out.push(new MathRun('   '));continue;}
      if(s.startsWith('\\quad',i)){i+=5;out.push(new MathRun('  '));continue;}
      let base=atom(),sub=null,sup=null;
      while(s[i]==='_'||s[i]==='^'){const op=s[i++],v=group();if(op==='_')sub=v;else sup=v;}
      if(sub&&sup)base=[new MathSubSuperScript({children:base,subScript:sub,superScript:sup})];
      else if(sub)base=[new MathSubScript({children:base,subScript:sub})];
      else if(sup)base=[new MathSuperScript({children:base,superScript:sup})];
      out.push(...base);
    }
    return out;
  };
  const result=seq(); return result.length?result:[new MathRun(String(source||''))];
}
function rich(s){
  const parts=String(s).split(/(\*\*[^*]+\*\*)/g);
  return parts.filter(Boolean).map(t=>text(t.startsWith('**')?t.slice(2,-2):t,{bold:t.startsWith('**')}));
}
function table(b){
  const n=b.headers.length;
  const relative=b.widths||Array(n).fill(1);
  const total=relative.reduce((a,v)=>a+v,0);
  const widths=relative.map(x=>Math.floor(BODY_WIDTH*x/total));
  widths[widths.length-1]+=BODY_WIDTH-widths.reduce((a,v)=>a+v,0);
  const edge={style:BorderStyle.SINGLE,size:6,color:'405460'};
  const none={style:BorderStyle.NONE,size:0,color:'FFFFFF'};
  const makeRow=(r,header=false)=>new TableRow({tableHeader:header,cantSplit:true,children:r.map((v,j)=>new TableCell({
    width:{size:widths[j],type:WidthType.DXA},
    margins:{top:60,bottom:60,left:70,right:70},
    borders:{top:header?edge:none,bottom:header?edge:none,left:none,right:none},
    children:[new Paragraph({children:[text(v??'',{size:18,bold:header})],alignment:header?AlignmentType.CENTER:(b.align?.[j]==='right'?AlignmentType.RIGHT:AlignmentType.LEFT),spacing:{after:30,line:240}})]
  }))});
  const rows=[makeRow(b.headers,true),...b.rows.map(r=>makeRow(r))];
  return new Table({width:{size:BODY_WIDTH,type:WidthType.DXA},columnWidths:widths,
    borders:{top:edge,bottom:edge,left:none,right:none,insideHorizontal:none,insideVertical:none},rows});
}
function figure(b){
  const f=path.isAbsolute(b.file)?b.file:path.join(here,b.file);
  const maxW=b.width||590,maxH=b.height||440;
  const ratio=b.ratio||1.8;
  let width=maxW,height=maxW/ratio;
  if(height>maxH){height=maxH;width=height*ratio;}
  return fs.readFile(f).then(data=>[
    new Paragraph({children:[new ImageRun({type:'png',data,transformation:{width,height},altText:{title:b.caption,description:b.description||b.caption,name:path.basename(f)}})],alignment:AlignmentType.CENTER,spacing:{before:100,after:70},keepNext:true}),
    new Paragraph({children:[text(b.caption,{size:19,bold:true})],style:'FigureCaption',alignment:AlignmentType.CENTER,spacing:{after:80,line:240},keepNext:!!b.note}),
    ...(b.note?[new Paragraph({children:[text(b.note,{size:18})],style:'FigureNote',spacing:{after:130,line:240}})]:[])
  ]);
}
async function renderBlocks(items){
  const out=[];
  for(const b of items){
    if(b.type==='h1')out.push(new Paragraph({text:b.text,heading:HeadingLevel.HEADING_1,keepNext:true,spacing:{before:220,after:130},pageBreakBefore:!!b.newPage&&out.length>0}));
    else if(b.type==='h2')out.push(new Paragraph({text:b.text,heading:HeadingLevel.HEADING_2,keepNext:true,spacing:{before:160,after:90}}));
    else if(b.type==='h3')out.push(b.toc===false
      ?new Paragraph({children:[text(b.text,{font:headingFont,size:22,bold:true})],keepNext:true,spacing:{before:100,after:80}})
      :new Paragraph({text:b.text,heading:HeadingLevel.HEADING_3,keepNext:true,spacing:{before:100,after:80}}));
    else if(b.type==='code_title')out.push(new Paragraph({children:[text(b.text,{font:headingFont,size:22,bold:true})],keepNext:true,spacing:{before:100,after:80}}));
    else if(b.type==='p')out.push(new Paragraph({children:rich(b.text),alignment:AlignmentType.JUSTIFIED,indent:{firstLine:420},spacing:{after:95,line:300},widowControl:true}));
    else if(b.type==='note')out.push(new Paragraph({children:rich(b.text),spacing:{after:100,line:270},widowControl:true}));
    else if(b.type==='equation')out.push(new Paragraph({children:[new PositionalTab({alignment:PositionalTabAlignment.CENTER,relativeTo:PositionalTabRelativeTo.MARGIN,leader:PositionalTabLeader.NONE}),new WordMath({children:editableMath(b.latex||b.text)}),new PositionalTab({alignment:PositionalTabAlignment.RIGHT,relativeTo:PositionalTabRelativeTo.MARGIN,leader:PositionalTabLeader.NONE}),text(`(${b.number})`,{size:20})],spacing:{before:100,after:110,line:280}}));
    else if(b.type==='table'){
      if(b.caption)out.push(new Paragraph({children:[text(b.caption,{bold:true,size:19})],alignment:AlignmentType.CENTER,keepNext:true,spacing:{before:90,after:80}}));
      out.push(table(b));
      if(b.note)out.push(new Paragraph({children:[text(b.note,{size:18})],spacing:{before:50,after:130,line:240}}));
    }else if(b.type==='figure')out.push(...await figure(b));
    else if(b.type==='pagebreak')out.push(new Paragraph({pageBreakBefore:true,children:[]}));
    else if(b.type==='reference')out.push(new Paragraph({children:[text(b.text,{size:19})],spacing:{after:70,line:260},widowControl:true}));
    else if(b.type==='code'){
      for(const line of b.text.split('\n'))out.push(new Paragraph({children:[new TextRun({text:line||' ',font:{ascii:'Consolas',hAnsi:'Consolas',eastAsia:'等线'},size:14})],spacing:{before:0,after:0,line:180},widowControl:false}));
    }
    else throw Error(`Unknown block ${b.type}`);
  }
  return out;
}
const page={size:{width:11906,height:16838},margin:{top:1134,bottom:1134,left:1418,right:1418,header:851,footer:992}};
const coverTableWidth=5300;
const coverEdge={style:BorderStyle.SINGLE,size:4,color:'000000'};
const coverTable=new Table({width:{size:coverTableWidth,type:WidthType.DXA},columnWidths:[coverTableWidth/2,coverTableWidth/2],alignment:AlignmentType.CENTER,borders:Object.fromEntries(['top','bottom','left','right','insideHorizontal','insideVertical'].map(k=>[k,coverEdge])),rows:[['队伍编号','MCB2603302'],['赛道','（A）']].map(row=>new TableRow({cantSplit:true,children:row.map(v=>new TableCell({width:{size:coverTableWidth/2,type:WidthType.DXA},margins:{top:80,bottom:80,left:100,right:100},borders:{top:coverEdge,bottom:coverEdge,left:coverEdge,right:coverEdge},children:[new Paragraph({children:[text(v,{font,size:21,bold:v==='队伍编号'||v==='赛道'})],alignment:AlignmentType.CENTER,spacing:{after:40,line:300}})]}))}))});
const cover=[coverTable,new Paragraph({children:[text(blocks.title,{font:headingFont,size:36,bold:true})],alignment:AlignmentType.CENTER,spacing:{before:180,after:220,line:420}}),
  new Paragraph({children:[text('摘 要',{font:headingFont,size:28,bold:true})],alignment:AlignmentType.CENTER,spacing:{after:150}}),
  ...blocks.abstract.map(t=>new Paragraph({children:[text(t,{size:22})],alignment:AlignmentType.JUSTIFIED,indent:{firstLine:440},spacing:{after:120,line:310}})),
  new Paragraph({children:[text('关键词：',{bold:true,size:22}),text(blocks.keywords.join('；'),{size:22})],spacing:{before:140,after:100,line:300}})];
const footer=new Footer({children:[new Paragraph({alignment:AlignmentType.CENTER,children:[text('第 ',{size:20}),new SimpleField('PAGE','1'),text(' 页 共 ',{size:20}),new SimpleField('SECTIONPAGES','1'),text(' 页',{size:20})]})]});
const doc=new Document({
  creator:'',lastModifiedBy:'',title:blocks.title,subject:'MathorCup赛道A研究论文',description:'可复现实验、风味预测与约束生成迁移',
  features:{updateFields:true},
  styles:{default:{document:{run:{font,size:21},paragraph:{spacing:{line:300}}}},paragraphStyles:[
    {id:'Heading1',name:'heading 1',basedOn:'Normal',next:'Normal',quickFormat:true,run:{font:headingFont,size:33,bold:true,color:'000000'},paragraph:{keepNext:true,outlineLevel:0,spacing:{before:220,after:140,line:300}}},
    {id:'Heading2',name:'heading 2',basedOn:'Normal',next:'Normal',quickFormat:true,run:{font:headingFont,size:27,bold:true,color:'000000'},paragraph:{keepNext:true,outlineLevel:1,spacing:{before:170,after:100,line:300}}},
    {id:'Heading3',name:'heading 3',basedOn:'Normal',next:'Normal',quickFormat:true,run:{font:headingFont,size:23,bold:true,color:'000000'},paragraph:{keepNext:true,outlineLevel:2,spacing:{before:110,after:70,line:280}}},
    {id:'FigureCaption',name:'Figure Caption',basedOn:'Normal',run:{font,size:19},paragraph:{spacing:{line:240}}},
    {id:'FigureNote',name:'Figure Note',basedOn:'Normal',run:{font,size:18},paragraph:{spacing:{line:240}}},
  ]},
  sections:blocks.kind==='note'?[{properties:{page},footers:{default:footer},children:[new Paragraph({children:[text(blocks.title,{font:headingFont,size:32,bold:true})],alignment:AlignmentType.CENTER,spacing:{after:220}}),...await renderBlocks(blocks.body)]}]:[
    {properties:{page},children:cover},
    {properties:{type:SectionType.NEXT_PAGE,page},children:[new Paragraph({children:[text('目 录',{font:headingFont,size:30,bold:true})],alignment:AlignmentType.CENTER,spacing:{after:220}}),new TableOfContents('',{hyperlink:true,headingStyleRange:'1-3'})]},
    {properties:{type:SectionType.NEXT_PAGE,page:{...page,pageNumbers:{start:1}}},footers:{default:footer},children:await renderBlocks(blocks.body)},
  ]
});
const output=option('--output',path.join(here,'paper','A_研究论文.docx'));
await fs.writeFile(output,await Packer.toBuffer(doc));
console.log(output);

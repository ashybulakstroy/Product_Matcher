'use strict';
const TASK=(location.pathname.match(/^\/tasks\/([a-f0-9]{32})\/ui\/?$/)||[])[1]||null;
const freshStart=!TASK&&new URLSearchParams(location.search).get('new')==='1';
if(freshStart){try{localStorage.removeItem('receipt-last-job');}catch{}history.replaceState(null,'','/');}
const $ = id => document.getElementById(id);
const SVG_NS = 'http://www.w3.org/2000/svg';
const state = {job:null, stream:null, assets:new Map(), rows:new Map(), result:null, token:0,
  maxUpload:20*1024*1024, activePhase:null, completed:new Set(), reviewOnly:false, selectedRow:null, blob:null,
  editingRow:null, selectedCatalog:null, searchToken:0, saving:false, passSimilarity:87, totalFocused:false,
  lastEventId:0, pendingUpload:null};
const stepKeys = ['geometry','ocr','layout','matching'];
function productLabel(count){const n=count%100;return count+' '+(n>=11&&n<=14?'товаров':count%10===1?'товар':count%10>=2&&count%10<=4?'товара':'товаров');}
function node(tag, className='', text=''){const element=document.createElement(tag);element.className=className;if(text!==undefined)element.textContent=text;return element;}
function icon(id){const svg=document.createElementNS(SVG_NS,'svg');const use=document.createElementNS(SVG_NS,'use');use.setAttribute('href','#i-'+id);svg.append(use);return svg;}
function setProcessingId(id){
  state.job=id;
  $('processing-id').textContent=id||'';
  $('job-reference').hidden=!id;
}
$('copy-job-id').addEventListener('click',async()=>{
  const id=state.job;
  if(!id)return;
  try{
    await navigator.clipboard.writeText($('job-copy-text').textContent);
    toast('ID задания скопирован');
  }catch{
    if(state.job!==id)return;
    const selection=window.getSelection();
    selection.selectAllChildren($('job-copy-text'));
    let copied=false;
    try{copied=document.execCommand('copy');}catch{}
    if(copied)selection.removeAllRanges();
    toast(copied?'ID задания скопирован':'ID выделен. Нажмите Ctrl+C для копирования');
  }
});
function toast(message){$('toast').textContent=message;$('toast').hidden=false;clearTimeout(toast.timer);toast.timer=setTimeout(()=>$('toast').hidden=true,5000);}
function setPill(text, kind){$('result-state').textContent=text;$('result-state').className='pill '+kind;}
function setProgress(value){const progress=Math.max(0,Math.min(100,value));$('progress-fill').style.width=progress+'%';$('progress-label').textContent=progress+'%';document.querySelector('[role=progressbar]').setAttribute('aria-valuenow',progress);}
function resetWebProgress(){
  geometryStage=null;
  state.lastEventId=0;
  $('progress-history').replaceChildren(node('li','empty','Этапы появятся после загрузки фотографии.'));
  $('progress-preview').removeAttribute('src');$('progress-preview-wrap').hidden=true;
  $('progress-preview-wrap').className='web-progress-preview';delete $('progress-preview-wrap').dataset.effect;
}
// Older servers kept the geometry timer running until the OCR draft was ready.
let geometryStage=null;
function showProgressEvent(event){
  if(event.type==='message' && event.title==='Подготовка OCR и чтение ячеек' && geometryStage && !geometryStage.split){
    const ms=(event.at-geometryStage.at)*1000;
    if(!Number.isFinite(ms)||ms<0)return;
    geometryStage.split=true;
    geometryStage.ms=ms;
    renderWebProgress({...geometryStage,status:'done',elapsed_ms:ms});
    renderWebProgress({...geometryStage,stage:'ocr',stage_id:'legacy-ocr',effect:'scan',label:'Распознавание и проверка чека'});
    return;
  }
  if(event.type!=='stage')return;
  if(event.stage==='geometry'){
    if(event.status==='running')geometryStage={...event};
    else{
      if(geometryStage?.split && geometryStage.stage_id===event.stage_id){
        event={...event,stage:'ocr',stage_id:'legacy-ocr',label:'Распознавание и проверка чека',
          elapsed_ms:Math.max(0,event.elapsed_ms-geometryStage.ms)};
      }
      geometryStage=null;
    }
  }
  renderWebProgress(event);
}
function renderWebProgress(event){
  const history=$('progress-history');history.querySelector('.empty')?.remove();
  const key=String(event.stage_id??event.id??event.stage);
  let item=history.querySelector(`li[data-stage-id="${CSS.escape(key)}"]`);
  if(!item){item=node('li');item.dataset.stageId=key;item.append(node('span','mark','…'),node('span','label',event.label||event.stage),node('small'));history.append(item);}
  item.className=event.status||'running';item.querySelector('.mark').textContent=event.status==='done'?'✓':event.status==='error'?'!':'…';
  item.querySelector('.label').textContent=event.detail||event.label||event.stage;
  const ms=event.elapsed_ms;
  item.querySelector('small').textContent=ms==null?'':`${Number(ms).toFixed(ms>0&&ms<1?2:0)} мс`;
  if(!VisualSync.presenting)item.scrollIntoView({block:'nearest'});
  const preview=$('progress-preview-wrap');
  if(event.status==='running'){preview.classList.add('running');preview.dataset.effect=event.effect||'';$('progress-preview-label').textContent=event.label||'';}
  else if(preview.dataset.effect===(event.effect||preview.dataset.effect)){preview.classList.remove('running');}
}
function updateProgressPreview(artifact){
  if(!artifact?.url)return;
  const wrap=$('progress-preview-wrap');$('progress-preview').src=artifact.url;wrap.hidden=false;
  $('progress-preview-label').textContent=artifact.title||'Промежуточное изображение';
}
function setPhase(phase, title){
  if(state.activePhase&&phase!==state.activePhase&&stepKeys.includes(state.activePhase))state.completed.add(state.activePhase);
  state.completed.delete(phase);state.activePhase=phase;
  // VISUAL_SYNC_V2: no artificial flying dots during non-OCR stages.
  $('process-title').textContent=title;
  const subtitles={input:'Сохраняем оригинал и учитываем ориентацию',geometry:'Контур → crop → выпрямленная таблица',ocr:'Распознавание выполняется на вашем компьютере',layout:'Визуализируем рамки и отделяем НДС',matching:'Названия сверяются с локальными справочниками',queued:'Можно загрузить следующее фото; оно встанет в очередь'};
  subtitles.header_wait='Читаем номер заказа и дату';
  subtitles.assemble='Сохраняем проверенные строки и итог';
  $('process-subtitle').textContent=subtitles[phase]||'Обработка фотографии';
  document.querySelectorAll('[data-step]').forEach(step=>{step.classList.toggle('active',step.dataset.step===phase);step.classList.toggle('complete',state.completed.has(step.dataset.step));});
  document.querySelectorAll('.image-card').forEach(card=>card.classList.remove('active-operation'));
  const target=phase==='geometry'?'original':phase==='input'?null:'rectified';
  const activeAsset=state.assets.get(target);if(activeAsset){activeAsset.card.classList.add('active-operation');drawAsset(activeAsset);}
}
function polygon(svg, points, className, delay=0){
  const shape=document.createElementNS(SVG_NS,'polygon');shape.setAttribute('points',points.map(p=>p.join(',')).join(' '));shape.setAttribute('class',className);shape.style.animationDelay=delay+'s';svg.append(shape);return shape;
}
function needsMatchReview(row){
  return Boolean(row&&row.kind==='product'&&row.stage!=='ocr'&&!row.name_confirmed&&
    (row.similarity==null||row.similarity<(state.result?.pass_similarity??state.passSimilarity)));
}
function syncTotalHighlight(asset){
  let shape=asset.overlay.querySelector('.receipt-total-focus');
  if(!state.totalFocused||!['original','rectified'].includes(asset.key)){shape?.remove();return;}
  if(!asset.totalBox){shape?.remove();return;}
  if(!shape)polygon(asset.overlay,asset.totalBox,'receipt-total-focus');
}
function focusReceiptTotal(){
  focusRow(null,true);state.totalFocused=true;
  state.assets.forEach(syncTotalHighlight);
}
function drawAsset(asset){
  const svg=asset.overlay;svg.getAnimations({subtree:true}).forEach(animation=>animation.cancel());svg.replaceChildren();svg.setAttribute('viewBox',`0 0 ${asset.width} ${asset.height}`);svg.setAttribute('preserveAspectRatio','xMidYMid meet');
  if(asset.contour)polygon(svg,asset.contour,'boundary');
  if(asset.region)polygon(svg,asset.region,'region');
  if(asset.headerBox){
    const xs=asset.divisions,y=asset.headerBox[2][1];
    xs.slice(1).forEach((u,i)=>polygon(svg,[[xs[i],0],[u,0],[u,y],[xs[i],y]],'grid-edge'));
  }
  if(asset.totalBox)polygon(svg,asset.totalBox,'grid-edge');
  if(asset.cells?.length){
    asset.cells.filter(cell=>cell.kind!=='total').forEach((cell,index)=>{
      const shape=polygon(svg,cell.box,'cell-box'+(cell.kind==='tax'?' tax':'')+(cell.row===state.selectedRow?' focused':''),(index%30)*.025);
      shape.dataset.row=cell.row;
      shape.dataset.field=cell.role;
      if(asset.key==='rectified'&&cell.role==='name'&&needsMatchReview(state.rows.get(cell.row))){
        const underline=document.createElementNS(SVG_NS,'line');
        underline.setAttribute('x1',cell.box[3][0]+3);underline.setAttribute('y1',cell.box[3][1]-3);
        underline.setAttribute('x2',cell.box[2][0]-3);underline.setAttribute('y2',cell.box[2][1]-3);
        underline.setAttribute('class','match-warning');underline.dataset.row=cell.row;svg.append(underline);
      }
    });
  }else if(asset.boxes){asset.boxes.forEach((box,index)=>polygon(svg,box,'ocr-box',(index%30)*.025));}
  if(asset.key===state.visualScanTarget && !state.visualScanPassed){
    state.visualScanPassed=true;
    const scan=document.createElementNS(SVG_NS,'line');
    scan.setAttribute('x1','0');scan.setAttribute('x2',asset.width);
    scan.setAttribute('y1','0');scan.setAttribute('y2','0');
    scan.setAttribute('class','scan-line');svg.append(scan);
    if(!matchMedia('(prefers-reduced-motion: reduce)').matches){
      scan.animate([{transform:'translateY(0px)',opacity:.8},
        {transform:`translateY(${asset.height}px)`,opacity:0}],
        {duration:1400,easing:'ease-out',fill:'forwards'});
    }else scan.remove();
  }
  syncTotalHighlight(asset);
  VisualSync.drawReading(asset);
  if(asset.key==='rectified')for(const cell of state.numericOverlay||[]){
    const [x0,y0,x1,y1]=cell.bounds;
    const shape=polygon(svg,[[x0,y0],[x1,y0],[x1,y1],[x0,y1]],'numeric-invalid-overlay');
    shape.dataset.row=cell.row;shape.dataset.field=cell.field;
    const title=document.createElementNS(SVG_NS,'title');title.textContent=cell.reason==='ocr_disagreement'?'Число OCR не подтверждено: проверьте по фотографии':(cell.field==='quantity'?'Количество не распознано':'Цена не распознана');shape.append(title);
  }
}
function openImage(key){const asset=state.assets.get(key);if(!asset)return;$('dialog-title').textContent=asset.title;$('dialog-image').replaceChildren(asset.card.querySelector('.grid-legend').cloneNode(true),asset.stage.cloneNode(true));$('image-dialog').showModal();}
function focusRecognitionImage(asset){
  if(asset.key!=='rectified'||!state.blob||state.result||
      focusRecognitionImage.token===state.token||!asset.img.complete||!asset.img.naturalWidth)return;
  const token=state.token;
  cancelAnimationFrame(focusRecognitionImage.frame);
  focusRecognitionImage.frame=requestAnimationFrame(()=>{
    if(token!==state.token||state.result||state.assets.get('rectified')!==asset)return;
    const panel=$('input-scroll');
    panel.scrollTo({top:panel.scrollTop+asset.card.getBoundingClientRect().top-panel.getBoundingClientRect().top-12,behavior:'instant'});
    asset.card.tabIndex=-1;asset.card.focus({preventScroll:true});
    focusRecognitionImage.token=token;
  });
}
function followProcessing(){
  if(VisualSync.active){VisualSync.schedule();return;}
  cancelAnimationFrame(followProcessing.frame);
  followProcessing.frame=requestAnimationFrame(()=>{
    if(state.result||!state.activePhase)return;
    const asset=state.assets.get('rectified')||state.assets.get('crop')||state.assets.get('original');
    const targets=[[$('input-scroll'),asset?.stage],[$('output-scroll'),$('receipt-body').lastElementChild]];
    for(const [panel,target] of targets){
      if(!target||!target.getClientRects().length)continue;
      const bounds=target.getBoundingClientRect(),viewport=panel.getBoundingClientRect();
      panel.scrollTo({top:panel.scrollTop+bounds.bottom-viewport.bottom+16,behavior:'instant'});
    }
  });
}
function receiptCell(row,field){
  return $('receipt-body').querySelector(`tr[data-row="${Number(row)}"] [data-field="${field}"]`);
}

// Original-photo evidence follows the physical cell, even after manual edits.
const CellPhotoPreview={
  active:null,timer:null,generation:0,x:0,y:0,
  panel(){
    if(this.element)return this.element;
    const panel=node('div','cell-photo-preview');panel.id='cell-photo-preview';panel.hidden=true;
    panel.setAttribute('role','tooltip');
    this.label=node('div','cell-photo-preview-label');this.image=node('img');
    this.image.alt='Фрагмент исходного фото чека';
    panel.append(this.label,this.image);document.body.append(panel);this.element=panel;return panel;
  },
  hide(){clearTimeout(this.timer);this.generation++;this.active?.classList.remove('cell-photo-hover');this.active=null;if(this.element)this.element.hidden=true;},
  position(){
    if(!this.element||this.element.hidden)return;
    const bounds=this.element.getBoundingClientRect();
    let left=this.x+18,top=this.y+18;
    if(left+bounds.width>innerWidth-8)left=this.x-bounds.width-18;
    if(top+bounds.height>innerHeight-8)top=this.y-bounds.height-18;
    this.element.style.left=Math.max(8,Math.min(left,innerWidth-bounds.width-8))+'px';
    this.element.style.top=Math.max(8,Math.min(top,innerHeight-bounds.height-8))+'px';
  },
  enter(cell,event){
    if(this.active===cell)return;
    this.hide();if(!state.result||!state.job)return;
    const row=cell.closest('tr[data-row]')?.dataset.row,field=cell.dataset.field;
    if(!row||!['number','name','quantity','price'].includes(field))return;
    this.active=cell;this.x=event.clientX;this.y=event.clientY;
    const generation=this.generation,job=state.job,token=state.token;
    this.timer=setTimeout(()=>{
      const panel=this.panel();
      const labels={number:'Номер',name:'Название',quantity:'Количество',price:'Цена'};
      this.label.textContent=`Оригинал · строка ${row} · ${labels[field]}`;
      this.image.onload=()=>{
        if(generation!==this.generation||job!==state.job||token!==state.token||!cell.isConnected)return;
        this.image.style.width=Math.min(540,Math.max(160,this.image.naturalWidth*2))+'px';
        cell.classList.add('cell-photo-hover');panel.hidden=false;this.position();
      };
      this.image.onerror=()=>{if(generation===this.generation)this.hide();};
      this.image.src=`/api/jobs/${encodeURIComponent(job)}/cell-preview?row=${encodeURIComponent(row)}&field=${field}`;
    },180);
  }
};
$('receipt-body').addEventListener('pointerover',event=>{
  if(event.pointerType==='touch')return;
  const cell=event.target.closest('td[data-field]');if(cell)CellPhotoPreview.enter(cell,event);
});
$('receipt-body').addEventListener('pointermove',event=>{
  if(event.pointerType==='touch')return;
  const cell=event.target.closest('td[data-field]');if(cell&&CellPhotoPreview.active!==cell)CellPhotoPreview.enter(cell,event);
  CellPhotoPreview.x=event.clientX;CellPhotoPreview.y=event.clientY;CellPhotoPreview.position();
});
$('receipt-body').addEventListener('pointerout',event=>{if(CellPhotoPreview.active&&!CellPhotoPreview.active.contains(event.relatedTarget))CellPhotoPreview.hide();});
document.addEventListener('scroll',()=>CellPhotoPreview.hide(),true);
window.addEventListener('resize',()=>CellPhotoPreview.hide());
window.addEventListener('blur',()=>CellPhotoPreview.hide());
document.addEventListener('keydown',event=>{if(event.key==='Escape')CellPhotoPreview.hide();});
function visibleCellPoint(element,panel){
  if(!element?.getClientRects().length)return null;
  const rect=element.getBoundingClientRect(),view=panel.getBoundingClientRect();
  const left=Math.max(rect.left,view.left,0),right=Math.min(rect.right,view.right,innerWidth);
  const top=Math.max(rect.top,view.top,0),bottom=Math.min(rect.bottom,view.bottom,innerHeight);
  return right-left>3&&bottom-top>3?{x:(left+right)/2,y:(top+bottom)/2,width:right-left}:null;
}
function animateCellTransfer(cell,registerCancel){
  return new Promise(resolve=>{
    let frame=null,card=null,started=null,done=false;
    const token=state.token;
    const land=()=>{if(done)return;done=true;cancelAnimationFrame(frame);card?.remove();resolve();};
    registerCancel(land);
    const tick=now=>{
      if(done)return;
      if(token!==state.token||document.hidden){land();return;}
      const source=VisualSync.source(cell),target=VisualSync.destination(cell);
      const from=visibleCellPoint(source,$('input-scroll')),to=visibleCellPoint(target,$('output-scroll'));
      // Never substitute a viewport edge or an editor control for a receipt cell.
      if(!from||!to){land();return;}
      if(started===null){
        started=now;card=node('div','receipt-transfer receipt-cell-transfer');
        card.dataset.cellKey=VisualSync.key(cell.row,cell.field);card.setAttribute('aria-hidden','true');
        card.textContent=cell.field==='total'?`Итог: ${formatMoney(cell.value)}`:cell.value;
        const width=Math.max(32,Math.min(cell.field==='name'?300:110,from.width,to.width));
        Object.assign(card.style,{width:width+'px',left:'0px',top:'0px'});document.body.append(card);
      }
      const progress=Math.min(1,(now-started)/650),ease=progress*progress*(3-2*progress);
      const width=card.offsetWidth,height=card.offsetHeight;
      const x=from.x+(to.x-from.x)*ease-width/2;
      const y=from.y+(to.y-from.y)*ease-height/2-Math.sin(Math.PI*progress)*18;
      card.style.transform=`translate(${x}px,${y}px)`;
      card.style.opacity=String(Math.min(1,progress*7,(1-progress)*8));
      if(progress===1){land();return;}
      frame=requestAnimationFrame(tick);
    };
    frame=requestAnimationFrame(tick);
  });
}
function stopTransferFlow(){
  clearInterval(startTransferFlow.timer);startTransferFlow.timer=null;
  document.querySelectorAll('.receipt-flow-dot,.receipt-transfer').forEach(element=>element.remove());
}
function startTransferFlow(){
  if(startTransferFlow.timer||matchMedia('(prefers-reduced-motion: reduce)').matches)return;
  const pulse=()=>{
    if(state.result)return;
    const asset=state.assets.get('rectified');if(!asset)return;
    const left=$('input-scroll').getBoundingClientRect(),right=$('output-scroll').getBoundingClientRect();
    if(left.right>=right.right)return;
    const source=asset.stage.getBoundingClientRect();
    const last=$('receipt-body').lastElementChild;
    const target=(last||$('receipt-area')).getBoundingClientRect();
    const clamp=(value,min,max)=>Math.max(min,Math.min(max,value));
    const x=clamp(source.right-24,left.left+20,left.right-20);
    const y=clamp(source.bottom-45,left.top+30,left.bottom-30);
    const endX=right.left+Math.min(85,right.width*.18);
    const endY=clamp(target.bottom-25,right.top+50,right.bottom-35);
    const dot=node('div','receipt-flow-dot');dot.setAttribute('aria-hidden','true');
    Object.assign(dot.style,{left:x+'px',top:y+'px'});document.body.append(dot);
    const animation=dot.animate([
      {transform:'translate(0,0) scale(.6)',opacity:0},
      {transform:`translate(${(endX-x)*.2}px,${(endY-y)*.2-20}px) scale(1)`,opacity:1,offset:.2},
      {transform:`translate(${endX-x}px,${endY-y}px) scale(.5)`,opacity:0}
    ],{duration:1100,easing:'ease-in-out'});
    animation.finished.catch(()=>{}).finally(()=>dot.remove());
  };
  pulse();startTransferFlow.timer=setInterval(pulse,420);
}
function addArtifact(data){
  let asset=state.assets.get(data.key);
  if(asset){
    const dom={card:asset.card,heading:asset.heading,subtitle:asset.subtitle,stage:asset.stage,
               img:asset.img,overlay:asset.overlay,dimensions:asset.dimensions};
    Object.assign(asset,data,dom);asset.img.src=data.url;asset.heading.textContent=data.title;
    asset.subtitle.textContent=data.subtitle||'';asset.dimensions.textContent=`${data.width} × ${data.height} px`;drawAsset(asset);return;
  }
  const card=node('article','image-card'+(['header','crop'].includes(data.key)?' debug-only':''));card.dataset.key=data.key;
  const header=node('div','image-card-header');const headings=node('div');const heading=node('h3','',data.title);const subtitle=node('p','',data.subtitle||'');headings.append(heading,subtitle);
  header.append(headings,node('span','operation-tag',data.role==='original'?'SOURCE':data.key.toUpperCase()));
  const stage=node('div','image-stage');const img=document.createElement('img');const artifactToken=state.token;
  img.addEventListener('load',()=>{followProcessing();const current=state.assets.get(data.key);if(artifactToken===state.token&&current?.img===img)focusRecognitionImage(current);});img.src=data.url;img.alt=data.title;img.loading='eager';
  const overlay=document.createElementNS(SVG_NS,'svg');overlay.setAttribute('aria-hidden','true');stage.append(img,overlay);
  stage.addEventListener('click',()=>openImage(data.key));
  const tools=node('div','image-tools');const dimensions=node('span','',`${data.width} × ${data.height} px`);const expand=node('button','','Рассмотреть');expand.type='button';expand.append(icon('expand'));expand.addEventListener('click',()=>openImage(data.key));tools.append(dimensions,expand);
  card.append(header,stage,tools);
  const legend=node('div','image-tools grid-legend',data.key==='original'
    ? 'Grid Maker · синий — границы ячеек на фото, жёлтый — выбранная строка поверх сетки.'
    : 'Grid Maker · синий — выпрямленная сетка, жёлтый — выбранная строка поверх сетки. Красный — требуется проверка.');
  card.insertBefore(legend,stage);$('image-list').append(card);
  const order=['original','header','crop','rectified'];
  [...$('image-list').children].sort((a,b)=>order.indexOf(a.dataset.key)-order.indexOf(b.dataset.key)).forEach(item=>$('image-list').append(item));
  asset={...data,card,heading,subtitle,stage,img,overlay,dimensions};state.assets.set(data.key,asset);drawAsset(asset);window.ReceiptUploadGate?.asset(data.key);
  focusRecognitionImage(asset);
  followProcessing();
}
function focusRow(rowId, persist=false){
  state.totalFocused=false;state.assets.forEach(syncTotalHighlight);
  state.selectedRow=rowId;
  const updateFocus=()=>{for(const asset of state.assets.values()){asset.overlay.classList.add('static-focus');asset.overlay.querySelectorAll('.cell-box').forEach(shape=>shape.classList.toggle('focused',state.selectedRow!==null&&Number(shape.dataset.row)===state.selectedRow));}};
  updateFocus();
  $('receipt-body').querySelectorAll('tr').forEach(row=>row.classList.toggle('selected',Number(row.dataset.row)===rowId));
  clearTimeout(focusRow.timer);
  if(!persist)focusRow.timer=setTimeout(()=>{if(state.selectedRow===rowId){state.selectedRow=null;updateFocus();}},900);
}
function formatPercent(value){return value===null||value===undefined?'—':Number(value).toFixed(1)+'%';}
function formatMoney(value){if(value===null||value===undefined||value==='')return '—';const [whole,decimal='00']=String(value).split('.');return whole.replace(/\B(?=(\d{3})+(?!\d))/g,' ') + ',' + decimal.padEnd(2,'0')+' ₸';}
function displayPrice(value){return String(value??'').replace(/\s*(?:KZT|ТГ|ТЕНГЕ|[TТ₸])\s*$/iu,'').trim()||'—';}
function isReceiptNumber(value){
  if(value==null||typeof value==='boolean'||typeof value==='object')return false;
  let text=String(value).replace(/\s+/g,'').replace(/(?:KZT|ТГ|ТЕНГЕ|[TТ₸])$/iu,'');
  if(text.length>40||!/^\d+(?:[.,]\d+)*$/.test(text))return false;
  if(text.includes('.')&&text.includes(','))text=text.replace(text.lastIndexOf('.')>text.lastIndexOf(',')?/,/g:/\./g,'');
  text=text.replace(/,/g,'.');
  return (text.match(/\./g)||[]).length<=1&&Number.isFinite(Number(text))&&Number(text)>=0&&Number(text)<1e15;
}
function numericReceiptCell(row,field){
  const value=row.cells[field]?.text;
  const invalid=Array.isArray(row.invalid_fields)?row.invalid_fields.includes(field):!isReceiptNumber(value);
  const shown=field==='price'?displayPrice(value):(value==null||String(value).trim()===''?'—':String(value));
  const cell=node('td',invalid?'invalid-number':'',shown);cell.dataset.field=field;
  if(invalid){cell.setAttribute('aria-invalid','true');cell.title=field==='quantity'?'Количество не распознано числом. Нажмите для исправления.':'Цена не распознана числом. Нажмите для исправления.';}
  return cell;
}
function makeReceiptRow(row,ordinal){
  const draft=row.stage==='ocr';
  const lowMatch=needsMatchReview(row);
  const tr=node('tr',(lowMatch?'needs-check ':row.kind!=='product'?'special-row ':'')+(draft?'ocr-draft':''));tr.dataset.row=row.row_id;
  if(row.kind==='tax'&&row.vat_status)tr.classList.add(row.vat_status==='match'?'vat-passed':'vat-failed');
  tr.addEventListener('mouseenter',()=>focusRow(row.row_id,true));tr.addEventListener('click',()=>{focusRow(row.row_id,true);if(state.result)editRow(row.row_id);state.assets.get('rectified')?.card.scrollIntoView({behavior:'smooth',block:'nearest'});});
  const rawPrintedNumber=String(row.cells.number?.text??'').trim();
  const recoveredNumber=String(row.item_number_recovered??'').trim();
  const printedNumber=/^\d+$/.test(rawPrintedNumber)?rawPrintedNumber:recoveredNumber;
  const hasPrintedNumber=/^\d+$/.test(printedNumber)&&Number(printedNumber)>0;
  const numberCell=node('td',hasPrintedNumber?'':'inferred-number',hasPrintedNumber?printedNumber:String(ordinal));
  numberCell.dataset.field='number';
  if(recoveredNumber&&printedNumber===recoveredNumber)numberCell.title='Номер повторно прочитан только из ячейки №.';
  else if(!hasPrintedNumber)numberCell.title='Номер не распознан: указан порядковый номер строки таблицы.';
  tr.append(numberCell);
  const description=node('td');description.dataset.field='name';const kindNames={tax:'НДС',service:row.cells.name.text||'Доставка',total:'Итог',unreadable:'Не удалось прочитать название'};
  const name=row.name??row.cells.name.text;
  description.append(node('div','item-name',row.kind==='tax'&& !/[нН][дД][сС]/.test(name)?'НДС':name||kindNames[row.kind]||'—'));
  if(row.kind==='product'){
    if(row.cells.name.real40_review&&!row.name_confirmed)description.append(node('strong','r40-alert','Проверьте цифры и артикул'));
    if(row.cells.name.real40_suggestion&&!row.name_confirmed)description.append(node('div','item-reference','Вариант резерва из справочника · '+row.cells.name.real40_suggestion));
    const debug=node('div','receipt-debug debug-only');
    if(row.cells.name.real40_raw)debug.append(node('span','item-reference','Real40 · '+row.cells.name.real40_raw+(row.cells.name.real40_fallback?' · резерв '+row.cells.name.real40_fallback:'')));
    debug.append(node('span','item-reference','OCR: '+row.cells.name.text));
    if(row.match?.best)debug.append(node('span','item-reference','Справочник: '+row.match.best.name));
    if(row.article)debug.append(node('span','item-reference','Артикул '+row.article));
    if(row.quantity_source==='cell_ocr')debug.append(node('span','item-reference',`Количество из отдельной ячейки: ${row.quantity} · OCR ${formatPercent((row.quantity_ocr?.views?.[0]?.confidence??0)*100)}`));
    const metrics=node('div','item-metrics');metrics.append(node('span','metric','Уверенность OCR '+formatPercent(row.ocr_name_confidence_pct)));
    if(row.match?.source==='manual_mapping'){
      metrics.append(node('span','metric pass','База ручных сопоставлений'));
      metrics.append(node('span','metric','Автоматическое сходство '+formatPercent(row.match.automatic_match?.best?.score)));
    }else if(row.similarity!=null)metrics.append(node('span','metric '+(needsMatchReview(row)?'low':'pass'),'Сходство '+formatPercent(row.similarity)));
    else if(draft)metrics.append(node('span','metric','Распознавание…'));
    debug.append(metrics);
    if(row.review_reason)debug.append(node('div','item-reason',row.review_reason));
    description.append(debug);
  }
  tr.append(description,numericReceiptCell(row,'quantity'),numericReceiptCell(row,'price'));
  VisualSync.maskRow(tr,row.row_id);
  return tr;
}
function renderRows(){
  CellPhotoPreview.hide();
  const rows=[...state.rows.values()].filter(row=>row.kind!=='total').sort((a,b)=>a.row_id-b.row_id);const products=rows.filter(row=>row.kind==='product');const review=rows.filter(row=>row.needs_review);
  $('product-count').textContent=productLabel(products.length);$('review-count').textContent=review.length;
  const selected=state.reviewOnly?rows.filter(row=>row.needs_review):rows;
  const ordinals=new Map(rows.map((row,index)=>[row.row_id,index+1]));
  $('receipt-body').replaceChildren(...selected.map(row=>makeReceiptRow(row,ordinals.get(row.row_id))));$('receipt-empty-filter').hidden=selected.length!==0;
  $('receipt-area').hidden=false;$('review-note').hidden=!review.length;
  const asset=state.assets.get('rectified');if(asset)drawAsset(asset);
  renderReceiptErrors(state.result||{rows:[...state.rows.values()]});
  VisualSync.schedule();
}
function showMathSuccess(){
  document.querySelector('.math-success-flash')?.remove();
  const panel=$('output-scroll').getBoundingClientRect();
  const top=Math.max(0,panel.top),bottom=Math.min(innerHeight,panel.bottom);
  if(bottom<=top)return;
  const badge=node('div','math-success-flash');badge.setAttribute('role','status');badge.setAttribute('aria-label','Сумма и НДС проверены: всё сходится');
  const svg=document.createElementNS(SVG_NS,'svg');svg.setAttribute('viewBox','0 0 100 100');svg.setAttribute('aria-hidden','true');
  const check=document.createElementNS(SVG_NS,'path');check.setAttribute('d','M22 51 L42 71 L79 30');svg.append(check);badge.append(svg);
  Object.assign(badge.style,{left:(panel.left+panel.width/2)+'px',top:((top+bottom)/2)+'px'});document.body.append(badge);
  clearTimeout(showMathSuccess.timer);showMathSuccess.timer=setTimeout(()=>badge.remove(),1300);
}
function renderReceiptErrors(result){
  const list=$('receipt-error-reasons');list.replaceChildren();
  const calc=result?.calculation, messages=[];
  const ordinals=new Map((result?.rows||[]).filter(row=>row.kind!=='total').map((row,index)=>[row.row_id,index+1]));
  for(const row of result?.rows||[]){
    if(row.kind==='total')continue;
    const fields=Array.isArray(row.invalid_fields)?row.invalid_fields:['quantity','price'].filter(field=>!isReceiptNumber(row.cells[field]?.text));
    if(!fields.length)continue;
    const number=/^\d+$/.test(String(row.cells.number?.text||''))?row.cells.number?.text:ordinals.get(row.row_id);
    const values=fields.map(field=>`${field==='quantity'?'количество':'цена'} «${String(row.cells[field]?.text??'').trim()||'не прочитано'}»`).join(', ');
    messages.push(`Строка ${number} «${row.name??row.cells.name.text??'Без названия'}»: ${values} — требуется числовое значение.`);
  }
  if(calc){
    if(calc.status==='incomplete')messages.push('Итог отмечен красным: проверка суммы не завершена, потому что не все количества или цены прочитаны. Даже если видимая сумма совпадает, чек пока не проверен.');
    else if(calc.status==='missing_original_total')messages.push('Итог отмечен красным: итог с фотографии не прочитан. Укажите его в редакторе чека.');
    else if(calc.status==='mismatch')messages.push(`Итог не совпадает: по строкам ${formatMoney(calc.computed_total)}, на фотографии ${formatMoney(calc.expected_total)}, разница (по строкам минус фото) ${formatMoney(calc.difference)}.`);
    const vat=calc.vat;
    if(vat?.status==='incomplete')messages.push(`Строка НДС отмечена красным: ${vat.reason||'не все количества и цены прочитаны, поэтому НДС пока нельзя проверить'}. Это не подтверждённая ошибка суммы НДС.`);
    else if(vat?.status==='mismatch')messages.push(`НДС не совпадает: в чеке ${formatMoney(vat.actual_tax)}, ожидается ${formatMoney(vat.expected_tax)} при ставке ${vat.rate_percent}%. База расчёта ${formatMoney(vat.taxable_base)}, разница ${formatMoney(vat.difference)}.`);
    else if(vat?.status==='invalid_rate')messages.push(`НДС отмечен красным: ${vat.reason||'ставка в настройках недействительна'}. Проверьте VAT_RATE_PERCENT в .env.`);
  }
  messages.forEach(message=>list.append(node('li','',message)));
  $('receipt-errors').hidden=messages.length===0;
}
function renderMath(){
  renderReceiptErrors(state.result);
  const result=state.result, calc=result?.calculation;if(!calc){$('math-panel').hidden=true;return;}
  const status=calc.validation_status??calc.status;
  if(status!=='match'){clearTimeout(showMathSuccess.timer);document.querySelector('.math-success-flash')?.remove();}
  if(status==='match'&&renderMath.previousStatus!=='match')showMathSuccess();
  renderMath.previousStatus=status;
  $('math-panel').hidden=true;$('math-panel').dataset.status=status;
  document.querySelector('.receipt-total').classList.toggle('math-passed',status==='match');
  document.querySelector('.receipt-total').classList.toggle('math-failed',status!=='match');
  const reasons={match:'Сумма и НДС проверены',mismatch:'Сумма не совпадает с фотографией',incomplete:'Не все количества или цены прочитаны',missing_original_total:'Итог с фотографии не прочитан',vat_mismatch:calc.vat?.reason||'НДС не прошёл проверку'};
  document.querySelector('.receipt-total').title=reasons[status]||'Требуется проверка';
  if(state.totalFocused)state.assets.forEach(syncTotalHighlight);
  const labels={match:'Суммы совпадают',mismatch:'Суммы не совпадают',incomplete:'Не все числа прочитаны',missing_original_total:'Укажите итог с фото',vat_mismatch:'Проверьте НДС'};
  $('math-status').textContent=labels[status]||'Проверка';$('math-status').className='pill '+(status==='match'?'done':'error');
  $('calculated-total').textContent=formatMoney(calc.computed_total);$('expected-total-label').textContent=formatMoney(calc.expected_total);$('total-difference').textContent=formatMoney(calc.difference);
  $('math-breakdown').textContent=`Товары: ${formatMoney(calc.products_subtotal)} · Доставка: ${formatMoney(calc.services_subtotal)} · НДС: ${formatMoney(calc.tax_subtotal)}`;
  $('math-issues').replaceChildren();
  (calc.missing_rows||[]).forEach(issue=>{const button=node('button','math-issue',`${issue.name||'Строка '+issue.row}: проверьте ${issue.fields.map(f=>f==='quantity'?'количество':'цену').join(' и ')}`);button.type='button';button.addEventListener('click',()=>editRow(issue.row));$('math-issues').append(button);});
  if(calc.status==='mismatch')$('math-issues').append(node('p','math-explanation','Сверьте количество и цену строк с фотографией. Нажмите на строку чека для редактирования.'));
  $('finalize-receipt').disabled=!result.can_finalize||result.finalized||state.saving;
  $('finalize-receipt').textContent=result.finalized?'Чек проверен':'Завершить проверку';
  $('finalize-hint').textContent=result.finalized?'Названия утверждены, сумма совпадает.':result.review_count?`Осталось проверить строк: ${result.review_count}`:calc.status==='match'?'Можно завершить проверку.':'Исправьте числа или итог с фотографии.';
}
function showCandidates(items){
  $('catalog-options').replaceChildren();
  if(!items.length){$('catalog-options').append(node('p','editor-evidence','Точный товар не найден. Уточните запрос или отредактируйте и утвердите название вручную.'));return;}
  items.forEach(item=>{const button=node('button','catalog-option');button.type='button';button.append(node('strong','',item.name),node('span','',item.articles.length?'Артикул '+item.articles.join(' / '):'Артикул не указан'));button.addEventListener('click',()=>selectCandidate(item));$('catalog-options').append(button);});
}
function selectCandidate(item, explicit=true){
  state.catalogChosen=explicit;
  state.selectedCatalog=item;$('edit-name').value=item.name;$('article-field').hidden=item.articles.length<=1;$('edit-article').replaceChildren();
  if(item.articles.length>1)$('edit-article').append(new Option('Выберите артикул',''));
  item.articles.forEach(article=>$('edit-article').append(new Option(article,article)));
  const row=state.rows.get(state.editingRow);if(row?.article&&item.articles.includes(row.article))$('edit-article').value=row.article;
  $('editor-hint').textContent='Выбран товар из справочника';
}
function editRow(rowId, scroll=true, highlight=true){
  if(!state.result)return;const row=state.rows.get(Number(rowId));if(!row)return;
  state.editingRow=row.row_id;state.selectedCatalog=null;state.catalogChosen=false;state.searchToken++;
  $('editor-panel').hidden=false;$('editor-panel').open=true;$('edit-row').value=String(row.row_id);
  $('edit-name').value=row.name??row.cells.name.text;$('edit-quantity').value=row.cells.quantity.text;$('edit-price').value=row.cells.price.text;
  $('edit-ocr-evidence').textContent='Исходный OCR: '+row.cells.name.text;
  $('catalog-search').value='';$('catalog-picker').hidden=row.kind!=='product';$('article-field').hidden=true;$('editor-error').hidden=true;
  $('editor-hint').textContent=row.needs_review?'Требует проверки':'Можно исправить данные';
  const options=(row.match?.top_matches||[]).map(item=>({key:item.normalized,name:item.name,articles:[...new Set(item.sources.map(s=>s.article).filter(Boolean))]}));showCandidates(options);
  $('accept-match').hidden=!row.match?.best||row.kind!=='product';
  if(row.catalog_key){const current=options.find(item=>item.key===row.catalog_key)||{key:row.catalog_key,name:row.name,articles:row.articles||[]};selectCandidate(current,false);}
  if(scroll)$('editor-panel').scrollIntoView({behavior:'smooth',block:'nearest'});
  if(highlight)focusRow(row.row_id,true);
}
function setupEditor(){
  $('editor-panel').hidden=false;const selected=state.editingRow;
  const editable=[...state.rows.values()].filter(row=>row.kind!=='total').sort((a,b)=>a.row_id-b.row_id);
  $('edit-row').replaceChildren(...editable.map((row,index)=>new Option(`${index+1}. ${(row.name??row.cells.name.text)||'Не прочитано'}`,String(row.row_id))));
  $('edit-expected-total').value=state.result.calculation.expected_total??'';
  const row=editable.find(row=>row.row_id===selected)||editable.find(row=>row.needs_review)||editable[0];
  const wasOpen=$('editor-panel').open;
  $('editor-row-fields').hidden=!row;if(row)editRow(row.row_id,false,false);
  $('editor-panel').open=wasOpen||Boolean(row?.needs_review);
}
async function sendEdit(payload){
  if(!state.result||state.saving)return;
  state.saving=true;$('save-row').disabled=true;$('save-total').disabled=true;$('editor-error').hidden=true;renderMath();
  try{
    const response=await fetch(`/api/jobs/${state.job}/edits`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({revision:state.result.revision,...payload})});
    const data=await response.json();if(!response.ok)throw Error(data.error||'Не удалось сохранить изменения');
    finish(data.result);toast(data.mapping_saved?'Выбор сохранён в базе ручных сопоставлений':data.result.finalized?'Чек проверен. Суммы совпадают.':'Изменения сохранены, сумма пересчитана');
  }catch(error){$('editor-error').textContent=error.message;$('editor-error').hidden=false;toast(error.message);}
  finally{state.saving=false;$('save-row').disabled=false;$('save-total').disabled=false;renderMath();}
}
async function saveEditedRow(){
  const row=state.rows.get(state.editingRow);if(!row)return;
  const payload={row:row.row_id,name:$('edit-name').value,confirm_name:true};
  if(state.selectedCatalog&&$('edit-name').value===state.selectedCatalog.name){payload.catalog_key=state.selectedCatalog.key;payload.learn_mapping=Boolean(state.catalogChosen);payload.article=state.selectedCatalog.articles.length>1?$('edit-article').value:state.selectedCatalog.articles[0]||'';}
  for(const [field,id] of [['quantity','edit-quantity'],['price','edit-price']])if($(id).value!==(row.cells[field]?.text))payload[field]=$(id).value;
  await sendEdit(payload);
}
// Browser clock includes upload, delivery and the automatic invoice workflow.
let handoff=null;
function highlightDuration(row,ms,title){
  const limit=title?.startsWith('Подготовка и получение PDF')?1000:2000;
  if(ms>limit){
    row.classList.add('timing-slow');
    row.title='Превышена норма '+limit/1000+' с';
  }
}
function displayHandoff(data){
  const label=$('handoff-time'),rows=$('handoff-rows');
  rows.replaceChildren();
  label.hidden=!data;
  if(!data)return;
  label.textContent=data.total==null?'Подготовка…':data.status+' · '+Math.round(data.total)+' мс';
  for(const [title,ms] of data.steps){
    const tr=document.createElement('tr');
    highlightDuration(tr,ms,title);
    for(const value of [title,(ms/1000).toFixed(3),'—'])tr.append(node('td','',value));
    rows.append(tr);
  }
  if(data.total!=null)rows.lastChild.style.fontWeight='700';
}
function startHandoff(start){
  const data={steps:[],cpu:[]};
  const stream=new EventSource('/api/cpu/live');
  stream.onmessage=event=>{
    const value=Number(event.data);
    if(handoff!==run||data.total!=null||!Number.isFinite(value))return;
    const elapsed_s=(performance.now()-start)/1000;
    data.cpu.push({elapsed_s,system_cpu_percent:value});
    cpuGraph(data.cpu,false,elapsed_s);
  };
  let last=start,closing=false;
  const run={
    stopCpu(){stream.close();},
    mark(title,duration){
      if(handoff!==run||data.total!=null)return;
      const now=duration==null?performance.now():Math.min(performance.now(),last+duration);
      data.steps.push([title,now-last]);
      last=now;
      displayHandoff(data);
    },
    complete(status){
      if(closing||handoff!==run)return;
      closing=true;
      // Let synchronous receipt rendering and pending microtasks finish first.
      queueMicrotask(()=>{
        if(handoff!==run)return;
        run.mark('Разблокировка интерфейса');
        data.total=last-start;
        run.stopCpu();
        cpuGraph(data.cpu,true,data.total/1000);
        data.status=status;
        data.steps.push(['Итого до передачи управления · '+status,data.total]);
        displayHandoff(data);
        try{localStorage.setItem('handoff:'+run.id,JSON.stringify(data));}catch{}
      });
    }
  };
  handoff=run;
  displayHandoff(data);
  $('cpu-graph-label').textContent='Нагрузка на ЦПУ · измеряем…';
}
function reset(){
  handoff?.stopCpu();handoff=null;displayHandoff(null);
  $('cancel-receipt').hidden=true;
  state.numericOverlay=[];
  CellPhotoPreview.hide();
  window.ReceiptUploadGate?.reset();
  VisualSync.reset();
  window.OcrActivity?.finish(false);
  renderMath.previousStatus=null;clearTimeout(showMathSuccess.timer);document.querySelector('.math-success-flash')?.remove();
  stopTransferFlow();
  document.querySelectorAll('.receipt-transfer').forEach(card=>card.remove());
  clearTraining();
  cpuGraph([]);
  $('profile').hidden=true;
  $('correction-log').hidden=true;
  state.token++;state.stream?.close();state.stream=null;setProcessingId(null);state.assets.clear();state.rows.clear();state.result=null;state.completed.clear();state.activePhase=null;state.selectedRow=null;state.reviewOnly=false;resetWebProgress();
  if(state.blob){URL.revokeObjectURL(state.blob);state.blob=null;}
  $('receipt-math-alert').hidden=true;
  state.totalFocused=false;state.editingRow=null;state.selectedCatalog=null;state.searchToken++;$('editor-panel').hidden=true;$('editor-panel').open=false;$('math-panel').hidden=true;$('receipt-errors').hidden=true;$('receipt-error-reasons').replaceChildren();
  document.querySelector('.receipt-total').classList.remove('math-passed','math-failed');document.querySelector('.receipt-total').removeAttribute('title');
  $('image-list').replaceChildren();$('receipt-body').replaceChildren();$('receipt-area').hidden=true;$('empty-result').hidden=true;$('error-card').hidden=true;$('geometry-note').hidden=true;$('exports').hidden=true;$('raw-text').textContent='';$('order-number').textContent='';$('receipt-date').textContent='Данные с фотографии';$('receipt-total').textContent='—';$('receipt-meta').textContent='Распознавание выполняется…';$('review-toggle').setAttribute('aria-pressed','false');$('review-note').hidden=true;$('process-card').classList.add('busy');
  document.querySelectorAll('[data-step]').forEach(step=>step.classList.remove('active','complete'));setProgress(0);setPill('Обработка','processing');
}
function showError(message){
  handoff?.stopCpu();handoff=null;displayHandoff(null);
  $('cancel-receipt').hidden=true;
  window.ReceiptUploadGate?.failed(message);
  VisualSync.reset();
  window.OcrActivity?.finish(false);
  stopTransferFlow();
  state.stream?.close();$('process-card').classList.remove('busy');$('error-card').hidden=false;$('error-text').textContent=message;$('process-title').textContent='Обработка остановлена';$('process-subtitle').textContent='Исходное фото сохранено';setPill('Нужна проверка','error');
  document.querySelectorAll('.image-card').forEach(card=>card.classList.remove('active-operation'));
}
function showReceiptMathWarning(result,previous){
  const calc=result?.calculation, status=calc?.validation_status??calc?.status;
  if(!status)return;
  const warning=$('receipt-math-alert');
  if(status==='match'){warning.hidden=true;return;}
  const previousStatus=previous?.calculation?.validation_status??previous?.calculation?.status;
  if(!previous||previous.job_id!==result.job_id||previousStatus==='match'){
    warning.hidden=false;
    requestAnimationFrame(()=>{
      const details=$('receipt-errors');
      if(!details.hidden){details.scrollIntoView({behavior:'smooth',block:'center'});details.focus({preventScroll:true});}
    });
  }
}
function numericProblemCells(result){
  // Never show a numeric red overlay if both total and VAT validate.
  if((result?.calculation?.validation_status??result?.calculation?.status)==='match')return [];
  const invalid=new Set((result.rows||[]).flatMap(row=>(row.invalid_fields||[]).filter(field=>['quantity','price'].includes(field)).map(field=>`${row.row_id}:${field}`)));
  const cells=new Map((result.numeric_overlay?.cells||[]).filter(cell=>['quantity','price'].includes(cell.field)).map(cell=>[`${cell.row}:${cell.field}`,cell]));
  for(const cell of state.assets.get('rectified')?.cells||[]){
    const key=`${cell.row}:${cell.role}`;if(!invalid.has(key)||cells.has(key))continue;
    const xs=cell.box.map(p=>p[0]),ys=cell.box.map(p=>p[1]);
    cells.set(key,{row:cell.row,field:cell.role,bounds:[Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys)]});
  }
  return [...cells.values()];
}
function finish(result){
  if(!result)return;
  $('cancel-receipt').hidden=true;
  state.stream?.close();state.stream=null;
  if(VisualSync.deferFinish(result))return;
  window.ReceiptUploadGate?.finished(result);
  VisualSync.finished();
  window.OcrActivity?.finish(true);
  stopTransferFlow();
  const previous=state.result;
  if(!previous)focusRow(null,true);
  if(handoff&&!handoff.id){
    handoff.id=result.job_id;
    handoff.mark('От загрузки фото до получения чека в браузере');
    if(!result.rows.length)handoff.complete('Без позиций');
  }else if(!handoff){
    try{displayHandoff(JSON.parse(localStorage.getItem('handoff:'+result.job_id)));}catch{displayHandoff(null);}
  }
  state.result=result;window.dispatchEvent(new Event('receipt-result-updated'));state.stream?.close();state.stream=null;state.rows=new Map(result.rows.map(row=>[row.row_id,row]));renderRows();
  state.numericOverlay=numericProblemCells(result);
  const numericAsset=state.assets.get('rectified');if(numericAsset)drawAsset(numericAsset);
  $('empty-result').hidden=true;$('error-card').hidden=true;$('process-card').classList.remove('busy');setProgress(100);
  $('process-title').textContent=result.finalized?'Чек проверен и готов':'Распознавание завершено';$('process-subtitle').textContent=`${productLabel(result.product_count)} · до сохранения ${(result.elapsed_ms/1000).toFixed(1)} с · ${result.catalog_names.toLocaleString('ru-RU')} названий в справочнике`;
  setPill(result.finalized?'Чек проверен':result.can_finalize?'Можно утвердить':'Нужна проверка',result.finalized?'done':result.can_finalize?'done':'processing');
  document.querySelectorAll('[data-step]').forEach(step=>{step.classList.remove('active');step.classList.add('complete');});
  document.querySelectorAll('.image-card').forEach(card=>card.classList.remove('active-operation'));
  $('order-number').textContent=result.order_number?'№ '+result.order_number:'';$('receipt-date').textContent=result.date||result.filename;
  $('receipt-total').textContent=result.calculation?formatMoney(result.calculation.computed_total):result.total||'Не прочитан';$('receipt-meta').textContent=result.finalized?'Проверено пользователем · итог совпадает с фотографией':'Черновик · исходный OCR сохранён отдельно';
  renderMath();setupEditor();showReceiptMathWarning(result,previous);
  showGridProfile(result);
  showStraightTable(result);
  $('download-json').href=result.downloads.json;$('download-csv').href=result.downloads.csv;$('exports').hidden=false;$('raw-text').textContent=result.raw_text;
  if(result.warnings?.length){$('geometry-note').hidden=false;$('geometry-note').textContent=result.warnings.some(w=>w.includes('не удалось'))?result.warnings.join(' · '):'Граница таблицы содержит неоднозначные участки. Проверьте результат выпрямления по исходному фото.';}
}
async function showStraightTable(result){
  const token=state.token,log=$('table-timing');
  log.textContent='Выпрямление таблицы · фоновая обработка…';
  try{
    for(let i=0;i<60;i++){
      const response=await fetch('/api/jobs/'+result.job_id+'/table-preview',{cache:'no-store'});
      if(!response.ok)throw Error('preview');
      const info=await response.json();
      if(token!==state.token||state.result!==result)return;
      if(info.status==='pending'){
        await new Promise(resolve=>setTimeout(resolve,Math.min(500,25*(i+1))));
        continue;
      }
      if(info.status!=='done')throw Error('preview');
      log.textContent='Выпрямление после OCR · '+info.wall_ms+' мс · CPU потока '+info.thread_cpu_ms+' мс'+(info.restored?' · сетка из файла':'');
      if(state.assets.get('rectified')?.url===info.asset.url)return;
      addArtifact(info.asset);
      const asset=state.assets.get('rectified');
      state.numericOverlay=numericProblemCells(result);
      drawAsset(asset);
      await asset.img.decode();
      if(token!==state.token||state.result!==result)return;
      const panel=$('input-scroll');
      panel.scrollTop+=asset.card.getBoundingClientRect().top-panel.getBoundingClientRect().top-12;
      return;
    }
    throw Error('timeout');
  }catch{
    if(token===state.token&&state.result===result)log.textContent='Выпрямленная таблица недоступна. Исходное фото сохранено.';
  }
}
const trainingReasons = {
  math_failed:'итоговая арифметика не сошлась', math_or_review:'суммы не совпали или нужна проверка OCR', correction:'числа требуют проверки',
  total:'не подтверждена сумма', printed_total:'не подтверждён печатный итог',
  partial_grid:'видна часть сетки', weak_lines:'слабые печатные линии',
  ordinals:'не подтверждена нумерация', unexpected_row:'неожиданная строка',
  missing_name:'нет названия товара', row_math:'не совпала сумма строки',
  printed_line_total:'не совпала напечатанная сумма строки', sum:'не совпала сумма строк',
  control:'контрольное фото', mesh_or_clipping:'границы сетки не подтверждены',
  duplicate:'дубликат', edited:'внесены ручные правки', invalid_artifacts:'ошибка чтения данных'
};
const trainingRows = document.createElement('tbody');
trainingRows.id = 'training-rows';
trainingRows.style.fontSize = '13px';
$('workspace-rows').after(trainingRows);
let trainingVersion = 0;

function clearTraining(){
  trainingVersion++;
  trainingRows.replaceChildren();
}

function showTraining(trace){
  const fragment = document.createDocumentFragment();
  function add(name, wall, cpu, bold=false){
    const tr = document.createElement('tr');
    highlightDuration(tr,wall,name);
    const seconds = ms => ms == null ? '—' : (ms/1000).toFixed(4);
    for(const text of [name,seconds(wall),seconds(cpu)]){
      const td = document.createElement('td');
      td.textContent = text;
      if(bold) td.style.fontWeight = '600';
      tr.append(td);
    }
    fragment.append(tr);
  }
  add('Тренинг · фоновый отбор примера · CPU потока',null,null,true);
  if(trace.status==='queued') add('Ожидание очереди…');
  if(trace.wait_ms!=null) add('Ожидание в очереди',trace.wait_ms);
  let wall=0, cpu=0;
  for(const sample of trace.samples||[]){
    add(sample.name,sample.wall_ms,sample.thread_cpu_ms);
    wall+=sample.wall_ms;
    cpu+=sample.thread_cpu_ms;
  }
  if(trace.status==='running') add('Идёт проверка…');
  if(trace.status==='error') add('Сборщик недоступен или результат не сохранён');
  if(trace.status==='unavailable') add('Не удалось загрузить журнал отбора');
  if(trace.status==='done'){
    if(trace.names || trace.numbers){
      add('OCR · названий '+trace.names+' · числовых ячеек '+trace.numbers);
      if(trace.held_out) add('Контрольное фото · исключено из обучения моделей');
    }
    const verdict = trace.tier==='REJECTED'
      ? 'Сетка исключена · '+(trainingReasons[trace.reason]||trace.reason)
      : 'Сетка · Принято ('+trace.tier+')';
    add(verdict+' · без ожидания',wall,cpu,true);
  }
  trainingRows.replaceChildren(fragment);
}

async function watchTraining(id){
  clearTraining();
  const version = trainingVersion;
  showTraining({status:'queued'});
  for(let attempt=0; version===trainingVersion && attempt<40; attempt++){
    await new Promise(resolve=>setTimeout(resolve,Math.min(250*(attempt+1),3000)));
    if(version!==trainingVersion) return;
    let trace;
    try{
      const response = await fetch('/api/jobs/'+id+'/training',{cache:'no-store'});
      if(!response.ok) throw Error();
      trace = await response.json();
    }catch{
      trace = {status:'unavailable'};
    }
    if(version!==trainingVersion) return;
    showTraining(trace);
    if(!['queued','running'].includes(trace.status)) return;
  }
  if(version===trainingVersion)showTraining({status:'unavailable'});
}

function profileRows(samples){const target=$('profile-rows');target.replaceChildren();for(const item of samples||[]){const row=document.createElement('tr');highlightDuration(row,item.wall_ms,item.name);for(const v of [item.name,(item.wall_ms/1000).toFixed(3),(item.process_cpu_ms/1000).toFixed(3)]){const td=document.createElement('td');td.textContent=v;row.append(td)}target.append(row)}}
function updateTextReview(current){
  const textReview=$('text-review'), rows=current?.rows||[];
  const hasFlags=rows.some(row=>row.cells?.name?.text_review_required!==undefined);
  const textSuspects=hasFlags ? rows.filter(row=>row.kind==='product'&&row.cells?.name?.text_review_required).length : Number(current?.problem_text?.suspects)||0;
  textReview.hidden=textSuspects<=0;
  textReview.textContent=textSuspects>0 ? `Проверьте наименования: признаки возможной ошибки в ${textSuspects} строках.` : '';
}
function renderCorrectionLog(events,current){
  const entries=$('correction-log-entries');
  entries.replaceChildren();
  updateTextReview(current);
  $('correction-log-file').textContent=current?.processing_log_file ? `Файл журнала: ${current.processing_log_file}` : '';
  for(const event of events||[]){
    const entry=document.createElement('li');
    entry.textContent=event.message||'';
    entry.className=event.type||'';
    entries.append(entry);
  }
  if(!entries.childElementCount){
    const note=document.createElement('li');
    note.textContent=current.cache?.hit?'Чек загружен из кеша. Повторное распознавание не запускалось.':'В журнале проверки нет записей.';
    entries.append(note);
  }
  $('correction-log').hidden=false;
}
function cpuGraph(history,finished=false,elapsed=0){
  const bars=$('cpu-graph-bars'),label=$('cpu-graph-label'),axis=$('cpu-graph-axis');
  const samples=(history||[]).filter(x=>Number.isFinite(Number(x.elapsed_s))&&Number.isFinite(Number(x.system_cpu_percent)));
  const duration=Math.max(0,Number(elapsed)||0,...samples.map(x=>Number(x.elapsed_s)));
  const count=Math.ceil(duration*5),buckets=Array(count).fill(null);
  for(const sample of samples){const i=Math.max(0,Math.min(count-1,Math.ceil(Number(sample.elapsed_s)*5)-1));if(count)buckets[i]=Number(sample.system_cpu_percent)}
  const levels='▁▂▃▄▅▆▇█';bars.replaceChildren();
  for(let i=count-1;i>=0;i--){
    const value=buckets[i],bar=document.createElement('span');
    bar.className='cpu-bar';bar.dataset.interval=String(i);
    if(value===null){bar.textContent='\u00a0';bar.dataset.missing='true';bar.title='Нет замера';}
    else{bar.textContent=levels[Math.min(7,Math.max(0,Math.floor(value/100*8)))];bar.dataset.cpu=String(value);bar.classList.add(value>=80?'cpu-high':value>=50?'cpu-medium':'cpu-low');bar.title=`${(i*.2).toFixed(1)}–${((i+1)*.2).toFixed(1)} с: ${value}%`;}
    bars.append(bar);
  }
  bars.dataset.intervals=String(count);
  const last=samples.at(-1);
  label.textContent=last?`Нагрузка на ЦПУ ${Math.round(last.system_cpu_percent)}%`:'Нагрузка на ЦПУ —';
  axis.textContent=`${duration.toFixed(1).replace(".",",")} с · шаг 0,2 с`;
  bars.setAttribute('aria-label',`Загрузка ЦП: новые замеры слева, старые справа. ${duration.toFixed(2)} секунд, столбец 0,2 секунды. Пробел означает отсутствие замера. До 50% зеленый, 50–80% желтый, от 80% красный.`);
  if(bars.parentElement)bars.parentElement.scrollLeft=0;
}

function showGridProfile(result){
  renderCorrectionLog(result.processing_log,result);
  const p=result.performance||{};
  $('profile').hidden=false;
  const percent=value=>Number.isFinite(value)?value+'%':'—';
  $('cpu-summary').textContent=[
    'Процесс: '+(p.process_cpu_ms==null?'—':(p.process_cpu_ms/1000).toFixed(2)+' с CPU'),
    'Средняя загрузка: '+percent(p.cpu_core_equivalents==null?null:Math.round(p.cpu_core_equivalents*100)),
    'Пик процесса: '+percent(p.peak_process_cpu_percent),
    'Пик всего CPU: '+percent(p.peak_system_cpu_percent)
  ].join(' · ');
  if(!handoff){
    let saved;
    try{saved=JSON.parse(localStorage.getItem('handoff:'+result.job_id));}catch{}
    if(saved?.cpu?.length)cpuGraph(saved.cpu,true,saved.total/1000);
    else cpuGraph(p.cpu_history,true,(p.wall_ms||0)/1000);
  }
  profileRows(p.samples);
  const target=$('workspace-rows');
  target.replaceChildren();
  const add=(label,wall,cpu)=>{
    if(wall==null)return;
    const tr=document.createElement('tr');
    highlightDuration(tr,wall,label);
    for(const text of [label,(wall/1000).toFixed(3),cpu==null?'—':(cpu/1000).toFixed(3)]){
      tr.append(node('td','',text));
    }
    target.append(tr);
  };
  add('Итого · обработка OCR и сетки',p.wall_ms,p.process_cpu_ms);
  if(!result.cache?.hit){
    add('Сетка · внутренний расчёт',result.geometry?.timings_ms?.internal_total);
    add('До предварительного результата',result.e4_early_comparison?.first_elapsed_ms);
  }
  add('Чтение шапки · всего, включая параллельную работу',result.header_ms);
  if(result.header_wait_ms>0)add('Ожидание шапки после сопоставления',result.header_wait_ms);
  add('Сопоставление со справочником Торгсофт',result.matching_ms);
  add('До сохранения электронного чека',result.elapsed_ms);
  watchTraining(result.job_id);
}
function consume(event){
  if(event.id&&event.id<=state.lastEventId)return;
  if(event.id)state.lastEventId=event.id;
  window.ReceiptUploadGate?.onPipeline(event);
  if(event.progress!==undefined)setProgress(event.progress);
  showProgressEvent(event);
  if(event.type==='phase'){setPhase(event.phase==='layout'&&event.progress<50?'geometry':event.phase,event.title);window.OcrActivity?.phase(event.phase,event.title);}
  else if(event.type==='artifact'){addArtifact(event.artifact);updateProgressPreview(event.artifact);}
  else if(event.type==='contour'){const asset=state.assets.get(event.target);if(asset){asset.contour=event.polygon;drawAsset(asset);}}
  else if(event.type==='region'){const asset=state.assets.get(event.target);if(asset){asset.region=event.box;drawAsset(asset);}}
  else if(event.type==='boxes'){const asset=state.assets.get(event.target);if(asset){asset.boxes=event.boxes;drawAsset(asset); /* VISUAL_SYNC_V2: keep row cells during OCR */}}
  else if(event.type==='cells'){const asset=state.assets.get(event.target);if(asset){asset.cells=event.cells;drawAsset(asset);}}
  else if(event.type==='header'){$('receipt-area').hidden=false;$('order-number').textContent=event.order_number?'№ '+event.order_number:'';$('receipt-date').textContent=event.date||'Дата не прочитана';}
  else if(event.type==='draft_rows'){window.OcrActivity?.rows(event.rows);if(event.pass_similarity!==undefined)state.passSimilarity=event.pass_similarity;const asset=state.assets.get('rectified');if(asset&&event.cells)asset.cells=event.cells;VisualSync.acceptDraft(event);state.rows=new Map(event.rows.map(row=>[row.row_id,row]));renderRows();$('receipt-meta').textContent='Черновик из OCR · названия ещё не сверены';}
  else if(event.type==='row'){state.rows.set(event.row.row_id,event.row);renderRows();focusRow(event.row.row_id);}
  else if(event.type==='visual'){VisualSync.handle(event);}
  else if(event.type==='numeric_overlay'){state.numericOverlay=event.cells||[];const asset=state.assets.get(event.target);if(asset)drawAsset(asset);}
  else if(event.type==='message'){window.OcrActivity?.message(event.title);$('process-subtitle').textContent=event.title;}
  else if(event.type==='ui_status'){window.OcrActivity?.uiStatus(event);$('process-subtitle').textContent=event.title;}
  else if(event.type==='complete'){finish(event.result);$('progress-preview-wrap').classList.remove('running');}
  else if(event.type==='error'||event.type==='cancelled')showError(event.title||'Обработка отменена');
  if(!['complete','error','cancelled'].includes(event.type))followProcessing();
  // Per-cell transfers follow completed OCR boxes, independently of catalog matching.
}
function listen(jobId, token){
  state.stream=new EventSource(`/api/jobs/${jobId}/events`);
  state.stream.onopen=()=>{if(token===state.token)window.OcrActivity?.heartbeat();};
  state.stream.addEventListener('heartbeat',()=>{if(token===state.token)window.OcrActivity?.heartbeat();});
  state.stream.addEventListener('pipeline',event=>{if(token!==state.token)return;window.OcrActivity?.heartbeat();try{consume(JSON.parse(event.data));}catch(error){console.error(error);toast('Не удалось отобразить обновление. Обновите страницу.');}});
  state.stream.onerror=async()=>{
    if(token!==state.token)return;
    window.OcrActivity?.connectionLost();
    try{const response=await fetch(`/api/jobs/${jobId}`);if(!response.ok)throw Error();const job=await response.json();if(token!==state.token)return;for(const event of job.events||[])consume(event);if(job.status==='done')finish(job.result);else if(job.status==='failed'||job.status==='cancelled')showError(job.error||'Обработка отменена');else $('process-subtitle').textContent='Восстанавливаем связь с обработкой…';}catch{ if(token===state.token)$('process-subtitle').textContent='Нет связи с сервером. Ожидаем подключения…'; }
  };
}
async function upload(file){
  if(!file)return;
  if(file.size>state.maxUpload){toast(`Максимальный размер фото — ${Math.floor(state.maxUpload/1024/1024)} МБ`);return;}
  if(file.type&&!['image/jpeg','image/png','image/webp'].includes(file.type)){toast('Выберите фотографию JPG, PNG или WEBP');return;}
  const started=performance.now();reset();startHandoff(started);$('cancel-receipt').hidden=false;VisualSync.begin();window.OcrActivity?.start();const token=state.token;window.ReceiptUploadGate?.begin(token);$('drop-zone').hidden=true;$('input-note').hidden=false;state.blob=URL.createObjectURL(file);

  const preview=new Image();preview.src=state.blob;preview.onload=()=>{if(token===state.token&&!state.assets.has('original'))addArtifact({key:'original',role:'original',title:'Исходное фото',subtitle:file.name,url:preview.src,width:preview.naturalWidth,height:preview.naturalHeight});};
  $('process-title').textContent='Загружаем фотографию';$('process-subtitle').textContent=file.name;
  // Retain POST result so that Cancel can stop a job whose ID is not yet known.
  const request=(async()=>{
    const response=await (TASK?postTaskPhoto(file):fetch('/api/jobs?filename='+encodeURIComponent(file.name||'clipboard.png'),{method:'POST',headers:{'Content-Type':file.type||'application/octet-stream'},body:file}));
    const job=await response.json();if(!response.ok)throw Error(job.error||'Не удалось загрузить фотографию');
    return job;
  })();
  state.pendingUpload=request;
  try{
    const job=await request;
    if(token!==state.token){ // Abandoned in-flight upload: don't leave a running job.
      void cancelRemoteJob(job.job_id||job.id).catch(error=>console.error('Отмена предыдущей загрузки:',error));
      return;
    }
    setProcessingId(job.job_id||job.id);if(TASK)updateTaskBadge(job);window.ReceiptUploadGate?.accepted(token);try{localStorage.setItem('receipt-last-job',state.job);}catch{}listen(state.job,token);
  }catch(error){if(token===state.token)showError(error.message||'Не удалось связаться с сервером');}
  finally{if(state.pendingUpload===request)state.pendingUpload=null;}
}
async function cancelRemoteJob(id){
  if(!id)return;
  const response=await fetch(`/api/jobs/${id}/cancel`,{method:'POST'});
  if(!response.ok)throw Error('Сервер не подтвердил отмену обработки');
  return response.json();
}
let cancellingReceipt=false;
async function cancelReceipt(event){
  event?.preventDefault();event?.stopPropagation();
  if(cancellingReceipt||$('cancel-receipt').hidden)return;
  cancellingReceipt=true;
  $('cancel-receipt').disabled=true;
  const previousJob=state.job;
  const pending=state.pendingUpload;
  reset(); // Close SSE, clear the old receipt and invalidate stale event callbacks.
  $('drop-zone').hidden=false;
  $('input-note').hidden=true;
  $('empty-result').hidden=false;
  $('process-card').classList.remove('busy');
  $('process-title').textContent='Ожидаем фотографию чека';
  $('process-subtitle').textContent='Новая обработка';
  setPill('Ожидает фото','neutral');
  try{localStorage.removeItem('receipt-last-job');}catch{}
  try{
    if(previousJob)await cancelRemoteJob(previousJob);
    // If clicked during upload, wait for the short POST reply to learn its job ID.
    if(pending){
      const uploaded=await pending.catch(()=>null);
      const uploadedId=uploaded?.job_id||uploaded?.id;
      if(uploadedId&&uploadedId!==previousJob)await cancelRemoteJob(uploadedId);
    }
  }catch(error){
    console.error('Сервер не подтвердил отмену OCR',error);
    toast('Сервер не подтвердил отмену OCR. Проверьте нагрузку ЦПУ.');
  }finally{
    location.assign('/?new=1'); // New blank standard page, including 1C invoice panel.
  }
}
function postTaskPhoto(file){
  const form=new FormData();form.append('file',file,file.name||'clipboard.png');
  return fetch(`/tasks/${TASK}/photos`,{method:'POST',body:form});
}
const TASK_LABELS={waiting_photo:'ожидает фото',review:'проверка чека',confirmed:'готово для 1С',applied:'применено в 1С'};
let TASK_STATE=null;
function updateTaskBadge(task){
  const badge=$('task-badge');
  if(!TASK){return;}
  TASK_STATE=task||null;
  window.dispatchEvent(new Event('ocr-task-state'));
  if(!badge)return;
  badge.hidden=false;
  badge.className='task-badge'+(task?.state==='confirmed'||task?.state==='applied'?' done':task?.stale_reason?' wait':'');
  badge.textContent='Задание 1С: '+(TASK_LABELS[task?.state]||'недоступно')+(task?.stale_reason?' · нужно подтвердить заново':'');
  if(task?.job_id){$('choose-top').hidden=true;$('paste-top').hidden=true;}
}
window.OCRTask=TASK?{
  id:TASK,
  get state(){return TASK_STATE;},
  async refresh(){
    try{
      const response=await fetch(`/tasks/${TASK}/ui/state`);
      if(!response.ok)return null;
      const task=await response.json();updateTaskBadge(task);return task;
    }catch{return null;}
  },
  async confirm(revision){
    const response=await fetch(`/tasks/${TASK}/confirm`,{
      method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({revision})});
    const data=await response.json().catch(()=>({}));
    if(!response.ok){
      const error=Error(data.error||'Не удалось подтвердить результат для 1С');
      error.reasons=data.reasons||[];throw error;
    }
    if(response.status!==200||data.state!=='confirmed'||!data.confirmed_by_operator){
      throw Error('Подтверждение ещё не сохранено сервером. Повторите попытку.');
    }
    updateTaskBadge(data);return data;
  }
}:null;
async function restoreTask(){
  const token=state.token;
  try{
    const response=await fetch(`/tasks/${TASK}/ui/state`);
    if(!response.ok){updateTaskBadge(null);showError('Задание 1С не найдено. Откройте его заново из 1С.');return;}
    const task=await response.json();if(token!==state.token)return;
    updateTaskBadge(task);
    if(task.job_id)await loadJob(task.job_id,token);
  }catch{toast('Нет связи с сервером задания 1С');}
}
async function loadJob(id,token){
  try{
    const response=await fetch(`/api/jobs/${id}`);if(!response.ok)return;const job=await response.json();if(token!==state.token)return;
    setProcessingId(id);window.ReceiptUploadGate?.restored(job);$('drop-zone').hidden=true;$('empty-result').hidden=true;
    job.artifacts.filter(a=>a.key!=='rectified').forEach(artifact=>{addArtifact(artifact);updateProgressPreview(artifact);});
    for(const event of job.events||[]){
      if(event.type==='stage')state.lastEventId=Math.max(state.lastEventId,event.id||0);
      // Older jobs timed header waiting and final assembly together with search.
      // Only the matching duration is known separately for those records.
      if(event.type==='stage' && event.stage==='matching' && event.status==='done'
          && job.result?.header_wait_ms==null && Number.isFinite(job.result?.matching_ms)
          && event.elapsed_ms>job.result.matching_ms){
        showProgressEvent({...event,elapsed_ms:job.result.matching_ms});
        showProgressEvent({...event,stage:'assemble',stage_id:'legacy-finish',
          label:'Ожидание шапки и завершение чека',elapsed_ms:event.elapsed_ms-job.result.matching_ms});
        continue;
      }
      showProgressEvent(event);
    }
    setProgress(job.progress);
    if(job.status==='done'){
      finish(job.result);

    }else if(job.status==='failed'||job.status==='cancelled')showError(job.error||'Обработка отменена');else{$('cancel-receipt').hidden=false;window.OcrActivity?.start();$('process-card').classList.add('busy');setPill('Обработка','processing');listen(id,token);}
  }catch{}
}
async function restore(){
  if(TASK)return restoreTask();
}
document.querySelector('.app-header').addEventListener('click',event=>{
  if(event.target.closest('.debug-toggle, #job-reference, [data-real40]'))return;
  if(event.button!==0||event.ctrlKey||event.metaKey||event.shiftKey||event.altKey)return;
  event.preventDefault();location.assign('/');
});
$('debug-toggle').checked=false;
$('cancel-receipt').addEventListener('click',cancelReceipt);
$('debug-toggle').addEventListener('change',event=>document.body.classList.toggle('debug-mode',event.target.checked));
['choose-main','choose-top','retry-button'].forEach(id=>$(id).addEventListener('click',event=>{event.stopPropagation();$('file-input').click();}));
$('drop-zone').addEventListener('click',event=>{if(!event.target.closest('button'))$('file-input').click();});
$('drop-zone').addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();$('file-input').click();}});
$('file-input').addEventListener('change',event=>{upload(event.target.files[0]);event.target.value='';});
document.addEventListener('paste',event=>{const item=[...(event.clipboardData?.items||[])].find(item=>item.type.startsWith('image/'));if(item){event.preventDefault();upload(item.getAsFile());}});
let dragDepth=0;
document.addEventListener('dragenter',event=>{if(event.dataTransfer?.types.includes('Files')){event.preventDefault();dragDepth++;$('drop-overlay').hidden=false;}});
document.addEventListener('dragover',event=>{if(event.dataTransfer?.types.includes('Files')){event.preventDefault();event.dataTransfer.dropEffect='copy';}});
document.addEventListener('dragleave',()=>{dragDepth=Math.max(0,dragDepth-1);if(!dragDepth)$('drop-overlay').hidden=true;});
document.addEventListener('drop',event=>{event.preventDefault();dragDepth=0;$('drop-overlay').hidden=true;if(event.dataTransfer?.files.length)upload(event.dataTransfer.files[0]);});
$('receipt-math-alert-close').addEventListener('click',()=>$('receipt-math-alert').hidden=true);
$('receipt-math-alert-details').addEventListener('click',()=>{
  $('receipt-math-alert').hidden=true;
  const details=$('receipt-errors');
  if(!details.hidden){details.scrollIntoView({behavior:'smooth',block:'center'});details.focus({preventScroll:true});}
});
$('review-toggle').addEventListener('click',()=>{state.reviewOnly=!state.reviewOnly;$('review-toggle').setAttribute('aria-pressed',state.reviewOnly);renderRows();});
$('close-dialog').addEventListener('click',()=>$('image-dialog').close());
$('image-dialog').addEventListener('click',event=>{if(event.target===$('image-dialog'))$('image-dialog').close();});
$('print-button').addEventListener('click',()=>window.print());
document.querySelector('.receipt-total').addEventListener('mouseenter',focusReceiptTotal);
$('row-editor').addEventListener('submit',event=>{event.preventDefault();saveEditedRow();});
$('edit-row').addEventListener('change',()=>editRow(Number($('edit-row').value),false));
$('edit-name').addEventListener('input',()=>{if(state.selectedCatalog&&$('edit-name').value!==state.selectedCatalog.name){state.selectedCatalog=null;$('article-field').hidden=true;}});
$('catalog-search').addEventListener('input',()=>{
  clearTimeout(state.searchTimer);const query=$('catalog-search').value;const token=++state.searchToken;
  state.searchTimer=setTimeout(async()=>{if(query.trim().length<2)return;try{const response=await fetch('/api/catalog?q='+encodeURIComponent(query));const data=await response.json();if(token===state.searchToken)showCandidates(data.items||[]);}catch{toast('Не удалось открыть справочник');}},250);
});
$('accept-match').addEventListener('click',()=>{const row=state.rows.get(state.editingRow);const best=row?.match?.best;if(!best)return;selectCandidate({key:best.normalized,name:best.name,articles:[...new Set(best.sources.map(source=>source.article).filter(Boolean))]});if(state.selectedCatalog.articles.length<=1)saveEditedRow();});
$('save-total').addEventListener('click',()=>sendEdit({expected_total:$('edit-expected-total').value}));
$('finalize-receipt').addEventListener('click',()=>sendEdit({finalize:true}));
fetch('/api/health').then(response=>{if(!response.ok)throw Error();return response.json();}).then(config=>{state.maxUpload=config.max_upload_bytes;$('upload-limit').textContent=Math.floor(state.maxUpload/1024/1024);$('connection-text').textContent='Сервер доступен';restore();}).catch(()=>{$('connection-dot').style.background='#dba55a';$('connection-text').textContent='Нет связи с сервером';});

// STOCK_AS_OF_FOOTER_V1: дата среза остатков 1С в нижней строке главной страницы.
// Показываем только дату/время и число товаров; TTL и служебные id не выводим.
function stockDateText(iso){
  const match=/^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/.exec(iso||'');
  return match?`${match[3]}.${match[2]}.${match[1]} ${match[4]}:${match[5]}`:'';
}
function renderStock(snapshots){
  const label=$('stock-as-of');
  if(!label)return;
  const rows=(snapshots||[]).filter(row=>row&&stockDateText(row.stock_as_of));
  label.hidden=false;
  if(!rows.length){label.textContent='Остатки 1С не загружены';label.title='';return;}
  const newest=rows[0];
  const extra=rows.length>1?` · баз: ${rows.length}`:'';
  label.textContent=`Остатки 1С на ${stockDateText(newest.stock_as_of)} · ${newest.record_count} тов.${extra}`;
  label.title=rows.map(row=>`${row.database_id}: ${stockDateText(row.stock_as_of)}, ${row.record_count} тов.`).join('\n');
}
function loadStock(){
  const label=$('stock-as-of');
  return fetch('/api/1c/stock-sync/summary')
    .then(response=>{if(!response.ok)throw Error();return response.json();})
    .then(data=>renderStock(data.snapshots))
    .catch(()=>{if(label){label.hidden=false;label.textContent='Остатки 1С: статус не получен';label.title='';}});
}
loadStock();
document.addEventListener('visibilitychange',()=>{if(!document.hidden)loadStock();});



// VISUAL_SYNC_V2_BEGIN — shared SSE state for the image and the electronic receipt.
// No timers simulate OCR progress. Row cards are an animation of ALREADY received OCR text.
const VisualSync = {
  totalSource:null, laserTarget:null, laserBoxes:[],
  scanTarget:null, scanPassUsed:false, active:false, generation:0, frame:null,
  pending:new Map(), inFlight:new Map(), revealed:new Set(),
  finishing:false, pendingResult:null, cellProtocol:false,
  get presenting(){return this.active&&(this.pending.size>0||this.inFlight.size>0);},
  key(row,field){return `${Number(row)}:${field}`;},
  destination(cell){return cell.field==='total'?$('receipt-total'):receiptCell(cell.row,cell.field);},
  source(cell){return cell.field==='total'?state.assets.get(this.totalSource?.target)?.overlay.querySelector('.total-transfer-source'):state.assets.get('rectified')?.overlay.querySelector(`.cell-box[data-row="${cell.row}"][data-field="${cell.field}"]`);},
  drawReading(asset){
    if(this.totalSource?.target===asset.key)polygon(asset.overlay,this.totalSource.box,'total-transfer-source');
    if(this.laserTarget!==asset.key)return;
    for(const [index,box] of this.laserBoxes.entries()){
      polygon(asset.overlay,box,'ocr-laser-region');
      const clip=document.createElementNS(SVG_NS,'clipPath'),clipId=`ocr-laser-${asset.key}-${state.token}-${index}`;
      clip.id=clipId;polygon(clip,box,'');asset.overlay.append(clip);
      const group=document.createElementNS(SVG_NS,'g');group.setAttribute('clip-path',`url(#${clipId})`);asset.overlay.append(group);
      const xs=box.map(p=>p[0]),ys=box.map(p=>p[1]);
      const beam=document.createElementNS(SVG_NS,'line');
      beam.setAttribute('x1',Math.min(...xs));beam.setAttribute('x2',Math.max(...xs));
      beam.setAttribute('y1',Math.min(...ys));beam.setAttribute('y2',Math.min(...ys));beam.setAttribute('class','ocr-laser-beam');
      group.append(beam);
      if(!matchMedia('(prefers-reduced-motion: reduce)').matches)beam.animate([
        {transform:'translateY(0px)'},{transform:`translateY(${Math.max(...ys)-Math.min(...ys)}px)`}
      ],{duration:700,iterations:Infinity,direction:'alternate',easing:'linear'});
    }
  },
  setReading(target,boxes=[]){
    const previous=this.laserTarget;this.laserTarget=boxes.length?target:null;this.laserBoxes=boxes;
    for(const key of new Set([previous,target])){const asset=state.assets.get(key);if(asset)drawAsset(asset);}
  },
  totalReady(data){
    if(!this.active||!data?.box||!data.value)return;
    this.totalSource=data;const asset=state.assets.get(data.target);if(asset)drawAsset(asset);
    this.acceptCell({row:0,field:'total',value:data.value});
  },
  reset(){
    this.generation++;this.active=false;this.finishing=false;this.pendingResult=null;
    cancelAnimationFrame(this.frame);this.frame=null;
    this.inFlight.forEach(flight=>flight.cancel?.());this.inFlight.clear();
    this.pending.clear();this.revealed.clear();this.cellProtocol=false;this.stopScan();
    this.totalSource=null;this.setReading(this.laserTarget,[]);
    document.querySelectorAll('.receipt-transfer').forEach(el=>el.remove());
  },
  begin(){this.reset();this.active=true;},
  finished(){this.stopScan();this.setReading(this.laserTarget,[]);},
  startScan(target){
    this.stopScan();this.scanTarget=target;this.scanPassUsed=false;
    state.visualScanTarget=target;state.visualScanPassed=false;
    const asset=state.assets.get(target);
    if(asset){asset.card.classList.add('scan-running');drawAsset(asset);}
  },
  stopScan(){
    const target=this.scanTarget;
    this.scanTarget=null;state.visualScanTarget=null;state.visualScanPassed=false;
    if(target){const asset=state.assets.get(target);if(asset){asset.card.classList.remove('scan-running');drawAsset(asset);}}
  },
  maskRow(element,row){
    if(!this.active)return;
    for(const cell of element.querySelectorAll('[data-field]')){
      if(this.revealed.has(this.key(row,cell.dataset.field)))continue;
      const content=node('div','receipt-cell-content');content.append(...cell.childNodes);cell.append(content);
      cell.classList.add('receipt-cell-awaiting');cell.setAttribute('aria-busy','true');
    }
  },
  reveal(key){
    this.revealed.add(key);
    const [row,field]=key.split(':'),cell=this.destination({row,field});
    if(field==='total'&&this.totalSource)cell.textContent=formatMoney(this.totalSource.value);
    cell?.classList.remove('receipt-cell-awaiting');cell?.removeAttribute('aria-busy');
  },
  acceptCell(cell){
    if(!this.active||!Number.isInteger(Number(cell.row))||
       !['number','name','quantity','price','total'].includes(cell.field)||!String(cell.value??'').trim())return;
    cell={...cell,row:Number(cell.row),value:String(cell.value)};
    const key=this.key(cell.row,cell.field);
    if(this.revealed.has(key)||this.inFlight.has(key))return;
    if(document.hidden||matchMedia('(prefers-reduced-motion: reduce)').matches){this.reveal(key);return;}
    this.pending.set(key,cell);this.schedule();
  },
  acceptRows(rows){
    for(const row of rows||[]){
      if(!['product','tax','service'].includes(row.kind))continue;
      for(const field of ['number','name','quantity','price']){
        const value=field==='number'?(row.cells.number?.text||row.item_number_recovered):row.cells[field]?.text;
        this.acceptCell({row:row.row_id,field,value,kind:row.kind});
      }
    }
  },
  acceptDraft(event){
    if(!this.active&&!state.result)this.begin();
    if(Array.isArray(event.ready_cells)){
      this.cellProtocol=true;event.ready_cells.forEach(cell=>this.acceptCell(cell));
    }else this.acceptRows(event.rows); // Compatibility with previously saved SSE jobs.
  },
  rowReady(row){
    if(!row||this.cellProtocol)return;
    this.acceptRows([row]);
  },
  schedule(){
    if(!this.active||this.frame!==null)return;
    this.frame=requestAnimationFrame(()=>{this.frame=null;this.flush();});
  },
  align(panel,element){
    const rect=element.getBoundingClientRect(),view=panel.getBoundingClientRect();
    if(rect.top<view.top+12||rect.bottom>view.bottom-12)panel.scrollTop+=rect.top-view.top-16;
  },
  launch(key,cell){
    const generation=this.generation,flight={cancel:null};this.pending.delete(key);this.inFlight.set(key,flight);
    flight.promise=animateCellTransfer(cell,cancel=>flight.cancel=cancel).finally(()=>{
      if(generation!==this.generation)return;
      this.inFlight.delete(key);this.reveal(key);this.checkFinished();this.schedule();
    });
  },
  flush(){
    if(!this.active)return;
    if(document.hidden||matchMedia('(prefers-reduced-motion: reduce)').matches){
      this.pending.forEach((_,key)=>this.reveal(key));this.pending.clear();
      this.inFlight.forEach(flight=>flight.cancel?.());this.checkFinished();return;
    }
    const candidates=[...this.pending].filter(([,cell])=>this.source(cell)?.getClientRects().length&&this.destination(cell)?.getClientRects().length);
    if(!this.inFlight.size&&candidates.length){
      const cell=candidates[0][1];
      this.align($('input-scroll'),this.source(cell));
      this.align($('output-scroll'),this.destination(cell));
    }
    for(const [key,cell] of candidates){
      if(visibleCellPoint(this.source(cell),$('input-scroll'))&&visibleCellPoint(this.destination(cell),$('output-scroll')))this.launch(key,cell);
    }
    // Missing geometry never invents a destination; final data is still available.
    if(this.finishing&&!this.inFlight.size&&this.pending.size){
      this.pending.forEach((_,key)=>this.reveal(key));this.pending.clear();
    }
    this.checkFinished();
  },
  deferFinish(result){
    if(!this.active)return false;
    this.finishing=true;this.pendingResult=result;
    if(result.printed_total_visual&&!this.totalSource)this.totalReady(result.printed_total_visual);
    state.rows=new Map(result.rows.map(row=>[row.row_id,row]));
    this.acceptRows(result.rows);renderRows();this.schedule();return true;
  },
  checkFinished(){
    if(!this.finishing||this.pending.size||this.inFlight.size)return;
    const result=this.pendingResult;this.pendingResult=null;this.finishing=false;this.active=false;
    cancelAnimationFrame(this.frame);this.frame=null;finish(result);
  },
  handle(event){
    if(event.schema!=='visual-sync-2.0')return;
    switch(event.action){
      case 'scan_start':this.startScan(event.target);break;
      case 'scan_stop':this.stopScan();break;
      case 'scan_region':this.setReading(event.target,event.boxes||[]);break;
      case 'scan_region_end':if(this.laserTarget===event.target)this.setReading(event.target,[]);break;
      case 'total_ready':this.totalReady(event);break;
      case 'row_ready':this.rowReady(event.row);break;
      default:if(event.message&&!this.finishing)$('process-subtitle').textContent=event.message;
    }
  }
};
document.addEventListener('visibilitychange',()=>{if(document.hidden&&VisualSync.active)VisualSync.flush();});
// VISUAL_SYNC_V2_END




// RECEIPT_START_SCREEN_V1_BEGIN
// Uses the app's existing upload(file) and paste event. No duplicate upload pipeline.
(function initReceiptStartScreen(){
  const zone = document.getElementById('drop-zone');
  const pasteButton = document.getElementById('paste-main');
  const pasteTop = document.getElementById('paste-top');
  if(pasteTop)pasteTop.addEventListener('click',event=>{
    event.preventDefault();event.stopPropagation();pasteButton?.click();
  });
  const overlay = document.getElementById('receipt-waiting-overlay');
  const resultScroll = document.getElementById('output-scroll');
  if(!zone || !pasteButton || !overlay || !resultScroll)return;

  // Restored jobs can start with the upload zone hidden; a MutationObserver catches
  // both an upload and a restored job without touching App's reset/restore logic.
  function syncWaitingState(){
    const waiting = !window.ReceiptUploadGate?.ready;
    document.body.classList.toggle('awaiting-receipt', waiting);
    overlay.setAttribute('aria-hidden', String(!waiting));
    resultScroll.inert = waiting;
  }
  new MutationObserver(syncWaitingState).observe(zone, {
    attributes: true, attributeFilter: ['hidden']
  });
  window.addEventListener('receipt-gate-change',syncWaitingState);
  syncWaitingState();

  pasteButton.addEventListener('click', async function(event){
    event.preventDefault();
    event.stopPropagation(); // The whole drop zone is also clickable.
    if(pasteButton.disabled)return;
    if(!navigator.clipboard || typeof navigator.clipboard.read !== 'function'){
      toast('Браузер не разрешает чтение буфера кнопкой. Нажмите Ctrl+V.');
      return;
    }
    pasteButton.disabled = true;
    try {
      const items = await navigator.clipboard.read();
      const allowed = ['image/png','image/jpeg','image/webp'];
      let imageFile = null;
      for(const item of items){
        const type = allowed.find(t=>item.types.includes(t));
        if(!type)continue;
        const blob = await item.getType(type);
        if(!blob.size)continue;
        const ext = {'image/png':'png','image/jpeg':'jpg','image/webp':'webp'}[type];
        imageFile = new File([blob], `clipboard-${Date.now()}.${ext}`, {type});
        break;
      }
      if(!imageFile){
        toast('В буфере нет изображения. Скопируйте фото чека и попробуйте снова.');
        return;
      }
      await upload(imageFile);
    } catch(error){
      // Browser permission can be denied even on localhost. Ctrl+V already works.
      toast('Не получилось прочитать буфер. Вставьте фото клавишами Ctrl+V.');
    } finally {
      pasteButton.disabled = false;
    }
  });
})();
// RECEIPT_START_SCREEN_V1_END


// RECEIPT_UPLOAD_GATE_V11_BEGIN — только события существующего upload(), SSE и DOM.
window.ReceiptUploadGate = (() => {
  let ready=false;
  let stateName='idle';
  let currentToken=null;
  let acceptedToken=null;
  let shownToken=null;
  let badgeTimer=null;

  const copy={
    idle:['Загрузите чек Торгсофта','Электронный чек появится после обнаружения товарной таблицы.'],
    uploading:['Загружаем фото чека','Проверяем, что фотография успешно передана на сервер.'],
    searching:['Фото получено','Ищем товарную таблицу. Электронный чек станет доступен после обнаружения её строк.'],
    ready:['Фото принято','Показываем фактический ход обработки и формируем электронный чек.'],
    failed:['Таблица пока не найдена','Не удалось продолжить обработку. Проверьте фото или загрузите другой чек.'],
  };
  const notify=() => window.dispatchEvent(new Event('receipt-gate-change'));
  function updateCopy(){
    const pair=copy[stateName]||copy.idle;
    const title=document.getElementById('receipt-gate-title');
    const message=document.getElementById('receipt-gate-description');
    if(title)title.textContent=pair[0];
    if(message)message.textContent=pair[1];
  }
  function transition(next){stateName=next;updateCopy();notify();}
  function clearBadge(){
    if(badgeTimer!==null){clearTimeout(badgeTimer);badgeTimer=null;}
    document.querySelectorAll('.receipt-upload-check').forEach(el=>el.remove());
  }
  function showBadge(){
    if(acceptedToken===null||acceptedToken!==currentToken||shownToken===currentToken)return;
    const original=state.assets?.get('original');
    if(!original?.stage)return;
    shownToken=currentToken;
    const badge=document.createElement('div');
    badge.className='receipt-upload-check';
    badge.setAttribute('role','status');badge.setAttribute('aria-label','Фото чека загружено');
    const circle=document.createElement('span');circle.className='receipt-upload-check-icon';
    circle.append(icon('check'));
    badge.append(circle,document.createTextNode('Фото загружено'));
    original.stage.append(badge);
    badgeTimer=setTimeout(()=>{
      badge.classList.add('receipt-upload-leave');
      badgeTimer=setTimeout(()=>{badge.remove();badgeTimer=null;},310);
    },1900);
  }
  function reset(){
    clearBadge();ready=false;stateName='idle';currentToken=null;
    acceptedToken=null;shownToken=null;transition('idle');
  }
  function begin(token){
    clearBadge();ready=false;currentToken=token;acceptedToken=null;
    shownToken=null;transition('uploading');
  }
  function accepted(token){
    if(token!==state.token||token!==currentToken)return;
    acceptedToken=token;
    // OCR_WEB_PROGRESS: a successful HTTP 202 is sufficient to open the
    // progress panel. Receipt rows still appear only from real SSE events.
    ready=true;transition('ready');
    showBadge();
  }
  function asset(key){if(key==='original')showBadge();}
  function hasTableCells(cells){
    if(!Array.isArray(cells)||!cells.length)return false;
    const rows=new Map();
    for(const cell of cells){
      if(!cell||!Number.isInteger(Number(cell.row))||!Array.isArray(cell.box)||cell.box.length!==4)continue;
      if(!['number','name','quantity','price'].includes(cell.role))continue;
      const valid=cell.box.every(p=>Array.isArray(p)&&p.length===2&&p.every(Number.isFinite));
      if(!valid)continue;
      if(!rows.has(cell.row))rows.set(cell.row,new Set());
      rows.get(cell.row).add(cell.role);
    }
    return [...rows.values()].some(roles=>['number','name','quantity','price'].every(role=>roles.has(role)));
  }
  function tableReady(){
    if(ready)return;
    ready=true;transition('ready');
  }
  function onPipeline(event){
    if(!event||ready)return;
    // A contour or a phase alone does NOT unlock the result.
    if(event.type==='cells'&&hasTableCells(event.cells))tableReady();
    else if(event.type==='draft_rows'&&Array.isArray(event.rows)&&event.rows.some(
        row=>row?.kind==='product'&&String(row.cells.name.text??row.name??'').trim()))tableReady();
  }
  function finished(result){
    // Restore of an already completed job has no SSE history in the current browser.
    if(result&&Array.isArray(result.rows)&&result.rows.length)tableReady();
  }
  function restored(job){
    clearBadge();currentToken=state.token;acceptedToken=null;shownToken=null;
    ready=Boolean(job&&!['failed','cancelled'].includes(job.status));
    if(job?.status==='done')finished(job.result);
    else if(job?.status==='failed'||job?.status==='cancelled')transition('failed');
    else transition('ready');
  }
  function failed(message){
    if(ready)return;
    transition('failed');
    const desc=document.getElementById('receipt-gate-description');
    if(desc&&message)desc.textContent=String(message).slice(0,250)+' Загрузите новое фото.';
  }
  updateCopy();
  return {get ready(){return ready;},reset,begin,accepted,asset,hasTableCells,
          tableReady,onPipeline,finished,restored,failed};
})();
window.dispatchEvent(new Event('receipt-gate-change'));
// RECEIPT_UPLOAD_GATE_V11_END

// RECEIPT_IDLE_INVITATION_V1_BEGIN — UI-only, no timers tied to OCR or upload.
(function receiptIdleInvitation(){
  const zone=document.getElementById('drop-zone');
  const landing=document.querySelector('.receipt-idle-landing');
  const label=document.querySelector('.receipt-waiting-card strong');
  if(!zone || !landing || !label)return;
  const xmlns='http://www.w3.org/2000/svg';
  const svg=document.createElementNS(xmlns,'svg');
  svg.classList.add('receipt-idle-guide');
  svg.setAttribute('aria-hidden','true');
  svg.setAttribute('focusable','false');
  const halo=document.createElementNS(xmlns,'path');halo.classList.add('receipt-idle-guide-halo');
  const arc=document.createElementNS(xmlns,'path');arc.classList.add('receipt-idle-guide-path');
  const head=document.createElementNS(xmlns,'path');head.classList.add('receipt-idle-guide-tip');
  svg.append(halo,arc,head);document.body.appendChild(svg);
  let frame=0;
  let active=false;
  const motion=window.matchMedia('(prefers-reduced-motion: reduce)');
  function geometry(){
    frame=0;
    if(!active || window.innerWidth<=760 || !label.isConnected || !zone.isConnected){
      svg.classList.remove('receipt-idle-guide-on');return;
    }
    const src=label.getBoundingClientRect();
    const dest=zone.getBoundingClientRect();
    // Начало непосредственно у левого края надписи справа;
    // наконечник направлен к правой стороне зоны загрузки слева.
    const sx=src.left-13,sy=src.top+src.height*.52;
    const ex=dest.right-Math.min(65,dest.width*.12);
    const ey=dest.top+Math.min(120,dest.height*.23);
    if(sx-ex<90){svg.classList.remove('receipt-idle-guide-on');return;}
    const d=`M ${sx.toFixed(1)} ${sy.toFixed(1)} C ${(sx-85).toFixed(1)} ${sy.toFixed(1)}, ${(ex+80).toFixed(1)} ${(ey-12).toFixed(1)}, ${ex.toFixed(1)} ${ey.toFixed(1)}`;
    halo.setAttribute('d',d);arc.setAttribute('d',d);
    head.setAttribute('d',`M ${(ex+13).toFixed(1)} ${(ey-8).toFixed(1)} L ${ex.toFixed(1)} ${ey.toFixed(1)} L ${(ex+14).toFixed(1)} ${(ey+7).toFixed(1)}`);
    svg.classList.add('receipt-idle-guide-on');
  }
  function schedule(){if(!frame)frame=requestAnimationFrame(geometry);}
  function refresh(){
    // Показываем анимацию только пока у пользователя нет фото.
    // Скрываем при начале upload(), когда drop-zone становится hidden.
    const next=!zone.hidden && !document.querySelector('#image-list .image-card');
    active=next;
    document.body.classList.toggle('receipt-idle-active',next);
    if(next)schedule();else svg.classList.remove('receipt-idle-guide-on');
  }
  new MutationObserver(refresh).observe(zone,{attributes:true,attributeFilter:['hidden']});
  // Копия правой панели может меняться в Upload Gate v1.1.
  window.addEventListener('receipt-gate-change',refresh);
  window.addEventListener('resize',schedule,{passive:true});
  window.addEventListener('scroll',schedule,{passive:true,capture:true});
  const resizer=typeof ResizeObserver==='function'?new ResizeObserver(schedule):null;
  if(resizer){resizer.observe(label);resizer.observe(zone);}
  motion.addEventListener?.('change',schedule);
  refresh();
})();
// RECEIPT_IDLE_INVITATION_V1_END

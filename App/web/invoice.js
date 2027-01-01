'use strict';
/* Invoice panel (Etap 5). Candidates are shown, but only the operator confirms a link.
   Reads the shared page state and helpers from app.js; touches no OCR behavior. */
(function invoicePanel(){
const $ = id => document.getElementById(id);
const TASK=window.OCRTask||null;
const INV = {jobId:null, revision:null, model:null, picks:new Map(), busy:false, dirty:false, pdfUrl:null, analogs:new Map(), openRows:new Set()};

function preparation(message,active=true,error=false){
  INV.preparing=active;
  const status=$('invoice-preparation');
  status.hidden=false;status.classList.toggle('is-running',active);status.classList.toggle('is-error',error);
  status.setAttribute('aria-busy',String(active));
  $('invoice-preparation-text').textContent=message;
  const pill=$('invoice-state');
  if(active){pill.className='pill processing';pill.textContent='Подготовка…';}
}

function clearPdf(){
  const frame=$('invoice-print-preview');
  frame.hidden=true;frame.removeAttribute('src');
  if(INV.pdfUrl)URL.revokeObjectURL(INV.pdfUrl);
  INV.pdfUrl=null;
}
function markDirty(){
  $('ocr-confirm-success').hidden=true;
  INV.dirty=true;clearPdf();
  $('invoice-pdf').hidden=true;
  $('invoice-train').disabled=true;
  $('invoice-pdf-hint').textContent='Сохраняем изменения для текущей квитанции…';
}

function money(value){
  if(value===null||value===undefined||value==='')return '—';
  const number=Number(String(value).replace(/\s+/g,'').replace(/,/g,'.'));
  if(!Number.isFinite(number))return String(value);
  return number.toLocaleString('ru-RU',{minimumFractionDigits:2,maximumFractionDigits:2})+' ₸';
}
function wholeMoney(value){
  if(value==null||value==='')return '—';
  const number=Number(String(value).replace(/\s+/g,'').replace(',','.'));
  return Number.isFinite(number)?number.toLocaleString('ru-RU',{maximumFractionDigits:0})+' ₸':'—';
}
function qty(value){
  const number=Number(String(value??'').replace(/,/g,'.'));
  return Number.isFinite(number)?number.toLocaleString('ru-RU',{maximumFractionDigits:0}):'—';
}
function result(){
  try{return state.result||null;}catch(error){return null;}
}
function badge(text,kind){
  const span=node('span','inv-badge '+(kind||''),text);return span;
}

async function fetchModel(preview,defer=false){
  try{
    const params=new URLSearchParams();
    if(preview)params.set('preview','1');
    if(defer)params.set('candidates','defer');
    const response=await fetch(`/api/jobs/${INV.jobId}/invoice?${params}`);
    if(response.ok)return await response.json();
    let message='Счёт не построен';
    try{const data=await response.json();if(data&&data.error)message=data.error;}catch(error){}
    throw Error(message);
  }catch(error){throw Error('Счёт недоступен. '+error.message);}
}

const candidateRequests=new WeakMap();
function loadCandidates(model){
  if(!candidateRequests.has(model)){
    const request=fetchModel(false).then(full=>{
      if(full.job_id!==model.job_id||full.revision!==model.revision||
         full.receipt_revision!==model.receipt_revision){
        throw Error('Счёт изменился. Обновите предпросмотр.');
      }
      model.candidates=full.candidates;
      model.candidates_deferred=false;
    }).finally(()=>candidateRequests.delete(model));
    candidateRequests.set(model,request);
  }
  return candidateRequests.get(model);
}

function pickFromRows(model){
  INV.picks=new Map();
  for(const row of model.generation.items){
    if(row.match_status==='manual'||row.match_status==='remembered'){
      INV.picks.set(String(row.row_id),{name:row.name,unit:row.unit||'шт',
        quantity:String(row.quantity||'1'),service:!!row.service,
        catalog_id:row.catalog_id||null,code:row.code||null,accounting_price:row.accounting_price??null});
    }
  }
}

function selectionPayload(){
  const selections={};
  for(const [rowId,pick] of INV.picks)selections[String(rowId)]={
    name:pick.name,unit:pick.unit,quantity:pick.quantity,service:!!pick.service,
    catalog_id:pick.catalog_id||null,code:pick.code||null};
  return {selections,split_empty:$('invoice-split').checked};
}

function pickLabel(row){
  const pick=INV.picks.get(String(row.row_id));
  const selected=pick||(row.match_status!=='unmatched'&&row.name?row:null);
  if(!selected)return null;
  const card=invCandidates(row).find(option=>sameCandidate(option,selected));
  const price=selected.accounting_price??card?.accounting_price??(sameCandidate(selected,row)?row.accounting_price:null);
  const label=node('span','inv-row-known');
  label.append(document.createTextNode(selected.name+' · '));
  const comparison=priceComparison(row.source_price,price);
  const kind=comparison?(comparison.percent<50?'normal':comparison.percent<=100?'warning':'high'):'';
  const priceLabel=node('span','inv-analog-price'+(kind?' inv-price-status '+kind:''),wholeMoney(price));
  priceLabel.title=comparison?comparison.label+' · Разница: '+Math.round(comparison.percent)+'%':'Нет данных для сравнения цен';
  label.append(priceLabel);
  return label;
}

function renderRow(item,index){
  const rowKey=String(item.row_id);
  const li=node('li','inv-row');
  const details=node('details','inv-row-details');
  const head=node('summary','inv-row-head');
  const left=node('div','inv-row-title');
  const number=node('span','inv-row-number','#'+(index+1));
  const name=node('span','inv-row-name',item.source_name||'—');
  head.title='Развернуть или свернуть товарную позицию';
  const amount=node('span','inv-row-amount',wholeMoney(item.source_price));
  left.append(number,name,amount);
  const chosen=node('div','inv-row-chosen');
  const known=pickLabel(item);
  if(item.parts)chosen.append(badge('Дробление · '+item.parts.length+' поз. 1С',''));
  else if(known)chosen.append(known);
  else chosen.append(badge('Товар 1С не определён','missing'));
  head.append(left,chosen);

  const body=node('div','inv-row-body');
  const search=node('input','inv-search');
  search.type='search';search.placeholder='Поиск в справочнике 1С (название или код)';
  search.setAttribute('aria-label','Поиск 1С для строки '+(item.source_name||''));
  const list=node('div','inv-options');
  const hasStock=option=>{
    const stock=Number(String(option.stock_quantity??'').replace(',','.'));
    const required=Number(String(item.source_quantity??'').replace(',','.'));
    return option.stock_quantity!=null&&Number.isFinite(stock)&&Number.isFinite(required)&&required>0&&stock>=required;
  };
  const draw=(options,explicit=false)=>{
    const ranked=options.some(o=>['functional_analog','category_analog'].includes(o.match_method)||o.requires_review);
    const available=options.filter(hasStock);
    const shown=ranked||explicit?available:available.slice(0,10);
    const selected=INV.picks.get(rowKey)||(item.match_status!=='unmatched'?item:null);
    if(selected?.name&&hasStock(selected)&&!shown.some(option=>sameCandidate(option,selected))){
      if(!ranked&&!explicit)shown.unshift({...selected,rowId:item.row_id,sourceQuantity:item.source_quantity,origin:'current'});
    }
    list.replaceChildren();for(const option of shown)list.append(optionButton(option,item));
    list.scrollTop=0;
    if(!shown.length&&!explicit)list.append(node('p','inv-choice-hint','Аналогов с достаточным остатком нет. Требуется: '+qty(item.source_quantity)));
    return shown.length;
  };
  const choiceHint=node('p','inv-choice-hint','Нажмите на строку аналога, чтобы выбрать его. Синий фон отмечает текущий выбор.');
  choiceHint.setAttribute('role','status');
  const semanticButton=node('button','button button-white','По смыслу');
  semanticButton.type='button';
  semanticButton.title='Искать по характеристикам из поля поиска или названия в чеке';
  let timer=null, searchVersion=0;
  const analogButton=node('button','button button-white','Аналоги');
  analogButton.type='button';
  analogButton.title='Сравнить похожие товары по характеристикам';
  const runSearch=(semantic=false,analogs=false)=>{
    const version=++searchVersion;
    clearTimeout(timer);
    const query=search.value.trim()||(semantic?item.source_name||'':'');
    const mode=analogs?'Аналоги':semantic?'По смыслу':'Поиск';
    semanticButton.setAttribute('aria-pressed',String(semantic&&!analogs));
    analogButton.setAttribute('aria-pressed',String(analogs));
    if(semantic){
      list.replaceChildren();
      aiTools.scrollIntoView({block:'nearest'});
    }
    choiceHint.textContent=analogs?'Ищу аналоги…':semantic?'Ищу по смыслу…':'Ищу в справочнике 1С…';
    timer=setTimeout(async()=>{
      if(query.length<2){draw(invCandidates(item));choiceHint.textContent='Введите название товара.';return;}
      try{
        const response=await fetch('/api/catalog-1c?q='+encodeURIComponent(query)+'&required_quantity='+encodeURIComponent(item.source_quantity??'')+(TASK?'&task_id='+encodeURIComponent(TASK.id):'')+(analogs?'&analogs=1':semantic?'&semantic=1':''));
        const data=await response.json().catch(()=>null);
        if(!response.ok||!data)throw Error(data?.error||'Ошибка ответа сервера ('+response.status+')');
        if(version!==searchVersion)return;
        const fresh=(data.items||[]).map(entry=>({rowId:item.row_id,sourceQuantity:item.source_quantity,
          origin:entry.origin||'search',match_method:entry.match_method,reasons:entry.reasons,code:entry.code,name:entry.name,unit:entry.unit,service:entry.service,
          stock_quantity:entry.stock_quantity,accounting_price:entry.accounting_price,catalog_id:entry.id,score:entry.score}));
        if(semantic){
          const error=data.errors?.[0];
          // Older servers can include automatic fallback results in semantic mode.
          const count=draw(analogs?fresh:fresh.filter(o=>!['functional_analog','category_analog'].includes(o.match_method)),true);
          choiceHint.textContent=mode+' · «'+query+'» · '+(count
            ? 'Найдено вариантов: '+count+'. Проверьте характеристики.'
            : error||(analogs?'Нет аналогов с достаточным остатком. Требуется: '+qty(item.source_quantity)
              :'Совпадений с достаточным остатком нет. Нажмите «Аналоги» для расширенного поиска.'));
          if(details.open&&document.activeElement=== (analogs?analogButton:semanticButton)){
            (list.firstElementChild||choiceHint).scrollIntoView({block:'nearest',behavior:'instant'});
          }
          return;
        }else{
          choiceHint.textContent=fresh.length?'Выберите подходящий товар.':'Товары с достаточным остатком не найдены.';
        }
        draw(fresh);
      }catch(error){if(version===searchVersion)choiceHint.textContent=mode+' · Поиск недоступен. '+error.message;}
    },semantic?0:300);
  };
  search.addEventListener('input',()=>runSearch());
  semanticButton.addEventListener('click',()=>runSearch(true));
  analogButton.addEventListener('click',()=>runSearch(true,true));
  if(item.documentary_analog&&!INV.picks.has(rowKey)){
    const note=node('small','inv-choice-hint',item.suggestion_method==='phonetic_fallback'
      ?'Резервный подбор · проверьте назначение и единицу'
      :'Документальный аналог · проверьте соответствие');
    note.title=(item.suggestion_reasons||[]).join(' · ');
    body.append(note);
  }
  if(item.match_status==='suggested'&&!INV.picks.has(rowKey)&&item.suggestion_differences?.length){
    body.append(node('small','inv-choice-hint',item.suggestion_differences.join(' · ')));
  }
  body.append(search);
  // OCR_ANALOG_BRIDGE_V1: suggestions stay local until explicit save.
  if(!INV.analogs.has(rowKey))INV.analogs.set(rowKey,{busy:false,options:null,message:''});
  const aiState=INV.analogs.get(rowKey);
  const aiTools=node('div','inv-ai-tools');
  const aiVote=node('button','button button-white','ИИ');
  aiVote.type='button';aiVote.title='Голосование алгоритмов и предварительный выбор';
  const aiSearch=node('a','button button-white','ИИ поиск');
  aiSearch.title='Открыть поиск аналогов с названием и ценой из чека';
  const params=new URLSearchParams({query:item.source_name||'',source_name:item.source_name||'',source_price:String(item.source_price??''),price:String(item.source_price??''),
    min_stock:String(item.source_quantity??3),job_id:INV.jobId||''});
  aiSearch.href='/analog?'+params.toString();aiSearch.target='_blank';aiSearch.rel='noopener';
  aiSearch.addEventListener('click',event=>{
    event.stopPropagation();
    const token=crypto.randomUUID();
    const channel=new BroadcastChannel('invoice-analog-'+token);
    const jobId=INV.jobId,revision=INV.revision;
    const url=new URL(aiSearch.href);url.searchParams.set('picker',token);
    let applying=false;
    channel.onmessage=async event=>{
      if(event.data?.type!=='choose'||applying)return;
      applying=true;
      try{
        if(INV.jobId!==jobId||INV.revision!==revision)throw Error('Квитанция изменилась. Откройте поиск заново.');
        if(INV.busy)throw Error('Дождитесь завершения текущего сохранения.');
        const query=new URLSearchParams({q:String(event.data.id||''),required_quantity:String(item.source_quantity)});
        if(TASK)query.set('task_id',TASK.id);
        const response=await fetch('/api/catalog-1c?'+query);
        const data=await response.json();
        if(!response.ok)throw Error(data.error||'Товар недоступен');
        const option=(data.items||[]).find(candidate=>[candidate.id,candidate.code,candidate.uuid].filter(Boolean).map(String).includes(String(event.data.id)));
        if(!option||!hasStock(option))throw Error('Товар не найден или остатка недостаточно.');
        const owner=occupiedBy(option,rowKey);
        if(owner)throw Error('Товар уже используется в строке '+owner);
        if(INV.jobId!==jobId||INV.revision!==revision||INV.busy)throw Error('Квитанция изменилась или занята. Повторите выбор.');
        INV.picks.set(rowKey,{name:option.name,unit:option.unit||'шт',quantity:option.service?'1':String(item.source_quantity),
          service:!!option.service,catalog_id:option.id,code:option.code||null,accounting_price:option.accounting_price??null});
        INV.openRows.add(rowKey);INV.selectionFeedback={rowId:rowKey,until:Date.now()+900};
        markDirty();
        if(!await send('selections',{auto:true,closeRow:rowKey}))throw Error('Не удалось сохранить выбор. Повторите попытку.');
        channel.postMessage({type:'accepted'});
        toast('Аналог выбран и сохранён для текущей квитанции: '+option.name);
        setTimeout(()=>channel.close(),1000);
      }catch(error){channel.postMessage({type:'error',message:error.message});}
      finally{applying=false;}
    };
    setTimeout(()=>channel.close(),3600000);
    const child=window.open('about:blank','_blank','popup,width=1280,height=900,resizable=yes,scrollbars=yes');
    if(child){child.opener=null;child.location.href=url.href;event.preventDefault();}else{aiSearch.href=url.href;}
  });
  const aiStatus=node('span','inv-ai-status',aiState.message);
  aiStatus.setAttribute('role','status');aiStatus.setAttribute('aria-live','polite');
  const updateAI=()=>{
    aiVote.disabled=aiSearch.disabled=INV.busy||aiState.busy;
    aiStatus.textContent=aiState.message;
  };
  const runAI=async mode=>{
    const currentJob=INV.jobId,currentRevision=INV.revision;
    if(!currentJob||aiState.busy||INV.busy)return;
    aiState.busy=true;aiState.message='Подбираем аналоги…';updateAI();
    try{
      const response=await fetch(`/api/jobs/${encodeURIComponent(currentJob)}/analogs`,{
        method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({row_id:rowKey,receipt_revision:result()?.revision??0})});
      const data=await response.json();
      if(!response.ok)throw new Error(data.error||'Ошибка поиска');
      if(INV.jobId!==currentJob||INV.revision!==currentRevision)return;
      const currentItem=INV.model?.generation.items.find(row=>String(row.row_id)===rowKey)||item;
      const options=(data.items||[]).map(candidate=>({...candidate,rowId:rowKey,
        sourceQuantity:currentItem.source_quantity,origin:'analog_vote',catalog_id:candidate.id}));
      aiState.options=options;
      const protectedPick=INV.picks.has(rowKey)||['manual','remembered','learned'].includes(currentItem.match_status);
      const winner=options.find(candidate=>String(candidate.catalog_id)===String(data.recommended_id));
      if(mode==='vote'&&winner&&!data.is_tie&&!protectedPick){
        aiState.message=`Лидер голосования: ${winner.name}. Выбор предварительный — сохраните связи отдельно.`;
        optionButton(winner,currentItem).click();
        return;
      }
      aiState.message=data.is_tie?'Ничья голосования — выберите товар вручную.':
        !options.length?'Аналоги с достаточным остатком не найдены.':
        mode==='vote'&&protectedPick?'Текущая связь сохранена. Для замены выберите товар вручную.':
        `Найдено аналогов: ${options.length}. Выберите товар вручную.`;
      if(data.errors?.length)aiState.message+=' Часть алгоритмов недоступна.';
      draw(options.length?options:invCandidates(currentItem));
    }catch(error){
      if(INV.jobId===currentJob&&INV.revision===currentRevision)aiState.message='ИИ поиск: '+error.message;
    }finally{
      aiState.busy=false;
      if(INV.jobId===currentJob&&INV.revision===currentRevision){
        if(li.isConnected)updateAI();else refresh();
      }
    }
  };
  aiVote.addEventListener('click',()=>runAI('vote'));
  updateAI();aiTools.append(semanticButton,analogButton,aiVote,aiSearch,aiStatus);body.append(aiTools,choiceHint,list);
  const picked=INV.picks.get(String(item.row_id));
  if(picked)body.append(selectionBar(item,picked));
  draw(aiState.options?.length?aiState.options:invCandidates(item));
  details.append(head,body);
  details.open=INV.openRows.has(rowKey);
  details.addEventListener('toggle',async()=>{
    if(!details.isConnected)return;
    if(details.open)INV.openRows.add(rowKey);else INV.openRows.delete(rowKey);
    const model=INV.model;
    if(!details.open||!model||search.value||aiState.options?.length)return;
    if(!model.candidates_deferred){
      draw(invCandidates(item));
      return;
    }
    list.textContent='Подбираем варианты 1С…';
    try{
      await loadCandidates(model);
      if(details.isConnected&&model===INV.model&&!search.value&&!aiState.options?.length)
        draw(invCandidates(item));
    }catch(error){
      if(details.isConnected&&!search.value)list.textContent=error.message;
    }
  });
  li.append(details);
  if(item.parts){
    const list=node('div','inv-split-list');
    for(const part of item.parts)list.append(node('div','',part.name+' · '+Number(part.quantity).toLocaleString('ru-RU')+' '+part.unit+' · '+money(part.amount)));
    li.append(list);
  }else if(INV.model.generation.split_notes?.[rowKey]){
    li.append(node('div','inv-split-list','Дробление невозможно. '+INV.model.generation.split_notes[rowKey]));
  }
  return li;
}

function selectionBar(item,picked){
  const bar=node('div','inv-selection');
  bar.append(node('span','inv-selection-note','Выбрано'));
  const qtyInput=node('input','inv-qty');
  qtyInput.disabled=INV.busy;qtyInput.inputMode='decimal';qtyInput.value=picked.quantity;
  qtyInput.setAttribute('aria-label','Количество в 1С для '+picked.name);
  qtyInput.addEventListener('change',()=>{
    const value=String(qtyInput.value).replace(',','.').trim();
    const number=Number(value);
    if(Number.isFinite(number)&&number>0){picked.quantity=value;markDirty();send('selections',{auto:true});}
    else{qtyInput.value=picked.quantity;toast('Количество в 1С должно быть положительным числом');}
  });
  bar.append(node('span','inv-selection-unit',picked.unit),qtyInput);
  const clear=node('button','inv-clear','Сбросить');
  clear.type='button';clear.disabled=INV.busy;
  clear.addEventListener('click',()=>{INV.picks.delete(String(item.row_id));markDirty();send('selections',{auto:true});});
  bar.append(clear);
  return bar;
}

function priceComparison(receiptPrice,catalogPrice){
  const parse=value=>value===null||value===undefined||String(value).trim()===''?NaN:Number(String(value).replace(/\s+/g,'').replace(/,/g,'.'));
  const receipt=parse(receiptPrice),catalog=parse(catalogPrice);
  if(!Number.isFinite(receipt)||receipt<0||!Number.isFinite(catalog)||catalog<=0)return null;
  const percent=Math.abs(receipt-catalog)/catalog*100;
  return {percent,label:percent<50?'Норма':percent<=100?'Внимание. Налог':'БОЛЬШОЙ НАЛОГ ИПН!!!'};
}

function sameCandidate(candidate,selected){
  if(!candidate||!selected)return false;
  const id=value=>value.catalog_id||value.id;
  if(id(candidate)&&id(selected))return String(id(candidate))===String(id(selected));
  if(candidate.code&&selected.code)return String(candidate.code)===String(selected.code);
  return candidate.name===selected.name&&(candidate.unit||'шт')===(selected.unit||'шт');
}

function occupiedBy(option,rowId){
  if(option.service)return null;
  const key=value=>String(value||'').trim().toLowerCase().replace(/ё/g,'е').replace(/\s+/g,' ');
  for(const row of INV.model.generation.items){
    const owner=String(row.split_parent??row.row_id);
    if(owner===String(rowId)||!row.name||row.service)continue;
    if(sameCandidate(row,option)||key(row.name)===key(option.name)||
       (row.code&&key(row.code)===key(option.code))||(row.uuid&&key(row.uuid)===key(option.uuid)))return owner;
  }
  return null;
}

function optionButton(option,item){
  const button=node('button','inv-option');
  button.type='button';button.disabled=INV.busy;
  const pick=INV.picks.get(String(item.row_id));
  const selected=pick|| (item.match_status!=='unmatched'?item:null);
  const active=sameCandidate(option,selected);
  button.classList.toggle('is-selected',active);
  button.setAttribute('aria-pressed',String(active));
  button.title='Нажмите, чтобы выбрать этот аналог для текущей позиции';
  const owner=occupiedBy(option,item.row_id);
  if(owner){
    button.disabled=true;
    button.title='Товар уже используется в строке '+owner;
    button.append(node('span','inv-option-meta',button.title));
  }
  if(active){
    button.append(node('span','inv-option-selected','✓ Выбрано'));
    if(INV.selectionFeedback?.rowId===String(item.row_id)&&Date.now()<INV.selectionFeedback.until){
      button.classList.add('just-selected');
    }
  }
  button.append(node('span','inv-option-name',option.name||'—'),
                node('span','inv-option-meta',[
                  option.origin==='name_fallback'?(['functional_analog','category_analog'].includes(option.match_method)?'Аналоги':'По смыслу')+' · '+(option.reasons||[]).join(', '):
                  option.origin==='analog_vote'?`Голосование: ${option.votes??0} голосов, ${option.vote_pct??0}% · ${(option.voters||[]).join(', ')}`:option.origin==='ai_matching'?'ИИ-сопоставление':option.origin==='proposal'?'в предложениях':option.origin==='remembered'?'подтверждено ранее':'справочник',
                  option.code?'код '+option.code:null,
                  option.unit?option.unit:null,
                  option.stock_quantity!=null?('остаток '+qty(option.stock_quantity)):'остаток unknown'
                ].filter(Boolean).join(' · ')));
  const comparison=priceComparison(item.source_price,option.accounting_price);
  const detail=node('span','inv-option-meta',
    'Цена 1С: '+wholeMoney(option.accounting_price)+' · Цена эл. чека: '+money(item.source_price)+' · '+
    (comparison?'Разница: '+comparison.percent.toLocaleString('ru-RU',{maximumFractionDigits:2})+'%':'Разница: — (нет цены или цена 1С равна нулю)'));
  detail.title='Абсолютная разница: |цена эл. чека − цена 1С| / цена 1С × 100%. Сравнение за единицу без пересчёта единиц и НДС. Цена 1С — учётная цена справочника.';
  if(comparison){
    detail.append(document.createTextNode(' · '),node('span',
      'inv-price-status '+(comparison.percent<50?'normal':comparison.percent<=100?'warning':'high'),comparison.label));
  }
  button.append(detail);
  button.addEventListener('click',()=>{
    const defaultQuantity=option.service?'1':String(safeQuantity(option));
    INV.picks.set(String(option.rowId),{name:option.name,unit:option.unit||(option.service?'усл':'шт'),
      quantity:defaultQuantity,service:!!option.service,catalog_id:option.catalog_id||option.id||null,
      code:option.code||null,accounting_price:option.accounting_price??null});
    INV.openRows.add(String(item.row_id));
    INV.selectionFeedback={rowId:String(item.row_id),until:Date.now()+900};
    markDirty();
    send('selections',{auto:true,closeRow:String(item.row_id)});
  });
  return button;
}

function safeQuantity(item){
  const number=Number(String(item.sourceQuantity??'1').replace(/,/g,'.'));
  return Number.isFinite(number)&&number>0?number:1;
}

function invCandidates(item){
  const data=(INV.model&&INV.model.candidates&&INV.model.candidates[String(item.row_id)])||{};
  const list=[];
  for(const option of data.items||[])list.push({rowId:item.row_id,sourceQuantity:item.source_quantity,origin:'proposal',...option});
  for(const option of data.remembered||[])list.push({rowId:item.row_id,sourceQuantity:item.source_quantity,origin:'remembered',...option});
  return list;
}

function renderDocument(model){
  const host=$('invoice-doc');
  host.replaceChildren();
  const form=model.document.print_form||{};
  const issuer=model.document.issuer||{};
  const heading=node('div','invoice-doc-head');
  heading.append(node('strong','invoice-doc-title',`Счёт ${model.document.number||''}`),
                 node('span','invoice-doc-date',form.date||model.document.date||''));
  const numbers=node('div','invoice-doc-sums');
  const cell=(label,value)=>{const wrap=node('div','invoice-doc-cell');wrap.append(node('span','',label),node('strong','',value));return wrap;};
  numbers.append(cell('Итого',form.total||money(model.document.total)),
                 cell((form.vat_label||'НДС').replace(/:$/,''),form.vat||'—'),
                 cell('Прописью',form.amount_words||''));
  const supplier=node('p','invoice-doc-supplier',(issuer.name||'')+((issuer.tax_id)?' · БИН '+issuer.tax_id:''));
  host.append(heading,numbers,supplier);
}

function renderBlockers(model){
  const reasons=$('invoice-reasons');
  reasons.replaceChildren();
  const notes=[...model.blocked,...(model.rounding_notes||[])];
  for(const reason of notes)reasons.append(node('li','',reason));
  $('invoice-blockers').hidden=!notes.length;
}

function renderPdf(model){
  const link=$('invoice-pdf');
  const hint=$('invoice-pdf-hint');
  if(INV.dirty){
    link.hidden=true;link.removeAttribute('href');
    hint.textContent='Данные изменены: сохраните счёт или постройте предпросмотр.';
  }else if(model.can_render){
    link.hidden=false;
    link.href=INV.pdfUrl||`/api/jobs/${INV.jobId}/invoice.pdf?revision=${encodeURIComponent(model.revision)}&token=${encodeURIComponent(model.token)}`;
    link.download=`invoice-${model.document.number||'preview'}.pdf`;
    hint.textContent='Счёт доступен без подтверждения. Замечания показаны в документе.';
  }else{
    link.hidden=true;link.removeAttribute('href');
    hint.textContent='Скачивание PDF станет доступно после подтверждения всех строк.';
  }
}

function render(){
  const model=INV.model;
  if(!model)return;
  const rows=$('invoice-rows');
  rows.replaceChildren();
  const grouped=new Map();
  let splitCount=0;
  for(const item of model.generation.items){
    if(item.split_parent==null){grouped.set(item.row_id,item);continue;}
    const key=item.split_parent;
    if(!grouped.has(key)){
      grouped.set(key,{row_id:key,source_name:item.source_name,source_price:item.source_price,
        source_quantity:0,parts:[],match_status:'split'});
      splitCount++;
    }
    const group=grouped.get(key);
    group.parts.push(item);
    group.source_quantity+=Number(item.source_quantity);
  }
  Array.from(grouped.values()).forEach((item,index)=>rows.append(renderRow(item,index)));
  if(!INV.busy)$('invoice-split').checked=!!model.split_empty;
  $('invoice-split-info').textContent=model.split_empty
    ? 'Разделено строк: '+splitCount+' · Позиций в счёте: '+model.generation.items.length
    : 'Только при достаточном общем остатке в одной единице измерения';
  renderDocument(model);
  renderBlockers(model);
  renderPdf(model);
  const pill=$('invoice-state');
  pill.className='pill '+(model.ready?'done':'processing');
  pill.textContent=model.ready?'Счёт сформирован':'Сформирован · есть замечания';
  $('invoice-empty').hidden=true;$('invoice-content').hidden=false;
}

function refreshTaskConfirm(){
  const button=$('invoice-confirm'),note=$('invoice-confirm-state');
  if(!button||!note)return;
  if(!TASK){button.hidden=true;note.hidden=true;$('ocr-confirm-success').hidden=true;return;}
  const task=TASK.state||{};
  const revision=INV.model?.revision||null;
  const applied=task.state==='applied';
  const confirmed=(task.state==='confirmed'&&task.confirmed_by_operator)||applied;
  const current=confirmed&&!task.stale_reason&&!!revision&&task.revision===revision;
  button.hidden=false;note.hidden=false;
  button.disabled=INV.busy||(!INV.dirty&&!INV.model?.exchange_ready)||current||applied;
  button.textContent=applied?'Счёт записан в 1С':current?'Подтверждено для 1С':(confirmed||task.stale_reason?'Подтвердить заново':'Подтвердить и передать в 1С');
  note.className='task-badge'+((current||applied)?' done':task.stale_reason?' wait':'');
  note.textContent=applied?`Применено в 1С, версия ${task.result_version}`:
    current?`Снимок для 1С: версия ${task.result_version}`:
    task.stale_reason?'Счёт изменён — для автоимпорта подтвердите заново':
    'Для автоимпорта подтвердите; вручную можно получить готовый счёт из 1С';
  $('ocr-confirm-success').hidden=!(current&&task.confirmed_by_operator&&!INV.dirty&&$('invoice-confirm-error').hidden);
}

async function confirmFor1C(){
  if(!TASK||!INV.model||INV.busy)return;
  const errorPanel=$('invoice-confirm-error');
  errorPanel.hidden=true;
  INV.busy=true;refresh();
  try{
    {
      const response=await fetch(`/api/jobs/${INV.jobId}/invoice/selections`,{
        method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(selectionPayload())});
      const model=await response.json();
      if(!response.ok)throw Error(model.error||'Не удалось сохранить выбор товаров');
      INV.model=model;INV.dirty=false;pickFromRows(model);
      await loadPrintPreview(selectionPayload());
    }
    preparation('Ожидайте, идёт подготовка: подтверждаем итоговый документ для передачи в 1С…');
    await TASK.confirm(INV.model.revision);
    preparation('Подготовка завершена. Документ подтверждён для передачи в 1С.',false);
    refresh();
    const panel=$('ocr-confirm-success');
    panel.hidden=false;
    requestAnimationFrame(()=>{
      panel.scrollIntoView({behavior:'smooth',block:'center'});
      try{panel.focus({preventScroll:true});}catch{panel.focus();}
    });
  }catch(error){
    $('ocr-confirm-success').hidden=true;
    const reasons=error.reasons?.length?' '+error.reasons.join(' '):'';
    if(INV.preparing)preparation('Подготовка не завершена: '+error.message,false,true);
    errorPanel.textContent=(error.message||'Не удалось подтвердить результат')+reasons;
    errorPanel.hidden=false;
  }finally{INV.busy=false;refresh();}
}

function refresh(){
  $('invoice-split').disabled=INV.busy||!INV.model;
  $('invoice-save').disabled=INV.busy;$('invoice-preview').disabled=INV.busy;
  $('invoice-train').disabled=INV.busy||INV.dirty||!INV.model?.ready;
  refreshTaskConfirm();
  if(INV.model)render();
  if(INV.preparing){$('invoice-state').className='pill processing';$('invoice-state').textContent='Подготовка…';}
}

async function refreshModel(){
  if(INV.busy)return;
  const revision=INV.revision;
  const clock=handoff?.id===INV.jobId?handoff:null;
  let status='Готово',stage='Подбор 1С и расчёт счёта';
  INV.busy=true;refresh();
  preparation('Ожидайте, идёт подготовка: подбираем номенклатуру 1С, рассчитываем суммы и проверяем счёт…');
  try{
    const calc=result()?.calculation;
    const preview=!calc||(calc.validation_status??calc.status)==='match';
    const model=await fetchModel(preview,true);
    if(revision!==INV.revision)return;
    if(!model?.generation)throw Error('Не удалось сформировать счёт.');
    const pdf=model.preview_pdf;
    delete model.preview_pdf;
    INV.model=model;INV.dirty=false;pickFromRows(model);refresh();
    clock?.mark(stage,model.calculation_ms);
    stage=null;
    if(!preview){
      status='Нужна проверка, без PDF';
      clearPdf();
      preparation('Счёт подготовлен. Сначала проверьте числовые данные и итог чека; PDF можно открыть вручную.',false);
    }else{
      stage='Подготовка и получение PDF';
      if(!pdf)throw Error('Не удалось построить печатную форму PDF');
      const bytes=Uint8Array.from(atob(pdf),c=>c.charCodeAt(0));
      showPrintPreview(new Blob([bytes],{type:'application/pdf'}));
      clock?.mark(stage);
      stage=null;
      preparation('Подготовка завершена. Документ готов к просмотру. При наличии замечаний проверьте их перед передачей в 1С.',false);
    }
    if(model.document?.issuer_missing){
      status='Черновик без реквизитов';
      preparation('Черновик без реквизитов поставщика. Для подтверждения добавьте data/invoice_issuer.json.'+
        (preview?'':' Также проверьте суммы чека.'),false,true);
    }
  }catch(error){
    if(revision!==INV.revision)return;
    status='Ошибка подготовки счёта';
    if(stage)clock?.mark(stage+' · ошибка');
    preparation('Подготовка не завершена: '+error.message+' Нажмите «Предпросмотр PDF», чтобы повторить.',false,true);
  }finally{
    INV.busy=false;
    if(revision===INV.revision){
      refresh();
      clock?.complete(status);
    }else if(INV.jobId)refreshModel();
  }
}

async function loadPrintPreview(payload,revision=INV.revision,focus=true){
  preparation('Ожидайте, идёт подготовка: создаём печатную форму PDF итогового документа…');
  const jobId=INV.jobId;
  const response=await fetch(`/api/jobs/${jobId}/invoice/preview-pdf`,{
    method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  if(!response.ok)throw Error('Не удалось построить печатную форму PDF');
  const blob=await response.blob();
  if(jobId!==INV.jobId||revision!==INV.revision)return;
  showPrintPreview(blob,focus);
}

function showPrintPreview(blob,focus=true){
  clearPdf();INV.pdfUrl=URL.createObjectURL(blob);
  const frame=$('invoice-print-preview');
  frame.src=INV.pdfUrl;
  frame.hidden=false;
  frame.setAttribute('tabindex','0');
  if(!focus)return;
  frame.scrollIntoView({block:'start',behavior:'instant'});
  frame.focus({preventScroll:true});
}

async function send(action,{auto=false,closeRow=null,toggle=false}={}){
  if(INV.busy)return;
  if(auto){$('invoice-autosave-status').textContent='Сохраняем выбор…';$('invoice-save').hidden=true;}
  const payload=selectionPayload();
  if(toggle&&!INV.dirty)payload.selections=INV.model.selections;
  const revision=INV.revision;
  if(action==='train')payload.confirm=true;
  INV.busy=true;refresh();
  try{
    const response=await fetch(`/api/jobs/${INV.jobId}/invoice/${action}`,{
      method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    const model=await response.json();
    if(revision!==INV.revision)return;
    if(!response.ok)throw Error(model.error||'Сервер не принял выбор');
    if(action==='train'){
      toast(`Обучение сохранено: ${model.training.remembered} связей`);
      if(TASK)await TASK.refresh();
      return;
    }
    INV.model=model;
    INV.dirty=false;clearPdf();
    if(action==='selections')pickFromRows(model);
    if(!auto||model.split_empty){await loadPrintPreview(payload,revision,!toggle&&!auto);preparation('Подготовка завершена. PDF готов к просмотру.',false);}
    if(TASK)await TASK.refresh();
    if(action==='selections'&&closeRow!==null)INV.openRows.delete(String(closeRow));
    refresh();
    if(action==='selections'){$('invoice-autosave-status').textContent='✓ Выбор сохранён для этой квитанции';$('invoice-save').hidden=true;}
    if(!auto&&!toggle)toast(action==='selections'?'Выбор сохранён для этой квитанции. Связи для будущих документов не изменены.':'Предпросмотр построен (изменения не сохранены)');
    return true;
  }catch(error){
    if(action==='selections'){
      $('invoice-autosave-status').textContent='Не удалось сохранить выбор: '+error.message;
      $('invoice-save').hidden=false;
    }
    if(INV.preparing)preparation('Подготовка не завершена: '+error.message,false,true);
    toast('Счёт недоступен: '+error.message);
    return false;
  }
  finally{INV.busy=false;refresh();}
}

function sync(){
  const receipt=result();
  const ok=!!(receipt&&receipt.rows&&receipt.rows.length&&receipt.job_id);
  const panel=$('invoice-panel');
  if(!ok){
    if(panel.hidden&&INV.jobId===null)return;
    panel.hidden=true;INV.analogs.clear();INV.openRows.clear();INV.jobId=null;INV.model=null;INV.picks=new Map();INV.revision=null;
    return;
  }
  panel.hidden=false;
  const revision=receipt.job_id+':'+receipt.revision;
  if(revision===INV.revision)return;
  INV.analogs.clear();INV.openRows.clear();INV.jobId=receipt.job_id;INV.revision=revision;
  clearPdf();INV.dirty=false;
  INV.model=null;INV.picks=new Map();
  preparation('Ожидайте, идёт подготовка счёта на оплату…');
  $('invoice-content').hidden=true;$('invoice-empty').hidden=false;
  if(TASK)TASK.refresh();
  refresh();
  refreshModel();
}

function start(){
  $('invoice-split').addEventListener('change',()=>send('selections',{toggle:true}));
  $('invoice-edit-products').addEventListener('click',()=>{
    const block=$('invoice-rows-block');
    if(block&&!block.open)block.open=true;
    const form=document.querySelector('#invoice-content .invoice-rows');
    form.scrollIntoView({block:'start',behavior:'instant'});
    INV.openRows.clear();
    for(const row of form.querySelectorAll('.inv-row-details'))row.open=false;
    block.querySelector(':scope > summary')?.focus({preventScroll:true});
  });
  const rowsBlock=$('invoice-rows-block');
  // Action buttons live inside the summary: keep them from collapsing the block.
  rowsBlock?.querySelector(':scope > summary')?.addEventListener('click',event=>{
    if(event.target.closest('button,input,select,textarea'))event.preventDefault();
  });
  $('invoice-save').addEventListener('click',()=>send('selections'));
  $('invoice-preview').addEventListener('click',()=>send('preview'));
  $('invoice-train').addEventListener('click',()=>send('train'));
  $('invoice-confirm')?.addEventListener('click',confirmFor1C);
  window.addEventListener('ocr-task-state',refreshTaskConfirm);
  window.addEventListener('receipt-result-updated',sync);
  setInterval(sync,1200);
}
start();
})();

// Layout only: the separator never changes receipt or invoice data.
(function invoiceDivider(){
  const workspace=document.querySelector('.workspace');
  const panel=document.getElementById('invoice-panel');
  const divider=document.getElementById('invoice-divider');
  const desktop=matchMedia('(min-width:981px)');
  let dragging=false;
  function update(){
    workspace.classList.toggle('invoice-split',!panel.hidden&&desktop.matches);
    const rect=workspace.getBoundingClientRect();
    const height=panel.getBoundingClientRect().top-rect.top;
    divider.setAttribute('aria-valuemin','180');
    divider.setAttribute('aria-valuemax',String(Math.max(180,Math.round(rect.height-180))));
    divider.setAttribute('aria-valuenow',String(Math.round(height)));
  }
  function setHeight(value){
    const max=Math.max(180,workspace.getBoundingClientRect().height-180);
    workspace.style.setProperty('--receipt-panel-height',Math.round(Math.max(180,Math.min(max,value)))+'px');
    update();
  }
  divider.addEventListener('pointerdown',event=>{
    if(event.button!==0||!desktop.matches)return;
    event.preventDefault();dragging=true;
    divider.setPointerCapture(event.pointerId);
    document.body.classList.add('invoice-resizing');
  });
  divider.addEventListener('pointermove',event=>{
    if(dragging)setHeight(event.clientY-workspace.getBoundingClientRect().top);
  });
  function end(){dragging=false;document.body.classList.remove('invoice-resizing');}
  divider.addEventListener('pointerup',end);
  divider.addEventListener('pointercancel',end);
  divider.addEventListener('lostpointercapture',end);
  divider.addEventListener('keydown',event=>{
    if(!['ArrowUp','ArrowDown','Home','End'].includes(event.key))return;
    event.preventDefault();
    const height=panel.getBoundingClientRect().top-workspace.getBoundingClientRect().top;
    setHeight(event.key==='Home'?180:event.key==='End'?Infinity:height+(event.key==='ArrowUp'?-20:20));
  });
  new MutationObserver(update).observe(panel,{attributes:true,attributeFilter:['hidden']});
  window.addEventListener('resize',()=>{
    if(workspace.style.getPropertyValue('--receipt-panel-height')){
      setHeight(parseFloat(workspace.style.getPropertyValue('--receipt-panel-height')));
    }else update();
  });
  desktop.addEventListener('change',update);
  update();
})();

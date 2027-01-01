(()=>{
  const dialog=document.createElement('dialog');
  dialog.id='r40';
  dialog.innerHTML=`
    <header><h2>Дообучение OCR · Real40</h2><button id="r-close">Закрыть</button></header>
    <div id="r-info"></div><p id="r-status" role="status"></p>
    <div class="r-tools"><button id="r-start">Дообучить</button><button id="r-apply" hidden>Применить модель</button></div>
    <hr>
    <div class="r-tools"><label>Чек <select id="r-jobs"></select></label>
    <label>Назначение <select id="r-role"><option value="train">Обучение</option><option value="control">Проверка</option></select></label></div>
    <p>Исправьте текст по фото, сохраняя регистр, Ø и цифры. Отметьте только проверенные строки. Для проверки выберите другой чек.</p>
    <div id="r-lines"></div>
    <footer><button id="r-save">Сохранить отмеченные</button> <span id="r-error" role="alert"></span></footer>`;
  document.body.append(dialog);
  const launch=document.createElement('button');
  launch.dataset.real40='';
  launch.textContent='Дообучение OCR';
  document.querySelector('.header-right').prepend(launch);
  const el=id=>dialog.querySelector('#r-'+id);
  const jobs=el('jobs');
  let sample, timer, dirty=false, running=false, busy=false;
  async function api(path='',body){
    const res=await fetch('/api/training/real40'+path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{cache:'no-store'});
    const data=await res.json();
    if(!res.ok)throw Error(data.error||'Ошибка сервера');
    return data;
  }
  function buttons(){
    el('save').disabled=busy||running||!sample;
    el('start').disabled=el('apply').disabled=busy||running||dirty;
    jobs.disabled=busy;
    el('role').disabled=busy||!sample;
    el('lines').querySelectorAll('input').forEach(i=>i.disabled=busy);
  }
  async function execute(fn){
    if(busy)return;
    busy=true;buttons();el('error').textContent='';
    try{await fn()}catch(e){el('error').textContent=e.message}
    finally{busy=false;buttons()}
  }
  function status(data){
    clearTimeout(timer);
    const counts=r=>(data.counts[r]?.photos||0)+' фото, строк '+(data.counts[r]?.lines||0);
    el('info').textContent=(data.enabled&&data.available?'Real40 включена':'Работает резерв')+' · Обучение '+counts('train')+' · Проверка '+counts('control');
    const score=m=>`точно ${m.exact}/${m.lines}, правок ${m.edits}, строк с ошибками в цифрах ${m.digits}, в Ø ${m.diameter}, в буквенно-цифровых кодах ${m.articles??'—'}, ${m.ms} мс/строку`;
    el('status').textContent=(data.message||'')+(data.metrics?'\nДо · '+score(data.metrics.before)+'\nПосле · '+score(data.metrics.after):'');
    el('apply').hidden=data.phase!=='ready';
    running=data.phase==='running';
    if(running&&dialog.open)timer=setTimeout(()=>execute(async()=>status(await api())),1500);
    buttons();
  }
  async function load(){
    dirty=false;sample=null;el('lines').replaceChildren();
    if(!jobs.value)throw Error('Сначала обработайте чек.');
    sample=await api('/'+jobs.value);
    el('role').value=sample.role;
    for(const line of sample.lines){
      const row=document.createElement('div'),img=new Image(),input=document.createElement('input'),check=document.createElement('input');
      img.src='data:image/png;base64,'+line.image;img.alt='Строка '+line.key;
      input.value=line.text;input.dataset.key=line.key;input.setAttribute('aria-label',img.alt);
      check.type='checkbox';check.checked=line.checked;check.setAttribute('aria-label','Подтвердить '+line.key);
      input.oninput=()=>{check.checked=false};
      row.append(check,img,input);el('lines').append(row);
    }
  }
  const confirmLoss=()=>!dirty||confirm('Отменить несохранённые изменения?');
  dialog.addEventListener('input',event=>{if(event.target!==jobs){dirty=true;buttons()}});
  jobs.onchange=()=>{
    if(!confirmLoss()){jobs.value=jobs.dataset.last;return}
    jobs.dataset.last=jobs.value;execute(load);
  };
  document.querySelectorAll('[data-real40]').forEach(btn=>btn.onclick=()=>execute(async()=>{
    dialog.showModal();
    status(await api());
    const ids=await api('/jobs');
    jobs.replaceChildren(...ids.map(id=>new Option(id,id)));
    if(ids.includes(state.job))jobs.value=state.job;
    jobs.dataset.last=jobs.value;
    await load();
  }));
  el('close').onclick=()=>{if(confirmLoss())dialog.close()};
  dialog.oncancel=e=>{if(!confirmLoss())e.preventDefault()};
  dialog.onclose=()=>clearTimeout(timer);
  el('save').onclick=()=>execute(async()=>{
    const labels={};
    for(const input of el('lines').querySelectorAll('[data-key]')){
      if(input.parentElement.firstChild.checked)labels[input.dataset.key]=input.value;
    }
    if(!Object.keys(labels).length&&!confirm('Снять разметку этого чека?'))return;
    status(await api('/save',{job:jobs.value,role:el('role').value,photo:sample.photo,labels}));
    dirty=false;
  });
  for(const action of ['start','apply'])el(action).onclick=()=>execute(async()=>status(await api('/'+action,{})));
})();

'use strict';

// All numbers come from the public tables or from the equations in Studies 7, 10 and 11.
const el = id => document.getElementById(id);
const set = (id, value) => { el(id).textContent = value; };
const pct = x => (100*x).toFixed(2)+'%';
const number = n => n.toLocaleString('en-US');
const sub = n => String(n).replace(/\d/g,d=>'₀₁₂₃₄₅₆₇₈₉'[+d]);
const sup = n => String(n).replace(/[-\d]/g,d=>d==='-'?'⁻':'⁰¹²³⁴⁵⁶⁷⁸⁹'[+d]);
const scientific = n => {
  const [c,p] = n.toExponential(2).split('e');
  return c+' × 10'+sup(Number(p));
};
const ratio = n => n >= 1e6 ? scientific(n) : n >= 100 ? number(Math.round(n)) : n.toFixed(2);
const mint = '#64efd0', violet = '#b49aff';
const setRange = input => input.style.setProperty('--val',100*(+input.value-input.min)/(input.max-input.min)+'%');
const buttons = id => [...el(id).querySelectorAll('button')];
const press = (id,i) => buttons(id).forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
const data = algebraData;

function divisors(n) {
  return Array.from({length:n-1},(_,i)=>i+2).filter(i=>n%i===0);
}
function powersNeeded(n) {
  const needs=[];
  for(let p=2;p<=n;p++){
    if(n%p || divisors(p).length!==1) continue;
    for(let d=p;n%d===0;d*=p) needs.push(d);
  }
  return needs.sort((a,b)=>a-b);
}
function multiply(a,b){
  const out=Array(a.length+b.length-1).fill(0);
  for(let i=0;i<a.length;i++)for(let j=0;j<b.length;j++)out[i+j]+=a[i]*b[j];
  return out;
}
const cyclo = new Map([[1,[-1,1]]]);
function phi(n){
  if(cyclo.has(n))return cyclo.get(n);
  let a=Array(n+1).fill(0);a[0]=-1;a[n]=1;
  for(let d=1;d<n;d++)if(n%d===0){
    const b=phi(d),out=Array(a.length-b.length+1).fill(0);
    for(let j=out.length-1;j>=0;j--){
      out[j]=a[j+b.length-1];
      for(let i=0;i<b.length;i++)a[i+j]-=out[j]*b[i];
    }
    if(a.some(Boolean))throw Error('Nonintegral channel relation');
    a=out;
  }
  cyclo.set(n,a);
  return a;
}
const gcd=(a,b)=>b?gcd(b,a%b):a;
const modulo=(word,q)=>word.reduce((s,v)=>s+v,0)%q;

// A conflict is encoded in the positive and negative coefficients of
// (z-1) times the selected cyclotomic polynomials. Prefer a shorter coset
// example if all selected channels sum to zero on a proper subgroup.
function example(q,orders,missing,distinct){
  if(!missing.length)return [[0,1],[1,0]];
  if(distinct<q)return [[0],[distinct]];
  const r=orders.reduce((a,d)=>multiply(a,phi(d)),[-1,1]);
  const lists=[[],[]];
  r.forEach((n,i)=>{for(let j=0;j<Math.abs(n);j++)lists[+(n<0)].push(i);});
  for(const p of divisors(q)){
    if(p>=q || p>lists[0].length)break;
    if(orders.every(d=>(q/p)%d!==0)){
      const a=Array.from({length:p},(_,j)=>j*q/p);
      return [a,a.map(i=>i+1)];
    }
  }
  return lists;
}
function clockArt(q,words,valid){
  const point=(j,r)=>[185+r*Math.sin(j*2*Math.PI/q),185-r*Math.cos(j*2*Math.PI/q)];
  const circle=(x,y,r,attrs)=>`<circle cx="${x}" cy="${y}" r="${r}" ${attrs}/>`;
  const path=pts=>pts.map(([x,y],i)=>(i?'L':'M')+x.toFixed(3)+' '+y.toFixed(3)).join(' ');
  let art=`<defs><radialGradient id="glow"><stop stop-color="#173c38"/><stop offset="1" stop-color="#0e1c20"/></radialGradient></defs>`;
  art+=circle(185,185,137,'fill="url(#glow)" stroke="#34514f"');
  for(const r of [64,100,158])art+=circle(185,185,r,'fill="none" stroke="#365050" stroke-dasharray="2 6"');
  for(let j=0;j<q;j++){
    art+=`<path d="${path([point(j,58),point(j,138)])}" stroke="#33454b" opacity=".63"/>`;
  }
  if(!valid){
    for(let t=0;t<2;t++){
      const pts=words[t].map(i=>point(i,137)), col=t?violet:mint;
      if(pts.length>1)art+=`<path d="${path(pts)}${pts.length>2?'Z':''}" stroke="${col}" stroke-width="2.25" fill="${col}" fill-opacity=".09" stroke-linejoin="round"/>`;
    }
  }else{
    const seq=Array.from({length:q},(_,j)=>point(j,137));
    for(let j=0;j<q;j++){
      const to=(j*Math.max(2,Math.floor(q/3))+1)%q;
      art+=`<path d="${path([seq[j],seq[to]])}" stroke="${j%2?mint:violet}" opacity=".55" stroke-width="1.5"/>`;
    }
  }
  for(let j=0;j<q;j++){
    const a=words[0].includes(j),b=words[1].includes(j);
    const [x,y]=point(j,137),[lx,ly]=point(j,169);
    const lit=!valid&&(a||b);
    const col=valid?mint:a?mint:b?violet:'#829b9d';
    if(lit)art+=circle(x,y,13,`fill="${col}" opacity=".14"`);
    art+=circle(x,y,lit?6:q>20?3:4,`fill="${col}" stroke="#111a20" stroke-width="1.5"`);
    art+=`<text x="${lx}" y="${ly}" text-anchor="middle" dominant-baseline="central" font-size="${q>19?13:15}" class="${lit?a?'lit-a':'lit-b':''}">${j}</text>`;
  }
  art+=circle(185,185,45,'fill="#101d23" stroke="#385558"');
  art+=`<text x="185" y="184" font-size="27" text-anchor="middle" style="fill:#eefafa">C${sub(q)}</text><text x="185" y="202" text-anchor="middle" font-size="10" letter-spacing="1">CYCLIC</text>`;
  el('clock').innerHTML=art;
  el('clock').setAttribute('aria-label',q+' symbols in cyclic order. '+(valid?'The selected channels preserve every sum.':'Colored points show the two example words.'));
}

let clockSize=12,chosen=new Set([12]);
function encode(){
  const q=clockSize,orders=[...chosen].sort((a,b)=>a-b);
  const missing=powersNeeded(q).filter(p=>!chosen.has(p));
  const distinct=orders.reduce((a,b)=>a*b/gcd(a,b),1);
  const valid=missing.length===0;
  const words=example(q,orders,missing,distinct);
  el('order').value=q;
  const focus=document.activeElement?.dataset.order;
  el('channels').replaceChildren(...divisors(q).map(d=>{
    const b=document.createElement('button');
    b.textContent=d;b.type='button';b.dataset.order=d;
    b.setAttribute('aria-label','Order '+d);
    b.setAttribute('aria-pressed',chosen.has(d));
    b.onclick=()=>{if(chosen.has(d))chosen.delete(d);else chosen.add(d);encode();};
    return b;
  }));
  if(focus)buttons('channels').find(b=>b.dataset.order===focus)?.focus({preventScroll:true});
  set('distinct',distinct+' of '+q);
  set('dims',orders.length*2-Number(chosen.has(2)));
  set('word-heading',valid?'Same answer':'Same vector sum');
  for(const [i,id] of ['words-a','words-b'].entries()){
    const w=words[i];
    const label=w.length<7?w.join(' + '):[...new Set(w)].map(g=>{
      const c=w.filter(x=>x===g).length;
      return c===1?g:c+'×'+g;
    }).join(' + ');
    el(id).innerHTML=`<span>${label}</span>≡ <b>${modulo(w,q)}</b>`;
  }
  set('conflict',valid?'Every sum is preserved':distinct<q?'Two symbols coincide':'Different answers');
  set('witness',valid?'The same sum of encoded vectors always gives the same answer, at any word length.':
    distinct<q?'These two symbols have exactly the same input. No model can tell them apart from these coordinates.':
    'These words have identical summed vectors in every selected channel. Their answers differ modulo '+q+'.');
  set('verdict',valid?'Polynomial':distinct<q?'Unidentifiable':'Exponential');
  set('channel-story',valid?'All required orders are present. The smallest sufficient selection here is '+powersNeeded(q).join(', ')+'. The construction fits every word with polynomially many ReLUs and polynomially bounded weights at fixed clock size.':
    'Missing '+(missing.length===1?'order ':'orders ')+missing.join(', ')+'. '+(distinct<q?'The input has already lost information.':'Every input symbol is distinct, yet a shallow ReLU network needs exponentially growing weight cost for low score error as words get longer.')+' Try the minimum set.');
  clockArt(q,words,valid);
}
el('order').replaceChildren(...Array.from({length:29},(_,j)=>new Option('C'+sub(j+2)+'  ·  '+(j+2)+' symbols',j+2)));
el('order').onchange=()=>{clockSize=+el('order').value;chosen=new Set([clockSize]);encode();};
buttons('presets').forEach((b,i)=>b.onclick=()=>{chosen=new Set([[clockSize],powersNeeded(clockSize),divisors(clockSize)][i]);encode();});
el('reset-encoding').onclick=()=>{clockSize=12;chosen=new Set([12]);encode();};
encode();
// The two quantities have different grids. Keep the nearest word length when switching.
let widthView=false, extra=true, k=32;
const series=()=>widthView?data.widths:data.signals[extra?'three':'two'];
const nearest=(rows,value)=>rows.reduce((a,b)=>Math.abs(a[0]-value)<=Math.abs(b[0]-value)?a:b);
function plotCurves(){
  const svg=el('curve'),rows=series(),first=rows[0][0];
  const {width:w,height:h}=svg.getBoundingClientRect();
  if(w<=0||h<=0)return;
  const left=w<400?37:49, right=w-13, bottom=h-27;
  const x=n=>left+(n-first)*(right-left)/(32-first);
  const low=widthView?0:-24, high=widthView?9:0;
  const y=n=>bottom-(bottom-14)*(n-low)/(high-low);
  const at=(a,b)=>`x="${a}" y="${b}"`;
  let art='';
  for(let j=low;j<=high;j+=widthView?3:6){
    art+=`<path d="M${left} ${y(j)}H${right}" stroke="#2b333e"/><text ${at(left-9,y(j))} text-anchor="end" dominant-baseline="central">${j===0?'1':'10'+sup(j)}</text>`;
  }
  const ticks=w>=500?[first,4,8,12,16,20,24,28,32]:[first,8,16,24,32];
  ticks.forEach(j=>{art+=`<text ${at(x(j),h-4)} text-anchor="middle">${j}</text>`;});
  art+=`<path d="M${x(k)} 9V${bottom+2}" stroke="#b3bdcb" stroke-dasharray="3 4"/>`;
  for(const i of [1,2]){
    const c=i===1?violet:mint;
    const d=rows.map((r,j)=>(j?'L':'M')+x(r[0])+' '+y(Math.log10(r[i]))).join(' ');
    art+=`<path d="${d}" stroke="${c}" stroke-width="2.3" fill="none" stroke-linejoin="round"/>`;
    for(const r of rows){
      const a=x(r[0]),b=y(Math.log10(r[i])),s=r[0]===k?5:widthView?1.6:2.7;
      if(r[0]===k)art+=`<circle cx="${a}" cy="${b}" r="10" fill="${c}" opacity=".19"/>`;
      art+=i===1?`<rect ${at(a-s,b-s)} width="${2*s}" height="${2*s}" fill="${c}"/>`:
        `<circle cx="${a}" cy="${b}" r="${s}" fill="${c}"/>`;
    }
  }
  svg.setAttribute('viewBox',`0 0 ${w} ${h}`);
  svg.innerHTML=art;
  const seek=event=>{
    const value=first+(32-first)*(event.clientX-svg.getBoundingClientRect().left-left)/(right-left);
    const n=nearest(rows,value)[0];
    if(n!==k){k=n;curves();}
  };
  svg.onpointerdown=event=>{svg.setPointerCapture(event.pointerId);seek(event);};
  svg.onpointermove=event=>{if(svg.hasPointerCapture(event.pointerId))seek(event);};
}
function curves(){
  const rows=series(),row=nearest(rows,k),s=el('length');
  k=row[0];
  const [,a,b,error]=row;
  s.max=rows.length-1;s.value=rows.indexOf(row);setRange(s);
  s.setAttribute('aria-valuetext',k+' symbols');
  press('measure',+widthView);press('extra',+extra);el('extra').hidden=widthView;
  set('length-start',rows[0][0]);set('word-length',k);
  const names=widthView?['Two signs · necessary','Three signs · sufficient']:['Independent','Shared direction'];
  const labels=widthView?['At least','At most']:names;
  const values=[a,b].map(widthView?number:scientific);
  set('curve-heading',widthView?'Hidden units for exact fit':'Squared gradient per unit');
  el('curve').setAttribute('aria-label','Length '+k+'. '+names[0]+' '+values[0]+'. '+names[1]+' '+values[1]+'.');
  el('series').innerHTML=`<span class="violet">${names[0]}</span><span class="mint">${names[1]}</span>`;
  el('curve-values').innerHTML=labels.map((label,i)=>`<span>${label}</span><strong>${values[i]}</strong>`).join('');
  el('signal-source').href='https://github.com/marbinner/nnmem/blob/main/studies/'+(widthView?'10-encoding':'11-calculation')+'.md';
  set('signal-source',widthView?'Width proof ↗':'Interval check ↗');
  if(widthView){
    set('factor-label','Proven width gap');
    set('factor',a>b?'≥ '+number(Math.floor(100*a/b)/100)+'×':'Inconclusive');
    set('curve-story',a>b?
      'At width '+number(b)+' the three-sign construction fits every word. With two signs the squared error is at least '+Math.floor(1e6*error)/1e4+'% of the zero predictor’s error, even with separate weights for every position.':
      'These bounds overlap at length '+k+'. They cannot tell us which encoding uses fewer hidden units here. At length 14 the necessary width for two signs first exceeds the sufficient width for three.');
  }else{
    const fold=data.signals.three[s.value][2]/data.signals.two[s.value][2];
    set('factor-label','Shared ÷ independent');set('factor',ratio(b/a)+'×');
    set('curve-story','At length '+k+' the third sign multiplies the shared signal by '+ratio(fold)+'. '+(extra?
      'The shared direction can now align with a representation of addition. Its signal decays at most polynomially in length.':
      'With only two signs even the shared signal falls exponentially as words get longer.')+' The independent signal falls exponentially for either input.');
  }
  plotCurves();
}
buttons('measure').forEach((b,i)=>b.onclick=()=>{widthView=!!i;curves();});
buttons('extra').forEach((b,i)=>b.onclick=()=>{extra=!!i;curves();});
el('length').oninput=event=>{k=series()[+event.target.value][0];curves();};
el('reset-curves').onclick=()=>{widthView=false;extra=true;k=32;curves();};
curves();
new ResizeObserver(plotCurves).observe(el('curve'));
// Only input locations and 16 scores per unseen row enter this calculation.
// Project onto each zero line-sum space in turn until their intersection is reached.
function residual(locations,raw){
  const lines=[];
  for(const stride of [256,16,1]){
    const groups=new Map();
    locations.forEach((n,i)=>{
      const key=n-(Math.floor(n/stride)%16)*stride;
      if(!groups.has(key))groups.set(key,[]);
      groups.get(key).push(i*16);
    });
    lines.push(...groups.values());
  }
  const r=raw.slice(),sum=new Float64Array(16);
  for(let iter=0;iter<300;iter++){
    let delta=0;
    for(const line of lines){
      sum.fill(0);
      for(const pos of line)for(let j=0;j<16;j++)sum[j]+=r[pos+j];
      for(let j=0;j<16;j++){
        sum[j]/=line.length;
        delta=Math.max(delta,Math.abs(sum[j]));
      }
      for(const pos of line)for(let j=0;j<16;j++)r[pos+j]-=sum[j];
    }
    if(delta<1e-11)return r;
  }
  throw Error('Pair-effect fit failed to converge');
}
const locations=data.field.map(r=>r[0]);
const rowIndex=new Int32Array(4096).fill(-1);
locations.forEach((n,i)=>rowIndex[n]=i);
const raw=Float64Array.from(data.field.flatMap(r=>r.slice(2)));
const corrected=residual(locations,raw);
const guesses=new Uint8Array(locations.length);
const truth=data.field.map(r=>r[1]);
let position=0, alpha=1;
const board=el('matrix');
const formula=n=>[n>>8,(n>>4)&15,n&15].join(', ');
const score=(i,j)=>(1-alpha)*raw[i*16+j]+alpha*corrected[i*16+j];
function showPrediction(){
  const i=rowIndex[position],best=guesses[i],label=truth[i];
  const a=el('symbol-a'),b=el('symbol-b');
  a.value=position>>8;b.value=(position>>4)&15;
  for(let j=0;j<16;j++)b.options[j].disabled=rowIndex[(position&3855)+16*j]<0;
  set('triple','Input ('+formula(position)+')');
  set('answer','Answer '+label);
  const values=Array.from({length:16},(_,j)=>score(i,j));
  const biggest=Math.max(...values.map(Math.abs))||1;
  el('class-bars').innerHTML=values.map((v,j)=>{
    const offset=v*50/biggest;
    return `<div class="bar-row"${j===label?' data-true':''}${best===j?' data-guess':''}><span>${j}</span><b><i style="left:${50+Math.min(offset,0)}%;width:${Math.abs(offset)}%"></i></b><span>${v.toFixed(2)}</span></div>`;
  }).join('');
  el('class-bars').setAttribute('aria-label',values.map((v,j)=>'Class '+j+', score '+v.toFixed(2)).join('. '));
  const margin=values[best]-Math.max(...values.filter((v,j)=>j!==label));
  set('pick',best===label?
    'Class '+best+' wins by '+margin.toFixed(3)+'. The model’s highest score gives the correct answer.':
    'The top guess is '+best+'. Class '+label+' is '+(values[best]-values[label]).toFixed(3)+' points behind it.');
}
const cells=[];
function selectCell(index,focus=false){
  if(rowIndex[index]<0)return;
  const old=cells[position>>4];
  old.setAttribute('aria-pressed','false');old.tabIndex=-1;
  position=index;
  const current=cells[position>>4];
  current.setAttribute('aria-pressed','true');current.tabIndex=0;
  if(focus)current.focus({preventScroll:true});
  showPrediction();
}
function buildBoard(){
  for(const id of ['symbol-a','symbol-b']){
    el(id).replaceChildren(...Array.from({length:16},(_,i)=>new Option(String(i),i)));
    el(id).onchange=()=>{
      const n=(+el('symbol-a').value)*256+(+el('symbol-b').value)*16+(position&15);
      selectCell(rowIndex[n]>=0?n:locations.find(x=>(x&3855)===(n&3855)));
    };
  }
  const label=n=>{const a=document.createElement('span');a.textContent=n;board.appendChild(a);};
  label('');
  for(let j=0;j<16;j++)label(j);
  for(let i=0;i<256;i++){
    if(i%16===0)label(i>>4);
    const b=document.createElement('button');
    b.onclick=()=>selectCell(i*16+(position&15));
    b.onkeydown=event=>{
      const d={ArrowUp:-16,ArrowDown:16,ArrowLeft:-1,ArrowRight:1}[event.key];
      if(!d)return;
      event.preventDefault();
      for(let t=1;t<16;t++){
        const dx=(i+d*t+256)%256;
        const next=(Math.abs(d)===1?((i&240)+(dx&15)):dx)*16+(position&15);
        if(rowIndex[next]>=0){selectCell(next,true);break;}
      }
    };
    board.appendChild(b);cells.push(b);
  }
}
function paintBoard(){
  const slice=+el('slice').value;
  set('slice-label',slice);setRange(el('slice'));
  const preferred=(position&4080)+slice;
  position=rowIndex[preferred]>=0?preferred:locations.find(n=>(n&15)===slice);
  for(let i=0;i<256;i++){
    const n=i*16+slice,b=cells[i],r=rowIndex[n],correct=r>=0&&guesses[r]===truth[r];
    b.classList.toggle('good',correct);b.disabled=r<0;
    b.textContent=r<0?'':guesses[r];
    b.title='('+formula(n)+') · '+(r<0?'Training row':'Guess '+guesses[r]+', answer '+truth[r]);
    b.setAttribute('aria-label',b.title);b.tabIndex=n===position?0:-1;
    b.setAttribute('aria-pressed',n===position);
  }
  showPrediction();
}
function updateScores(){
  const s=el('blend');
  alpha=s.value/100;setRange(s);set('amount',s.value+'%');
  press('correct',alpha===0?0:alpha===1?1:-1);
  let right=0;
  for(let i=0;i<locations.length;i++){
    let best=0;
    for(let j=1;j<16;j++)if(score(i,j)>score(i,best))best=j;
    guesses[i]=best;
    if(best===truth[i])right++;
  }
  paintBoard();
  set('field-accuracy',pct(right/locations.length));
  set('field-story',number(right)+' of '+number(locations.length)+' correct at '+s.value+'% removal. '+
    (alpha===0?'Uniform guessing would average 192 correct. The model fits all 1,024 training rows.':
     alpha===1?'Originally just 87 were right. The network weights are unchanged.':
     'The raw scores get 87 right. Removing all fitted pair effects gets 2,579 right.')+
    ' Each square shows a predicted class. Select one to see all 16 scores.');
}
buildBoard();
el('blend').oninput=updateScores;el('slice').oninput=paintBoard;
buttons('correct').forEach((b,i)=>b.onclick=()=>{el('blend').value=i*100;updateScores();});
el('reset-scores').onclick=()=>{position=0;el('slice').value=0;el('blend').value=100;updateScores();};
updateScores();

const tasks=[
  ['bits','Four-bit addition'],['c4_c2_c2','C₄ × C₂ × C₂'],['d8_c2','D₈ × C₂'],
  ['octonions','Signed octonions'],['q8_c2','Q₈ × C₂'],['c4_c4','C₄ × C₄'],
  ['c8_c2','C₈ × C₂'],['dihedral','Dihedral D₁₆'],['cyclic','Addition mod 16'],
  ['mixed_right','Mixed R'],['random','Balanced shuffle']
];
function compare(){
  const s=el('checkpoint'),index=+s.value,m=+el('method').value;
  const [step,rawAcc,,,baseline,fit]=data.scores.bits[index];
  setRange(s);s.setAttribute('aria-valuetext','Step '+step);
  set('checkpoint-label',step);
  set('chosen-method',el('method').selectedOptions[0].textContent);
  el('ranking').innerHTML=tasks.map(([id,title])=>{
    const v=data.scores[id][index],a=pct(v[1]),b=pct(v[m]);
    return `<div class="rank"><b>${title}</b><div class="tracks"><i style="width:${a}"></i><i style="width:${b}"></i></div><span>${a}</span><span>${b}</span></div>`;
  }).join('');
  set('comparison-note','At step '+step+' the four-bit model averaged '+pct(fit)+' on training inputs and '+pct(rawAcc)+' on unseen inputs. '+
    (m===4?'The label-only control stays at '+pct(baseline)+' throughout. It is computed directly from the training answers.':
    (m===2?'Removing pair effects on unseen inputs':'Centering scores over the entire cube')+' gives '+pct(data.scores.bits[index][m])+' on the unseen inputs. Move the slider to see when this changes.'));
}
el('method').onchange=compare;el('checkpoint').oninput=compare;compare();

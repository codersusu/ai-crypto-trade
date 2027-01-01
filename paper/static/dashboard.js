"use strict";
const $=id=>document.getElementById(id);
const paths={
  overview:"M3 3h7v8H3z M14 3h7v5h-7z M3 15h7v6H3z M14 12h7v9h-7z",
  account:"M3 7l9-4 9 4-9 4z M3 12l9 4 9-4 M3 17l9 4 9-4",
  orders:"M3 7h17l-4-4 M21 17H4l4 4 M20 7l-4 4 M4 17l4-4",
  alpha:"M2 14h5l3-10 4 16 3-10 2 4h3",
  logs:"M12 3l8 3v6q0 6-8 9-8-3-8-9V6z M8.5 12l2.5 2.5 4.5-5",
  refresh:"M20 5v6h-6 M4 19v-6h6 M20 11a8 8 0 0 0-14-5 M4 13a8 8 0 0 0 14 5",
  logout:"M10 4H4v16h6 M8 12h13m-5-5 5 5-5 5",
  arrow:"M5 12h14m-5-5 5 5-5 5",
  clock:"M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0 M12 7v5l3 2",
  expand:"M9 6l6 6-6 6",
  check:"M5 12l4 4L19 6",
  warn:"M12 3 2 21h20L12 3z M12 10v4m0 3v.2"
};
const icon=(key,size=18)=>`<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[key]}"/></svg>`;
const pages={overview:"账户总览",account:"持仓与风险",orders:"调仓执行",alpha:"Alpha 监控",logs:"运行记录"};
const code={C_base:"C",E_base:"E",C_guard:"C+",E_long150:"E+",F_base:"F",CF_guard:"CF"};
const colors=["#158169","#506acf","#ad722d","#8964c8","#1587ac","#d26461"];
const names=Object.keys(code);
const phase={warming:"行情预热",starting:"启动中",ready:"等待起跑",running:"运行中",reconciling:"对账中",paused:"等待核验"};
const meanings={
 C_base:"14 日主动买卖额差占比。流动性前 30 名加 6 个扩展席，按七日分批与持续弱势建立多空。",
 E_base:"与 C 同一订单流信号。扩展席先看资金费是否触发，同一档优先保留昨日成员。",
 C_guard:"当 C 的多空信号差为正且高于此前 365 日中位数，目标放大至两倍。单多 15%，单空 5%，总空 30% 封顶。",
 E_long150:"只将 E 的正权重放大至 1.5 倍，保留原始空头。1.5 倍为新增风险的融资额度。",
 F_base:"流动性排名 72 名以外的合格币，按剔除 BTC 敏感度的 30 日残差动量，每日多二空二，分七日建仓。",
 CF_guard:"先将 80% C 与 20% F 同币净额合并，再使用 C 的强度开关及单币和总空头限额。"
};
const labels={cut:"减仓",add:"加仓",fund:"资金费",terminal:"合约终止",filled:"全部成交",capacity:"日容量",lot:"步长",minimum:"最小单",hour_limit:"小时容量",collateral:"额度",rounded:"按步长取整",no_price:"缺少报价",contract:"合约变更",risk_stop:"风险冻结",short_limit:"空头限额复核",book_gap:"盘口或标记价缺测",book_depth:"盘口深度或限价",post_min:"子单低于门槛"};
const esc=x=>String(x??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const valid=x=>typeof x==="number"&&Number.isFinite(x);
const fmt=(x,d=2)=>valid(x)?(Math.abs(x)<.5*10**(-d)?0:x).toLocaleString("en-US",{minimumFractionDigits:d,maximumFractionDigits:d}):"—";
const sign=(x,d=2)=>valid(x)?(x>0?"+":"")+fmt(x,d):"—";
const pct=(x,d=2,s=false)=>valid(x)?(s&&x>0?"+":"")+fmt(x*100,d)+"%":"—";
const color=x=>x>1e-8?"up":x< -1e-8?"down":"";
const cash=(x,d=2)=>`<span class="${color(x)}">${sign(x,d)}</span>`;
const units=x=>valid(x)?x.toLocaleString("en-US",{maximumFractionDigits:8}):"—";
const coin=x=>esc(x?.replace(/USDT$/,""));
const time=(ts,kind="short")=>{
 if(!ts)return "—";
 const iso=new Date(ts*1000).toISOString();
 return kind==="date"?iso.slice(0,10):kind==="time"?iso.slice(11,19):kind==="hm"?iso.slice(11,16):iso.slice(5,16).replace("T"," ");
};
const badge=(label,kind="")=>`<span class="badge ${kind}">${esc(label)}</span>`;
const empty=text=>`<div class="empty">${esc(text)}</div>`;
const panel=(title,body,more="",cls="")=>`<section class="panel ${cls}"><div class="panelhead"><h2>${esc(title)}</h2>${more}</div>${body}</section>`;
const sub=x=>`<p class="muted note">${x}</p>`;
const table=(head,rows,emptyMsg="等待首个完整 UTC 周期",cls="")=>rows.length?
 `<div class="scroll"><table class="${cls}"><thead><tr>${head.map(x=>`<th scope="col">${x}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`:empty(emptyMsg);
const tr=(a,cls="")=>`<tr class="${cls}">${a.map(x=>`<td>${x}</td>`).join("")}</tr>`;
const tab=(opts,chosen,action)=>`<div class="segments">${Object.entries(opts).map(([v,t])=>`<button data-action="${action}" data-value="${v}" aria-pressed="${v==chosen}">${esc(t)}</button>`).join("")}</div>`;
const stat=(a,b,c="",cl="")=>`<div class="stat"><span>${a}</span><strong class="${cl}">${b}</strong><small>${c}</small></div>`;
const kv=(a,b)=>`<div class="kv"><span>${a}</span><b>${b}</b></div>`;
const jump=(route,label)=>`<a class="jump" href="#${route}">${label} ${icon("arrow",15)}</a>`;
const idLabel=k=>`<b class="id i${names.indexOf(k)}">${code[k]}</b>`;
let view="overview",book="C_base",data,extra,alphaRows=[],range=0,h=1,n=30,group="C",activeTab="target";
let navData=null,navKey="";
let epoch=0,base=0,lastOk=0,fetchNo=0,unreachable=false,plotData=[],nextStep=0;
const now=()=>base?base+Math.floor((Date.now()-epoch)/1000):Math.floor(Date.now()/1000);
const namesOf=()=>data.status.books;
const first=()=>!data.status.start||now()<data.status.start;
const allCards=()=>data?.live?.cards||{};
const current=()=>allCards()[book]||{};
const bookSelect=()=>`<div class="selector">${names.map(k=>`<button data-action="book" data-value="${k}" aria-pressed="${k===book}">${idLabel(k)}<span>${esc(namesOf()[k].title)}</span></button>`).join("")}</div>`;
const sumSide=(weights,side)=>Object.values(weights||{}).reduce((a,v)=>a+Math.max(0,side*v),0);
const mainSignal=()=>first()?data.upcoming:(sameDay(data.decision?.time,now())?data.decision:null);
function deliveryStatus(){
 const d=data.delivery;
 if(!data.status.telegram)return badge("未配置","amber");
 if(d?.attempts>0)return badge("退避重试","amber");
 if(d?.pending)return badge("待发送","amber");
 return d?.last_sent?badge("已获回执","soft"):badge("待首个回执","amber");
}
const weightsFor=k=>mainSignal()?.targets?.[k]||{};
const depthModel=x=>x?.model==="depth-v1";
const allDepth=()=>data.comparison?.start||data.status.depth_from;
const depthDate=()=>time(allDepth()||data.status.f_depth_from,"date");
const depthNote=()=>allDepth()?`自 ${depthDate()} UTC 起，六个主账按盘口模拟，原小时模型作为影子账独立结算。此前记录保留。`:
 data.status.f_depth_from?`F 自 ${depthDate()} UTC 起按盘口模拟，保留此前账本。`:"";
const share=(x,total)=>total>0&&valid(x)?x/total:null;
const sameDay=(ts,t)=>Math.floor(ts/86400)===Math.floor(t/86400);
function countdown(){
 const t=now();
 $("clock").textContent=time(t,"date")+"  "+time(t,"time")+" UTC";
 if($("count")&&nextStep){
   const diff=Math.max(0,nextStep-t);
   $("count").textContent=[Math.floor(diff/3600),Math.floor(diff/60)%60,diff%60].map(x=>String(x).padStart(2,"0")).join(":");
 }
 const status=data?.status;
 const alive=status&&data.health.alive&&t-data.health.heartbeat<60;
 const fresh=alive&&data.health.fresh&&t-status.observed<45;
 const failed=unreachable||lastOk&&Date.now()-lastOk>45000;
 const alerts=(data?.alerts||[]).filter(a=>!a.closed);
 const pause=status?.phase==="paused"||status?.delay>300;
 const safe=fresh&&!failed&&!pause;
 for(const tag of document.querySelectorAll("[data-phase]"))tag.textContent=failed?"断开连接":!alive?"心跳失效":!fresh?"估值待核":pause?"暂停核验":phase[status?.phase]||status?.phase||"等待数据";
 $("health").className=failed||!alive||!fresh||pause?"bad":alerts.length?"warn":"good";
 $("health").textContent=failed?"连接中断":!status?"连接中":!alive?"心跳失效":!fresh?"行情过期":pause?"暂停核验":alerts.length?"有告警":"行情正常";
 $("led").className=safe?"ok":"off";
 $("source").textContent=safe?`标记价 ${time(status.observed,"time")}`:"等待有效行情";
 const caution=failed?"看板连接失败，仅保留上次读取的快照。":!status?"":!alive?"模拟进程已失去心跳，请检查 Worker。":!fresh?"标记价已过期，以下是最后有效估值。":pause?"交易数据待核对，账本暂停推进。":alerts[0]?.detail||"";
 $("warning").hidden=!caution;
 $("warning").textContent=caution?(caution+"  ·  "+time(status?.observed)+" UTC"):"";
}
function schedule(){
 const t=now(),s=data.status,day=Math.max(s.start||0,Math.floor(t/86400)*86400);
 const steps=[[0,"核对资金费 · 锁定目标"],[3600,"减仓窗口"],[7200,"加仓窗口"],[10800,"核对成交与风险"],[11400,"生成日报"]];
 let idx=steps.findIndex(([offset])=>day+offset>t);
 const next=idx<0?day+86400:day+steps[idx][0];
 nextStep=next;
 return `<section class="timer"><div class="timerhead">${icon("clock",19)} ${first()?"距离同步起跑":"距离"+steps[Math.max(0,idx)][1]}</div>
  <div id="count" class="count">--:--:--</div><div class="when">${time(next,"date")} &nbsp; ${time(next,"hm")} UTC</div>
  <div class="steps">${steps.map(([x,txt],j)=>{
   const past=day+x<=t;
   const good=past&&(x===11400?data.report?.time===day:x===3600||x===7200?
      data.windows.some(z=>z.slot===day+x&&z.payload.committed):x===0?data.decision?.time===day:s.last>=day+x);
   return `<div class="step ${idx===j?"next":""} ${good?"done":""}"><span class="node">${good?icon("check",11):""}</span><time>${time(day+x,"hm")}</time>${txt}${past&&!good?" · 待核":""}</div>`;
  }).join("")}</div></section>`;
}
function targetBars(){
 const sig=mainSignal();
 if(!sig)return empty("等待完整收盘数据和合约规则");
 const pairs=names.map(k=>[sumSide(weightsFor(k),1),sumSide(weightsFor(k),-1)]);
 const width=Math.max(1,...pairs.map(p=>p[0]))+.44;
 return `<div class="legend"><span><i class="lg short"></i>空头</span><span><i class="lg long"></i>多头</span><span>占账户净值</span></div>
 <div class="bars">${names.map((k,i)=>{
  const [l,s]=pairs[i],left=100*.43/width;
  return `<button class="barrow" data-action="detail" data-value="${k}" title="${esc(namesOf()[k].title)}">${idLabel(k)}
   <span class="bar-value shorttxt">${pct(s,1)}</span>
   <svg width="100%" height="23" viewBox="0 0 100 23" preserveAspectRatio="none" aria-hidden="true">
    <rect x="${left-s*100/width}" y="5" width="${s*100/width}" height="13" rx=".7" fill="#dc8173"/>
    <rect x="${left}" y="5" width="${l*100/width}" height="13" rx=".7" fill="#26967d"/>
    <path d="M${left} 0v23" stroke="#85988f" stroke-width=".28"/></svg>
    <span class="bar-value longtxt">${pct(l,1)}</span></button>`;
 }).join("")}</div>
 ${sub(`${time(sig.signal,"date")} 收盘信号 · ${first()?"预览权重，开盘后锁定":"目标权重，实际数量受容量与下单规则约束"}${sig.f_model==="depth-v1"?"。F 已应用空头限额。":""}`)}`;
}
function plot(series,meta,unit){
  plotData=[];
  if(series.length<2)return empty("尚无两个可比较的数据点");
  plotData=series;
  const vals=series.flatMap(x=>meta.map(i=>x[i[0]])).filter(valid);
  if(!vals.length)return empty("等待观测值");
  const min=Math.min(...vals),max=Math.max(...vals),extra=Math.max((max-min)*.12,unit==="u"?1:.002);
  const a=min-extra,b=max+extra;
  const ticks=Array.from({length:5},(_,i)=>a+(b-a)*i/4);
  const span=series.at(-1).t-series[0].t;
  const x=i=>64+660*(span>0?(series[i].t-series[0].t)/span:i/(series.length-1)),y=v=>224-202*(v-a)/(b-a);
  const format=v=>unit==="u"?fmt(v,1):unit==="p"?pct(v,1):fmt(v,3);
  const last=series.at(-1),firstDay=series[0].t;
  const axis=t=>span<=3*86400&&!sameDay(firstDay,last.t)?time(t):span<=86400?time(t,"hm"):
     span>366*86400?time(t,"date"):time(t).slice(0,5);
  const marks=[...new Set([0,...[.33,.66].map(f=>series.reduce((j,p,i)=>Math.abs(x(i)-64-660*f)<Math.abs(x(j)-64-660*f)?i:j,0)),series.length-1])];
  return `<div class="plot">
   <div class="plot-key" id="key">${meta.map(([k,label,c])=>`<span><b class="dot i${c}">●</b>${label} <strong>${format(last[k])}</strong></span>`).join("")}</div>
   <svg id="plot" viewBox="0 0 744 254" role="img" aria-label="历史曲线" preserveAspectRatio="xMidYMid meet" data-unit="${unit}">
    ${ticks.map(v=>`<path d="M64 ${y(v)}H724" stroke="#e6ebe7"/><text x="54" text-anchor="end" y="${y(v)+4}">${format(v)}</text>`).join("")}
    ${meta.map(([k,label,c])=>{
      let skip=true;
      const path=series.map((p,i)=>{
        if(p.live||!valid(p[k])){ skip=true;return ""; }
        const move=skip||p.gap?"M":"L";skip=false;return move+x(i)+" "+y(p[k]);
      }).join(" ");
      const prev=series.at(-2);
      const floating=last.live&&valid(last[k])?
        (valid(prev[k])&&!last.gap?`<path d="M${x(series.length-2)} ${y(prev[k])} L724 ${y(last[k])}" stroke="${colors[c]}" stroke-width="2.3" stroke-dasharray="3 3" vector-effect="non-scaling-stroke"/>`:"")+
        `<circle cx="724" cy="${y(last[k])}" r="3.7" fill="${colors[c]}"/>`:"";
      return `<path d="${path}" fill="none" stroke="${colors[c]}" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke" ${k==="shadow"?'stroke-dasharray="4 5"':""}/>${floating}`;
    }).join("")}
    ${marks.filter(i=>!i||i===series.length-1||x(i)>224&&x(i)<566).map(i=>`<text x="${x(i)}" y="249" text-anchor="${i===0?"start":i===series.length-1?"end":"middle"}">${axis(series[i].t)}</text>`).join("")}
    <path d="M0 22V225" stroke="#637d76" stroke-dasharray="4 4" id="tracker" visibility="hidden"/>
   </svg>
   <div id="point" aria-live="polite"></div></div>`;
}
const navIdentity=s=>[s.run,s.start,s.last].join("/");
async function loadNav(snap){
 const s=snap.status;
 if(!s?.start||navKey===navIdentity(s))return;
 try{
   const nav=await request("/api/nav");
   if(nav.run!==s.run||nav.start!==s.start||!valid(nav.initial)||!Array.isArray(nav.days)||!Array.isArray(nav.hours))return;
   if(s.last>s.start&&nav.hours.at(-1)?.t!==s.last)return;
   navData=nav;navKey=navIdentity(s);
 }catch{ /* Keep the health panel and positions available even if the series is down. */ }
}
function history(){
 const {status:s,health,live}=data;
 const controls=tab({0:"全部",1:"24 小时",7:"7 日",30:"30 日",90:"90 日",366:"1 年"},range,"range");
 const chart=body=>panel("净值走势",body,controls,"plotbox");
 if(!navData||navKey!==navIdentity(s))return chart(empty("净值历史暂不可用，等待下次刷新"));
 const day=86400,hour=3600;
 const end=health.now,cutoff=range?Math.max(s.start,end-range*day):s.start;
 const hourly=end-cutoff<=30*day;
 const width=hourly?hour:day;
 const items=(hourly?navData.hours:navData.days).filter(p=>p.t>=cutoff&&p.t<=end&&p.t>s.start).map(p=>({...p}));
 if(cutoff===s.start)items.unshift({t:s.start,...Object.fromEntries(names.map(k=>[k,navData.initial]))});
 const latest=navData.hours.at(-1);
 if(!hourly&&latest&&latest.t>(items.at(-1)?.t||cutoff)&&latest.t<=end)items.push({...latest});
 // A valuation is a separate, revocable point, never a settled hourly close.
 const liveOK=health.alive&&health.fresh&&valid(live?.ts)&&end-live.ts<45&&live.ts<=end+5&&
   names.every(k=>valid(live.cards?.[k]?.nav));
 if(liveOK&&live.ts>(items.at(-1)?.t??cutoff)){
    items.push({t:live.ts,live:true,...Object.fromEntries(names.map(k=>[k,live.cards[k].nav]))});
 }
 if(items.length<2)return chart(empty("等待下一次净值更新"));
 let missing=items[0].t-cutoff>=width;
 for(let i=1;i<items.length;i++){
    const p=items[i];
    p.gap=p.t-items[i-1].t>(p.live?hour+60:width);
    if(p.gap||names.some(k=>!valid(p[k])))missing=true;
 }
 const begin=items[0].t,last=items.at(-1);
 const label=t=>time(t,"date")+" "+time(t,"hm");
 const interval=`<div class="nav-period">${label(begin)} 至 ${label(last.t)} UTC</div>`;
 const note=(range&&cutoff===s.start&&end-s.start<range*day?"所选时段长于运行时间，已显示全部记录。":"")+
   (hourly?"每小时净值":"每日净值及最近整点")+"，单位 USDT。"+
   (last.live?"虚线和圆点为最新浮动估值。":liveOK?"":"行情待核，仅显示已结算净值。")+
   (missing?"部分净值记录缺失，断点处未补值。":"");
 return chart(interval+plot(items,names.map((k,i)=>[k,code[k],i]),"u")+sub(note));
}
const samePeriod=c=>`${time(c.start,"date")} ${time(c.start,"hm")} 至 ${time(c.asof,"date")} ${time(c.asof,"hm")} UTC`;
const pp=(a,b)=>{
 if(!valid(a)||!valid(b))return "—";
 const delta=Math.round((a-b)*1e4)/100;
 return `<b class="${color(delta)}">${sign(delta)}</b>`;
};
function pairedOverview(){
 const c=data.comparison;
 if(!allDepth())return "";
 const title="盘口主账与小时影子账";
 if(!c?.asof){
   const waiting=now()<allDepth();
   return panel(title,sub(`${depthDate()} 00:00 UTC 起，每一对账户沿用切换时同一份净值与持仓，随后独立结算。首个整点核对完成后显示累计收益与最大回撤。`),badge(waiting?"待启动":"等待整点核对",waiting?"":"amber"));
 }
 const missing=names.some(k=>!c.cards?.[k]?.primary||!c.cards[k].shadow);
 const issue=c.halted?"对照已暂停":missing?"部分账户待核":now()-c.asof>3900?"整点估值延迟":"";
 const rows=names.map(k=>{
   const a=c.cards?.[k]?.primary||{},b=c.cards?.[k]?.shadow||{};
   const stopped=a.stopped&&b.stopped?"双账冻结":a.stopped?"主账冻结":b.stopped?"影子冻结":"";
   const name=`<button data-action="detail" data-value="${k}" class="label" aria-label="查看 ${code[k]} 双账明细">${idLabel(k)}${icon("expand",14)}</button>`+(stopped?badge(stopped,"red"):"");
   return tr([name,pct(a.ret,2,true),pct(b.ret,2,true),pp(a.ret,b.ret),pct(a.mdd),pct(b.mdd),pp(a.mdd,b.mdd)]);
 });
 return panel(title,`<div class="muted pairwindow">${samePeriod(c)}</div>`+
   table(["账户","主账收益","影子收益","收益差","主账最大回撤","影子最大回撤","回撤差"],rows,"","paired")+
   sub("各对账户从相同净值和持仓出发，使用相同的策略目标权重，独立记账。差值为主账减影子账，单位为百分点。回撤按每小时净值计算，回撤差为正表示主账回撤更小。点账户查看曲线和执行率。"),
   badge(issue||"切换以来",issue?"amber":"soft"));
}
function pairedDetail(){
 const c=data.comparison,pair=c?.cards?.[book];
 if(!c?.asof||!pair?.primary||!pair.shadow)return allDepth()?panel("同策略成交对照",sub(`从 ${depthDate()} 00:00 UTC 起对比两种模拟成交方式，等待可核对的双账记录。`)):"";
 const lines=(c.history||[]).map(r=>({t:r.ts,primary:r.values?.[book]?.[0],shadow:r.values?.[book]?.[1]}));
 const {primary:a,shadow:b}=pair;
 const state=x=>c.halted?badge("截至暂停时","amber"):x.stopped?badge("冻结","red"):badge("未冻结","soft");
 const metrics=[
   ["整点净值 / USDT","nav",fmt],["累计收益","ret",x=>pct(x,2,true)],["当前回撤","dd",pct],
   ["最大回撤","mdd",pct],["累计执行率","ratio",pct],["调仓成交额 / USDT","turn",fmt],
   ["资金费 / USDT","funding",cash]
 ];
 const rows=metrics.map(([title,key,show])=>tr([title,show(a[key]),show(b[key])]));
 rows.push(tr(["加仓状态",state(a),state(b)]));
 const curve=plot(lines,[["primary","盘口主账",0],["shadow","小时影子",1]],"p");
 const deltas=(c.halted?sub("对照暂停，以下两侧均为最后一次完整核对的结果。"):"")+`<div class="pairdelta"><span>收益差 ${pp(a.ret,b.ret)}</span><span>最大回撤差 ${pp(a.mdd,b.mdd)}</span></div>`;
 return `<div class="split pairdetail">${panel("切换以来的累计收益",deltas+curve+
   sub(`${samePeriod(c)}。共同起始净值 ${fmt(pair.base)} USDT。差值为主账减影子账，单位为百分点。回撤差为正表示主账回撤更小。`)+
   sub("曲线显示最近 90 天内每天 00:00 UTC 和最新整点的累计收益，虚线为影子账。最大回撤按切换以来每小时净值计算。"),idLabel(book))}
   ${panel("同策略成交对照",table(["项目","盘口主账","小时影子"],rows)+
   sub("主账按盘口和限价模拟。影子账按小时成交均价、成交量上限和综合成本模拟。调仓成交额按开盘参考价折算，执行率以各自累计调仓意向为分母，无调仓需求时显示横线。"))}</div>`;
}
function overview(){
 const s=data.status,cards=allCards(),sig=mainSignal();
 const starting=first()||!data.daily.length&&!s.settled&&!data.hours.some(x=>names.some(k=>Math.abs(x.payload[k].nav-1000)>1e-8));
 const hero=starting?panel(first()?"首轮目标敞口":"本轮目标敞口",targetBars(),badge(first()?"预览 · 未锁定":sig?"已锁定":"待核对",sig?"soft":"amber")):history();
 const equity=names.map(k=>cards[k]?.nav).filter(valid);
 const rows=names.map(k=>{
   const z=cards[k]||{},w=weightsFor(k);
   return tr([`<button class="label" data-action="detail" data-value="${k}">${idLabel(k)}<span>${esc(namesOf()[k].title)}</span></button>`,
     `<b>${fmt(z.nav)}</b>`,cash(z.today),`<span class="${color(z.gain)}">${pct(z.gain,2,true)}</span>`,
     pct(share(z.gross,z.nav),1),pct(z.drawdown),z.pos?Object.keys(z.pos).length:"—",
     first()&&sig?`${Object.keys(w).length} 个目标`:z.stopped?badge("已冻结","red"):z.awaiting?badge("待结算","amber"):badge(z.pos&&Object.keys(z.pos).length?"持仓":"空仓","soft"),
     `<button class="chev" data-action="detail" data-value="${k}" aria-label="查看 ${code[k]}">${icon("expand",16)}</button>`]);
 });
 const cs=signal=>!signal?"—":signal.strong?"开启":"关闭";
 return `<section class="summary panel">
  ${stat("独立账户",`6 <em>个</em>`,equity.length===6?"各自记账 · 同步比较":"等待首次估值")}
  ${stat("单户起始本金",`1,000 <em>USDT</em>`,"不汇总为一个投资组合")}
  ${stat("符合条件的合约",`${fmt(s.eligible,0)} <em>/ ${fmt(s.count,0)}</em>`,time(s.complete,"date")+" 收盘筛选")}
  ${stat("完整调仓周期",`${fmt(s.settled,0)} <em>次</em>`,`${s.gaps} 次漏窗 · <span data-phase></span>`)}
 </section>
 <div class="twocol">${hero}${schedule()}</div>
 ${panel("六账对照",table(["策略账户","净值 / USDT","日内损益","累计收益","总敞口","当前回撤","持仓数","状态",""],rows,"","overviewtable"),
  jump("account","查看持仓"))}
 ${pairedOverview()}
 <div class="split">${panel("信号状态",sig?`<div class="rows">
   ${kv("信号日期",time(sig.signal,"date"))}
   ${kv("C / E / F 池规模",["C","E","F"].map(k=>sig.pools[k]).join(" / "))}
   ${kv("C 多空强度 · 前期中位数",`${pct(sig.strength,3)} · ${pct(sig.prior,3)}`)}
   ${kv("C+ 与 CF 加仓开关",badge(cs(sig),sig.strong?"soft":""))}</div>`:empty("等待有效信号"),jump("alpha","看预测力"))}
 ${panel("运行摘要",`<div class="rows">${kv("累计流水",s.posted==null?"—":`${fmt(s.posted,0)} 笔`)}${kv("上次全量核对",`${fmt(s.journal,0)} 笔`)}
 ${kv("Telegram",deliveryStatus())}
 ${kv("未恢复告警",data.alerts.filter(x=>!x.closed).length+" 项")}</div>`,jump("logs","查看记录"))}</div>`;
}
function account(){
 const z=current(),pos=z.pos||{},risk=z.risk||{},w=weightsFor(book),signal=mainSignal();
 const upgraded=allDepth()||book==="F_base"&&data.status.f_depth_from;
 const raw=book==="F_base"&&signal?.f_model==="depth-v1"?signal.f_raw:null;
 const ids=Array.from(new Set([...Object.keys(pos),...Object.keys(w),...Object.keys(raw||{})]));
 const targetHead=raw?["原始权重",first()?"风控预览":"风控目标"]:[first()?"预览权重":"目标权重"];
 const exposure=Object.fromEntries((extra?.exposure||[]).map(o=>[o.symbol,o]));
 const pnl=Object.entries(exposure).map(([k,v])=>[k,v.flows+(pos[k]?.value||0),v.funding||0]).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1]));
 const pendingOnly=Object.keys(pos).length===0;
 const rows=ids.sort((a,b)=>Math.abs(pos[b]?.value||0)-Math.abs(pos[a]?.value||0)||Math.abs(w[b]||0)-Math.abs(w[a]||0)).map(k=>{
  const p=pos[k],exit=data.exit?.books?.[book]?.[k];
  const windows=exit?.status==="ok"?exit.windows+" 次":exit?.status==="blocked"?"无容量":"—";
  const weights=[...(raw?[pct(raw[k]||0,2,true)]:[]),`<span class="${color(w[k])}">${pct(signal?(w[k]||0):null,2,true)}</span>`];
  if(pendingOnly)return tr([`<b>${coin(k)}</b>`,!w[k]?"—":badge(w[k]>0?"拟做多":"拟做空",w[k]>0?"soft":"red"),...weights,fmt((z.nav||0)*Math.abs(w[k]||0))]);
  return tr([`<b>${coin(k)}</b>`,p?badge(p.qty>0?"多":"空",p.qty>0?"soft":"red"):"—",units(p?.qty),units(p?.cost),units(p?.price),
    cash(p?.pnl),pct(share(p?.value,z.nav),2,true),...weights,windows]);
 });
 const cases={room5:"5% 维持保证金",room10:"10% 维持保证金",single:"最大空头上涨 500%",pair:"前两大空头各涨 500%",broad:"全部空头上涨 200%",joint:"多头跌 50% 且空头涨 100%",extreme:"最大空头上涨 1,131%"};
 const worst=data.hours.filter(r=>r.payload[book]).reduce((a,r)=>Math.min(a,r.payload[book].room10),Infinity);
 const remain=Object.entries(cases).map(([k,v])=>kv(v,cash(risk[k]))).join("");
 const costs=valid(z.fees)?-z.fees:null;
 return `${bookSelect()}<div class="explain">${idLabel(book)}<span>${meanings[book]}${upgraded&&book==="F_base"?`自 ${depthDate()} UTC 起，单币空头目标上限 7%，总空头 25%，每笔加仓前按实仓复核，削减额度不再分配。`:""}</span></div>
 <section class="summary panel">
  ${stat("当前净值",fmt(z.nav),`累计 ${pct(z.gain,2,true)}`)}
  ${stat("多头 / 空头",pct(share(z.long,z.nav),1)+" <em>/</em> "+pct(share(z.short,z.nav),1),`总敞口 ${pct(share(z.gross,z.nav),1)}`)}
  ${stat("当前回撤",pct(z.drawdown),`日末最大回撤 ${pct(z.low)}`)}
  ${stat("新增融资额度",fmt(z.limit,1)+"×",z.stopped?"冻结加仓":`待结算指令 ${z.awaiting??0} 笔`)}
 </section>
 ${pairedDetail()}
 ${panel(pendingOnly?"待执行目标":"仓位与目标",table(pendingOnly?["合约","方向",...targetHead,"名义额 / USDT"]:["合约","方向","数量","成本均价","标记价","未实现损益","当前权重",...targetHead,upgraded?"退出压力":"预计退出"],rows,"尚无仓位或有效目标")+
  sub(`${signal?time(signal.signal,"date")+" 收盘信号 · ":"今日尚无锁定目标。"}${raw?`${time(signal.day,"date")} UTC 调仓，空头目标合计由 ${pct(sumSide(raw,-1))} 调至 ${pct(sumSide(w,-1))}。`:""}${pendingOnly?"当前空仓。名义额按当前净值估算，尚未成交。":"按标记价估值。正值为多头，负值为空头。"}实际交易受步长、容量和保证金额度约束。${!pendingOnly&&data.exit?"退出次数按 "+time(data.exit.day,"date")+" 已完成的减仓窗口容量估算。"+(upgraded?"此项沿用 0.01% 小时上限，仅作压力参考。":""):""}`),badge(first()?"首轮待锁定":time(data.live?.ts,"time")+" UTC"))}
 <div class="split">
 ${panel("累计损益归因",`<div class="rows">${kv("已实现价差",cash(z.realized))}${kv("未实现价差",cash(z.unreal))}
 ${kv("已结算资金费",cash(z.funding))}${kv(upgraded?"账本扣费":"综合交易摩擦",cash(costs))}${kv("终止损失",cash(-z.terminal))}
 ${kv("净损益",cash(z.nav-1000))}</div>${sub(upgraded?`USDT · ${depthDate()} UTC 前按综合摩擦扣费，此后仅扣 5 bp 手续费，滑点计入成交价。`:"USDT · 交易摩擦已包含手续费、价差和冲击，盘口估算单列。")}`)}
 ${panel("压力后剩余额度",`<div class="rows">${remain}${kv("最近 24 小时最低 10% 余量",fmt(worst))}</div>`+
 sub(`USDT · ${z.awaiting?"同时考虑待成交指令成交前后的较差结果。":"按已成交持仓估算。"}最大空头 ${coin(risk.leader)||"—"}。负数表示假设情景下的缺口，不等于实际亏损，也不能推断真实强平价。`))}
 </div>${panel("单币累计贡献",table(["合约","价格及交易成本","资金费","净贡献"],pnl.map(([k,v,f])=>tr([coin(k),cash(v-f),cash(f),cash(v)])),"尚无成交，暂无单币归因"),"USDT")}`;
}
function missedPanel(stats){
 const entries=Object.entries(stats.missed||{}).filter(([_,v])=>v>1e-6).sort((a,b)=>b[1]-a[1]);
 if(!entries.length)return "";
 const names={...labels,capacity:"日容量与单笔上限",minimum:"提交前最小单",post_min:depthModel(stats)?"子单低于最小量或金额":"成交时最小单",unknown:"无法复核",hour_limit:"小时成交量上限"};
 const sum=entries.reduce((s,[_,x])=>s+x,0);
 return panel("未成交金额拆解",table(["受限环节","金额 / USDT","占未成交","占全部意向"],entries.map(([key,x])=>
   tr([esc(names[key]||key),fmt(x,3),pct(share(x,sum),1),pct(share(x,stats.desired),1)])))+
   sub((depthModel(stats)?"按风控目标形成调仓意向。缺测子单不补成交，盘口深度、限价及最低交易门槛单独核对。":"按开盘参考价依次扣除额度、日容量、交易规格、小时容量与结算时的最小单。")+"每笔差额只计算一次。未成交名义额不代表交易损失。"),
   badge(fmt(sum)+" USDT"));
}
function bookProbe(p,depth){
 if(!p?.count)return panel("按最小单拆分",empty("有调仓指令后，在日报中显示公开盘口与成交样本。"));
 const ms=x=>valid(x)?fmt(x,0)+" ms":"—";
 const show=(a,flag)=>flag?pct(a,1):"—";
 return `<div class="split">
 ${panel(depth?"不限价吃单参考":"主动吃单估算",`<div class="rows">
 ${kv("可核对 / 计划子单",fmt(p.seen,0)+" / "+fmt(p.count,0))}
 ${kv("调整后仍低于门槛",fmt(p.min_reject,0)+" 笔")}
 ${kv("可见十档成交占比",show(p.ratio,p.seen))}
 ${kv("相对到达中价 P50 / P95",fmt(p.p50)+" / "+fmt(p.p95)+" bp")}
 ${kv("报价时延 P95",ms(p.age))}
 ${kv("观察间隔 P95",ms(p.latency))}
 ${kv("费用假设 2 / 5 / 10 bp",["2","5","10"].map(r=>fmt(p.costs[r],3)).join(" / "))}
 </div>`+sub((depth?"独立按可见十档估算，未应用加仓限价，不计入账本。":"先按最小名义额和步长拆成 1–4 笔。到达时看中价，约 500 ms 后按对手盘估算。")+"费用一行含价差和冲击，单位 USDT。"))}
 ${panel("被动挂单估算",`<div class="rows">
 ${kv("有连续成交证据",fmt(p.passive_seen,0)+" 笔")}
 ${kv("可核对名义额占比",pct(p.passive_coverage,1))}
 ${kv("消化前方可见队列后",show(p.lower,p.passive_seen))}
 ${kv("假设排在队首",show(p.upper,p.passive_seen))}
 ${kv("30 秒未完成 / 挂单过小",fmt(p.timeout,0)+" / "+fmt(p.passive_min,0))}
 ${kv("首笔等待 P95",ms(p.first))}
 ${kv("完成等待 P95",ms(p.complete))}
 </div>`+sub("以同侧最优价观察 30 秒，首笔和完成用有相应成交的样本。缺数计入计划分母。真实排队位置未知，两种估算均不入账。"))}
 </div>`;
}
function crossBookReport(day){
 if(!day?.execution) return "";
 const rows=names.map(k=>{
   const m=day.execution[k]||{},p=m.probe||{},c=p.costs||{};
   // The first report stored fee scenarios. Their difference recovers the
   // traded notional from the same observations without rewriting that day.
   const traded=p.crossed_notional??((c["10"]-c["2"])/.0008);
   const bp=traded>0?10000*c["5"]/traded:null;
   const hit=valid(p.active)&&m.desired>0?p.active/m.desired:null;
   return tr([idLabel(k),fmt(m.desired),pct(m.ratio,2),pct(hit,2),valid(bp)?fmt(bp)+" bp":"—",pct(p.coverage,1)]);
 });
 return panel("六账户执行对照",table(["账户","调仓意向","主账执行率","不限价十档估算","估算成本","采样覆盖"],rows)+
   sub("执行率均以各自调仓意向为分母，缺测计入未成交。十档估算使用通过提交规则的子单，未逐笔应用主账的额度复核和限价。该估算与独立的小时影子账分开统计。估算成本为相对到达中价的滑点加 5 bp 手续费，按估算成交额加权。各账户独立模拟，共用部分盘口。"),badge(time(day.time,"date")+" UTC"));
}
function ordersPage(){
 const batches=extra?.orders||[],tx=extra?.tx||[],day=data.report,stats=day?.execution[book]||{};
 const depth=depthModel(stats);
 const mixed=allDepth()||book==="F_base"&&data.status.f_depth_from||depth||batches.some(a=>a.rows?.some(depthModel));
 const fillRows=[];
 for(const a of batches.filter(r=>r.kind==="intent")){
   const results=batches.find(r=>r.slot===a.slot&&r.kind==="fills");
   for(const o of a.rows||[]){
     const result=results?.rows?.find(r=>r.symbol===o.symbol);
     const reason=result?.reason||o.reason;
     fillRows.push(tr([time(a.slot),coin(o.symbol),labels[o.side],...(mixed?[depthModel(o)||depthModel(result)?"盘口":"小时"]:[]),units(o.diff),units(o.delta),
       units(result?.qty),units(result?.price),fmt(result?.fee,4),
       badge(labels[reason]||"待结算",!reason?"amber":reason==="filled"||reason==="rounded"?"soft":"amber")]));
   }
 }
 const money=tx.map(x=>tr([time(x.ts),coin(x.symbol),esc(labels[x.kind]),units(x.units),units(x.price),pct(x.rate,4),
                      fmt(x.fee,4),cash(x.cashflow,4)]));
 const windows=data.windows.map(({payload:r,slot,created})=>tr([time(slot),labels[r.side],time(created,"time"),
     fmt(r.delay,1)+" 秒",badge(r.committed?"已提交":"漏窗",r.committed?"soft":"red")]));
 const bookTab=tab({target:"调仓指令",cash:"资金流水",schedule:"窗口记录"},activeTab,"order-tab");
 const tbl=activeTab==="cash"?table(["时间","合约","类型","数量","价格","费率","费用","记账变动"],money,"尚无成交或资金费记录"):
  activeTab==="schedule"?table(["窗口 UTC","操作","记录时间","启动延迟","状态"],windows,"首个减仓窗口从 01:00 UTC 开始"):
  table(["窗口 UTC","合约","方向",...(mixed?["模型"]:[]),"意向数量","提交数量","成交数量",mixed?"成交均价":"窗口均价","费用","结果"],fillRows,"等待首个调仓指令，未达到最小单的意向也会列出");
 const model=`<div class="rows">${kv("意向名义金额",fmt(stats.desired)+" USDT")}${kv("提交名义金额",fmt(stats.quote)+" USDT")}${kv("已成交名义金额",fmt(stats.notional)+" USDT")}${kv("未成交意向",fmt(stats.skipped,0)+" 笔")}${depth?kv("手续费",fmt(stats.paid,4)+" USDT"):""}</div>`;
 return `${bookSelect()}${mixed?`<div class="explain">${idLabel(book)}<span>${depthNote()} 汇总指标按最近日报展示，逐笔记录按所属窗口展示。两种模型的收益与回撤见 <a class="detailink" href="#account">持仓与风险</a>。</span></div>`:""}
 <section class="summary panel">
  ${stat("有成交 / 全部意向",fmt(stats.filled,0)+" <em>/ "+fmt(stats.count,0)+"</em>",day?time(day.time,"date")+" 调仓":"等待 03:10 UTC 日报")}
  ${stat("名义执行率",pct(stats.ratio,1),`含 ${fmt(stats.partial,0)} 笔部分成交`)}
  ${depth?stat("缺测 / 计划子单",fmt(stats.unseen,0)+" <em>/ "+fmt(stats.children,0)+"</em>","缺测不补成交"):stat("盘口覆盖率",pct(stats.coverage,1),"每笔计划 4 次采样")}
  ${depth?stat("成交加权滑点",sign(stats.slip)+" <em>bp</em>","相对到达中价 · 不含手续费"):stat("吃单滑点 P95",fmt(stats.p95,2)+" <em>bp</em>",`中位数 ${fmt(stats.p50)} bp`)}
 </section>
 ${panel("成交与结算",tbl+sub(activeTab==="cash"?"最近 120 笔。现金变动包含开平仓名义本金，损益归因见持仓页。":mixed&&activeTab==="target"?"正数量买入，负数量卖出。盘口单按子单成交量加权计价，窗口结束后入账。旧小时单采用窗口成交均价。":"UTC 时间。正数量买入，负数量卖出。整点到达后最多等待 180 秒确认先前数据，超时跳过。"),bookTab)}
 <div class="split">${panel(depth?"盘口成交模型":mixed?"小时成交模型":"冻结模型",model+
 sub(depth?"金额按开盘参考价统计。保留日容量，每单在四个时点中分 1–4 笔，约 500 ms 后按可见十档吃单。加仓逐档相对到达中价最多付出 20 bp，减仓可走满十档。滑点已计入成交价，另扣 5 bp 手续费，不能与旧版 12–24 bp 综合摩擦直接比较。":"按开盘参考价统计。01 时减仓、02 时加仓。在整小时结束后按该小时成交均价与容量结算，每侧计入 12–24 个基点的综合摩擦。"),mixed&&day?badge(time(day.time,"date")):"")}
 ${panel("四等份盘口参考",`<div class="rows">${kv("已观察快照",fmt(stats.seen,0))}${kv("可见深度覆盖下的可执行比例",pct(stats.depth,1))}${kv("相对小时均价的中位成本",fmt(stats.vs)+" bp")}</div>`+
 sub("用公开十档盘口，在窗口内分四次估算主动吃单。缺失采样计入分母，无法确定排队或真实成交。此处未逐份取整。该估算不改变主账净值。"))}</div>${missedPanel(stats)}${crossBookReport(day)}${bookProbe(stats.probe,depth)}`;
}
function attribution(){
 const days=data.daily.slice(-n);
 if(!days.length)return panel("实际账户归因",empty("首个完整 UTC 日结束后，分账户展示价格、资金费与交易成本。"));
 const buckets={};
 for(const k of names){
   const initial=days[0].payload[k].nav-days[0].payload[k].change;
   const parts={price:0,funding:0,fee:0,net:0};
   for(const day of days){
     const x=day.payload[k];
     parts.price+=x.price;parts.funding+=x.funding;parts.fee-=x.fees+x.terminal;parts.net+=x.change;
   }
   for(const key of Object.keys(parts))parts[key]=share(parts[key],initial);
   buckets[k]=parts;
 }
 const specs=[
   ["C_base",null,"订单流基准"],["F_base",null,"小币多空"],
   ["E_base","C_base","留任"],["C_guard","C_base","受限加仓"],
   ["E_long150","E_base","多头放大"],["CF_guard","C_guard","混合小币"]
 ];
 const rows=specs.map(([a,b,label])=>tr([
   idLabel(a)+(b?" − "+idLabel(b):""),label,...["price","funding","fee","net"].map(k=>{
     const x=buckets[a][k],y=b?buckets[b][k]:0;
     const v=valid(x)&&valid(y)?x-y:null;
     return '<span class="'+color(v)+'">'+pct(v,2,true)+'</span>';
   })]));
 return panel("实际账户归因",table(["账户或差值","观察项","价格","资金费","成本","净收益"],rows)+
   sub("各项按本账户区间起始净值归一化。差值行比较两账收益率，成本包含终止惩罚。CF 与 C+ 还存在净额和限仓差异。未满窗口时只展示已有完整日。"+(allDepth()&&days.at(-1).slot>=allDepth()?`自 ${depthDate()} UTC 起，盘口滑点已计入价格列。`:"")),
   badge(days.length+" / "+n+" 个 UTC 日",days.length===n?"soft":"amber"));
}
function carryPanel(){
 const rows=data.report?.carry;
 if(!rows)return "";
 const observed=rows.C_base;
 if(!observed?.ready) return panel("资金费与摩擦监测",empty(observed?.days===30?"近 30 日存在漏窗或无有效本金，保留上次告警，等待完整记录。":"已核对 "+(observed?.days||0)+" / 30 个完整 UTC 日。信号强度与持仓成本分开观察。"));
 return panel("资金费与摩擦监测",table(["账户","资金费贡献","历史 P10","摩擦支出","历史 P90","观察结果"],
  names.map(k=>{
    const v=rows[k];
    const label=v.poor&&v.expensive?"两项异常":v.poor?"资金费低":v.expensive?"摩擦偏高":"常态";
    return tr([idLabel(k),pct(v.funding,3,true),pct(v.p10,3,true),pct(v.costs,3),pct(v.p90,3),badge(v.ready?label:"待核对",v.ready&&!v.poor&&!v.expensive?"soft":"amber")]);
  }))+sub("按近 30 个完整交易日归一到各账户期初权益。资金费为净收支，摩擦以支出列示。与本账户历史 2,157 个滚动窗口对照。"+(Object.values(data.report.execution||{}).some(depthModel)?"盘口交易按手续费、滑点和终止损失合计监测。滑点已含在成交价内，净值不重复扣减。":"")),
  badge("30 日 · 独立于信号监测"));
}
function alphaPage(){
 const key=`${group}/${h}/${n}`;
 const s=data.alpha?.series?.[key]||{days:0,valid:0,ready:false};
 const ref=s.ref||data.reference?.series?.[key]||{};
 const history=alphaRows.map(r=>r.payload).filter(x=>x.pool===group&&x.h===h).map(r=>({...r,t:r.day}));
 const readiness=s.ready?(s.weak?"双指标偏弱":s.crowding?"疑似拥挤":"已达到观察门槛"):(s.days>=n?"覆盖不足":"积累中");
 const keys={ic:"排名预测力 IC",spread:"入场后强弱差",early:"入场前强弱差",dispersion:"横截面分化"};
 const render=(v,k)=>k==="ic"?fmt(v,4):pct(v,2);
 const refRows=Object.entries(keys).map(([k,label])=>{
    const v=s.ready?s[k]:null,r=ref[k]||{};
    return tr([label,`<b>${render(v,k)}</b>`,render(r.p10,k),render(r.p50,k),render(r.p90,k),
      !valid(v)?badge("积累中"):v<r.p10?badge("低于 P10","amber"):v>r.p90?badge("高于 P90","soft"):badge("P10–P90")]);
 });
 const label=group==="F"?"BTC 残差动量 · 2 多 2 空":"14 日订单流 · 3 多 3 空";
 return `<section class="panel controls">
 <div><small>观察池</small>${tab({C:"C 基准",E:"E 留任",F:"F 小币"},group,"pool")}</div>
 <div><small>未来持有期</small>${tab({1:"1 日",3:"3 日",7:"7 日"},h,"horizon")}</div>
 <div><small>滚动窗口</small>${tab({30:"30 日",90:"90 日"},n,"window")}</div></section>
 <section class="summary panel">
  ${stat("有效观测日",`${s.valid} <em>/ ${n}</em>`,readiness)}
  ${stat("样本配对率",pct(s.coverage,1),"未配对和退市样本保留在分母")}
  ${stat("多端收益",s.ready?pct(s.long,2,true):"—","强组等权")}
  ${stat("空端收益",s.ready?pct(s.short,2,true):"—","弱组等权反向")}
 </section>
 ${panel("Alpha 衰减诊断",`<div class="explain"><span>${label} · ${h} 日收益 · ${n} 日滚动均值</span>${badge(readiness,s.ready&&!s.weak?"soft":"amber")}</div>`+
 table(["指标","当前窗口","历史 P10","历史中位数","历史 P90","相对位置"],refRows)+
 sub(`历史参考 ${esc(data.reference?.first)} 至 ${esc(data.reference?.last)} · ${fmt(ref.windows,0)} 个合格滚动窗口。历史窗口有重叠。实测须覆盖 ${n} 个日历日，有效日数至少 90%，配对率至少 95%。`),
 badge("只监控 · 不调参","soft"))}
 <div class="split">${panel("逐日预测力",history.length>1?plot(history,[["ic","Rank IC",0]],"r"):
 empty("每个持有期结束后才计算排名相关性，未来收益不提前填充"))}
 ${panel("怎样判断信号变弱",`<ol class="guide">
 <li><b>预测力</b> 同一币池内比较信号排名和未来价格涨跌排名。交易日 02 时窗口均价要到 03 时后才可用。${allDepth()?"信号仍以窗口均价评估，升级后主账另按盘口记账。":""}</li>
 <li><b>疑似拥挤</b> 入场前强弱差高于历史 P90，同时入场后低于 P10。先查时延和流动性。</li>
 <li><b>复核</b> 以 1 日收益为告警口径。30 日双弱先排查，90 日两次连续月末双弱再提示人工复核。</li>
 </ol>`)}
 </div>${attribution()}${carryPanel()}${panel("最近成熟样本",table(["入场日","成熟日","覆盖","IC","入场前差","入场后差"],history.slice(-14).reverse().map(r=>
 tr([time(r.origin,"date"),time(r.day,"date"),r.paired+" / "+r.total,fmt(r.ic,4),pct(r.early,2,true),pct(r.spread,2,true)])),
 "当前持有期尚无已成熟的样本"))}`;
}
function logs(){
 const s=data.status;
 const alerts=data.alerts.map(x=>tr([time(x.opened),badge(x.closed?"已恢复":x.severity==="red"?"严重":"关注",x.closed?"soft":x.severity==="red"?"red":"amber"),esc(x.detail),time(x.closed)]));
 const alertsOpen=data.alerts.filter(z=>!z.closed).length;
 return `<div class="split">${panel("数据与进程",`<div class="rows">
 ${kv("模拟进程","<span data-phase></span>")}${kv("最近心跳",time(data.health.heartbeat))}
 ${kv("公开标记价",time(s.observed))}${kv("秒级流覆盖",s.stream?s.stream.recent+" / "+s.stream.expected+(s.stream.recent<s.stream.expected?" · REST 补充":""):"—")}${kv("最近完整日线",time(s.complete,"date"))}
 ${kv("已处理整点",time(s.last))}${kv("累计流水",s.posted==null?"—":`${fmt(s.posted,0)} 笔`)}
 ${kv("上次全量核对",`${fmt(s.journal,0)} 笔`)}
 ${kv("全量对账时间",time(s.checked))}${kv("费率二次核对",time(s.rate_checked))}
 ${kv("迟到结算",`${s.late_rates??0} 笔`)}${kv("试运行起点",time(s.start))}</div>`)}
 ${panel("通知与保护",`<div class="rows">${kv("Telegram",deliveryStatus())}
 ${kv("最近回执",time(data.delivery?.last_sent))}${kv("通知待发",fmt(data.delivery?.pending??0,0))}
 ${kv("超过 48 小时未发",fmt(data.delivery?.expired??0,0))}${kv("下次重试",data.delivery?.retry?time(data.delivery.retry):"—")}
 ${kv("独立心跳",s.watchdog?time(s.pinged):badge("未配置","amber"))}
 ${kv("实盘接口",badge("未接入","soft"))}${kv("行情来源","Binance USDⓈ-M")}
 ${allDepth()?kv("盘口与影子对照起点",depthDate()+" UTC"):""}
 ${kv("运行编号",esc(s.run))}${kv("策略版本",esc(s.version))}</div>`)}
 </div>
 ${panel("最近告警",table(["触发 UTC","状态","事件","恢复 UTC"],alerts,"尚无告警事件"),badge(`${alertsOpen} 条未恢复`,alertsOpen?"amber":"soft"))}
 ${panel("最近日报",data.report?`<div class="digest">${data.report.summary.map(a=>`<div>${esc(a)}</div>`).join("")}</div>`:empty("首份核对报告将在第一个调仓日 03:10 UTC 后生成"))}`;
}
function render(){
 const s=data?.status;
 if(!s){$("content").innerHTML=empty("模拟进程正在连接，等待首次心跳。");return;}
 $("run").textContent=s.run;
 $("foot").textContent="仅模拟 · "+s.version+" · 估值 "+time(data.live?.ts);
 $("page").textContent=pages[view];
 document.title=pages[view]+" · AI Trade Lab";
 for(const link of $("nav").querySelectorAll("a")){
    if(link.hash==="#"+view)link.setAttribute("aria-current","page");
    else link.removeAttribute("aria-current");
 }
 const old=[...document.querySelectorAll(".scroll, .selector")].map(x=>[x.scrollLeft,x.scrollTop]);
 const focus=document.activeElement;
 const target=focus?.dataset?.action;
 const key=focus?.dataset?.value;
 $("content").innerHTML=({overview,account,orders:ordersPage,alpha:alphaPage,logs})[view]();
 [...document.querySelectorAll(".scroll, .selector")].forEach((x,i)=>{if(old[i])x.scrollTo(...old[i]);});
 if(target){
  const button=[...document.querySelectorAll("[data-action]")].find(b=>b.dataset.action===target&&b.dataset.value===key);
  button?.focus({preventScroll:true});
 }
 countdown();
}
async function request(path){
 const r=await fetch(path,{cache:"no-store",signal:AbortSignal.timeout(10000)});
 if(r.status===401){location.replace("/");throw new Error("session");}
 if(!r.ok)throw new Error("http");
 return r.json();
}
async function refresh(){
 if($("leaving").open)return;
 const id=++fetchNo;
 $("update").classList.add("busy");
 try{
   const [snap,details,rows]=await Promise.all([request("/api/overview"),
     ["account","orders"].includes(view)?request("/api/book/"+book):null,
     view==="alpha"?request("/api/alpha"):[]]);
   if(id!==fetchNo)return;
   if(view==="overview")await loadNav(snap);
   if(id!==fetchNo)return;
   data=snap;extra=details;alphaRows=rows;
   lastOk=epoch=Date.now();base=data.health.now;unreachable=false;render();
 }catch{
   if(id===fetchNo){unreachable=true;countdown();}
 }finally{
   if(id===fetchNo)$("update").classList.remove("busy");
 }
}
function route(){
 const next=location.hash.slice(1);
 view=Object.hasOwn(pages,next)?next:"overview";
 window.scrollTo(0,0);
 extra=null;
 if(data)render();
 refresh();
}
$("nav").innerHTML=Object.entries(pages).map(([id,title])=>`<a href="#${id}">${icon(id,19)}<span>${title}</span></a>`).join("");
$("update").innerHTML=icon("refresh");
$("mobile-logout").innerHTML=icon("logout");
$("logout").innerHTML=icon("logout",16)+" 退出登录";
$("leaving").addEventListener("cancel",ev=>ev.preventDefault());
document.addEventListener("click",async ev=>{
 const b=ev.target.closest("[data-action]");if(!b)return;
 const {action,value}=b.dataset;
 if(action==="logout"){
   const dialog=$("leaving"),retry=$("retry-exit"),note=$("exit-note");
   if(dialog.open&&retry.disabled)return;
   if(!dialog.open)dialog.showModal();
   ++fetchNo;
   retry.disabled=true;
   note.textContent="正在退出登录…";
   try{
     const resp=await fetch("/logout",{method:"POST",signal:AbortSignal.timeout(10000)});
     if(resp.ok){location.replace("/");return;}
   }catch{/* The session cookie can only be cleared by a server response. */}
   note.textContent="退出未确认，登录可能仍然有效。请检查网络连接后重试。";
   retry.disabled=false;
   retry.focus();
   return;
 }
 if(action==="refresh"){refresh();return;}
 if(action==="detail"){book=value;location.hash="account";return;}
 if(action==="book"){book=value;extra=null;render();refresh();return;}
 if(action==="range")range=+value;
 if(action==="horizon")h=+value;
 if(action==="window")n=+value;
 if(action==="pool")group=value;
 if(action==="order-tab")activeTab=value;
 render();
});
function trackPlot(ev){
 const el=$("plot");if(!el||!plotData.length)return;
 const over=el.contains(ev.target),tracker=$("tracker"),label=$("point");
 if(!over){tracker.setAttribute("visibility","hidden");label.textContent="";return;}
 const x=new DOMPoint(ev.clientX,ev.clientY).matrixTransform(el.getScreenCTM().inverse()).x;
 const start=plotData[0].t,span=plotData.at(-1).t-start;
 const at=i=>64+660*(span>0?(plotData[i].t-start)/span:i/(plotData.length-1));
 const j=plotData.reduce((best,p,i)=>Math.abs(at(i)-x)<Math.abs(at(best)-x)?i:best,0);
 tracker.setAttribute("transform",`translate(${at(j)},0)`);
 tracker.setAttribute("visibility","visible");
 const p=plotData[j];
 label.textContent=(view==="overview"?time(p.t,"date")+" "+time(p.t,"hm")+" UTC"+(p.live?" · 浮动":""):time(p.t))+"  ·  "+(view==="account"?`主账 ${pct(p.primary,2,true)}   影子 ${pct(p.shadow,2,true)}`:view==="alpha"?"IC "+fmt(p.ic,4):names.map(k=>code[k]+" "+fmt(p[k])).join("   "));
}
document.addEventListener("pointermove",trackPlot);
document.addEventListener("pointerdown",trackPlot);
window.addEventListener("hashchange",route);
document.addEventListener("visibilitychange",()=>{if(!document.hidden)refresh();});
route();setInterval(countdown,1000);setInterval(()=>{if(!document.hidden)refresh();},15000);

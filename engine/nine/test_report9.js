/* Offline smoke test. Run with Node.js from the project root. No browser or network. */
const assert=require("node:assert/strict"),fs=require("node:fs"),vm=require("node:vm"),zlib=require("node:zlib");
const root="results/round9/";
const page=fs.readFileSync(root+"pools.html","utf8");
const encoded=page.match(/<script id="data9" type="application\/json">([\s\S]*?)<\/script>/)[1];
const data=JSON.parse(encoded),code=page.match(/<script>\n([\s\S]*?)<\/script>/)[1];
const nodes={},hooks={};
function element(id){
 return {id,innerHTML:"",textContent:"",value:"",clientWidth:660,children:[],listeners:{},
  setAttribute(k,v){this[k]=v},appendChild(o){this.children.push(o)},addEventListener(k,v){this.listeners[k]=v}};
}
for(const match of page.matchAll(/ id="([\w-]+)"/g)){assert(!nodes[match[1]]);nodes[match[1]]=element(match[1])}
nodes.start.value=48;
nodes.data9.textContent=encoded;
const document={getElementById:k=>nodes[k],createElement:k=>element(k)};
const window={addEventListener:(k,v)=>hooks[k]=v};
vm.runInNewContext(code,{document,window});
assert.equal(nodes.pool.children.length,13);
assert.equal(nodes.rate.textContent,"25.96%");
assert.match(nodes.uncertainty.textContent,/区间包含零/);
let views=0;
for(const pool of Object.keys(data.pools))for(const rule of Object.keys(data.rules)){
 for(const fund of Object.keys(data.funds))for(const period of Object.keys(data.periods)){
  for(const [k,v] of Object.entries({pool,rule,fund,period}))nodes[k].value=v;
  nodes.period.listeners.change();
  const v=data.curves[pool+"_"+rule+"/"+fund][period];
  assert.equal(nodes.rate.textContent,(v.cagr/1000).toFixed(2)+"%");
  assert.equal(nodes.draw.textContent,(v.dd/1000).toFixed(2)+"%");
  for(const width of [260,425,910]){
   nodes.nav.clientWidth=nodes.restart.clientWidth=width;
   hooks.resize();
   for(const k of ["nav","restart"]){
    const text=nodes[k].innerHTML;
    assert.equal((text.match(/polyline/g)||[]).length,2);
    assert.ok(!/NaN|undefined|Infinity/.test(text));
    for(const match of text.matchAll(/points="([^"]+)"/g)){
     for(const pair of match[1].split(" ")){
      const [x,y]=pair.split(",").map(Number);
      assert.ok(x>0 && x<width && y>0 && y<250);
     }
    }
   }
  }
  for(const i of [0,24,48]){
   nodes.start.value=i;
   nodes.start.listeners.input();
   assert.ok(nodes.readout.textContent.includes(data.starts[i].slice(0,7)));
  }
  assert.equal((nodes.stress.innerHTML.match(/<tr/g)||[]).length,4);
  assert.equal((nodes.compare.innerHTML.match(/data-focus/g)||[]).length,1);
  views++;
 }
}
const rows=zlib.gunzipSync(fs.readFileSync(root+"admissions.csv.gz")).toString().trim().split("\n");
const cols=rows.shift().split(",");
const days={};
for(const line of rows){
 const x=line.split(","),get=k=>x[cols.indexOf(k)];
 if(Number(get("rank"))<=30)continue;
 const date=get("signal");
 const v=days[date]??={prior:[],swap:[],extra:[]};
 const symbol=get("symbol");
 if(Number(get("rank"))<=36)v.prior.push(symbol);
 if(Number(get("rank"))>36 && get("in_hot")==="True")v.extra.push(symbol);
 if(get("in_replace")==="True")v.swap.push(symbol);
}
for(const [date,day] of Object.entries(days)){
 nodes.date.value=date;
 nodes.date.listeners.change();
 for(const [k,values] of Object.entries(day)){
  const observed=Array.from(nodes[k].innerHTML.matchAll(/<b>([^<>]+)<\/b>/g),r=>r[1]);
  assert.deepEqual(observed.sort(),values.sort());
 }
}
assert.equal(views,312);
assert.equal(Object.keys(days).length,2186);
console.log("Passed",views,"views, three widths, and",Object.keys(days).length,"selection dates.");

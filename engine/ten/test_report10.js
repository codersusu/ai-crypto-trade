/* Run the offline report logic for all combinations. No network or browser required. */
const assert=require("node:assert/strict"),fs=require("node:fs"),vm=require("node:vm");
const page=fs.readFileSync("results/round10/portfolio.html","utf8");
const encoded=page.match(/<script id="data10" type="application\/json">([\s\S]*?)<\/script>/)[1];
const data=JSON.parse(encoded),code=page.match(/<script>\n([\s\S]*?)<\/script>/)[1];
const nodes={},hooks={};
function element(id){
 return {id,innerHTML:"",textContent:"",value:"",clientWidth:660,children:[],listeners:{},
  appendChild(o){this.children.push(o)},addEventListener(k,v){this.listeners[k]=v}};
}
for(const match of page.matchAll(/ id="([\w-]+)"/g)){assert(!nodes[match[1]]);nodes[match[1]]=element(match[1])}
Object.assign(nodes.data10,{textContent:encoded});
for(const [k,v] of Object.entries({focus:"48",stage:"forward",fund:"base",period:"whole",measure:"nav"}))nodes[k].value=v;
const document={getElementById:k=>nodes[k],createElement:k=>element(k)};
const window={addEventListener:(k,v)=>hooks[k]=v};
vm.runInNewContext(code,{document,window});
assert.equal(nodes.strategy.children.length,48);
assert.equal(nodes.annual.textContent,"40.83%");
assert.equal(nodes.loss.textContent,"27.80%");
assert.match(nodes.delta.textContent,/区间为/);
assert.match(nodes.manager.innerHTML,/50.50%/);
assert.ok(!page.match(/<script[^>]* src=|<link |fetch\(|<iframe |<form /));
let count=0;
for(const n of Object.keys(data.series))for(const p of ["whole","late"])for(const f of ["base","cap","none"]){
 const r=data.series[n][f][p];
 for(const [k,v] of Object.entries({strategy:n,period:p,fund:f}))nodes[k].value=v;
 nodes.strategy.listeners.change();
 assert.equal(nodes.annual.textContent,(r.cagr/10000000).toFixed(2)+"%");
 assert.equal(nodes.loss.textContent,(r.maxdd/10000000).toFixed(2)+"%");
 assert.equal(nodes.gross.textContent,(r.gross/10000000).toFixed(2)+"%");
 assert.ok(nodes.stress.innerHTML.includes(r.pair+" 天"));
 assert.ok(nodes.stress.innerHTML.includes(r.all+" 天"));
 assert.ok(nodes.refName.textContent===(n==="replace_limit"?"核心 A":"主线 C"));
 assert.equal(data.series[n][f].roll.length,49);
 for(const width of [250,390,800]){
   nodes.history.clientWidth=nodes.restarts.clientWidth=width;
   for(const measure of ["nav","dd"]){
    nodes.measure.value=measure;
    hooks.resize();
    for(const k of ["history","restarts"]){
      const html=nodes[k].innerHTML;
      assert.equal((html.match(/polyline/g)||[]).length,2);
      assert.ok(!/NaN|undefined|Infinity/.test(html),n);
      for(const [,pts] of html.matchAll(/points="([^"]+)"/g))for(const pt of pts.split(" ")){
       const [x,y]=pt.split(",").map(Number);
       assert(x>=0&&x<=width&&y>=0&&y<=(k==="restarts"?196:242));
      }
    }
    count++;
   }
 }
 for(const i of [0,19,48]){
   nodes.focus.value=i;nodes.focus.listeners.input();
   assert.ok(nodes.cohort.textContent.includes((data.series[n][f].roll[i]/10000000).toFixed(2)+"%"));
 }
}
for(const stage of ["pair2","late","forward"]){
 nodes.stage.value=stage;nodes.stage.listeners.change();
 assert.ok(nodes.manager.innerHTML.includes((data.manager[stage][2][0]/10000000).toFixed(2)+"%"));
}
console.log("Passed",count,"responsive chart states, 288 paired windows, 3 manager periods");

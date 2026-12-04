/* Dependency-free 3D orthographic replay. No simulated data. */
"use strict";
const $ = id => document.getElementById(id);
let header = null, frames = [], index = 0, timer = null, poll = null;
let yaw = -0.18, pitch = 0.30, dragging = null, hitNodes = [], hitEdges = [];
let generation = 0, selected = null, following = false;
const clamp = x => Math.max(0, Math.min(1, x));
function stopPlay() { if(timer !== null) clearInterval(timer); timer=null; $("play").textContent="Play"; }
function disconnect() { generation++; if(poll !== null) clearTimeout(poll); poll=null; following=false; }
function parse(text) {
  const lines=text.split("\n"); lines.pop();
  const rows=lines.filter(x=>x.trim()).map(x=>JSON.parse(x));
  const h=rows.shift();
  if(!h || h.type!=="header" || h.schema!=="dpsn/1") throw Error("Invalid DPSN/1 recording");
  const fs=rows.filter(r=>r.type==="frame");
  const events=rows.filter(r=>r.type==="event");
  const n=h.graph.nodes.length,e=h.graph.edges.length;
  const ids=new Set(h.graph.nodes.map(x=>x.id));
  if(ids.size!==n || h.graph.edges.some(x=>!ids.has(x.source)||!ids.has(x.target))) throw Error("Invalid graph");
  for(const [i,f] of fs.entries()){
    if(!Number.isInteger(f.step) || (i && f.step<=fs[i-1].step)) throw Error("Invalid step order");
    for(const k of ["weight","gradient","delta","activation"]){
      const v=f[k]; if(v===null && f.step===0 && ["gradient","delta"].includes(k)) continue;
      if(!Array.isArray(v)||v.length!==(k==="activation"?n:e)||v.some(x=>!Number.isFinite(x))) throw Error("Invalid "+k+" vector");
    }
  }
  return {h,fs,events};
}
function load(text, follow=false) {
  const {h,fs,events}=parse(text);
  header=h;frames=fs;
  index=follow?Math.max(0,frames.length-1):Math.min(index,Math.max(0,frames.length-1));
  $("status").textContent=frames.length+" recorded frames"+(follow?" · following":"")+
    (events.length?" · EVENT: "+events.at(-1).name+" at step "+events.at(-1).step:"");
  render();
}
function setup(canvas){
  const rect=canvas.getBoundingClientRect(),dpr=window.devicePixelRatio||1;
  canvas.width=Math.max(1,Math.round(rect.width*dpr));canvas.height=Math.max(1,Math.round(rect.height*dpr));
  const c=canvas.getContext("2d");c.setTransform(dpr,0,0,dpr,0,0);
  return {c,w:rect.width,h:rect.height};
}
function render(){
  const {c,w,h}=setup($("graph"));hitNodes=[];hitEdges=[];
  if(!header||!frames.length){c.fillStyle="#aebccc";c.fillText("No recorded frames",20,30);return;}
  const f=frames[index],g=header.graph,mode=$("mode").value,sc=header.scales[mode],as=header.scales.activation;
  const maxX=Math.max(...g.nodes.map(n=>n.xyz[0])), center=maxX/2;
  const factor=Math.min((w-60)/(maxX+3),(h-50)/4);
  const positions=new Map();
  g.nodes.forEach((n,i)=>{
    const [x0,y,z]=n.xyz,x=x0-center;
    const X=Math.cos(yaw)*x+Math.sin(yaw)*z;
    const Z=-Math.sin(yaw)*x+Math.cos(yaw)*z;
    const Y=Math.cos(pitch)*y-Math.sin(pitch)*Z;
    positions.set(n.id,{x:w/2+X*factor,y:h/2-Y*factor,
      depth:Math.sin(pitch)*y+Math.cos(pitch)*Z,n,i});
  });
  const vals=f[mode],available=vals!==null;
  const sorted=g.edges.map((e,i)=>({e,i,a:positions.get(e.source),b:positions.get(e.target)}))
    .sort((x,y)=>x.a.depth+x.b.depth-y.a.depth-y.b.depth);
  for(const {e,i,a,b} of sorted){
    const v=available?vals[i]:0,u=clamp(Math.abs(v)/sc);
    c.strokeStyle=available?(v>=0?"rgba(56,189,248,":"rgba(251,113,133,")+(0.06+0.84*u)+")":"rgba(148,163,184,.08)";
    c.lineWidth=.4+3.5*u;
    if(selected?.kind==="edge"&&selected.id===e.id){c.strokeStyle="#ffffff";c.lineWidth=3;}
    c.beginPath();c.moveTo(a.x,a.y);c.lineTo(b.x,b.y);c.stroke();
    hitEdges.push({e,i,a,b});
  }
  for(const p of [...positions.values()].sort((a,b)=>a.depth-b.depth)){
    const a=clamp(Math.abs(f.activation[p.i])/as),r=p.n.kind==="bias"?5:4+7*a;
    c.beginPath();c.arc(p.x,p.y,r,0,Math.PI*2);
    c.fillStyle=p.n.kind==="bias"?"#94a3b8":"#fbbf24";c.globalAlpha=.4+.6*a;c.fill();c.globalAlpha=1;
    c.strokeStyle=selected?.kind==="node"&&selected.id===p.n.id?"#ffffff":"#101820";c.lineWidth=1.5;c.stroke();
    c.fillStyle="#dbeafe";c.font="10px system-ui";c.fillText(p.n.label,p.x+8,p.y-5);
    hitNodes.push({...p,r});
  }
  $("time").max=frames.length-1;$("time").value=index;
  $("step").textContent=f.step.toLocaleString();
  $("acc").textContent=(100*f.metrics.eval_accuracy).toFixed(1)+"%";
  $("loss").textContent=f.metrics.eval_loss.toFixed(4);
  $("train").textContent=f.metrics.train_loss_pre===null?"—":f.metrics.train_loss_pre.toFixed(4);
  $("scale").textContent="Fixed "+mode+" scale: ±"+sc+" · "+
    (available?"saturated "+vals.filter(v=>Math.abs(v)>sc).length+"/"+vals.length:"unavailable at initialization");
  const m=header.metadata;$("meta").textContent=m.experiment+" · seed "+m.seed+" · "+g.edges.length+" parameters · "+m.optimizer+" · "+m.device;
  if(selected){
    const i=selected.kind==="edge"?g.edges.findIndex(e=>e.id===selected.id):g.nodes.findIndex(n=>n.id===selected.id);
    $("selection").textContent=i<0?"Selection not in this graph":selected.id+" = "+
      (selected.kind==="edge"?(available?vals[i].toExponential(5):"unavailable"):f.activation[i].toExponential(5));
  }
  drawChart(f);
}
function drawChart(f){
  const {c,w,h}=setup($("chart")),x0=40,y0=h-24,dx=w-50,dy=h-42;
  const last=Math.max(1,frames.at(-1).step);
  c.font="10px system-ui";c.fillStyle="#aebccc";
  for(const a of [0,.25,.5,.75,1]){
    const y=y0-dy*a;c.strokeStyle="#344552";c.lineWidth=1;c.beginPath();c.moveTo(x0,y);c.lineTo(w-10,y);c.stroke();c.fillText(a.toFixed(2),5,y+4);
  }
  c.strokeStyle="#2dd4bf";c.lineWidth=2;c.beginPath();
  frames.forEach((r,i)=>{const x=x0+dx*r.step/last,y=y0-dy*r.metrics.eval_accuracy;i?c.lineTo(x,y):c.moveTo(x,y);});c.stroke();
  const x=x0+dx*f.step/last;c.strokeStyle="#e2e8f0";c.setLineDash([3,4]);c.beginPath();c.moveTo(x,10);c.lineTo(x,y0);c.stroke();c.setLineDash([]);
  c.fillText("0",x0,y0+15);c.fillText(String(last),Math.max(x0,w-45),y0+15);
}
$("file").onchange=async e=>{
  disconnect();stopPlay();index=0;selected=null;
  try{const file=e.target.files[0];if(file)load(await file.text());}catch(err){$("status").textContent=err.message;}
};
$("live").onclick=()=>{
  disconnect();stopPlay();following=true;const id=generation;
  const refresh=async()=>{
    if(id!==generation)return;
    try{
      const response=await fetch($("path").value,{cache:"no-store"});
      if(!response.ok)throw Error("HTTP "+response.status);
      const text=await response.text();if(id!==generation)return;
      load(text,following);
    }catch(err){if(id===generation)$("status").textContent="Live: "+err.message;}
    if(id===generation)poll=setTimeout(refresh,1000);
  };refresh();
};
$("disconnect").onclick=()=>{disconnect();$("status").textContent="Disconnected; retained recorded frames."};
function seek(i){following=false;index=Math.max(0,Math.min(frames.length-1,i));render();}
$("time").oninput=e=>{stopPlay();seek(Number(e.target.value));};
$("back").onclick=()=>{stopPlay();seek(index-1);};
$("forward").onclick=()=>{stopPlay();seek(index+1);};
$("mode").onchange=render;
$("speed").onchange=stopPlay;
$("play").onclick=()=>{
  if(timer!==null){stopPlay();return;}if(!frames.length)return;
  following=false;if(index>=frames.length-1)index=0;render();$("play").textContent="Pause";
  timer=setInterval(()=>{if(index>=frames.length-1){stopPlay();return;}seek(index+1);},Number($("speed").value));
};
const canvas=$("graph");
canvas.addEventListener("pointerdown",e=>{dragging={x:e.clientX,y:e.clientY,total:0};canvas.setPointerCapture(e.pointerId);});
canvas.addEventListener("pointermove",e=>{if(!dragging)return;const dx=e.clientX-dragging.x,dy=e.clientY-dragging.y;dragging.total+=Math.abs(dx)+Math.abs(dy);if(dragging.total>3){yaw+=dx*.008;pitch=Math.max(-1.3,Math.min(1.3,pitch+dy*.008));render();}dragging.x=e.clientX;dragging.y=e.clientY;});
canvas.addEventListener("pointerup",e=>{
  if(dragging&&dragging.total<=3){
    const r=canvas.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;
    const node=[...hitNodes].reverse().find(p=>Math.hypot(p.x-x,p.y-y)<p.r+4);
    if(node)selected={kind:"node",id:node.n.id};
    else{
      let best=null,distance=7;
      for(const {e,a,b} of hitEdges){
        const dx=b.x-a.x,dy=b.y-a.y,t=clamp(((x-a.x)*dx+(y-a.y)*dy)/(dx*dx+dy*dy||1));
        const d=Math.hypot(x-a.x-t*dx,y-a.y-t*dy);
        if(d<distance){distance=d;best=e;}
      }
      selected=best?{kind:"edge",id:best.id}:null;
      if(!selected)$("selection").textContent="Click a node or edge to inspect its recorded value.";
    }render();
  }dragging=null;
});
canvas.addEventListener("pointercancel",()=>{dragging=null;});
window.addEventListener("resize",render);render();

"use strict";
const el = id => document.getElementById(id);
let current, uploaded, options;

function color(value) {
  return `hsl(${225 - 205 * Math.max(0, Math.min(1, value))} 68% 50%)`;
}
function range(values) {
  return [Math.min(...values), Math.max(...values)];
}
function map(id, values, observed, fixed) {
  const canvas = el(id), c = canvas.getContext("2d"), [lo,hi] = fixed || range(values);
  c.clearRect(0,0,canvas.width,canvas.height);
  const size = Math.min(canvas.width,canvas.height)/10;
  values.forEach((v,i) => {
    const x = Math.floor(i/10)*size, y=(9-i%10)*size;
    c.fillStyle=color((v-lo)/(hi-lo || 1)); c.fillRect(x,y,size,size);
    if(observed.includes(i)){c.strokeStyle="#fff";c.strokeRect(x+2,y+2,size-4,size-4);}
  });
  el(id+"-range").textContent=`${lo.toFixed(3)} to ${hi.toFixed(3)} m/s`;
}
function line(id,x,y,lo=null,hi=null) {
  const canvas=el(id),c=canvas.getContext("2d");
  c.clearRect(0,0,canvas.width,canvas.height);
  const [xmin,xmax]=range(x), [ymin,ymax]=range(lo ? [...y,...lo,...hi] : y);
  const a=i=>56+(x[i]-xmin)/(xmax-xmin||1)*(canvas.width-75);
  const b=v=>canvas.height-36-(v-ymin)/(ymax-ymin||1)*(canvas.height-58);
  if(lo){
    c.beginPath();lo.forEach((v,i)=>i?c.lineTo(a(i),b(v)):c.moveTo(a(i),b(v)));
    for(let i=hi.length-1;i>=0;i--)c.lineTo(a(i),b(hi[i]));
    c.fillStyle="#c9e0f2";c.fill();
  }
  c.beginPath();y.forEach((v,i)=>i?c.lineTo(a(i),b(v)):c.moveTo(a(i),b(v)));
  c.strokeStyle="#105083";c.lineWidth=2;c.stroke();
  c.fillStyle="#273d53";c.font="13px system-ui";
  c.fillText(ymax.toPrecision(3),1,24);c.fillText(ymin.toPrecision(3),1,canvas.height-36);
  c.fillText(xmin.toPrecision(3),56,canvas.height-12);c.fillText(xmax.toPrecision(3),canvas.width-65,canvas.height-12);
}
function render() {
  const j=+el("sensor").value, t=+el("time").value, member=+el("member").value;
  const traces=member<0 ? current.mean : current.samples[member];
  const steps=current.times.slice(0,current.acf[j].length).map(x=>x-current.times[0]);
  el("timestamp").value=current.times[t].toFixed(3)+" s";
  map("field",traces.map(x=>x[t]),current.observed_sensor_ids);
  map("sigma",current.sigma,[],[0,Math.max(...current.sigma)]);
  line("trace",current.times,traces[j],current.lower90[j],current.upper90[j]);
  line("psd",current.frequency_hz,current.psd[j].map(x=>Math.log10(Math.max(x,1e-14))));
  line("acf",steps,current.acf[j]);
}
function correlation() {
  const canvas=el("corr"), c=canvas.getContext("2d"), size=canvas.height/100;
  current.correlation.forEach((row,i)=>row.forEach((v,j)=>{
    c.fillStyle=color((v+1)/2);c.fillRect(j*size,i*size,size+0.15,size+0.15);
  }));
}
function post(endpoint) {
  return fetch(`/${endpoint}?${options}`,{
    method:"POST",headers:{"Content-Type":"application/octet-stream"},body:uploaded
  }).then(async r=>{if(!r.ok) throw Error(await r.text());return r;});
}
async function reconstruct(bytes) {
  const form=el("form");
  el("download").disabled=true;
  el("result").hidden=true;
  form.querySelectorAll("button").forEach(b=>b.disabled=true);
  try {
    uploaded=bytes;
    options=new URLSearchParams({seed:el("seed").value,pairs:el("pairs").value});
    el("status").textContent="Reconstructing locally…";
    current=await (await post("predict")).json();
    el("sensor").replaceChildren(...current.xyz.map((_,i)=>new Option(`Sensor ${i}`,i)));
    el("sensor").value=current.withheld_sensor_ids[0];
    el("member").replaceChildren(new Option("Conditional mean",-1),
      ...(current.samples||[]).map((_,i)=>new Option(`Draw ${i+1}`,i)));
    el("result").hidden=false; render(); correlation();
    el("provenance").textContent=`Model SHA-256 ${current.model_sha256} · input SHA-256 ${current.input_sha256} · seed ${current.seed} · interval scale ${current.calibration_multiplier}`;
    el("status").textContent="Reconstructed 60 withheld histories. The observation file stayed on this computer.";
  } catch(e) {
    current=null; el("status").textContent=e.message;
  } finally {
    form.querySelectorAll("button").forEach(b=>b.disabled=false);
    el("download").disabled=!current;
  }
}
el("form").addEventListener("submit",e=>{
  e.preventDefault();
  const f=el("file").files[0];
  if(f) reconstruct(f); else el("status").textContent="Choose an observation file.";
});
el("example").addEventListener("click",async()=>{
  if(!el("form").reportValidity()) return;
  try {
    const r=await fetch("/example");
    if(!r.ok)throw Error("Start the app with --example to enable the bundled fixture.");
    await reconstruct(await r.arrayBuffer());
  } catch(e) {el("status").textContent=e.message;}
});
el("download").addEventListener("click",async()=>{
  try {
    const url=URL.createObjectURL(await (await post("download")).blob()),a=document.createElement("a");
    a.href=url;a.download="windvision-reconstruction.npz";a.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  } catch(e){el("status").textContent=e.message;}
});
["sensor","time","member"].forEach(id=>el(id).addEventListener("input",render));

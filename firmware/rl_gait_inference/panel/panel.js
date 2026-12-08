"use strict";

const $ = id => document.getElementById(id);
const servos = [
  {ch:4, name:"中央转向", pin:26, span:40, x:.577, y:.089, color:"#f2c572"},
  {ch:2, name:"右上腿", pin:13, span:60, x:.3455, y:.4655, color:"#8acdec"},
  {ch:0, name:"左上腿", pin:14, span:60, x:.601, y:.4869, color:"#89e1bc"},
  {ch:1, name:"左膝", pin:27, span:60, x:.6133, y:.6453, color:"#c9b3ff"},
  {ch:3, name:"右膝", pin:12, span:60, x:.3715, y:.6163, color:"#f4ab9d"}
];
let port, reader, writer, active = false, closing = false, opening = false;
let pumpBusy = false, pumpJob, lastPing = 0, lastFrame = 0, openedAt = 0, helloAt = 0;
let snapshot = null;
let stanceCenters = null, pendingCommand = null;
let walkAvailable = false, walkState = "idle", tiltConfigurable = false;
const tiltInput = $("tilt-limit");
const walking = () => ["arming","running","ending"].includes(walkState);
const desired = new Map();
const encoder = new TextEncoder();

for (const s of servos) {
  const row = document.createElement("div");
  row.className = "row";
  row.style.setProperty("--tone",s.color);
  row.innerHTML = '<span class="anchor" id="end'+s.ch+'"></span><div class="rowtitle"><span class="dot">CH'+s.ch+'</span><label for="ch'+s.ch+'">'+s.name+'</label><output id="val'+s.ch+'">1500 <small>µs</small></output></div><input disabled id="ch'+s.ch+'" type="range" min="'+(1500-s.span)+'" max="'+(1500+s.span)+'" value="1500" step="1"><div class="rowmeta"><span>GPIO '+s.pin+'</span><span id="ack'+s.ch+'">未输出</span><span id="range'+s.ch+'">'+(1500-s.span)+'–'+(1500+s.span)+' µs</span></div>';
  $("channels").append(row);
  const slider = $("ch"+s.ch);
  slider.oninput = () => {
    if (!active || closing || walking()) return;
    if (walkState==="held") setWalkState("idle","已连接 · 手动调节脉宽");
    desired.set(s.ch,Number(slider.value));
    $("val"+s.ch).innerHTML = slider.value+' <small>µs</small>';
  };
}
function wires() {
  const base = $("work").getBoundingClientRect(), img = $("robot").getBoundingClientRect();
  if (!img.width) return;
  $("wires").innerHTML = servos.map(s=>{
    const end = $("end"+s.ch).getBoundingClientRect();
    const x=img.left-base.left+img.width*s.x, y=img.top-base.top+img.height*s.y;
    const ex=end.left-base.left, ey=end.top-base.top;
    const bend=Math.max(x+8,ex-(ex-x)*.25);
    return '<path fill="none" stroke="'+s.color+'" stroke-opacity=".8" d="M'+x+' '+y+' L'+bend+' '+y+' L'+ex+' '+ey+'"/><circle cx="'+x+'" cy="'+y+'" r="4" fill="'+s.color+'" stroke="#162023"/><circle cx="'+ex+'" cy="'+ey+'" r="3" fill="'+s.color+'"/>';
  }).join("");
}
new ResizeObserver(wires).observe($("work"));
$("robot").addEventListener("load",wires);
window.addEventListener("resize",wires);

function setRanges(bounds) {
  for (const s of servos) {
    const input = $("ch"+s.ch);
    input.min = bounds[2*s.ch];
    input.max = bounds[2*s.ch+1];
    $("range"+s.ch).textContent = input.min+"–"+input.max+" µs";
  }
}
function showTarget(ch, us) {
  $("ch"+ch).value = us;
  $("val"+ch).innerHTML = us+' <small>µs</small>';
}
function controls(on) {
  active = on;
  for (const s of servos) {
    $("ch"+s.ch).disabled = !on || walking();
    if (!on) {
      showTarget(s.ch, stanceCenters?.[s.ch] ?? 1500);
      $("ack"+s.ch).textContent = "未输出";
    }
  }
  $("stop").disabled = !on;
  $("stand").disabled = !on || stanceCenters===null || walking();
  tiltInput.disabled = !on || !tiltConfigurable || walking();
  $("walk").disabled = !on || !walkAvailable || walking() || (tiltConfigurable && !tiltInput.checkValidity());
  $("finish").disabled = !on || !walkAvailable || !walking() || walkState==="ending";
}
function setWalkState(state,message) {
  walkState=state;
  controls(active);
  $("state").textContent=message;
}
function instruments() {
  const elapsed = Math.max(0,performance.now()-lastFrame);
  const d = snapshot;
  const age = i => d && d[i]>=0 ? Math.round(d[i]+elapsed) : null;
  const aq=age(6), ag=age(7);
  const q=active && aq!==null && aq<=250, g=active && ag!==null && ag<=250;
  const deg=180/Math.PI;
  const pitch=q?Math.atan2(d[8],Math.hypot(d[9],d[10]))*deg:0;
  const roll=q?Math.atan2(d[9],-d[10])*deg:0;
  for (const [id,v] of [["pitch",pitch],["roll",roll],["yaw",d?.[11]],["tilt",d?.[12]]])
    $(id).textContent=q?v.toFixed(1)+"°":"—";
  $("sky").style.transform="rotate("+roll+"deg) translateY("+Math.max(-40,Math.min(40,-pitch))+"px)";
  $("sky").style.opacity=q?"1":".25";
  $("noatt").textContent=q?"":"等待姿态";
  $("att").setAttribute("aria-label",q?"前倾 "+pitch.toFixed(1)+" 度，左倾 "+roll.toFixed(1)+" 度":"等待姿态");
  $("rates").textContent=["X","Y","Z"].map((axis,i)=>axis+" "+(g?(d[13+i]*deg).toFixed(1):"—")).join("　");
  $("ages").textContent="姿态 "+(aq===null?"—":aq+" ms")+"　陀螺仪 "+(ag===null?"—":ag+" ms");
  $("fresh").textContent=!active?"等待串口数据":q&&g?"实时 · 5 Hz":q?"姿态有效 · 等待陀螺仪":"等待有效姿态数据";
}

const send = line => writer.write(encoder.encode(line+"\n"));
async function disconnect(reason) {
  if (closing) return;
  closing=true;
  clearInterval(pumpJob);
  controls(false);
  desired.clear();
  pendingCommand=null;
  walkState="idle";
  snapshot=null;
  instruments();
  $("state").textContent=reason;
  $("connect").disabled=true;
  // An in-flight frame precedes x on the same writer. The pump cannot queue more.
  try { if (writer) await send("x"); } catch {}
  try { if (reader) await reader.cancel(); } catch {}
  try { writer?.releaseLock(); } catch {}
  writer=null;
  try { await port?.close(); } catch {}
  port=null;
  $("connect").disabled=false;
  $("connect").textContent="连接串口";
  opening=closing=false;
}
function handleLine(line) {
  if (closing) return;
  if (!active && line.startsWith("[PANEL] LIMITS ")) {
    const bounds = line.slice("[PANEL] LIMITS ".length).trim().split(/\s+/).map(Number);
    if (bounds.length!==10 || !bounds.every(Number.isInteger) ||
        !servos.every(({ch}) => bounds[2*ch]>=500 && bounds[2*ch]<1500 &&
                                 bounds[2*ch+1]>1500 && bounds[2*ch+1]<=2500)) {
      void disconnect("固件脉宽范围无效"); return;
    }
    setRanges(bounds);
    return;
  }
  if (!active && line.startsWith("[PANEL] CENTERS ")) {
    const centers = line.slice("[PANEL] CENTERS ".length).trim().split(/\s+/).map(Number);
    const valid = centers.length===servos.length && servos.every(({ch}) => {
      const input = $("ch"+ch);
      return Number.isInteger(centers[ch]) && centers[ch]>=Number(input.min) && centers[ch]<=Number(input.max);
    });
    if (!valid) {void disconnect("固件默认姿势超出脉宽范围");return;}
    stanceCenters=centers;
    for (const s of servos) showTarget(s.ch, centers[s.ch]);
    return;
  }
  if (!active && line==="[PANEL] WALK AVAILABLE") {
    walkAvailable=true;
    return;
  }
  const tiltRange = !active && line.match(/^\[PANEL\] WALK TILT RANGE (\d+) (\d+)$/);
  if (tiltRange) {
    const [,min,max] = tiltRange;
    tiltInput.min=min;
    tiltInput.max=max;
    tiltInput.value=min;
    tiltConfigurable=true;
    return;
  }
  if (line==="[PANEL] READY 1") {
    controls(true); lastFrame=performance.now(); opening=false;
    $("connect").disabled=false; $("connect").textContent="断开串口";
    $("state").textContent="已连接 · 拖动滑块启用对应通道";
    return;
  }
  if (active && (line.startsWith("[MODE] -> OFF") || line==="[PANEL] CLOSED" || line==="[PANEL] INVALID")) {
    void disconnect(line.includes("tilt limit") ? "超过倾角保护阈值，已撤销 PWM" : "固件已结束面板控制，重新连接可继续"); return;
  }
  if (active && line.startsWith("[PANEL] WALK ")) {
    if (line==="[PANEL] WALK ARM" && walkState!=="ending") setWalkState("arming","正在进入预弯姿势");
    if (line==="[PANEL] WALK RUN" && walkState!=="ending") setWalkState("running","正在运行悬空步态");
    if (line==="[PANEL] WALK HOLD") setWalkState("held","步态已结束 · 保持当前姿势");
    if (line==="[PANEL] WALK TILT INVALID") setWalkState("idle","固件拒绝了倾角阈值，请输入 15°–60° 的整数");
    if (line==="[PANEL] WALK BLOCKED") setWalkState("idle","步态未启动 · 确认机身直立且 IMU 数据正常");
    return;
  }
  if (!active || !line.startsWith("[PANEL] DATA ")) return;
  const d=line.slice(13).trim().split(/\s+/).map(Number);
  if (d.length!==16 || !d.every(Number.isFinite)) return;
  snapshot=d; lastFrame=performance.now();
  for (const s of servos) {
    const enabled = (d[0] & (1 << s.ch)) !== 0;
    $("ack"+s.ch).textContent=enabled?"固件指令 "+d[1+s.ch]+" µs":"未输出";
    if (enabled && (walking() || walkState==="held")) showTarget(s.ch,d[1+s.ch]);
  }
  instruments();
}
async function listen(r) {
  let buffer=""; const decoder=new TextDecoder();
  let ended=false;
  try {
    while(true) {
      const part=await r.read();
      if(part.done) break;
      buffer+=decoder.decode(part.value,{stream:true});
      const lines=buffer.split("\n"); buffer=lines.pop().slice(-4096);
      for(const line of lines) handleLine(line.trim());
    }
    ended=true;
  } catch { ended=true; }
  finally { r.releaseLock(); if(reader===r) reader=null; }
  if(ended && !closing) void disconnect("串口连接已断开");
}
async function pump() {
  if (pumpBusy || closing || !writer) return;
  pumpBusy=true;
  try {
    const now=performance.now();
    if (!active) {
      if(now-openedAt>7000) {void disconnect("未收到面板固件应答，请核对烧录版本及端口");return;}
      if(now-helloAt>850){helloAt=now;await send("panel open");}
      return;
    }
    if(now-lastFrame>1100){void disconnect("遥测超时，已停止发送目标");return;}
    if(now-lastPing>200){lastPing=now;await send("panel ping");}
    if (pendingCommand!==null) {
      const command=pendingCommand;
      pendingCommand=null;
      await send(command);
    }
    for(const [ch,us] of desired) {
      if(closing || !active) break;
      desired.delete(ch); await send("panel set "+ch+" "+us);
    }
  } catch { if(!closing) void disconnect("串口写入失败"); }
  finally {pumpBusy=false;}
}
$("connect").onclick=async()=>{
  if (active) {await disconnect("串口已断开");return;}
  if(opening||closing) return;
  if(!navigator.serial){$("state").textContent="请用 Windows 版 Edge 或 Chrome 打开本页面";return;}
  opening=true; $("connect").disabled=true;
  try {
    const picked=await navigator.serial.requestPort();
    await picked.open({baudRate:115200,flowControl:"none"});
    // V1 firmware only sends READY and uses the original observation limits.
    const fallback = [];
    for (const s of servos) {
      fallback[2*s.ch] = 1500-s.span;
      fallback[2*s.ch+1] = 1500+s.span;
    }
    setRanges(fallback);
    stanceCenters=null;
    walkAvailable=false;
    tiltConfigurable=false;
    tiltInput.value=15;
    walkState="idle";
    controls(false);
    port=picked;
    await port.setSignals({dataTerminalReady:false,requestToSend:false});
    writer=port.writable.getWriter();reader=port.readable.getReader();
    void listen(reader);
    $("state").textContent="正在核对面板固件…";
    await send("x");
    openedAt=performance.now();helloAt=-Infinity;lastPing=0;
    pumpJob=setInterval(pump,50);
  } catch(e){await disconnect(e.name==="NotFoundError"?"未选择串口":"无法打开串口，请关闭 VS Code 串口监视器。"+e.message);}
};
$("stand").onclick=()=>{
  if (!active || closing || stanceCenters===null || walking()) return;
  desired.clear();
  setWalkState("idle","正在进入预弯姿势");
  pendingCommand="panel stand";
  for (const s of servos) showTarget(s.ch, stanceCenters[s.ch]);
};
tiltInput.oninput=()=>controls(active);
$("walk").onclick=()=>{
  if (!active || closing || $("walk").disabled) return;
  desired.clear();
  pendingCommand=tiltConfigurable ? "panel walk "+tiltInput.valueAsNumber : "panel walk";
  setWalkState("arming","正在进入预弯姿势");
};
$("finish").onclick=()=>{
  if (!active || closing || !walking() || walkState==="ending") return;
  if (pendingCommand?.startsWith("panel walk")) {
    pendingCommand=null;
    setWalkState("idle","已取消步态启动");
    return;
  }
  pendingCommand="panel finish";
  setWalkState("ending","正在保持当前姿势");
};
$("stop").onclick=()=>disconnect("已请求停止全部输出，串口已断开");
window.addEventListener("pagehide",()=>{if(port) void disconnect("页面已关闭");});
setInterval(instruments,100);
wires();

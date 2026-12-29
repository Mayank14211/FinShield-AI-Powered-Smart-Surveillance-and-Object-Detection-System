"use strict";
const $ = id => document.getElementById(id);
const video = document.querySelector("video"), canvas = document.querySelector("canvas");
const icons = {
  monitor:"M3 4h18v13H3z M8 21h8 M12 17v4",
  activity:"M2 13h5l3-9 4 16 3-10 2 3h3",
  camera:"M3 6h12v12H3z M15 10l6-4v12l-6-4",
  image:"M3 3h18v18H3z M3 17l6-6 4 4 3-3 5 5 M15 7h1v1h-1z",
  upload:"M12 16V3 M6 9l6-6 6 6 M3 15v6h18v-6",
  layers:"M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5",
  qr:"M3 3h6v6H3z M15 3h6v6h-6z M3 15h6v6H3z M15 15h2v3h4v3 M21 14v1 M15 21h1",
  shield:"M12 2l9 4v6q-1 6-9 10Q4 18 3 12V6z M8 12l3 3 5-6",
  receipt:"M5 3h14v18l-4-2-3 2-3-2-4 2z M9 8h6 M9 13h4",
  scan:"M3 8V3h5 M16 3h5v5 M3 16v5h5 M16 21h5v-5 M3 12h18",
  lock:"M5 10h14v11H5z M8 10V7a4 4 0 018 0v3 M12 15v2",
  arrow:"M3 12h18 M15 6l6 6-6 6"
};
for (const icon of document.querySelectorAll("i")) {
  icon.innerHTML = '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"><path d="'+icons[icon.dataset.icon]+'"/></svg>';
}
const money = amount => (amount/100).toLocaleString("en-IN",{style:"currency",currency:"INR"});
const stamp = (n,t) => "Frame "+n+"  ·  "+t.toFixed(2)+" s";
const jpeg = bytes => "data:image/jpeg;base64,"+bytes;
function add(node,tag,text,cls="") {
  const item=document.createElement(tag);
  item.textContent=text;
  item.className=cls;
  node.append(item);
  return item;
}
function post(type,data) {
  parent.postMessage({isStreamlitMessage:true,type:"streamlit:"+type,...data},location.origin);
}
let catalog, limit, mode="demo", full=false, playing=false, firstTime;
let epoch=0, pending=null, queue=[], timer, watchdog, current=null, busy=false;

// Only one message can be outstanding. Give explicit controls priority over the next frame.
function send(action, fields={}) {
  clearTimeout(timer);
  queue.push({action,...fields,id:crypto.randomUUID(),epoch});
  pump();
}
function pump() {
  if (pending || !queue.length) return;
  pending=queue.shift();
  if (video.srcObject) {
    watchdog=setTimeout(()=>reset("camera","Camera stopped after a connection timeout."),15000);
  }
  post("setComponentValue",{dataType:"json",value:pending});
}
function tick() {
  if (pending) return;
  if (video.srcObject && video.videoWidth) {
    const scale=Math.min(640/video.videoWidth,480/video.videoHeight,1);
    canvas.width=Math.round(video.videoWidth*scale);
    canvas.height=Math.round(video.videoHeight*scale);
    canvas.getContext("2d").drawImage(video,0,0,canvas.width,canvas.height);
    send("frame",{jpeg:canvas.toDataURL("image/jpeg",.94).split(",")[1],time:(performance.now()-firstTime)/1000});
  } else if (playing) send("next");
  else if (busy) send("poll");
}
function receive(reply) {
  if (!pending || reply.id!==pending.id) return;
  clearTimeout(watchdog);
  const request=pending;
  pending=null;
  if (request.epoch===epoch) {
    if (reply.error) return reset(mode,reply.error);
    if (request.action==="sample" && !queue.some(m=>m.action==="settings")) {
      $("checkout").value=reply.checkout;
      $("target").value=reply.target;
    }
    // A settings change invalidates payment evidence, but the media is still current.
    paint(reply,queue.some(m=>m.action==="settings"));
    // Replace the component's last large upload value even if QR has already finished.
    busy=reply.busy || request.action==="file";
    if (busy || playing || video.srcObject) timer=setTimeout(tick,100);
  }
  pump();
}
function stopTracks(stream) {
  stream?.getTracks().forEach(track=>track.stop());
}
function clearEvidence() {
  $("thumb").removeAttribute("src");
  $("ocr").textContent="";
  $("details").open=false;
  $("details").hidden=true;
  decision("qr");
  decision("receipt");
}
function reset(next, error="", clear=true) {
  epoch++;
  clearTimeout(timer);
  clearTimeout(watchdog);
  queue=[];
  playing=busy=false;
  current=null;
  mode=next;
  stopTracks(video.srcObject);
  video.srcObject=null;
  canvas.width=canvas.height=0;
  $("preview").removeAttribute("src");
  $("preview").hidden=$("clip").hidden=$("note").hidden=true;
  $("objects").textContent="No active frame";
  $("stamp").textContent="";
  $("read").disabled=$("start").disabled=true;
  $("error").hidden=!error;
  $("error").textContent=error;
  $("sample").hidden=mode!=="demo";
  $("choose").hidden=mode!=="upload";
  $("start").hidden=mode!=="camera";
  $("stop").hidden=true;
  $("file").value="";
  $("empty").hidden=false;
  $("empty").textContent={demo:"Select a demo file to begin.",upload:"Choose a simulated screenshot or object-only clip. PNG, JPEG, AVI, MOV or MP4 up to 16 MB.",camera:"Point the camera at demo objects only. Audio is off."}[mode];
  if (mode==="camera") {
    const label=add($("empty"),"label","");
    const box=document.createElement("input");
    box.type="checkbox";
    box.onchange=()=>{$("start").disabled=!box.checked};
    label.append(box," I have permission for this object-only demonstration.");
  }
  document.querySelectorAll("[data-mode]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.mode===mode));
  clearEvidence();
  if (clear) {
    $("sample").value="";
    send("clear");
    send("settings",{checkout:$("checkout").value,target:$("target").value});
  }
}
function sample(key) {
  reset("demo","",false);
  $("sample").value=key;
  $("empty").textContent="Processing demo…";
  send("sample",{key});
}
$("sample").onchange=()=>sample($("sample").value);
document.querySelectorAll("[data-mode]").forEach(b=>b.onclick=()=>{
  if (mode!==b.dataset.mode) b.dataset.mode==="demo" ? sample("counter.png") : reset(b.dataset.mode);
});
$("choose").onclick=()=>$("file").click();
$("file").onchange=()=>{
  const file=$("file").files[0];
  if (!file) return;
  reset("upload");
  const suffix=file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
  if (!file.size || file.size>limit || ![".png",".jpg",".jpeg",".mp4",".avi",".mov"].includes(suffix))
    return reset("upload","Choose a supported, nonempty file up to 16 MB.");
  const reader=new FileReader(), generation=epoch;
  $("empty").textContent="Processing upload…";
  reader.onload=()=>{
    if (epoch===generation) send("file",{suffix,data:reader.result.split(",")[1]});
  };
  reader.onerror=()=>{if(epoch===generation)reset("upload","Cannot read the file. Try another.")};
  reader.readAsDataURL(file);
};
$("start").onclick=async()=>{
  const generation=epoch;
  $("start").hidden=true;
  $("stop").hidden=false;
  $("empty").textContent="Starting camera…";
  try {
    const stream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480}},audio:false});
    if (generation!==epoch) return stopTracks(stream);
    video.srcObject=stream;
    stream.getVideoTracks()[0].onended=()=>{if(epoch===generation)reset("camera","Camera disconnected.")};
    await video.play();
    if (generation!==epoch) return;
    firstTime=performance.now();
    send("start");
  } catch {
    if (generation===epoch) reset("camera","Camera unavailable. Check browser permission and try again.");
  }
};
$("stop").onclick=$("clear").onclick=()=>reset(mode);
function hideCamera() {
  if (mode==="camera" && !$("stop").hidden) reset(mode);
}
window.addEventListener("pagehide",hideCamera);
document.addEventListener("visibilitychange",()=>{if(document.hidden)hideCamera()});
$("step").onclick=()=>send("next");
$("play").onclick=()=>{
  playing=!playing;
  playback(false);
  if (playing) tick();
};
function playback(ended) {
  if (ended) playing=false;
  $("play").textContent=playing?"Pause":"Play clip";
  $("play").disabled=ended;
  $("step").disabled=ended || playing;
  $("clipState").textContent=ended?"Ended · reopen to replay":playing?"Playing":"Paused";
}
$("view").onchange=()=>send("view",{view:$("view").value});
$("target").onchange=$("checkout").onchange=()=>{
  clearEvidence();
  expected();
  send("settings",{checkout:$("checkout").value,target:$("target").value});
};
$("read").onclick=()=>{
  $("read").disabled=true;
  $("details").hidden=true;
  $("details").open=false;
  send("read",{number:current});
};

function expected() {
  const order=catalog.orders[$("checkout").value];
  $("expected").textContent=order.recipient+"   ·   "+money(order.amount_minor)+" expected";
}
function decision(key,d,working=false) {
  const qr=key==="qr", box=$(key), badge=$(key+"Status");
  box.replaceChildren();
  badge.className="badge";
  badge.textContent=d?.outcome || (working ? (qr?"Scanning":"Reading…") : (qr?"Idle":"On demand"));
  if (d?.outcome==="Matched") badge.classList.add("good");
  if (d?.outcome==="Potential discrepancy") badge.classList.add("warn");
  if (!d) {
    add(box,"p",qr?"Show one clear demo QR code.":working?"Checking the captured frame against the ledger…":"Read this frame to compare payment details with the synthetic merchant ledger.");
    return;
  }
  add(box,"p",d.reason);
  for (const diff of d.differences) {
    const amount=diff.field==="amount_minor", format=x=>amount?money(x):x;
    add(box,"p",(amount?"amount":diff.field)+" · "+format(diff.observed)+" observed, "+format(diff.expected)+" expected ("+diff.compared_with+")","warn");
  }
  if (d.outcome==="Awaiting ledger") add(box,"p","Rechecking automatically…");
  if (!qr && d.outcome==="Needs review") add(box,"p","Read a clearer frame or leave this result for review.");
  add(box,"small",stamp(d.capture.number,d.capture.time_s)+(d.record_ids.length?" · Ledger "+d.record_ids.join(", "):""));
}
function paint(r,changingSettings) {
  expected();
  if (r.preview) {
    $("empty").hidden=true;
    $("preview").src=jpeg(r.preview);
    $("preview").hidden=false;
    current=r.number;
    $("objects").textContent=r.objects.map(o=>o.label+" #"+o.track_id).join("  ·  ") || "No tracked objects";
    $("stamp").textContent=stamp(r.number,r.time);
    $("note").hidden=!r.note;
    $("note").textContent=r.note;
  }
  $("clip").hidden=r.kind!=="video";
  if (r.kind==="video") playback(r.ended);
  $("read").disabled=current===null || r.readingBusy || changingSettings || queue.some(m=>m.action==="read");
  if (changingSettings) return;
  decision("qr",r.decisions.find(d=>d.kind!=="confirmation"),current!==null);
  decision("receipt",r.decisions.find(d=>d.kind==="confirmation"),r.readingBusy);
  if (r.thumbnail) $("thumb").src=jpeg(r.thumbnail);
  $("details").hidden=!r.reading;
  $("ocr").textContent=r.reading?.text || "No readable text";
}
function transactions() {
  const id=$("session").value, rows=catalog.sessions[id], box=$("rows");
  const alerts=rows.filter(r=>r.forest_flag || r.baseline_flag);
  $("txInfo").textContent="Synthetic replay "+id+" · "+alerts.length+" of "+rows.length+" payments flagged by either detector. Independent of the counter feed.";
  box.replaceChildren();
  for (const row of full ? ($("flagOnly").checked?alerts:rows) : alerts.slice(0,3)) {
    const item=add(box,"div","","event");
    add(item,"b",row.event_id+"  ·  "+row.at_s+" s");
    add(item,"span",money(row.amount));
    add(item,"span",row.count+" payments / 30 s");
    const flags=[row.forest_flag?"Isolation Forest":"",row.baseline_flag?"IQR":""].filter(Boolean);
    add(item,flags.length?"strong":"span",flags.join(" + ") || "No alert");
    const detail=add(item,"details","");
    add(detail,"summary","Detector evidence");
    add(detail,"p",row.context);
    add(detail,"p",row.baseline_flag?"Above the IQR upper fence for "+row.upper_outliers.map(k=>k==="count"?"payment count":"amount").join(" and ")+".":"Within both IQR upper fences.");
  }
  if (!box.children.length) add(box,"p","No alerts in this replay.");
}
function tab(showAll) {
  if (showAll) hideCamera();
  full=showAll;
  $("monitor").hidden=$("openAll").hidden=full;
  $("txHeading").hidden=$("filter").hidden=!full;
  $("eventTitle").textContent=full?"Payment history":"Transaction alerts";
  $("monitorTab").setAttribute("aria-pressed",!full);
  $("txTab").setAttribute("aria-pressed",full);
  transactions();
  $("root").scrollIntoView();
}
$("txTab").onclick=$("openAll").onclick=()=>tab(true);
$("monitorTab").onclick=()=>tab(false);
$("session").onchange=$("flagOnly").onchange=transactions;
window.addEventListener("message",event=>{
  if (event.source!==parent || event.origin!==location.origin || event.data.type!=="streamlit:render") return;
  const args=event.data.args;
  if (!catalog) {
    catalog=args.catalog;
    limit=args.limit;
    $("sample").add(new Option("Choose demo","",true,true));
    $("sample").options[0].disabled=true;
    for (const [key,title] of Object.entries(catalog.examples)) $("sample").add(new Option(title,key));
    for (const [key,order] of Object.entries(catalog.orders)) $("checkout").add(new Option(key+" · "+order.reference,key));
    for (const view of args.views) $("view").add(new Option(view));
    for (const key of Object.keys(catalog.sessions)) $("session").add(new Option("Session "+key,key));
    transactions();
    sample("counter.png");
  } else receive(args.reply);
});
new ResizeObserver(()=>post("setFrameHeight",{height:$("root").offsetHeight+1})).observe($("root"));
post("componentReady",{apiVersion:1});

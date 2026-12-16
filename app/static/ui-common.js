/* Shared display helpers and persistent, keyboard-accessible desktop zoom. */
(()=>{
 const key='clipforge-ui-zoom-v1';let zoom=100;
 try{const v=Number(localStorage.getItem(key));if(v>=50&&v<=200)zoom=v;}catch{}
 const apply=()=>{document.documentElement.style.zoom=String(zoom/100);document.documentElement.style.setProperty('--ui-zoom',String(zoom/100));document.documentElement.dataset.uiZoom=String(zoom);const x=document.getElementById('zoomValue');if(x)x.textContent=zoom+'%';};
 function change(n){zoom=Math.max(50,Math.min(200,n));apply();try{localStorage.setItem(key,String(zoom));}catch{}}
 document.addEventListener('keydown',e=>{if(!e.ctrlKey||e.altKey||e.metaKey)return;const plus=['+','=','Add'].includes(e.key)||e.code==='NumpadAdd',minus=['-','Subtract'].includes(e.key)||e.code==='NumpadSubtract',reset=e.key==='0'||e.code==='Numpad0';if(plus||minus||reset){e.preventDefault();change(reset?100:zoom+(plus?10:-10));}},true);
 apply();window.cfZoom={get:()=>zoom,change};
 const known=v=>typeof v==='number'&&Number.isFinite(v)&&v>=0;
 const bytes=v=>{if(!known(v))return 'Unknown';const u=['B','KB','MB','GB','TB'];let i=0;while(v>=1000&&i<4){v/=1000;i++;}return `${v.toFixed(i===0?0:2)} ${u[i]}`;};
 const duration=v=>{if(!known(v))return 'Unknown';let n=Math.floor(v),h=Math.floor(n/3600),m=Math.floor(n%3600/60),s=n%60;return `${h?h+':':''}${String(m).padStart(2,'0')}:${String(s).padStart(2,'0')}`;};
 const metrics=d=>{d=d||{};return [['Downloaded / total',`${bytes(d.available_bytes)} / ${bytes(d.total_bytes)}`],['Remaining size',bytes(d.remaining_bytes)],['Transferred this attempt',bytes(d.transferred_bytes)],['Average speed',known(d.speed_bps)?bytes(d.speed_bps)+'/s':'Unknown'],['Elapsed time',duration(d.elapsed)],['Estimated remaining time',duration(d.eta_seconds)],['Files / layers',known(d.files_done)?`${d.files_done} / ${known(d.files_total)?d.files_total:'?'}`:'Unknown']];};
 window.cfTransfer={bytes,duration,metrics,known};
})();

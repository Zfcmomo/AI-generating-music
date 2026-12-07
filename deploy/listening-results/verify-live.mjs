import {readFileSync,writeFileSync} from 'node:fs';
import map from './src/trial-map.json' with {type:'json'};
const base=process.env.LISTENING_API_URL;
if(!base)throw new Error('LISTENING_API_URL is required (e.g. https://<your-worker>.workers.dev)');
const origin=process.env.ALLOWED_ORIGIN;
if(!origin)throw new Error('ALLOWED_ORIGIN is required (e.g. https://<your-pages-domain>)');
const file=new URL('./live-check.json',import.meta.url);
const report={submission_id:crypto.randomUUID(),url:base,checks:{}};
writeFileSync(file,JSON.stringify(report,null,2));
async function request(path,options={}){
 for(let attempt=0;attempt<4;attempt++){
  try{const response=await fetch(base+path,{...options,signal:AbortSignal.timeout(20000)});
   const text=await response.text();let data;try{data=JSON.parse(text);}catch{data=text;}
   return {response,data};
  }catch(error){if(attempt===3)throw error;await new Promise(r=>setTimeout(r,1000+attempt*1000));}
 }
}
const payload={submission_id:report.submission_id,build:map.build,listener:'__deployment_check__',
 trials:map.trials.map(t=>({trial:t.trial,choice:'?',answered_at:'2026-11-17T12:00:00Z'}))};
const options={method:'POST',headers:{Origin:origin,'Content-Type':'application/json'},body:JSON.stringify(payload)};
report.checks.health=(await request('/health')).data.ok===true;
const pre=await request('/api/submit',{method:'OPTIONS',headers:{Origin:origin,'Access-Control-Request-Method':'POST','Access-Control-Request-Headers':'content-type'}});
report.checks.preflight=pre.response.status===204&&pre.response.headers.get('Access-Control-Allow-Origin')===origin;
const first=await request('/api/submit',options);
report.checks.submission_acknowledged=first.response.status===200&&first.data.ok&&first.data.submission_id===report.submission_id;
const duplicate=await request('/api/submit',options);
report.checks.retry_idempotent=duplicate.data.duplicate===true;
report.checks.admin_requires_auth=(await request('/api/admin/results')).response.status===401;
const secret=readFileSync(new URL('./.admin-token',import.meta.url),'utf8').trim();
const adminOptions={headers:{Authorization:'Bearer '+secret}};
const admin=await request('/api/admin/results',adminOptions);
const rows=(admin.data.submissions||[]).filter(r=>r.submission_id===report.submission_id);
report.checks.stored_exactly_once_and_readable=rows.length===1&&rows[0].trials.length===12&&rows[0].trials.every(t=>t.picked_label==='听不出');
const csv=await request('/api/admin/results?format=csv',adminOptions);
report.checks.admin_csv=csv.response.status===200&&typeof csv.data==='string'&&csv.data.includes(report.submission_id);
report.all_passed=Object.values(report.checks).every(Boolean);
writeFileSync(file,JSON.stringify(report,null,2));
console.log(JSON.stringify(report,null,2));
if(!report.all_passed)process.exitCode=1;

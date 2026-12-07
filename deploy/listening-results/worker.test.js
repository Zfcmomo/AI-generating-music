import test from 'node:test';
import assert from 'node:assert/strict';
import {DatabaseSync} from 'node:sqlite';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
import worker, {validate} from './src/worker.js';
import {adminHtml} from './src/admin.js';
import map from './src/trial-map.json' with {type:'json'};

const origin = 'https://example.github.io';
function fixture(){return {submission_id:crypto.randomUUID(),build:map.build,listener:'同学A',
 trials:map.trials.map(t=>({trial:t.trial,choice:'a',answered_at:'2026-11-17T10:00:00.000Z',picked_label:'forged'}))};}
function environment(){
 const sqlite=new DatabaseSync(':memory:');sqlite.exec(readFileSync(new URL('./schema.sql',import.meta.url),'utf8'));
 const env={ALLOWED_ORIGIN:origin,ADMIN_TOKEN:'local-test-admin',DB:{
  prepare(sql){let params=[];return {bind(...args){params=args;return this;},all:async()=>({results:sqlite.prepare(sql).all(...params)}),
   execute(){const stmt=sqlite.prepare(sql);if(/^SELECT/.test(sql))return {results:stmt.all(...params)};return {results:[],meta:stmt.run(...params)};}};},
  async batch(statements){sqlite.exec('BEGIN');try{const out=statements.map(s=>s.execute());sqlite.exec('COMMIT');return out;}catch(e){sqlite.exec('ROLLBACK');throw e;}}
 }};return {env,sqlite};
}
function submit(data,headers={}){return new Request('https://example.workers.dev/api/submit',{method:'POST',headers:{Origin:origin,'Content-Type':'application/json',...headers},body:JSON.stringify(data)});}

test('server derives method labels; rejects missing, duplicate or unknown trials',()=>{
 const data=fixture();assert.equal(validate(data).trials[0].picked_label,map.trials[0].a_label);
 for(const mutate of [d=>d.trials.pop(),d=>d.trials[0].choice=null,d=>d.trials[1].trial=d.trials[0].trial,d=>d.build='old',d=>d.listener='x'.repeat(41)]){
  const d=fixture();mutate(d);assert.throws(()=>validate(d));
 }
});
test('real SQL stores once, retries idempotently, refuses changed payload with same id',async()=>{
 const {env,sqlite}=environment();const data=fixture();
 let response=await worker.fetch(submit(data),env);assert.equal(response.status,200);assert.equal((await response.json()).duplicate,false);
 response=await worker.fetch(submit(data),env);assert.equal((await response.json()).duplicate,true);
 data.trials[0].choice='b';response=await worker.fetch(submit(data),env);assert.equal(response.status,409);
 assert.equal(sqlite.prepare('SELECT COUNT(*) AS n FROM submissions').get().n,1);
 sqlite.close();
});
test('rejects foreign origin, incomplete data and oversized stream; CORS preflight works',async()=>{
 const {env,sqlite}=environment();
 assert.equal((await worker.fetch(submit(fixture(),{Origin:'https://evil.example'}),env)).status,403);
 const data=fixture();data.trials[0].choice=null;assert.equal((await worker.fetch(submit(data),env)).status,400);
 const big=fixture();big.padding='a'.repeat(25000);assert.equal((await worker.fetch(submit(big),env)).status,413);
 const preflight=await worker.fetch(new Request('https://example.workers.dev/api/submit',{method:'OPTIONS',headers:{Origin:origin}}),env);
 assert.equal(preflight.status,204);assert.equal(preflight.headers.get('Access-Control-Allow-Origin'),origin);
 assert.equal(sqlite.prepare('SELECT COUNT(*) AS n FROM submissions').get().n,0);sqlite.close();
});
test('admin reads require credential; exports correctly mapped JSON and spreadsheet-safe CSV',async()=>{
 const {env,sqlite}=environment();const data=fixture();data.listener='=FORMULA';await worker.fetch(submit(data),env);
 const url='https://example.workers.dev/api/admin/results';
 assert.equal((await worker.fetch(new Request(url),env)).status,401);
 const headers={Authorization:'Bearer local-test-admin'};
 const json=await (await worker.fetch(new Request(url,{headers}),env)).json();assert.equal(json.count,1);assert.equal(json.submissions[0].trials.length,12);
 const csv=await (await worker.fetch(new Request(url+'?format=csv',{headers}),env)).text();assert.ok(csv.includes('"\'=FORMULA"'));assert.equal(csv.trim().split('\r\n').length,13);
 sqlite.close();
});
test('database failure returns retriable error with proper CORS, never success',async()=>{
 const {env,sqlite}=environment();env.DB.batch=async()=>{throw Error('db unavailable');};
 const response=await worker.fetch(submit(fixture()),env);assert.equal(response.status,503);assert.equal(response.headers.get('Access-Control-Allow-Origin'),origin);sqlite.close();
});
test('admin page embedded JavaScript parses',()=>{new vm.Script(adminHtml.match(/<script>([\s\S]*?)<\/script>/)[1]);});

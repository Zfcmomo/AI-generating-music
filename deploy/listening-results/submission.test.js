import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import {readFileSync} from 'node:fs';

const source=readFileSync(new URL('../../reports/pages/submission.js',import.meta.url),'utf8');
const tick=()=>new Promise(resolve=>setImmediate(resolve));
async function page({stored=new Map(),complete=true,failFirst=false,config={endpoint:'https://example.workers.dev/api/submit'}}={}){
 const controls={};for(const id of ['submit-results','submit-status','listener'])controls[id]={disabled:false,value:'',textContent:'',events:{},addEventListener(name,fn){this.events[name]=fn;}};
 const requests=[];let failures=failFirst?1:0;
 const context={PAGE:'ab_neutral',BUILD:'5971fd4f23',location:{pathname:'/music-ab-test/'},crypto,URL,AbortController,setTimeout,clearTimeout,
  document:{getElementById:id=>controls[id],addEventListener(){}},
  localStorage:{getItem:k=>stored.get(k)||null,setItem:(k,v)=>stored.set(k,v)},
  resultData:()=>({build:'5971fd4f23',listener:controls.listener.value,trials:Array.from({length:12},(_,i)=>({trial:'trial'+i,choice:complete?'a':null}))}),
  fetch:async(url,options)=>{
   if(!options?.method)return new Response(JSON.stringify(config));
   requests.push(JSON.parse(options.body));if(failures-->0)throw Error('network lost');
   return new Response(JSON.stringify({ok:true,submission_id:requests.at(-1).submission_id,received_at:'2026-11-17T12:00:00Z'}));
  }};
 vm.createContext(context);vm.runInContext(source,context);await tick();return {controls,requests,stored,click:()=>controls['submit-results'].events.click()};
}
test('completed existing answers do not auto-upload; explicit click confirms submission and restores receipt',async()=>{
 const p=await page();assert.equal(p.requests.length,0);assert.equal(p.controls['submit-results'].disabled,false);
 p.controls.listener.value='同学A';await p.click();assert.equal(p.requests.length,1);assert.equal(p.requests[0].listener,'同学A');
 assert.match(p.controls['submit-status'].textContent,/提交成功/);
 const restored=await page({stored:p.stored});assert.equal(restored.controls.listener.value,'同学A');assert.equal(restored.controls['submit-results'].disabled,true);assert.equal(restored.requests.length,0);
});
test('network failure remains retryable, retaining same submission id and exact payload',async()=>{
 const p=await page({failFirst:true});await p.click();assert.match(p.controls['submit-status'].textContent,/尚未确认/);
 assert.equal(p.controls['submit-results'].disabled,false);await p.click();assert.equal(p.requests.length,2);
 assert.deepEqual(p.requests[0],p.requests[1]);assert.match(p.controls['submit-status'].textContent,/提交成功/);
});
test('incomplete answers cannot be submitted',async()=>{
 const p=await page({complete:false});assert.equal(p.controls['submit-results'].disabled,true);await p.click();assert.equal(p.requests.length,0);
});

test('legacy Cloudflare receipt without target can resubmit identical answers to OBS',async()=>{
 const p=await page({config:{endpoint:'https://music-listening-results.music-listening-results.workers.dev/api/submit'}});
 await p.click();
 const key=[...p.stored.keys()][0];const old=JSON.parse(p.stored.get(key));delete old.target;p.stored.set(key,JSON.stringify(old));
 const config={mode:'obs',bucket_url:'https://your-obs-bucket.obs.cn-north-4.myhuaweicloud.com/ab'};
 const migrated=await page({stored:p.stored,config});
 assert.equal(migrated.controls['submit-results'].disabled,false);
 assert.equal(migrated.requests.length,0);
 await migrated.click();assert.deepEqual(migrated.requests[0],p.requests[0]);
 assert.match(migrated.controls['submit-status'].textContent,/提交成功/);
 const restored=await page({stored:p.stored,config});assert.equal(restored.controls['submit-results'].disabled,true);
});

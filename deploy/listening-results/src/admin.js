export const adminHtml = `<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>试听结果管理</title>
<style>body{font:16px/1.7 system-ui,sans-serif;max-width:900px;margin:auto;padding:24px;background:#fafafa}input,button{font:inherit;padding:10px;margin:5px 0}input{max-width:95%;width:440px}pre{white-space:pre-wrap;overflow-wrap:anywhere}button{cursor:pointer}#list{overflow:auto}</style>
<h1>试听结果管理</h1><p>输入管理员口令查看结果。口令仅保留在当前页面内存，请勿分享给听者。</p>
<input id="token" type="password" autocomplete="off" placeholder="管理员口令" aria-label="管理员口令">
<div><button id="refresh">查看／刷新结果</button> <button id="json">下载全部 JSON</button> <button id="csv">下载逐题 CSV</button></div>
<p id="status">尚未读取。</p><pre id="list"></pre>
<script>
async function request(format){
 const token=document.getElementById('token').value.trim();
 if(!token)throw Error('请先输入管理员口令');
 const response=await fetch('/api/admin/results'+(format?'?format='+format:''),{headers:{Authorization:'Bearer '+token},cache:'no-store'});
 if(!response.ok)throw Error(response.status===401?'口令不正确':'读取失败，请稍后重试');
 return response;
}
async function run(format){
 const status=document.getElementById('status');status.textContent='正在读取…';
 try{
  const response=await request(format);
  if(format){const blob=await response.blob();const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='listening_results.'+format;a.click();setTimeout(()=>URL.revokeObjectURL(url),30000);status.textContent='已导出。';return;}
  const data=await response.json();status.textContent='已收到 '+data.count+' 份结果'+(data.truncated?'（仅显示前 1000 份）':'');
  document.getElementById('list').textContent=data.submissions.map((r,i)=>(i+1)+'. '+(r.listener||'未填代号')+' · '+r.trials.length+' 题 · '+r.received_at+' · '+r.submission_id).join('\\n');
 }catch(error){status.textContent=error.message;}
}
document.getElementById('refresh').onclick=()=>run('');document.getElementById('json').onclick=()=>run('json');document.getElementById('csv').onclick=()=>run('csv');
</script></html>`;

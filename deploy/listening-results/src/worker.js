import trialMap from './trial-map.json' with {type: 'json'};
import {adminHtml} from './admin.js';

const MAX_BYTES = 24000;
const ID = /^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/i;

export function getTrialMap(env) {
  const raw = env?.TRIAL_MAP_JSON;
  if (!raw) return trialMap;
  const parsed = typeof raw === 'string' ? JSON.parse(raw) : raw;
  if (!parsed || !Array.isArray(parsed.trials)) throw new Error('invalid_trial_map');
  return parsed;
}

function reply(body, status = 200, origin = '') {
  const headers = {'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'};
  if (origin) Object.assign(headers, {'Access-Control-Allow-Origin': origin, 'Vary': 'Origin'});
  return new Response(JSON.stringify(body), {status, headers});
}

async function boundedJson(request) {
  if (Number(request.headers.get('Content-Length')) > MAX_BYTES) throw new Error('too_large');
  const reader = request.body?.getReader();
  if (!reader) throw new Error('invalid_json');
  const parts = [];
  let bytes = 0;
  while (true) {
    const {done, value} = await reader.read();
    if (done) break;
    bytes += value.byteLength;
    if (bytes > MAX_BYTES) { await reader.cancel(); throw new Error('too_large'); }
    parts.push(value);
  }
  const merged = new Uint8Array(bytes);
  let offset = 0;
  for (const part of parts) { merged.set(part, offset); offset += part.byteLength; }
  return JSON.parse(new TextDecoder().decode(merged));
}

export function validate(data, map = trialMap) {
  if (!data || !ID.test(data.submission_id || '')) throw new Error('invalid_id');
  if (data.build !== map.build) throw new Error('unsupported_build');
  if (typeof data.listener !== 'string' || data.listener.trim().length > 40) throw new Error('invalid_listener');
  if (!Array.isArray(data.trials) || data.trials.length !== map.trials.length) throw new Error('incomplete');
  const byKey = new Map();
  for (const row of data.trials) {
    if (!row || typeof row.trial !== 'string' || byKey.has(row.trial)) throw new Error('invalid_trials');
    if (!['a', 'b', '?'].includes(row.choice)) throw new Error('incomplete');
    if (typeof row.answered_at !== 'string' || row.answered_at.length > 40 || !Number.isFinite(Date.parse(row.answered_at))) throw new Error('invalid_time');
    byKey.set(row.trial, row);
  }
  const trials = map.trials.map(info => {
    const row = byKey.get(info.trial);
    if (!row) throw new Error('invalid_trials');
    return {...info, choice: row.choice,
      picked_label: row.choice === '?' ? '听不出' : info[row.choice + '_label'], answered_at: row.answered_at};
  });
  return {page: 'ab_neutral', build: data.build, listener: data.listener.trim(), trials};
}

async function digest(value) {
  return new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(value)));
}

async function authenticated(request, secret) {
  if (!secret) return false;
  const header = request.headers.get('Authorization') || '';
  if (!header.startsWith('Bearer ')) return false;
  const a = await digest(header.slice(7)), b = await digest(secret);
  let difference = 0;
  for (let i = 0; i < a.length; i++) difference |= a[i] ^ b[i];
  return difference === 0;
}

function csvValue(value) {
  let text = String(value ?? '');
  if (/^[=+@\-\t\r]/.test(text)) text = "'" + text;
  return '"' + text.replaceAll('"', '""') + '"';
}

async function handle(request, env) {
  const url = new URL(request.url);
  const map = getTrialMap(env);
  const allowed = env.ALLOWED_ORIGIN || '';
  const origin = request.headers.get('Origin') || '';
  const cors = origin === allowed ? origin : '';
  if (url.pathname === '/health' && request.method === 'GET') {
    return reply({ok: true, build: map.build, trials: map.trials.length});
  }
  if (url.pathname === '/admin' && request.method === 'GET') {
    return new Response(adminHtml, {headers: {'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store', 'Referrer-Policy': 'no-referrer'}});
  }
  if (url.pathname === '/api/submit') {
    if (!cors) return reply({ok: false, error: 'origin_not_allowed'}, 403);
    if (request.method === 'OPTIONS') {
      return new Response(null, {status: 204, headers: {'Access-Control-Allow-Origin': allowed,
        'Access-Control-Allow-Methods': 'POST, OPTIONS', 'Access-Control-Allow-Headers': 'Content-Type',
        'Access-Control-Max-Age': '600', 'Vary': 'Origin'}});
    }
    if (request.method !== 'POST') return reply({ok: false, error: 'method_not_allowed'}, 405, cors);
    if (!(request.headers.get('Content-Type') || '').toLowerCase().startsWith('application/json')) {
      return reply({ok: false, error: 'json_required'}, 415, cors);
    }
    let raw, data;
    try { raw = await boundedJson(request); data = validate(raw, map); }
    catch (error) { return reply({ok: false, error: error.message === 'too_large' ? 'too_large' : 'invalid_or_incomplete_results'}, error.message === 'too_large' ? 413 : 400, cors); }
    const payload = JSON.stringify(data);
    const hash = Array.from(await digest(payload), byte => byte.toString(16).padStart(2, '0')).join('');
    const received = new Date().toISOString();
    const results = await env.DB.batch([
      env.DB.prepare('INSERT INTO submissions (submission_id, build, listener, received_at, payload_hash, payload) VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(submission_id) DO NOTHING')
        .bind(raw.submission_id, data.build, data.listener, received, hash, payload),
      env.DB.prepare('SELECT submission_id, received_at, payload_hash FROM submissions WHERE submission_id = ?').bind(raw.submission_id)
    ]);
    const row = results[1].results[0];
    if (!row) throw new Error('storage_failed');
    if (row.payload_hash !== hash) return reply({ok: false, error: 'already_submitted_with_different_results'}, 409, cors);
    return reply({ok: true, submission_id: row.submission_id, received_at: row.received_at,
      duplicate: results[0].meta.changes === 0}, 200, cors);
  }
  if (url.pathname === '/api/admin/results' && request.method === 'GET') {
    if (!await authenticated(request, env.ADMIN_TOKEN)) return reply({ok: false, error: 'unauthorized'}, 401);
    const {results} = await env.DB.prepare('SELECT submission_id, build, listener, received_at, payload FROM submissions ORDER BY received_at ASC LIMIT 1001').all();
    const rows = results.slice(0, 1000).map(row => ({submission_id: row.submission_id, received_at: row.received_at, ...JSON.parse(row.payload)}));
    if (url.searchParams.get('format') === 'csv') {
      const columns = ['submission_id','received_at','build','listener','trial','piece','section','choice','picked_label','a_label','b_label','a_side','b_side','answered_at'];
      const lines = [columns.join(',')];
      for (const row of rows) for (const trial of row.trials) {
        const combined = {...row, ...trial};
        lines.push(columns.map(key => csvValue(combined[key])).join(','));
      }
      return new Response('\uFEFF' + lines.join('\r\n'), {headers: {'Content-Type': 'text/csv; charset=utf-8', 'Cache-Control': 'no-store'}});
    }
    return reply({ok: true, count: rows.length, truncated: results.length > 1000, submissions: rows});
  }
  return reply({ok: false, error: 'not_found'}, 404);
}

export default {async fetch(request, env) {
  try { return await handle(request, env); }
  catch { return reply({ok: false, error: 'temporary_server_error'}, 503,
    request.headers.get('Origin') === env.ALLOWED_ORIGIN ? env.ALLOWED_ORIGIN : ''); }
}};

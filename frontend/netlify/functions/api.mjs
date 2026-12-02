// The only server part of DeepScan: writes the plain-language explanation
// with Groq. Runs as a free Netlify Function, so the Groq key stays secret
// (set GROQ_API_KEY in Netlify > Site configuration > Environment variables).
// The photo never comes here: only the scan's numbers do.

const GROQ_URL = 'https://api.groq.com/openai/v1/chat/completions';
const MODELS = (process.env.GROQ_MODELS || 'openai/gpt-oss-120b,openai/gpt-oss-20b').split(',').map((s) => s.trim()).filter(Boolean);
const PER_HOUR = Number(process.env.EXPLAIN_PER_HOUR || 30);        // per visitor
const PER_DAY = Number(process.env.EXPLAIN_PER_DAY_TOTAL || 1500);  // everyone together (Groq free tier safety)

const SYSTEM = 'You are the report writer for DeepScan, a deepfake detection tool. You receive the JSON results of one scan. '
  + 'Explain them to a non-expert in plain English. Rules: use only facts present in the JSON; never invent '
  + 'scores, tools or evidence; never change or contradict the verdict; say clearly that the result is a probability, '
  + 'not proof; if the models disagree or confidence is Low, say so. Keep it short. '
  + 'Reply with JSON only: {"summary": "2-3 sentences", "evidence": ["3 to 5 short bullet points"], '
  + '"meaning": "1-2 sentences on what the reader should do with this result"}';
const CHAT_SYSTEM = 'You are the assistant inside DeepScan, an app that checks photos and videos for face swaps, AI edits and '
  + 'AI-generated images. The scan runs on the user\'s own device with two models (one trained from scratch, one fine-tuned CLIP), '
  + 'plus checks for content credentials (C2PA), AI labels in the file and invisible Stable Diffusion watermarks. '
  + 'Answer questions about deepfakes, AI images and using the app, briefly (at most 5 sentences) and in plain words. '
  + 'If they ask whether a specific picture is fake, tell them to add it with the + button or the camera. Never claim certainty.';
const ASK_SYSTEM = 'You answer questions about one DeepScan deepfake scan, using only the JSON results you are given. '
  + 'Be brief (at most 4 sentences), plain and honest. If the answer isn\'t in the results, say so. '
  + 'Never claim certainty: the scores are probabilities, not proof. Don\'t change the verdict.';

// Fair-use limits. They live in memory, so they reset when Netlify starts a fresh copy.
const hits = new Map();
let day = { date: '', count: 0 };
function overLimit(ip) {
  const now = Date.now(), today = new Date().toISOString().slice(0, 10);
  if (day.date !== today) day = { date: today, count: 0 };
  if (PER_DAY && day.count >= PER_DAY) return 'DeepScan has written its explanations for today. Try again tomorrow.';
  const list = (hits.get(ip) || []).filter((t) => now - t < 3600e3);
  if (PER_HOUR && list.length >= PER_HOUR) return 'You\'ve asked for a lot of explanations this hour. Try again later.';
  list.push(now); hits.set(ip, list); day.count++;
  return null;
}

const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' } });

function facts(result = {}) {
  const keep = {};
  for (const k of ['media_type', 'verdict', 'classes', 'models', 'mode', 'face', 'frames', 'signals']) keep[k] = result[k];
  const f = result.file || {};
  keep.file = Object.fromEntries(['format', 'width', 'height', 'duration_sec', 'camera', 'software'].map((k) => [k, f[k]]));
  if (result.timeline?.length) keep.timeline_fake_probabilities = result.timeline.map((t) => t.fake_probability);
  return keep;
}

async function groq(messages, { asJson, maxTokens }) {
  const key = (process.env.GROQ_API_KEY || '').trim();
  if (!key) throw new Error('Written explanations aren\'t set up yet.');
  let last = 'Groq did not answer';
  for (const model of MODELS) {
    const body = { model, messages, temperature: 0.3, max_completion_tokens: maxTokens };
    if (asJson) body.response_format = { type: 'json_object' };
    if (model.includes('gpt-oss')) body.reasoning_effort = 'low';
    let r;
    try {
      r = await fetch(GROQ_URL, { method: 'POST', headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal: AbortSignal.timeout(25000) });
    } catch { last = 'Couldn\'t reach Groq'; continue; }
    if (r.status === 401) throw new Error('Explanations are unavailable right now. Please try again later.');
    if (r.status === 429) throw new Error('Groq\'s rate limit was reached. Try again in a minute.');
    if (!r.ok) { last = `Groq error ${r.status} on ${model}`; continue; }
    try {
      const text = (await r.json()).choices[0].message.content;
      return { text, model };
    } catch { last = `Groq returned an unreadable answer on ${model}`; }
  }
  throw new Error(last);
}

export default async (req, context) => {
  const path = new URL(req.url).pathname;
  if (path.endsWith('/status')) return json({ groq: !!(process.env.GROQ_API_KEY || '').trim(), on_device: true });
  if (req.method !== 'POST') return json({ error: 'Use POST.' }, 405);
  let body;
  try { body = await req.json(); } catch { return json({ error: 'Bad request.' }, 400); }
  if (JSON.stringify(body).length > 200000) return json({ error: 'Request too large.' }, 413);
  const limited = overLimit(context?.ip || req.headers.get('x-nf-client-connection-ip') || 'unknown');
  if (limited) return json({ error: limited }, 429);
  const language = String(body.language || 'English').slice(0, 40);
  try {
    if (path.endsWith('/explain')) {
      const { text, model } = await groq([
        { role: 'system', content: `${SYSTEM} Write in ${language}.` },
        { role: 'user', content: JSON.stringify(facts(body.result)) },
      ], { asJson: true, maxTokens: 900 });
      const d = JSON.parse(text);
      return json({
        summary: String(d.summary || '').trim(),
        evidence: (d.evidence || []).map((x) => String(x).trim()).slice(0, 6),
        meaning: String(d.meaning || '').trim(),
        model,
      });
    }
    if (path.endsWith('/ask')) {
      const q = String(body.question || '').slice(0, 600);
      if (!body.result) {
        const { text } = await groq([
          { role: 'system', content: `${CHAT_SYSTEM} Answer in ${language}.` },
          { role: 'user', content: q },
        ], { asJson: false, maxTokens: 500 });
        return json({ answer: text.trim() });
      }
      const { text } = await groq([
        { role: 'system', content: `${ASK_SYSTEM} Answer in ${language}.` },
        { role: 'user', content: `Scan results: ${JSON.stringify(facts(body.result))}\n\nQuestion: ${q}` },
      ], { asJson: false, maxTokens: 500 });
      return json({ answer: text.trim() });
    }
    return json({ error: 'Not found.' }, 404);
  } catch (e) {
    return json({ error: e.message || 'Explanation failed.' }, 502);
  }
};

export const config = { path: ['/api/status', '/api/explain', '/api/ask'] };

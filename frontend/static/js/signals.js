// Plain-language list of what each check found, used by the app and the PDF.
const fmt2 = (p) => (p ?? 0).toFixed(2);

export function signalsFor(r) {
  const out = [];
  const c = r.classes;
  if (c) {
    out.push({ name: 'Face swap check', val: fmt2(c.face_swap), cls: c.face_swap >= 0.5 ? 'flag' : 'ok', note: c.face_swap >= 0.5 ? 'Blending or identity clues around the face.' : 'No sign the face was pasted on.' });
    out.push({ name: 'AI-edit check', val: fmt2(c.ai_edited), cls: c.ai_edited >= 0.5 ? 'warnc' : 'ok', note: c.ai_edited >= 0.5 ? 'Looks upscaled, retouched or partly changed.' : 'No sign of upscaling or retouching.' });
    out.push({ name: 'AI-generation check', val: fmt2(c.ai_generated), cls: c.ai_generated >= 0.5 ? 'flag' : 'ok', note: c.ai_generated >= 0.5 ? 'The pixel pattern matches AI generators.' : 'The pixel pattern looks like a real camera.' });
  }
  const s = r.signals || {};
  const cr = s.credentials;
  if (cr && cr.kind) {
    const who = cr.issuer || cr.generator || 'the maker';
    const what = cr.kind === 'ai_generated' ? 'made with generative AI' : 'changed with generative AI';
    if (cr.verified === false) {
      out.push({ name: 'Content credentials (C2PA)', val: 'labelled', cls: 'flag',
        note: `The file's Content Credentials${cr.issuer ? ` (${who})` : ''} say it was ${what}. The signature can't be checked on the device; confirm on contentcredentials.org.` });
    } else {
      out.push({ name: 'Content credentials (C2PA)', val: cr.valid ? 'signed' : 'broken', cls: 'flag',
        note: cr.valid ? `Signed by ${who}${cr.tools?.length ? ` (${cr.tools.join(', ')})` : ''}: ${what}.`
                       : `Says AI was used, but the file was changed after ${who} signed it.` });
    }
  } else if (cr) {
    out.push({ name: 'Content credentials (C2PA)', val: 'found', cls: 'ok', note: `A signed history${cr.issuer ? ` from ${cr.issuer}` : ''} with no generative AI step recorded.` });
  } else {
    out.push({ name: 'Content credentials (C2PA)', val: s.c2pa_present ? 'found' : 'none', cls: s.c2pa_present ? 'warnc' : 'none', note: s.c2pa_present ? 'The file carries a signed history. Check it on contentcredentials.org.' : 'No signed record. WhatsApp and screenshots remove it, so this proves nothing.' });
  }
  if (r.media_type === 'image' && s.watermarks) {
    const wm = s.watermarks;
    out.push({ name: 'Pixel watermark', val: wm.length ? 'found' : 'none', cls: wm.length ? 'flag' : 'none',
      note: wm.length ? `${wm.map((m) => m.name).join(', ')} hidden in the pixels (${Math.round(wm[0].match * 100)}% match).`
                      : 'No readable AI watermark in the pixels. Google SynthID can only be checked on Google\'s site.' });
  }
  out.push({ name: 'AI tool tags', val: s.ai_tags?.length ? 'found' : 'none', cls: s.ai_tags?.length ? 'flag' : 'none', note: s.ai_tags?.length ? s.ai_tags.join(', ') : 'No AI tool named in the file metadata.' });
  const f = r.file || {};
  if (r.media_type === 'image') {
    out.push({ name: 'Camera metadata', val: f.camera ? 'found' : 'none', cls: f.camera ? 'ok' : 'none', note: f.camera ? `${f.camera}${f.taken ? `, taken ${f.taken}` : ''}. Metadata can be faked.` : 'No camera model saved in the file.' });
  } else if (r.frames) {
    const steady = r.frames.spread < 0.12;
    out.push({ name: 'Frame consistency', val: steady ? 'steady' : 'mixed', cls: 'none', note: steady ? 'Scores stay similar from frame to frame.' : 'Some frames score much higher than others, so check the timeline.' });
  }
  if (r.media_type === 'video' && r.frames) {
    out.push({ name: 'Faces found', val: `${r.frames.with_face}/${r.frames.analysed}`, cls: 'none', note: r.frames.with_face ? 'Frames with a face were also checked on the face crop alone.' : 'No face found, so only the full frames were checked.' });
  } else {
    out.push({ name: 'Faces found', val: r.face ? String(r.face.count) : 'none', cls: 'none', note: r.face ? 'The face crop was checked on its own as well as the full picture.' : 'No face found, so only the full picture was checked.' });
  }
  return out;
}

// Where the AI models are downloaded from: your Hugging Face model repo.
// If you use another Hugging Face account, change sanjay72005 to that username.
// The app reads models.json there and offers an update whenever its version changes.
export const MODEL_BASE = 'https://huggingface.co/sanjay72005/deepscan-models/resolve/main';

export const LIMITS = { imageMB: 50, videoMB: 500 };

export const LABELS = {
  real: { title: 'Real', color: 'var(--real)', line: 'No signs of AI generation, face swapping or AI editing were found.' },
  face_swap: { title: 'Face swap', color: 'var(--fake)', line: "The face appears to be pasted onto someone else's body or footage." },
  ai_edited: { title: 'AI-edited', color: 'var(--edit)', line: 'A real photo that seems to have been upscaled, retouched or partly changed.' },
  ai_generated: { title: 'AI-generated', color: 'var(--fake)', line: 'The whole picture appears to have been created by an AI generator.' },
  fake: { title: 'Likely fake', color: 'var(--fake)', line: 'The models think this is manipulated. The current model version cannot tell which kind.' },
};

export const CLASS_NAMES = { real: 'Real', face_swap: 'Face swap', ai_edited: 'AI-edited', ai_generated: 'AI-generated' };

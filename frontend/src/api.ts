export type Voice = {
  name: string
  ref_audio_path: string
  prompt_text: string
  prompt_lang: string
  text_lang: string
}

export type TtsResult = {
  id: string
  url: string
  duration: number
  sample_rate: number
  engine: string
  latency: number
  seed?: number
}

export async function getVoices(): Promise<Record<string, Voice>> {
  const r = await fetch('/api/voices')
  if (!r.ok) throw new Error('failed to load voices')
  return r.json()
}

export async function getHealth(): Promise<{ ok: boolean; engine: string }> {
  const r = await fetch('/api/health')
  if (!r.ok) throw new Error('backend unavailable')
  return r.json()
}

export async function synthesize(text: string, voice: string, mode: string, seed?: number): Promise<TtsResult> {
  const r = await fetch('/api/tts', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, voice, mode, seed }),
  })
  if (!r.ok) {
    const msg = await r.text()
    throw new Error(msg)
  }
  return r.json()
}

export async function parseScript(
  script: string,
  defaultRole = '旁白',
  singleRole = false,
): Promise<{ clips: { role: string; text: string; mode: string }[] }> {
  const r = await fetch('/api/parse', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ script, default_role: defaultRole, single_role: singleRole }),
  })
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

export type ExportClip = {
  id: string
  audio_id: string | null
  start: number
  trim_start: number
  trim_end: number
  speed: number
  pan: number
  gain: number
  distance: number
}

export async function exportMix(
  clips: ExportClip[],
  duration: number,
): Promise<{ url: string; duration: number }> {
  const r = await fetch('/api/export', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ clips, duration }),
  })
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

/* --------------------------------- projects -------------------------------- */

export type ProjectMeta = { name: string; savedAt: string; size: number }

export async function listProjects(): Promise<ProjectMeta[]> {
  const r = await fetch('/api/projects')
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

export async function saveProject(name: string, data: any): Promise<ProjectMeta> {
  const r = await fetch('/api/projects', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, data }),
  })
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

export async function loadProject(name: string): Promise<any> {
  const r = await fetch('/api/projects/' + encodeURIComponent(name))
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

export async function deleteProject(name: string): Promise<void> {
  const r = await fetch('/api/projects/' + encodeURIComponent(name), { method: 'DELETE' })
  if (!r.ok) throw new Error(await r.text())
}
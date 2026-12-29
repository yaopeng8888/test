import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  deleteProject,
  getHealth,
  getVoices,
  listProjects,
  loadProject,
  parseScript,
  saveProject,
  synthesize,
  type ProjectMeta,
  type Voice,
} from './api'
import {
  audioUrl,
  clipDur,
  deserialize,
  serialize,
  useProjectHistory,
  type Clip,
  type Mode,
  type Track,
} from './project'
import WorkspaceRail from './WorkspaceRail'
import PrepView from './PrepView'
import TrainView from './TrainView'
import SettingsView from './SettingsView'
import LabelTimeline from './LabelTimeline'
import { Timeline, type TimelineState } from '@xzdarcy/react-timeline-editor'
import '@xzdarcy/react-timeline-editor/dist/react-timeline-editor.css'
import WavesurferPlayer from '@wavesurfer/react'

const MODE_LABEL: Record<Mode, string> = {
  normal: '常态',
  whisper: '耳语',
  breath: '气声',
  sigh: '叹气',
  laugh: '笑',
}

const ROLE_HUES = [205, 160, 45, 330, 270, 15, 120, 250]
function hueFor(s: string) {
  let h = 0
  for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) >>> 0
  return ROLE_HUES[h % ROLE_HUES.length]
}

let seq = 0
const nextId = (p: string) => `${p}${Date.now().toString(36)}_${seq++}`

type TAction = { id: string; start: number; end: number; effectId: string; movable?: boolean; flexible?: boolean }
type TRow = { id: string; actions: TAction[] }

type View = 'timeline' | 'labels' | 'prep' | 'train' | 'settings'
const AUTOSAVE_KEY = 'voice-studio.autosave.v1'

export default function App() {
  const [view, setView] = useState<View>('timeline')
  const { state, canUndo, canRedo, undo, redo, update, reset, pushPast } = useProjectHistory()
  const { tracks, clips } = state

  const [engine, setEngine] = useState('…')
  const [voices, setVoices] = useState<Record<string, Voice>>({})
  const [voiceKey, setVoiceKey] = useState('narrator')
  const [name, setName] = useState('未命名工程')
  const [script, setScript] = useState(
    '小乐（whisper）：你还没睡啊。\n旁白：窗外下着小雨。\n小乐：别怕，我在这儿。\n小乐（breath）：晚安。',
  )
  const [defaultRole, setDefaultRole] = useState('旁白')
  const [singleRole, setSingleRole] = useState(false)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [log, setLog] = useState('')
  const [playing, setPlaying] = useState(false)
  const [mixUrl, setMixUrl] = useState<string | null>(null)
  const [showOpen, setShowOpen] = useState(false)
  const [projectList, setProjectList] = useState<ProjectMeta[]>([])

  const timelineRef = useRef<TimelineState | null>(null)
  const scriptRef = useRef<HTMLTextAreaElement>(null)
  const ctxRef = useRef<AudioContext | null>(null)
  const bufRef = useRef<Map<string, AudioBuffer>>(new Map())
  const srcRef = useRef<AudioBufferSourceNode[]>([])
  const rafRef = useRef<number | null>(null)
  const clipsRef = useRef<Clip[]>([])
  clipsRef.current = clips
  const editSnapshot = useRef<{ tracks: Track[]; clips: Clip[] } | null>(null)
  const hydrated = useRef(false)

  const selected = clips.find((c) => c.id === selectedId) || null
  const voiceEntries = Object.entries(voices)
  const currentVoice = voices[voiceKey]
  const voiceUsable = Boolean(currentVoice?.ref_audio_path)
  const roleOptions = useMemo(() => {
    const names = new Set<string>(['旁白', defaultRole || '旁白'])
    // Only real roles are candidates. Empty/generic tracks like "轨道 1"
    // created by "添加轨道" must not leak into the script as a role.
    for (const c of clips) if (c.role) names.add(c.role)
    for (const t of tracks) {
      if (!t.name) continue
      if (/^轨道\s*\d*$/i.test(t.name) || /^track\s*\d*$/i.test(t.name)) continue
      names.add(t.name)
    }
    for (const raw of script.split(/\r?\n/)) {
      const line = raw.trim()
      if (!line) continue
      for (const sep of ['：', ':']) {
        const idx = line.indexOf(sep)
        if (idx > 0 && idx <= 16 && line.slice(idx + 1).trim()) {
          const head = line.slice(0, idx).replace(/[（(].*?[）)]/g, '').trim()
          if (head) names.add(head)
          break
        }
      }
    }
    return Array.from(names)
  }, [defaultRole, tracks, clips, script])

  const refreshVoices = useCallback(() => {
    getVoices()
      .then((v) => {
        setVoices(v)
        const keys = Object.keys(v)
        setVoiceKey((prev) => {
          if (prev && v[prev]?.ref_audio_path) return prev
          const usable = keys.find((k) => v[k].ref_audio_path)
          return usable || keys[0] || prev
        })
      })
      .catch(() => {})
  }, [])

  useEffect(() => {
    getHealth().then((h) => setEngine(h.engine)).catch(() => setEngine('offline'))
    refreshVoices()
    try {
      const raw = localStorage.getItem(AUTOSAVE_KEY)
      if (raw) {
        const obj = JSON.parse(raw)
        if (obj?.name) setName(obj.name)
        reset(deserialize(obj))
        setLog('已恢复上次编辑内容（本地自动保存）')
      }
    } catch {
      /* ignore */
    }
    hydrated.current = true
  }, [reset, refreshVoices])

  // Re-read the voice catalog when coming back to the timeline, so a voice
  // edited/registered in the training view (or another window) is not stale.
  useEffect(() => {
    if (view !== 'timeline') return
    refreshVoices()
    getHealth().then((h) => setEngine(h.engine)).catch(() => {})
  }, [view, refreshVoices])

  useEffect(() => {
    if (!hydrated.current) return
    const t = setTimeout(() => {
      try {
        localStorage.setItem(AUTOSAVE_KEY, JSON.stringify(serialize(name, state)))
      } catch {
        /* quota */
      }
    }, 600)
    return () => clearTimeout(t)
  }, [state, name])

  const patch = useCallback(
    (id: string, p: Partial<Clip>, record = true) =>
      update((s) => ({ ...s, clips: s.clips.map((c) => (c.id === id ? { ...c, ...p } : c)) }), record),
    [update],
  )

  const beginEdit = () => { editSnapshot.current = state }
  const endEdit = () => {
    if (editSnapshot.current) {
      pushPast(editSnapshot.current)
      editSnapshot.current = null
    }
  }

  const editorData: TRow[] = useMemo(
    () =>
      tracks.map((t) => ({
        id: t.id,
        actions: clips
          .filter((c) => c.trackId === t.id)
          .map((c) => ({
            id: c.id,
            start: c.start,
            end: c.start + clipDur(c),
            effectId: 'clip',
            movable: true,
            flexible: true,
          })),
      })),
    [tracks, clips],
  )
  const effects = useMemo(() => ({ clip: { id: 'clip', name: 'clip' } }), [])

  const onTimelineChange = useCallback(
    (data: TRow[]) => {
      const pos = new Map<string, { start: number; end: number }>()
      for (const row of data) for (const a of row.actions) pos.set(a.id, { start: a.start, end: a.end })
      update((s) => ({
        ...s,
        clips: s.clips.map((c) => {
          const p = pos.get(c.id)
          if (!p) return c
          const dur = Math.max(0.1, p.end - p.start)
          const trimEnd = Math.min(c.srcDuration || dur * c.speed, c.trimStart + dur * c.speed)
          return { ...c, start: Math.max(0, p.start), trimEnd }
        }),
      }))
    },
    [update],
  )

  async function synthClip(c: Clip, seed?: number): Promise<Partial<Clip>> {
    try {
      const r = await synthesize(c.text, voiceKey, c.mode, seed)
      return {
        status: 'ready', audioId: r.id, url: r.url, srcDuration: r.duration,
        trimStart: 0, trimEnd: r.duration, speed: 1, seed: r.seed ?? seed, error: undefined,
      }
    } catch (e: any) {
      return { status: 'error', error: String(e?.message || e) }
    }
  }

  async function regenerate(c: Clip, sameSeed = false) {
    const seed = sameSeed ? c.seed : Math.floor(Math.random() * 1e8)
    patch(c.id, { status: 'synth' }, false)
    const p = await synthClip(c, seed)
    patch(c.id, p, true)
    setLog(p.status === 'error' ? `重新生成失败：${p.error}` : `「${c.text}」已重新生成`)
  }

  async function handleImport() {
    setBusy(true)
    setLog('解析台本…')
    try {
      const { clips: parsed } = await parseScript(script, defaultRole, singleRole)
      const nextTracks = [...tracks]
      const trackOf = (role: string) => {
        let t = nextTracks.find((x) => x.name === role)
        if (!t) { t = { id: nextId('t'), name: role }; nextTracks.push(t) }
        return t.id
      }
      let cursor = clips.reduce((m, c) => Math.max(m, c.start + clipDur(c)), 0)
      const created: Clip[] = []
      for (let i = 0; i < parsed.length; i++) {
        const p = parsed[i]
        const c: Clip = {
          id: nextId('c'), trackId: trackOf(p.role), role: p.role, text: p.text,
          mode: p.mode as Mode, start: 0, trimStart: 0, trimEnd: 1.2, speed: 1,
          srcDuration: 1.2, status: 'idle',
        }
        setLog(`合成中 ${i + 1}/${parsed.length}：${p.text}`)
        Object.assign(c, await synthClip(c))
        c.start = cursor
        cursor += clipDur(c) + 0.2
        created.push(c)
      }
      update((s) => ({ tracks: nextTracks, clips: [...s.clips, ...created] }))
      setSelectedId(created[0]?.id ?? null)
      setLog(`导入 ${created.length} 句，共 ${nextTracks.length} 轨`)
    } catch (e: any) {
      setLog(`失败：${e?.message || e}`)
    } finally {
      setBusy(false)
    }
  }

  function insertRole(role: string) {
    if (!role) return
    if (singleRole) { setDefaultRole(role); return }
    const prefix = `${role}：`
    const el = scriptRef.current
    if (!el || document.activeElement !== el) {
      setScript((s) => (s && !s.endsWith('\n') ? s + '\n' : s) + prefix)
      requestAnimationFrame(() => {
        if (!el) return
        el.focus()
        const pos = el.value.length
        el.setSelectionRange(pos, pos)
      })
      return
    }
    const start = el.selectionStart
    const end = el.selectionEnd
    setScript((s) => s.slice(0, start) + prefix + s.slice(end))
    requestAnimationFrame(() => {
      el.focus()
      const pos = start + prefix.length
      el.setSelectionRange(pos, pos)
    })
  }

  async function normalizeScript() {
    setBusy(true)
    try {
      const { clips: parsed } = await parseScript(script, defaultRole, singleRole)
      const lines: string[] = []
      for (const c of parsed) {
        const mode = c.mode && c.mode !== 'normal' ? `（${c.mode}）` : ''
        const sentences = c.text.match(/[^。！？!?…]+[。！？!?…]?/g) || [c.text]
        for (const sentence of sentences) {
          const t = sentence.trim()
          if (t) lines.push(`${c.role}${mode}：${t}`)
        }
      }
      setScript(lines.join('\n'))
      setLog(`已整理为 ${lines.length} 句标准台本（按句切分）`)
    } catch (e: any) {
      setLog(`整理失败：${e?.message || e}`)
    } finally {
      setBusy(false)
    }
  }

  function addTrack() {
    const n = window.prompt('轨道名称', `轨道 ${tracks.length + 1}`)
    if (!n) return
    update((s) => ({ ...s, tracks: [...s.tracks, { id: nextId('t'), name: n }] }))
  }

  function newProject() {
    stopPlayback()
    reset({ tracks: [], clips: [] })
    setName('未命名工程')
    setSelectedId(null)
    setMixUrl(null)
    setLog('已新建空工程')
  }

  async function refreshProjects() {
    try { setProjectList(await listProjects()) } catch (e: any) { setLog(`读取工程列表失败：${e?.message || e}`) }
  }
  async function handleSave() {
    const n = window.prompt('工程名称', name)
    if (!n) return
    try {
      await saveProject(n, serialize(n, state))
      setName(n); setLog(`已保存工程「${n}」`)
    } catch (e: any) { setLog(`保存失败：${e?.message || e}`) }
  }
  async function handleOpen(n: string) {
    try {
      const data = await loadProject(n)
      reset(deserialize(data)); setName(data?.name || n); setSelectedId(null); setShowOpen(false)
      setLog(`已打开工程「${n}」`)
    } catch (e: any) { setLog(`打开失败：${e?.message || e}`) }
  }

  function stopPlayback() {
    if (rafRef.current) cancelAnimationFrame(rafRef.current)
    rafRef.current = null
    for (const s of srcRef.current) { try { s.stop() } catch { /* noop */ } }
    srcRef.current = []
    setPlaying(false)
  }
  async function loadBuf(ctx: AudioContext, url: string) {
    const cached = bufRef.current.get(url)
    if (cached) return cached
    const ab = await (await fetch(url)).arrayBuffer()
    const buf = await ctx.decodeAudioData(ab)
    bufRef.current.set(url, buf)
    return buf
  }
  async function playAll() {
    const ready = clipsRef.current.filter((c) => c.status === 'ready' && c.url)
    if (!ready.length) { setLog('还没有可播放的片段'); return }
    const ctx = ctxRef.current ?? new AudioContext()
    ctxRef.current = ctx; await ctx.resume(); stopPlayback()
    const from = timelineRef.current?.getTime() ?? 0
    const t0 = ctx.currentTime + 0.1
    let endAt = 0
    for (const c of ready) {
      const dur = clipDur(c)
      if (c.start + dur <= from) continue
      endAt = Math.max(endAt, c.start + dur)
      const buf = await loadBuf(ctx, c.url!)
      const src = ctx.createBufferSource()
      src.buffer = buf; src.playbackRate.value = c.speed
      const gain = ctx.createGain(); gain.gain.value = 1
      const panner = ctx.createPanner()
      panner.panningModel = 'HRTF'; panner.distanceModel = 'inverse'
      panner.refDistance = 1; panner.rolloffFactor = 1
      panner.positionX.value = 0; panner.positionZ.value = 0.5
      src.connect(gain).connect(panner).connect(ctx.destination)
      const rel = Math.max(0, c.start - from)
      const trimOffset = c.trimStart + Math.max(0, from - c.start) * c.speed
      const playLen = Math.max(0, c.trimEnd - trimOffset)
      if (playLen <= 0) continue
      src.start(t0 + rel, trimOffset, playLen)
      srcRef.current.push(src)
    }
    setPlaying(true)
    const tick = () => {
      const c2 = ctxRef.current
      if (!c2) return
      const t = from + (c2.currentTime - t0)
      timelineRef.current?.setTime(Math.max(0, t))
      if (t < endAt) rafRef.current = requestAnimationFrame(tick)
      else { stopPlayback(); timelineRef.current?.setTime(0) }
    }
    rafRef.current = requestAnimationFrame(tick)
  }
  function playFrom(c: Clip) {
    stopPlayback(); timelineRef.current?.setTime(c.start); void playAll()
  }
  async function exportAll() {
    const ready = clips.filter((c) => c.status === 'ready' && c.audioId)
    if (!ready.length) { setLog('没有可导出的片段'); return }
    setBusy(true)
    try {
      const total = ready.reduce((m, c) => Math.max(m, c.start + clipDur(c)), 0)
      const r = await (await import('./api')).exportMix(
        ready.map((c) => ({
          id: c.id, audio_id: c.audioId!, start: c.start,
          trim_start: c.trimStart, trim_end: c.trimEnd, speed: c.speed,
          pan: 0, gain: 1, distance: 0.4,
        })),
        total,
      )
      setMixUrl(r.url); setLog(`已导出混音（${r.duration}s）`)
    } catch (e: any) { setLog(`导出失败：${e?.message || e}`) } finally { setBusy(false) }
  }
  function downloadClip(c: Clip, idx: number) {
    if (!c.url) return
    const a = document.createElement('a')
    a.href = c.url; a.download = `${String(idx + 1).padStart(3, '0')}_${c.role}.wav`
    document.body.appendChild(a); a.click(); a.remove()
  }

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const mod = e.ctrlKey || e.metaKey
      if (!mod) return
      const k = e.key.toLowerCase()
      if (k === 'z' && !e.shiftKey) { e.preventDefault(); undo() }
      else if ((k === 'z' && e.shiftKey) || k === 'y') { e.preventDefault(); redo() }
      else if (k === 's') { e.preventDefault(); void handleSave() }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  return (
    <div className="shell">
      <WorkspaceRail view={view} onChange={setView} engine={engine} />

      <div className="workspace">
        {view === 'timeline' && (
          <div className="app">
            <header className="topbar">
              <div className="brand">Voice Studio <span className="ver">v0.1 · 时间线</span></div>
              <span className="divider" />
              <span className="engine">音色</span>
              <select
                value={voiceKey}
                onChange={(e) => setVoiceKey(e.target.value)}
                disabled={!voiceEntries.length}
                title={currentVoice
                  ? (currentVoice.ref_audio_path || '缺少参考音频，无法推理')
                  : '音色库为空'}
              >
                {voiceEntries.map(([key, v]) => (
                  <option key={key} value={key} disabled={!v.ref_audio_path}>
                    {v.name || key}{v.ref_audio_path ? '' : '（缺参考音频）'}
                  </option>
                ))}
              </select>
              <button title="重新读取音色库"
                onClick={() => { refreshVoices(); getHealth().then((h) => setEngine(h.engine)).catch(() => {}) }}>
                刷新音色
              </button>
              <div className="spacer" />
              <button onClick={newProject}>新建</button>
              <button onClick={() => { void refreshProjects(); setShowOpen(true) }}>打开</button>
              <button onClick={handleSave}>保存</button>
              <span className="divider" />
              <button onClick={undo} disabled={!canUndo}>撤销</button>
              <button onClick={redo} disabled={!canRedo}>重做</button>
              <span className="divider" />
              <button onClick={addTrack}>添加轨道</button>
              <button onClick={playing ? stopPlayback : playAll} disabled={!clips.length}>
                {playing ? '停止' : '播放'}
              </button>
              <button onClick={exportAll} disabled={busy || !clips.length}>导出整集</button>
            </header>

            <div className="main">
              <aside className="panel">
                <div className="panel-title">工程</div>
                <input className="name-input" value={name} onChange={(e) => setName(e.target.value)} />
                {voiceKey && !voiceUsable && (
                  <div className="hint" style={{ color: '#fbbf24' }}>
                    当前音色缺少参考音频，无法推理。请到「模型训练」页填写参考音频并重新注册。
                  </div>
                )}
                <div className="panel-title" style={{ marginTop: 12 }}>台本</div>
                <div className="row" style={{ margin: '4px 0' }}>
                  <label>默认角色</label>
                  <select value={defaultRole} onChange={(e) => {
                    const val = e.target.value
                    if (val === '__new__') {
                      const name = window.prompt('新角色名称', '')
                      if (name?.trim()) setDefaultRole(name.trim())
                      return
                    }
                    setDefaultRole(val)
                  }}>
                    {roleOptions.map((r) => <option key={r} value={r}>{r}</option>)}
                    <option value="__new__">＋ 新建角色…</option>
                  </select>
                </div>
                <label style={{ display: 'flex', alignItems: 'center', gap: 6, margin: '4px 0', fontSize: 11, color: '#8b95a1', cursor: 'pointer' }}>
                  <input type="checkbox" checked={singleRole} onChange={(e) => setSingleRole(e.target.checked)} />
                  单角色演绎（不解析「角色：」前缀）
                </label>
                {!singleRole && (
                  <div className="row" style={{ margin: '4px 0', gap: 4 }}>
                    {roleOptions.map((r) => (
                      <button key={r} type="button" className="mini" title={`插入 ${r}：`}
                        onClick={() => insertRole(r)}>{r}</button>
                    ))}
                  </div>
                )}
                <textarea ref={scriptRef} value={script} onChange={(e) => setScript(e.target.value)} spellCheck={false} />
                <div className="hint">
                  <code>角色：台词</code> · <code>角色（whisper）：台词</code> · <code>[叹气] 台词</code>；
                  不写角色前缀的行用「默认角色」。
                </div>
                <button disabled={busy} onClick={() => void normalizeScript()}>整理为标准格式（按句切分）</button>
                <button className="primary" disabled={busy} onClick={handleImport}>
                  {busy ? '合成中…' : '导入台本并合成'}
                </button>
                <div className="panel-title" style={{ marginTop: 14 }}>轨道（{tracks.length}）</div>
                <div className="track-list">
                  {tracks.map((t) => (
                    <div key={t.id} className="track-row">
                      <span className="swatch" style={{ background: `hsl(${hueFor(t.name)} 60% 45%)` }} />
                      <span className="tname">{t.name}</span>
                      <button className="mini" onClick={() => update((s) => ({
                        tracks: s.tracks.filter((x) => x.id !== t.id),
                        clips: s.clips.filter((c) => c.trackId !== t.id),
                      }))}>删除</button>
                    </div>
                  ))}
                  {!tracks.length && <div className="hint">还没有轨道</div>}
                </div>
                {mixUrl && (
                  <div style={{ marginTop: 12 }}>
                    <div className="panel-title">混音预览</div>
                    <audio controls src={mixUrl} style={{ width: '100%' }} />
                    <a className="link" href={mixUrl} download="mix.wav">下载 mix.wav</a>
                  </div>
                )}
                <div className="log">{log}</div>
              </aside>

              <section className="center">
                <div className="timeline-wrap">
                  {tracks.length ? (
                    <Timeline
                      ref={timelineRef}
                      editorData={editorData as any}
                      effects={effects as any}
                      scale={1} scaleWidth={70} startLeft={0} minScaleCount={30} rowHeight={46}
                      gridSnap dragLine
                      onClickAction={(_e: any, p: any) => setSelectedId(p.action.id)}
                      onChange={onTimelineChange as any}
                      getActionRender={(action: any) => {
                        const c = clips.find((x) => x.id === action.id)
                        if (!c) return null
                        return (
                          <div className="tl-clip" style={{
                            background: `hsl(${hueFor(c.role)} 48% 26%)`,
                            borderColor: `hsl(${hueFor(c.role)} 65% 50%)`,
                          }} title={`${c.role}：${c.text}`}>
                            <span className="tl-role">{c.role}</span>
                            <span className="tl-text">{c.text}</span>
                            {c.status === 'synth' && <span className="tl-state">合成中…</span>}
                            {c.status === 'error' && <span className="tl-state err">失败</span>}
                          </div>
                        )
                      }}
                    />
                  ) : (
                    <div className="empty">
                      <div>空工程</div>
                      <div className="hint">点「添加轨道」，或左侧导入台本自动建轨</div>
                    </div>
                  )}
                </div>
              </section>
            </div>

            <section className="detail">
              {selected ? (
                <>
                  <div className="detail-head">
                    <span className="k">角色</span>
                    <select className="role-input" value={selected.role} onFocus={beginEdit} onBlur={endEdit}
                      onChange={(e) => {
                        const val = e.target.value
                        if (val === '__new__') {
                          const name = window.prompt('新角色名称', '')
                          if (name?.trim()) patch(selected.id, { role: name.trim() }, false)
                          return
                        }
                        patch(selected.id, { role: val }, false)
                      }}>
                      {roleOptions.map((r) => <option key={r} value={r}>{r}</option>)}
                      {!roleOptions.includes(selected.role) && <option value={selected.role}>{selected.role}</option>}
                      <option value="__new__">＋ 新建角色…</option>
                    </select>
                    <span className="k">模式</span>
                    <select value={selected.mode} onChange={(e) => patch(selected.id, { mode: e.target.value as Mode })}>
                      {(Object.keys(MODE_LABEL) as Mode[]).map((m) => (
                        <option key={m} value={m}>{MODE_LABEL[m]}</option>
                      ))}
                    </select>
                    <input className="text-input" value={selected.text} onFocus={beginEdit} onBlur={endEdit}
                      onChange={(e) => patch(selected.id, { text: e.target.value }, false)} />
                    <button disabled={busy} onClick={() => void regenerate(selected)}>重新生成</button>
                    <button disabled={selected.status !== 'ready'} onClick={() => playFrom(selected)}>试听</button>
                    <button disabled={selected.status !== 'ready'}
                      onClick={() => downloadClip(selected, clips.findIndex((c) => c.id === selected.id))}>
                      导出本句
                    </button>
                    <button disabled={selected.status !== 'ready' || !selected.seed}
                      onClick={() => void regenerate(selected, true)}>同种子</button>
                    <button onClick={() => {
                      update((s) => ({ ...s, clips: s.clips.filter((c) => c.id !== selected.id) }))
                      setSelectedId(null)
                    }}>删除片段</button>
                  </div>
                  <div className="detail-row">
                    <span className="k">速度</span>
                    <input type="range" min={0.5} max={2} step={0.05} value={selected.speed}
                      onChange={(e) => patch(selected.id, { speed: parseFloat(e.target.value) }, false)}
                      onPointerUp={endEdit} onFocus={beginEdit} onBlur={endEdit} />
                    <span className="v">{selected.speed.toFixed(2)}×</span>
                    <span className="k">起点</span>
                    <input type="number" step={0.1} min={0} value={selected.start.toFixed(2)}
                      onChange={(e) => patch(selected.id, { start: Math.max(0, parseFloat(e.target.value) || 0) })}
                      style={{ width: 70 }} />
                    <span className="k">源长度</span>
                    <span className="v">{(selected.srcDuration || 0).toFixed(2)}s</span>
                    <span className="k">裁剪</span>
                    <span className="v">{(selected.trimStart || 0).toFixed(2)}–{(selected.trimEnd || 0).toFixed(2)}s</span>
                    <button onClick={() => patch(selected.id, { trimStart: 0, trimEnd: selected.srcDuration, speed: 1 })}>
                      重置裁剪
                    </button>
                  </div>
                  {selected.url ? (
                    <WavesurferPlayer key={selected.url} url={selected.url} height={52}
                      waveColor="#6ea8fe" progressColor="#d0e2ff" cursorColor="transparent" />
                  ) : (
                    <div className="empty-detail">{selected.status === 'synth' ? '合成中…' : '尚未合成'}</div>
                  )}
                  {selected.error && <div className="err">{selected.error}</div>}
                </>
              ) : (
                <div className="empty-detail">
                  {tracks.length ? '点时间线上的片段查看 / 编辑；拖动两端可裁剪' : '先新建轨道或导入台本'}
                </div>
              )}
            </section>
          </div>
        )}

        {view === 'prep' && <PrepView />}
        {view === 'labels' && <LabelTimeline />}
        {view === 'train' && <TrainView onVoicesChanged={refreshVoices} />}
        {view === 'settings' && <SettingsView onChanged={() => { getHealth().then((h) => setEngine(h.engine)).catch(() => {}) }} />}
      </div>

      {showOpen && (
        <div className="modal-mask" onClick={() => setShowOpen(false)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-title">打开工程</div>
            <div className="proj-list">
              {projectList.map((p) => (
                <div key={p.name} className="proj-row">
                  <button className="proj-name" onClick={() => void handleOpen(p.name)}>{p.name}</button>
                  <span className="proj-time">{p.savedAt || ''}</span>
                  <button className="mini" onClick={async () => { await deleteProject(p.name); void refreshProjects() }}>删除</button>
                </div>
              ))}
              {!projectList.length && <div className="hint">还没有保存过的工程</div>}
            </div>
            <button className="modal-close" onClick={() => setShowOpen(false)}>关闭</button>
          </div>
        </div>
      )}
    </div>
  )
}

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Timeline, type TimelineState } from '@xzdarcy/react-timeline-editor'

type Item = { file: string; rel: string; text: string; status: string }
type Action = { id: string; start: number; end: number; effectId: string; movable: boolean; flexible: boolean }
type Row = { id: string; actions: Action[] }
const API = '/api/gsv'
let waveformContext: AudioContext | null = null

function WaveformBars({ url }: { url: string }) {
  const [bars, setBars] = useState<number[]>([])
  useEffect(() => {
    let disposed = false
    const load = async () => {
      try {
        const response = await fetch(url)
        const buffer = await response.arrayBuffer()
        waveformContext ||= new AudioContext()
        const audio = await waveformContext.decodeAudioData(buffer)
        const data = audio.getChannelData(0)
        const count = 48
        const step = Math.max(1, Math.floor(data.length / count))
        const next = Array.from({ length: count }, (_, i) => {
          let peak = 0
          for (let j = i * step; j < Math.min(data.length, (i + 1) * step); j++) peak = Math.max(peak, Math.abs(data[j]))
          return Math.max(3, Math.round(peak * 100))
        })
        if (!disposed) setBars(next)
      } catch { if (!disposed) setBars([]) }
    }
    void load()
    return () => { disposed = true }
  }, [url])
  return <span className="action-waveform">{(bars.length ? bars : Array(48).fill(8)).map((height, i) => <i key={i} style={{ height: `${height}%` }} />)}</span>
}

async function request(path: string, init?: RequestInit) {
  const r = await fetch(API + path, init)
  const d = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(d.detail || JSON.stringify(d))
  return d
}

export default function LabelTimeline() {
  const [dataset, setDataset] = useState('gali')
  const [datasets, setDatasets] = useState<string[]>([])
  const [items, setItems] = useState<Item[]>([])
  const [rows, setRows] = useState<Row[]>([{ id: 'labels', actions: [] }])
  const [selected, setSelected] = useState<string | null>(null)
  const [playing, setPlaying] = useState<string | null>(null)
  const [log, setLog] = useState('')
  const [draftText, setDraftText] = useState('')
  const audioRef = useRef<HTMLAudioElement | null>(null)
  const timelineRef = useRef<TimelineState | null>(null)
  const rafRef = useRef<number | null>(null)
  const scrollRef = useRef<HTMLDivElement | null>(null)
  const baseStarts = useRef<Record<string, number>>({})

  const load = useCallback(async (name: string) => {
    if (!name) return
    try {
      const r = await request(`/datasets/${encodeURIComponent(name)}/items`)
      setItems(r.items || [])
      const durations = await Promise.all((r.items || []).map((it: Item) => new Promise<number>((resolve) => {
        const a = new Audio(`${API}/datasets/${encodeURIComponent(name)}/clip?path=${encodeURIComponent(it.rel)}`)
        a.onloadedmetadata = () => resolve(Math.max(0.1, a.duration || 0.1))
        a.onerror = () => resolve(1)
      })))
      let cursor = 0
      const starts: Record<string, number> = {}
      setRows([{ id: 'labels', actions: (r.items || []).map((it: Item, i: number) => {
        const start = cursor; const end = cursor + durations[i]; cursor = end + 0.05; starts[it.file] = start
        return { id: it.file, start, end, effectId: 'label', movable: true, flexible: true }
      }) }])
      baseStarts.current = starts
      setLog(`已加载 ${r.count} 个 ASR/标注片段`)
    } catch (e: any) { setLog(`加载失败：${e.message}`) }
  }, [])

  useEffect(() => { request('/datasets').then((r) => {
    const names = (r || []).map((x: { name: string }) => x.name)
    setDatasets(names)
    const initial = names.includes('gali') ? 'gali' : names[0] || ''
    setDataset(initial); if (initial) void load(initial)
  }).catch((e: any) => setLog(e.message)) }, [load])

  const selectedAction = useMemo(() => rows[0]?.actions.find((x) => x.id === selected), [rows, selected])
  const selectedItem = items.find((x) => x.file === selected)

  function stop() {
    audioRef.current?.pause(); audioRef.current = null; setPlaying(null)
    if (rafRef.current) cancelAnimationFrame(rafRef.current)
    rafRef.current = null
  }

  function play(file: string) {
    if (playing === file) { stop(); return }
    const item = items.find((x) => x.file === file)
    if (!item) return
    stop()
    const action = rows[0]?.actions.find((x) => x.id === file)
    if (!action) return
    const a = new Audio(`${API}/datasets/${encodeURIComponent(dataset)}/clip?path=${encodeURIComponent(item.rel)}`)
    audioRef.current = a
    a.addEventListener('error', () => { setLog(`音频接口失败：${a.error?.message || '无法读取音频'}`); stop() }, { once: true })
    const t0 = performance.now()
    const tick = (now: number) => {
      const t = action.start + (now - t0) / 1000
      timelineRef.current?.setTime(Math.min(action.end, t))
      if (scrollRef.current) scrollRef.current.scrollLeft = Math.max(0, t * 70 - scrollRef.current.clientWidth * 0.6)
      if (!audioRef.current?.paused && t < action.end) rafRef.current = requestAnimationFrame(tick)
    }
    a.onended = () => { stop(); timelineRef.current?.setTime(action.end) }
    a.volume = 1
    a.load()
    a.play().then(() => {
      setPlaying(file); timelineRef.current?.setTime(action.start); rafRef.current = requestAnimationFrame(tick)
    }).catch((e) => { setLog(`播放失败：${e.message || '浏览器拒绝播放'}`); stop() })
  }

  async function saveText() {
    if (!selectedItem) return
    const next = items.map((it) => it.file === selectedItem.file ? { ...it, text: draftText, status: draftText.trim() ? 'label' : 'nonlang', speaker: 'sliced', lang: 'ZH', path: it.rel } : { ...it, speaker: 'sliced', lang: 'ZH', path: it.rel })
    try {
      await request(`/datasets/${encodeURIComponent(dataset)}/items`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ items: next }) })
      setItems(next); setLog('文字已保存')
    } catch (e: any) { setLog(`文字保存失败：${e.message}`) }
  }

  async function applyTrim() {
    if (!selectedAction) return
    try {
      const base = baseStarts.current[selectedAction.id] || 0
      const start = Math.max(0, selectedAction.start - base)
      const end = Math.max(start + 0.01, selectedAction.end - base)
      await request(`/datasets/${encodeURIComponent(dataset)}/items/edit`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ operation: 'trim', files: [selectedAction.id], start_ms: Math.round(start * 1000), end_ms: Math.round(end * 1000) }) })
      setLog(`已应用裁剪：${selectedAction.id}`); await load(dataset)
    } catch (e: any) { setLog(`裁剪失败：${e.message}`) }
  }

  return <div className="label-timeline-view">
    <header className="topbar"><div className="brand">文本标注时间线 <span className="ver">ASR / 裁剪 / 播放</span></div>
      <select value={dataset} onChange={(e) => { setDataset(e.target.value); void load(e.target.value) }}>{datasets.map((x) => <option key={x}>{x}</option>)}</select>
      <button onClick={() => void load(dataset)}>刷新</button><button onClick={() => selected ? play(selected) : undefined}>{playing ? '暂停' : '播放'}</button><button disabled={!selectedAction} onClick={() => void applyTrim()}>应用裁剪</button>
    </header>
    <div className="label-timeline-help">点击片段播放/暂停。拖动片段移动位置，拖动左右边界调整裁剪范围。文字来自 ASR，可回到工程准备页修改标注。</div>
    {selectedItem && <div className="label-edit-bar"><textarea value={draftText} onChange={(e) => setDraftText(e.target.value)} placeholder="修改 ASR 文本，留空表示非语言" /><button onClick={() => void saveText()}>保存文字</button></div>}
    <div className="label-timeline-texts">{items.map((it) => <div key={it.file} className={selected === it.file ? 'label-text selected' : 'label-text'} onClick={() => { setSelected(it.file); setDraftText(it.text); play(it.file) }}><b>{it.text || '（非语言 / 未标注）'}</b><span>{it.file}</span></div>)}</div>
    <div ref={scrollRef} className="timeline-wrap label-timeline-wrap"><Timeline ref={timelineRef} editorData={rows as any} effects={{ label: { id: 'label', name: 'ASR' } } as any} scale={1} scaleWidth={70} startLeft={0} minScaleCount={30} rowHeight={64}
      onClickAction={(_e: any, p: any) => { setSelected(p.action.id); setDraftText(items.find((x) => x.file === p.action.id)?.text || ''); play(p.action.id) }}
      onChange={(next: any) => setRows(next)} getActionRender={(action: any) => {
        const it = items.find((x) => x.file === action.id)
        const url = it ? `${API}/datasets/${encodeURIComponent(dataset)}/clip?path=${encodeURIComponent(it.rel)}` : ''
        return <div className={`label-action ${playing === action.id ? 'playing' : ''}`}><WaveformBars url={url} /><span className="action-text">{it?.text || '（非语言）'}</span></div>
      }} />
    </div>
    <pre className="log-box">{log}</pre>
  </div>
}

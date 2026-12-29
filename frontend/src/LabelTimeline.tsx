import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Timeline, type TimelineState } from '@xzdarcy/react-timeline-editor'

type Status = 'label' | 'nonlang' | 'excluded' | 'unlabeled'
type Item = {
  file: string
  rel: string
  text: string
  status: Status
  type?: string
  speaker?: string
  lang?: string
  duration?: number
}
type Action = { id: string; start: number; end: number; effectId: string; movable: boolean; flexible: boolean }
type Row = { id: string; actions: Action[] }
type TypeMap = { speech: string[]; nonlang: string[] }

const API = '/api/gsv'
const DEFAULT_TYPES: TypeMap = {
  speech: ['常态', '欣喜', '平淡', '沮丧'],
  nonlang: ['笑', '呼气', '啵啵', '叹气'],
}
let waveformContext: AudioContext | null = null

function WaveformBars({ url, active }: { url: string; active: boolean }) {
  const [bars, setBars] = useState<number[]>([])
  useEffect(() => {
    if (!active || !url) { setBars([]); return }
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
  }, [url, active])
  // Rendering all 165 clips used to fire 165 audio downloads + decodes and
  // made "refresh" feel frozen. Waveforms now load only for the selected or
  // playing clip; the rest use a lightweight placeholder until opened.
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
  const [types, setTypes] = useState<TypeMap>(DEFAULT_TYPES)
  const [rows, setRows] = useState<Row[]>([{ id: 'labels', actions: [] }])
  const [selected, setSelected] = useState<string | null>(null)
  const [playing, setPlaying] = useState<string | null>(null)
  const [log, setLog] = useState('')
  const [draftText, setDraftText] = useState('')
  const [splitTime, setSplitTime] = useState(0)
  const [saveState, setSaveState] = useState('')
  const audioRef = useRef<HTMLAudioElement | null>(null)
  const timelineRef = useRef<TimelineState | null>(null)
  const rafRef = useRef<number | null>(null)
  const scrollRef = useRef<HTMLDivElement | null>(null)
  const baseStarts = useRef<Record<string, number>>({})
  const saveChain = useRef<Promise<unknown> | null>(null)
  const autoTimer = useRef<number | null>(null)

  const load = useCallback(async (name: string) => {
    if (!name) return
    try {
      const r = await request(`/datasets/${encodeURIComponent(name)}/items`)
      const next: Item[] = r.items || []
      setItems(next)
      setTypes(r.types || DEFAULT_TYPES)
      let cursor = 0
      const starts: Record<string, number> = {}
      setRows([{ id: 'labels', actions: next.map((it) => {
        const duration = Math.max(0.1, Number(it.duration) || 0.1)
        const start = cursor; const end = cursor + duration; cursor = end + 0.05
        starts[it.file] = start
        return { id: it.file, start, end, effectId: 'label', movable: true, flexible: true }
      }) }])
      baseStarts.current = starts
      setLog(`已加载 ${next.length} 个 ASR/标注片段`)
    } catch (e: any) { setLog(`加载失败：${e.message}`) }
  }, [])

  useEffect(() => {
    request('/datasets').then((r) => {
      const names = (r || []).map((x: { name: string }) => x.name)
      setDatasets(names)
      const initial = names.includes('gali') ? 'gali' : names[0] || ''
      setDataset(initial); if (initial) void load(initial)
    }).catch((e: any) => setLog(e.message))
  }, [load])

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

  const persist = useCallback(async (next: Item[], message: string) => {
    const run = (saveChain.current || Promise.resolve()).catch(() => {}).then(async () => {
      setSaveState('保存中…')
      try {
        await request(`/datasets/${encodeURIComponent(dataset)}/items`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ items: next }),
        })
        setSaveState(`已保存 ${new Date().toLocaleTimeString()}`)
        setLog(message)
      } catch (e: any) {
        setSaveState('保存失败'); setLog(`保存失败：${e.message}`)
      }
    })
    saveChain.current = run
    return run
  }, [dataset])

  const saveTextFor = useCallback(async (file: string, text: string) => {
    if (!file) return
    const next = items.map((it) => it.file === file
      ? { ...it, text, status: (text.trim() ? 'label' : 'nonlang') as Status }
      : it)
    setItems(next)
    await persist(next, '文字已自动保存')
  }, [items, persist])

  // Debounced auto-save for text corrections. Like the original Submit Text,
  // but no manual button is required; leaving an item also flushes it below.
  useEffect(() => {
    if (!selected) return
    const it = items.find((x) => x.file === selected)
    if (!it || (it.text || '') === draftText) return
    if (autoTimer.current) window.clearTimeout(autoTimer.current)
    autoTimer.current = window.setTimeout(() => {
      autoTimer.current = null
      void saveTextFor(selected, draftText)
    }, 700)
    return () => {
      if (autoTimer.current) {
        window.clearTimeout(autoTimer.current)
        autoTimer.current = null
      }
    }
  }, [draftText, selected, items, saveTextFor])

  async function flushText() {
    if (autoTimer.current) {
      window.clearTimeout(autoTimer.current)
      autoTimer.current = null
    }
    if (!selected || !selectedItem) return
    if ((selectedItem.text || '') !== draftText) await saveTextFor(selected, draftText)
  }

  function openItem(file: string) {
    if (selected && selected !== file) {
      const old = items.find((x) => x.file === selected)
      if (old && (old.text || '') !== draftText) void saveTextFor(selected, draftText)
    }
    if (selected !== file) {
      setSelected(file)
      setDraftText(items.find((x) => x.file === file)?.text || '')
    }
    play(file)
  }

  async function createType(top: 'speech' | 'nonlang', name: string) {
    const r = await request(`/datasets/${encodeURIComponent(dataset)}/types`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ top, name }),
    })
    setTypes(r.types)
  }

  async function changeType(value: string) {
    if (!selected || !selectedItem) return
    let name = value
    if (value === '__new__') {
      const top: 'speech' | 'nonlang' = selectedItem.status === 'nonlang' ? 'nonlang' : 'speech'
      const entered = window.prompt(top === 'speech' ? '新语言类型名称' : '新非语言类型名称', '')
      if (!entered?.trim()) return
      name = entered.trim()
      try { await createType(top, name) } catch (e: any) { setLog(`新建类型失败：${e.message}`); return }
    }
    const next = items.map((it) => it.file === selected ? { ...it, type: name } : it)
    setItems(next)
    await persist(next, name ? `已设置类型：${name}` : '已清除类型')
  }

  async function saveText() {
    if (!selectedItem) return
    await saveTextFor(selectedItem.file, draftText)
  }

  async function applyTrim() {
    if (!selectedAction) return
    try {
      await flushText()
      const base = baseStarts.current[selectedAction.id] || 0
      const start = Math.max(0, selectedAction.start - base)
      const end = Math.max(start + 0.01, selectedAction.end - base)
      await request(`/datasets/${encodeURIComponent(dataset)}/items/edit`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ operation: 'trim', files: [selectedAction.id], start_ms: Math.round(start * 1000), end_ms: Math.round(end * 1000) }),
      })
      setLog(`已应用裁剪：${selectedAction.id}`); await load(dataset)
    } catch (e: any) { setLog(`裁剪失败：${e.message}`) }
  }

  async function applySplit() {
    if (!selectedAction || !selectedItem) return
    const base = baseStarts.current[selectedAction.id] || 0
    const local = splitTime - base
    const duration = selectedItem.duration || Math.max(0.1, selectedAction.end - selectedAction.start)
    if (local <= 0.05 || local >= duration - 0.05) {
      setLog('先在时间轴的片段时间位置点击刀口，再点“切开”'); return
    }
    try {
      await flushText()
      const r = await request(`/datasets/${encodeURIComponent(dataset)}/items/edit`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ operation: 'split', files: [selectedAction.id], split_ms: Math.round(local * 1000) }),
      })
      setLog(`已切开：${(r.files || [selectedAction.id]).join(' / ')}`); await load(dataset)
    } catch (e: any) { setLog(`切开失败：${e.message}`) }
  }

  const editTypeList = selectedItem
    ? (selectedItem.status === 'label' ? types.speech : selectedItem.status === 'nonlang' ? types.nonlang : [])
    : []
  const typeShown = selectedItem?.type && !editTypeList.includes(selectedItem.type)
    ? [selectedItem.type, ...editTypeList] : editTypeList

  return <div className="label-timeline-view">
    <header className="topbar"><div className="brand">文本标注时间线 <span className="ver">ASR / 裁剪 / 切开 / 播放</span></div>
      <select value={dataset} onChange={(e) => { setDataset(e.target.value); setSelected(null); setDraftText(''); void load(e.target.value) }}>{datasets.map((x) => <option key={x}>{x}</option>)}</select>
      <button onClick={() => void load(dataset)}>刷新</button>
      <button onClick={() => selected ? play(selected) : undefined}>{playing ? '暂停' : '播放'}</button>
      <button disabled={!selectedAction} onClick={() => void applyTrim()}>应用裁剪</button>
      <button disabled={!selectedAction} onClick={() => void applySplit()}>✂ 切开</button>
    </header>
    <div className="label-timeline-help">
      点击片段播放/暂停，拖动片段左右边界调整裁剪范围。点击时间轴或片段内部定位刀口（当前刀口 {splitTime.toFixed(2)}s），再点“✂ 切开”；先“应用裁剪”再切开也可以。文字和类型修改会自动保存。
    </div>
    {selectedItem && <div className="label-edit-bar">
      <textarea value={draftText} onChange={(e) => setDraftText(e.target.value)} onBlur={() => void flushText()} placeholder="修改 ASR 文本，留空表示非语言" />
      <select value={selectedItem.type || ''} disabled={!editTypeList.length} onChange={(e) => void changeType(e.target.value)}>
        <option value="">类型…</option>
        {typeShown.map((name) => <option key={name} value={name}>{name}</option>)}
        {editTypeList.length > 0 && <option value="__new__">＋ 新建类型…</option>}
      </select>
      <button onClick={() => void saveText()}>保存文字</button>
      <span className="hint" style={{ margin: 0 }}>{saveState}</span>
    </div>}
    <div className="label-timeline-texts">{items.map((it) => <div key={it.file} className={selected === it.file ? 'label-text selected' : 'label-text'} onClick={() => openItem(it.file)}><b>{it.text || '（非语言 / 未标注）'}</b><span>{it.file}{it.type ? ` · ${it.type}` : ''}</span></div>)}</div>
    <div ref={scrollRef} className="timeline-wrap label-timeline-wrap"><Timeline ref={timelineRef} editorData={rows as any} effects={{ label: { id: 'label', name: 'ASR' } } as any} scale={1} scaleWidth={70} startLeft={0} minScaleCount={30} rowHeight={64}
      onClickTimeArea={(time: number) => { setSplitTime(time); timelineRef.current?.setTime(time); return true }}
      onClickAction={(_e: any, p: any) => { setSplitTime(p.time ?? 0); openItem(p.action.id) }} onChange={(next: any) => setRows(next)} getActionRender={(action: any) => {
        const it = items.find((x) => x.file === action.id)
        const url = it ? `${API}/datasets/${encodeURIComponent(dataset)}/clip?path=${encodeURIComponent(it.rel)}` : ''
        return <div className={`label-action ${playing === action.id ? 'playing' : ''}`}><WaveformBars url={url} active={selected === action.id || playing === action.id} /><span className="action-text">{it?.text || '（非语言）'}</span></div>
      }} />
    </div>
    <pre className="log-box">{log}</pre>
  </div>
}

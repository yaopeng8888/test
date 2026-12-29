import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import WaveSurfer from 'wavesurfer.js'
import RegionsPlugin from 'wavesurfer.js/dist/plugins/regions.esm.js'

type Status = 'label' | 'nonlang' | 'excluded' | 'unlabeled'
type Item = {
  file: string
  path: string
  rel: string
  text: string
  status: Status
  type?: string
  speaker: string
  lang: string
  duration?: number
}
type TypeMap = { speech: string[]; nonlang: string[] }

const API = '/api/gsv'
const PAGE_SIZE = 10
const DEFAULT_TYPES: TypeMap = {
  speech: ['常态', '欣喜', '平淡', '沮丧'],
  nonlang: ['笑', '呼气', '啵啵', '叹气'],
}

function ClipWaveform({ url, onRange }: { url: string; onRange: (start: number, end: number) => void }) {
  const container = useRef<HTMLDivElement>(null)
  const wsRef = useRef<WaveSurfer | null>(null)
  useEffect(() => {
    if (!container.current) return
    const regions = RegionsPlugin.create()
    const ws = WaveSurfer.create({
      container: container.current,
      height: 110,
      waveColor: '#93b4d8',
      progressColor: '#2878d0',
      cursorColor: '#e65151',
      normalize: true,
      plugins: [regions],
    })
    wsRef.current = ws
    ws.load(url)
    const onReady = () => {
      const end = ws.getDuration()
      regions.addRegion({ start: 0, end, color: 'rgba(40,120,208,0.18)', drag: true, resize: true })
      onRange(0, end)
    }
    const onUpdated = (region: { start: number; end: number }) => onRange(region.start, region.end)
    ws.on('ready', onReady)
    regions.on('region-updated', onUpdated)
    return () => {
      wsRef.current = null
      ws.destroy()
    }
  }, [url, onRange])
  return <div className="waveform-editor">
    <div ref={container} />
    <button type="button" className="mini" onClick={() => {
      const ws = wsRef.current
      if (!ws) return
      if (ws.isPlaying()) ws.pause()
      else void ws.play()
    }}>播放 / 暂停</button>
  </div>
}

async function req(path: string, init?: RequestInit) {
  const r = await fetch(API + path, init)
  const data = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(data.detail || JSON.stringify(data))
  return data
}

export default function LabelEditor({ dataset }: { dataset: string | null }) {
  const [items, setItems] = useState<Item[]>([])
  const [types, setTypes] = useState<TypeMap>(DEFAULT_TYPES)
  const [source, setSource] = useState('')
  const [busy, setBusy] = useState(false)
  const [log, setLog] = useState('')
  const [saveState, setSaveState] = useState('')
  const [selectedFiles, setSelectedFiles] = useState<string[]>([])
  const [page, setPage] = useState(0)
  const [trimStart, setTrimStart] = useState(0)
  const [trimEnd, setTrimEnd] = useState(0)
  const [mergeInterval, setMergeInterval] = useState(0)
  const saveTimer = useRef<number | null>(null)
  const loadedItems = useRef<Item[] | null>(null)
  const saveChain = useRef<Promise<unknown> | null>(null)
  const selectedItem = selectedFiles.length === 1 ? items.find((it) => it.file === selectedFiles[0]) : undefined

  const persist = useCallback(async (next: Item[], silent = true) => {
    if (!dataset) return
    if (!silent) setBusy(true)
    const run = (saveChain.current || Promise.resolve()).catch(() => {}).then(async () => {
      setSaveState('保存中…')
      try {
        const r = await req(`/datasets/${encodeURIComponent(dataset)}/items`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ items: next }),
        })
        setSaveState(`已保存 ${new Date().toLocaleTimeString()}`)
        setLog(`已保存：文字 ${r.label} · 非语言 ${r.nonlang} · 排除 ${r.excluded}`)
      } catch (e: any) {
        setSaveState('保存失败')
        setLog(`保存失败：${e.message}`)
      } finally {
        if (!silent) setBusy(false)
      }
    })
    saveChain.current = run
    return run
  }, [dataset])

  const load = useCallback(async () => {
    if (!dataset) { loadedItems.current = null; setItems([]); return }
    setBusy(true); setLog('读取逐句列表…')
    loadedItems.current = null
    try {
      const r = await req(`/datasets/${encodeURIComponent(dataset)}/items`)
      const nextItems: Item[] = r.items || []
      loadedItems.current = nextItems
      setItems(nextItems)
      setTypes(r.types || DEFAULT_TYPES)
      setSource(r.source)
      setSelectedFiles([]); setTrimStart(0); setTrimEnd(0); setPage(0)
      setSaveState('')
      setLog(`已加载 ${r.count} 句（来源 ${r.source}/）`)
    } catch (e: any) { setLog(`加载失败：${e.message}`) }
    finally { setBusy(false) }
  }, [dataset])

  useEffect(() => { void load() }, [load])

  // Auto-save while typing/categorising, like the original "Submit Text" but
  // without requiring a manual button. The old implementation rebuilt the
  // waveform on every render because its callback was not stable; keep that
  // callback stable here as well.
  useEffect(() => {
    if (!dataset) return
    if (!loadedItems.current || items === loadedItems.current) return
    if (saveTimer.current) window.clearTimeout(saveTimer.current)
    saveTimer.current = window.setTimeout(() => {
      saveTimer.current = null
      void persist(items, true)
    }, 700)
    return () => {
      if (saveTimer.current) {
        window.clearTimeout(saveTimer.current)
        saveTimer.current = null
      }
    }
  }, [items, dataset, persist])

  const flushSave = useCallback(async () => {
    if (saveTimer.current) {
      window.clearTimeout(saveTimer.current)
      saveTimer.current = null
    }
    await persist(items, true)
  }, [items, persist])

  useEffect(() => {
    const pages = Math.max(1, Math.ceil(items.length / PAGE_SIZE))
    if (page >= pages) setPage(pages - 1)
  }, [items.length, page])

  function update(idx: number, patch: Partial<Item>) {
    setItems((prev) => prev.map((it, i) => (i === idx ? { ...it, ...patch } : it)))
  }

  async function changeType(idx: number, it: Item, value: string) {
    if (value !== '__new__') { update(idx, { type: value }); return }
    const top: 'speech' | 'nonlang' = it.status === 'nonlang' ? 'nonlang' : 'speech'
    const name = window.prompt(top === 'speech' ? '新语言类型名称（如：欣喜）' : '新非语言类型名称（如：啵啵）', '')
    if (!name?.trim()) return
    try {
      const r = await req(`/datasets/${encodeURIComponent(dataset!)}/types`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ top, name: name.trim() }),
      })
      setTypes(r.types)
      update(idx, { type: name.trim() })
    } catch (e: any) { setLog(`新建类型失败：${e.message}`) }
  }

  async function save() {
    await flushSave()
  }

  async function edit(operation: 'trim' | 'merge' | 'delete') {
    if (!dataset || !selectedFiles.length) return
    if (operation === 'trim' && selectedFiles.length !== 1) { setLog('裁剪只能选择一个切片'); return }
    const ordered = items.filter((it) => selectedFiles.includes(it.file)).map((it) => it.file)
    const mergeIntervalMs = Math.max(0, Math.round(mergeInterval * 1000))
    if (operation === 'merge') {
      if (ordered.length < 2) { setLog('合并至少需要两个切片'); return }
      if (!window.confirm(`按当前顺序合并选中的 ${ordered.length} 个切片？音频会拼接（间隔 ${mergeInterval.toFixed(2)} 秒），文字会合并，原切片会被替换。`)) return
    } else if (operation === 'delete') {
      if (!window.confirm('删除选中的切片？此操作不可撤销。')) return
    } else if (!window.confirm('按时间范围裁剪当前切片？')) return

    setBusy(true); setLog('处理素材…')
    try {
      await flushSave()
      const r = await req(`/datasets/${encodeURIComponent(dataset)}/items/edit`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          operation, files: ordered,
          start_ms: Math.round(trimStart * 1000),
          end_ms: Math.round(trimEnd * 1000) || undefined,
          interval_ms: mergeIntervalMs,
        }),
      })
      await load()
      setLog(operation === 'merge'
        ? `合并完成：${r.file}（文字已合并：${r.text || '无'}）`
        : operation === 'trim' ? '裁剪完成' : '已删除')
    } catch (e: any) { setLog(`素材处理失败：${e.message}`) }
    finally { setBusy(false) }
  }

  async function goPage(next: number) {
    const pages = Math.max(1, Math.ceil(items.length / PAGE_SIZE))
    const target = Math.max(0, Math.min(pages - 1, next))
    if (target === page) return
    await flushSave()
    setPage(target)
    setSelectedFiles([])
    setTrimStart(0); setTrimEnd(0)
  }

  const pages = Math.max(1, Math.ceil(items.length / PAGE_SIZE))
  const currentPage = Math.min(page, pages - 1)
  const pageItems = useMemo(
    () => items.slice(currentPage * PAGE_SIZE, (currentPage + 1) * PAGE_SIZE),
    [items, currentPage],
  )
  const handleRange = useCallback((start: number, end: number) => {
    setTrimStart(start)
    setTrimEnd(end)
  }, [])

  if (!dataset) return <div className="card"><div className="hint">先在上方选择数据集</div></div>

  const counts = {
    label: items.filter((i) => i.status === 'label').length,
    nonlang: items.filter((i) => i.status === 'nonlang').length,
    excluded: items.filter((i) => i.status === 'excluded').length,
    unlabeled: items.filter((i) => i.status === 'unlabeled').length,
  }
  return (
    <div className="card">
      <div className="card-title">逐句标注 · {dataset}</div>
      {selectedItem && <div className="clip-editor card">
        <div className="card-title">波形裁剪 · {selectedItem.file}</div>
        <ClipWaveform
          url={`${API}/datasets/${encodeURIComponent(dataset)}/clip?path=${encodeURIComponent(selectedItem.rel)}`}
          onRange={handleRange} />
        <div className="hint">拖动波形区域左右边界选择保留范围，播放按钮可试听当前切片，点击“裁剪当前”应用。</div>
      </div>}
      <div className="row">
        <span className="hint" style={{ margin: 0 }}>
          来源 {source || '-'} / · 语言 {counts.label} · 非语言 {counts.nonlang} · 排除 {counts.excluded} · 未处理 {counts.unlabeled}
        </span>
        <span className="spacer" />
        <span className="hint" style={{ margin: 0 }}>{saveState}</span>
        <button disabled={busy} onClick={() => void load()}>重新加载</button>
        <button className="primary" style={{ width: 'auto', marginTop: 0 }} disabled={busy} onClick={() => void save()}>立即保存</button>
      </div>
      <div className="hint">
        逐句试听并修改文字，修改会自动保存。「非语言」= 气口/叹气/笑声等，不进 label.list，记入 nonlang.list；
        「排除」= 不参与训练；文字留空会按「非语言」处理。
      </div>
      <div className="row">
        <span className="hint" style={{ margin: 0 }}>
          第 {currentPage + 1} / {pages} 页 · 本页 {pageItems.length} 句 · 已选 {selectedFiles.length} 个
        </span>
        <span className="spacer" />
        <button disabled={busy || currentPage <= 0} onClick={() => void goPage(currentPage - 1)}>上一页</button>
        <button disabled={busy || currentPage >= pages - 1} onClick={() => void goPage(currentPage + 1)}>下一页</button>
      </div>
      <div className="row">
        <span className="hint" style={{ margin: 0 }}>已选 {selectedFiles.length} 个切片</span>
        <button disabled={busy || selectedFiles.length !== 1} onClick={() => void edit('trim')}>裁剪当前</button>
        <button disabled={busy || selectedFiles.length < 2} onClick={() => void edit('merge')}>合并选中</button>
        <button disabled={busy || !selectedFiles.length} onClick={() => void edit('delete')}>删除选中</button>
        <label className="hint" style={{ margin: 0, display: 'inline-flex', alignItems: 'center', gap: 4 }}>
          合并间隔
          <input type="number" min={0} max={2} step={0.05} value={mergeInterval}
            onChange={(e) => setMergeInterval(Math.min(2, Math.max(0, Number(e.target.value) || 0)))}
            style={{ width: 56 }} />
          秒
        </label>
        {selectedFiles.length === 1 && <span className="hint" style={{ margin: 0 }}>范围 {trimStart.toFixed(2)}s - {trimEnd.toFixed(2)}s</span>}
      </div>
      <div className="label-items">
        {pageItems.map((it, localIdx) => {
          const idx = currentPage * PAGE_SIZE + localIdx
          const typeList = it.status === 'label' ? types.speech : it.status === 'nonlang' ? types.nonlang : []
          const shown = it.type && !typeList.includes(it.type) ? [it.type, ...typeList] : typeList
          return (
            <div key={it.file} className="label-item">
              <div className="label-main">
                <input type="checkbox" checked={selectedFiles.includes(it.file)} onChange={(e) => {
                  setSelectedFiles((prev) => e.target.checked ? [...prev, it.file] : prev.filter((x) => x !== it.file))
                  if (e.target.checked) {
                    setTrimStart(0)
                    setTrimEnd(it.duration || 0)
                  }
                }} />
                <div className="label-name" title={it.rel}>{it.file}</div>
                <input className="full" value={it.text} disabled={it.status === 'nonlang' || it.status === 'excluded'}
                  placeholder={it.status === 'nonlang' ? '（非语言）' : it.status === 'excluded' ? '（已排除）' : '输入这一句的文字…'}
                  onChange={(e) => update(idx, {
                    text: e.target.value,
                    status: it.status === 'unlabeled' && e.target.value.trim() ? 'label' : it.status,
                  })}
                  onBlur={() => void flushSave()} />
              </div>
              <div className="label-side">
                <select value={it.status} onChange={(e) => {
                  const status = e.target.value as Status
                  const sameTop = (it.status === 'label' && status === 'label') || (it.status === 'nonlang' && status === 'nonlang')
                  update(idx, { status, type: sameTop ? it.type : '' })
                }}>
                  <option value="label">语言</option>
                  <option value="nonlang">非语言</option>
                  <option value="excluded">排除</option>
                  <option value="unlabeled">未处理</option>
                </select>
                <select value={it.type || ''} disabled={!typeList.length} onChange={(e) => void changeType(idx, it, e.target.value)}>
                  <option value="">类型…</option>
                  {shown.map((name) => <option key={name} value={name}>{name}</option>)}
                  {typeList.length > 0 && <option value="__new__">＋ 新建类型…</option>}
                </select>
                <audio controls preload="metadata"
                  src={`${API}/datasets/${encodeURIComponent(dataset)}/clip?path=${encodeURIComponent(it.rel)}`} />
              </div>
            </div>
          )
        })}
        {!items.length && <div className="hint">没有可标注的片段（先切分，或跑 ASR 生成标注）</div>}
      </div>
      <pre className="log-box">{log}</pre>
    </div>
  )
}

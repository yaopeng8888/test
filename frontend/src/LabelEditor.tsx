import { useCallback, useEffect, useRef, useState } from 'react'
import WaveSurfer from 'wavesurfer.js'
import RegionsPlugin from 'wavesurfer.js/dist/plugins/regions.esm.js'

type Item = {
  file: string
  path: string
  rel: string
  text: string
  status: 'label' | 'nonlang' | 'excluded' | 'unlabeled'
  speaker: string
  lang: string
}

const API = '/api/gsv'

function ClipWaveform({ url, onRange }: { url: string; onRange: (start: number, end: number) => void }) {
  const container = useRef<HTMLDivElement>(null)
  const range = useRef<{ start: number; end: number }>({ start: 0, end: 0 })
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
    ws.load(url)
    const onReady = () => {
      const end = ws.getDuration()
      range.current = { start: 0, end }
      regions.addRegion({ start: 0, end, color: 'rgba(40,120,208,0.18)', drag: true, resize: true })
      onRange(0, end)
    }
    const onUpdated = (region: { start: number; end: number }) => {
      range.current = { start: region.start, end: region.end }
      onRange(region.start, region.end)
    }
    ws.on('ready', onReady)
    regions.on('region-updated', onUpdated)
    return () => { ws.destroy() }
  }, [url, onRange])
  return <div className="waveform-editor"><div ref={container} /></div>
}

async function req(path: string, init?: RequestInit) {
  const r = await fetch(API + path, init)
  const data = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(data.detail || JSON.stringify(data))
  return data
}

export default function LabelEditor({ dataset }: { dataset: string | null }) {
  const [items, setItems] = useState<Item[]>([])
  const [source, setSource] = useState('')
  const [busy, setBusy] = useState(false)
  const [log, setLog] = useState('')
  const [selectedFiles, setSelectedFiles] = useState<string[]>([])
  const [durations, setDurations] = useState<Record<string, number>>({})
  const [trimStart, setTrimStart] = useState(0)
  const [trimEnd, setTrimEnd] = useState(0)
  const selectedItem = selectedFiles.length === 1 ? items.find((it) => it.file === selectedFiles[0]) : undefined

  const load = useCallback(async () => {
    if (!dataset) { setItems([]); return }
    setBusy(true); setLog('读取逐句列表…')
    try {
      const r = await req(`/datasets/${encodeURIComponent(dataset)}/items`)
      setItems(r.items); setSource(r.source); setSelectedFiles([]); setDurations({})
      setLog(`已加载 ${r.count} 句（来源 ${r.source}/）`)
    } catch (e: any) { setLog(`加载失败：${e.message}`) }
    finally { setBusy(false) }
  }, [dataset])

  useEffect(() => { void load() }, [load])

  function update(idx: number, patch: Partial<Item>) {
    setItems((prev) => prev.map((it, i) => (i === idx ? { ...it, ...patch } : it)))
  }

  async function save() {
    if (!dataset) return
    setBusy(true); setLog('保存标注…')
    try {
      const r = await req(`/datasets/${encodeURIComponent(dataset)}/items`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ items }),
      })
      setLog(`已保存：文字 ${r.label} · 非语言 ${r.nonlang} · 排除 ${r.excluded}`)
    } catch (e: any) { setLog(`保存失败：${e.message}`) }
    finally { setBusy(false) }
  }

  async function edit(operation: 'trim' | 'merge' | 'delete') {
    if (!dataset || !selectedFiles.length) return
    if (operation === 'trim' && selectedFiles.length !== 1) { setLog('裁剪只能选择一个切片'); return }
    if (!window.confirm(operation === 'delete' ? '删除选中的切片？此操作不可撤销。' : operation === 'merge' ? '按当前顺序合并选中的切片？原切片会被删除。' : '按时间范围裁剪当前切片？')) return
    setBusy(true); setLog('处理素材…')
    try {
      await req(`/datasets/${encodeURIComponent(dataset)}/items/edit`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ operation, files: selectedFiles, start_ms: Math.round(trimStart * 1000), end_ms: Math.round(trimEnd * 1000) || undefined }),
      })
      await load(); setLog('素材处理完成')
    } catch (e: any) { setLog(`素材处理失败：${e.message}`) }
    finally { setBusy(false) }
  }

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
          onRange={(start, end) => { setTrimStart(start); setTrimEnd(end) }} />
        <div className="hint">拖动波形区域左右边界选择保留范围，播放按钮可试听当前切片，点击“裁剪当前”应用。</div>
      </div>}
      <div className="row">
        <span className="hint" style={{ margin: 0 }}>
          来源 {source || '-'} / · 文字 {counts.label} · 非语言 {counts.nonlang} · 排除 {counts.excluded} · 未处理 {counts.unlabeled}
        </span>
        <span className="spacer" />
        <button disabled={busy} onClick={() => void load()}>重新加载</button>
        <button className="primary" style={{ width: 'auto', marginTop: 0 }} disabled={busy} onClick={() => void save()}>保存全部</button>
      </div>
      <div className="hint">
        逐句试听并修改文字。「非语言」= 气口/叹气/笑声等，不进 label.list，记入 nonlang.list；
        「排除」= 不参与训练；文字留空会按「非语言」处理。
      </div>
      <div className="row">
        <span className="hint" style={{ margin: 0 }}>已选 {selectedFiles.length} 个切片</span>
        <button disabled={busy || selectedFiles.length !== 1} onClick={() => void edit('trim')}>裁剪当前</button>
        <button disabled={busy || selectedFiles.length < 2} onClick={() => void edit('merge')}>合并选中</button>
        <button disabled={busy || !selectedFiles.length} onClick={() => void edit('delete')}>删除选中</button>
        {selectedFiles.length === 1 && <span className="hint" style={{ margin: 0 }}>范围 {trimStart.toFixed(2)}s - {trimEnd.toFixed(2)}s</span>}
      </div>
      <div className="label-items">
        {items.map((it, idx) => (
          <div key={it.file} className="label-item">
            <div className="label-main">
              <input type="checkbox" checked={selectedFiles.includes(it.file)} onChange={(e) => {
                setSelectedFiles((prev) => e.target.checked ? [...prev, it.file] : prev.filter((x) => x !== it.file))
                if (e.target.checked) { setTrimStart(0); setTrimEnd(durations[it.file] || 0) }
              }} />
              <div className="label-name" title={it.rel}>{it.file}</div>
              <input className="full" value={it.text} disabled={it.status === 'nonlang' || it.status === 'excluded'}
                placeholder={it.status === 'nonlang' ? '（非语言）' : it.status === 'excluded' ? '（已排除）' : '输入这一句的文字…'}
                onChange={(e) => update(idx, {
                  text: e.target.value,
                  status: it.status === 'unlabeled' && e.target.value.trim() ? 'label' : it.status,
                })} />
            </div>
            <div className="label-side">
              <select value={it.status} onChange={(e) => update(idx, { status: e.target.value as Item['status'] })}>
                <option value="label">文字</option>
                <option value="nonlang">非语言</option>
                <option value="excluded">排除</option>
                <option value="unlabeled">未处理</option>
              </select>
              <audio controls preload="metadata" onLoadedMetadata={(e) => {
                const d = e.currentTarget.duration
                setDurations((prev) => ({ ...prev, [it.file]: d }))
                if (selectedFiles.length === 1 && selectedFiles[0] === it.file && !trimEnd) setTrimEnd(d)
              }}
                src={`${API}/datasets/${encodeURIComponent(dataset)}/clip?path=${encodeURIComponent(it.rel)}`} />
            </div>
          </div>
        ))}
        {!items.length && <div className="hint">没有可标注的片段（先切分，或跑 ASR 生成标注）</div>}
      </div>
      <pre className="log-box">{log}</pre>
    </div>
  )
}

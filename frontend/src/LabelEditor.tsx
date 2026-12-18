import { useCallback, useEffect, useState } from 'react'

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

  const load = useCallback(async () => {
    if (!dataset) { setItems([]); return }
    setBusy(true); setLog('读取逐句列表…')
    try {
      const r = await req(`/datasets/${encodeURIComponent(dataset)}/items`)
      setItems(r.items); setSource(r.source)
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
      <div className="label-items">
        {items.map((it, idx) => (
          <div key={it.file} className="label-item">
            <div className="label-main">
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
              <audio controls preload="none"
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

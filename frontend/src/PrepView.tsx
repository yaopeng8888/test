import { useCallback, useEffect, useRef, useState } from 'react'

type Dataset = { name: string; raw: number; clean: number; sliced: number; labeled: boolean; duration_hint: number }

const API = '/api/gsv'

async function req(path: string, init?: RequestInit) {
  const r = await fetch(API + path, init)
  const data = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(data.detail || JSON.stringify(data))
  return data
}

export default function PrepView() {
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [name, setName] = useState('')
  const [log, setLog] = useState('')
  const [busy, setBusy] = useState(false)
  const [selected, setSelected] = useState<string | null>(null)
  const [labelText, setLabelText] = useState('')
  const [cfg, setCfg] = useState<any>(null)
  const fileRef = useRef<HTMLInputElement>(null)

  const refresh = useCallback(async () => {
    try {
      const [list, config] = await Promise.all([req('/datasets'), req('/config')])
      setDatasets(list); setCfg(config)
    } catch (e: any) { setLog(e.message) }
  }, [])

  useEffect(() => { void refresh() }, [refresh])

  async function upload(files: FileList | null) {
    if (!files || !files.length || !name.trim()) { setLog('请先填数据集名称并选择音频'); return }
    setBusy(true); setLog(`上传 ${files.length} 个文件…`)
    try {
      const fd = new FormData()
      for (const f of Array.from(files)) fd.append('files', f)
      const r = await req(`/datasets/${encodeURIComponent(name.trim())}/upload`, { method: 'POST', body: fd })
      setLog(`已上传 ${r.count} 个文件`); setSelected(name.trim()); void refresh()
    } catch (e: any) { setLog(`上传失败：${e.message}`) } finally { setBusy(false) }
  }

  async function runUvr5() {
    if (!selected) { setLog('请先选择数据集'); return }
    const curDs = datasets.find((d) => d.name === selected)
    const hasDownstream = curDs && (curDs.sliced > 0 || curDs.labeled)
    const msg = hasDownstream
      ? `重跑 UVR5 会重新处理 raw/ 里的全部素材，并清空现有的切分结果与标注。\n\n确定继续？`
      : `UVR5 会处理 raw/ 里的全部 ${curDs?.raw ?? 0} 个素材。\n请确认素材已一次传完（分批上传后再跑 UVR5 会重跑全部）。\n\n继续？`
    if (!window.confirm(msg)) return
    setBusy(true); setLog('UVR5 三步处理中（人声提取 → 去混响 → 去回声）…')
    try {
      const r = await req(`/datasets/${encodeURIComponent(selected)}/uvr5`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}',
      })
      setLog(`UVR5 完成：${r.clean} 个 clean 人声 → ${r.clean_dir}（已清空旧切分/标注）`)
      void refresh()
    } catch (e: any) { setLog(`UVR5 失败：${e.message}`) } finally { setBusy(false) }
  }

  async function runSlice() {
    if (!selected) { setLog('请先选择数据集'); return }
    setBusy(true); setLog('切分中（调用官方 slice_audio.py）…')
    try {
      const r = await req(`/datasets/${encodeURIComponent(selected)}/slice`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}',
      })
      setLog(`切分完成：${r.sliced} 段`); void refresh()
    } catch (e: any) { setLog(`切分失败：${e.message}`) } finally { setBusy(false) }
  }

  async function runAsr() {
    if (!selected) { setLog('请先选择数据集'); return }
    setBusy(true); setLog('ASR 打标中（调用官方 funasr_asr.py，首次会下载模型）…')
    try {
      const r = await req(`/datasets/${encodeURIComponent(selected)}/asr`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}',
      })
      setLabelText((await req(`/datasets/${encodeURIComponent(selected)}/label`)).content)
      setLog(`ASR 完成：${r.lines} 行标注`); void refresh()
    } catch (e: any) { setLog(`ASR 失败：${e.message}`) } finally { setBusy(false) }
  }

  async function openLabel(ds: string) {
    setSelected(ds)
    try { setLabelText((await req(`/datasets/${encodeURIComponent(ds)}/label`)).content) }
    catch { setLabelText('') }
  }

  async function saveLabel() {
    if (!selected) return
    try {
      const r = await req(`/datasets/${encodeURIComponent(selected)}/label`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ content: labelText }),
      })
      setLog(`标注已保存：${r.lines} 行`); void refresh()
    } catch (e: any) { setLog(`保存失败：${e.message}`) }
  }

  const cur = datasets.find((d) => d.name === selected)

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h2>工程准备 · 数据集</h2>
          <p className="sub">UVR5 清洗 → 切分 → ASR 打标；底层调用 GPT-SoVITS 官方脚本。</p>
        </div>
        <div className={`cfg-badge ${cfg?.configured ? 'ok' : 'warn'}`}>
          {cfg?.configured ? 'GSV 已配置' : 'GSV 未配置（去「设置」填写根目录）'}
        </div>
      </div>

      <div className="prep-grid">
        <div className="card">
          <div className="card-title">新建数据集 / 上传素材</div>
          <input className="full" placeholder="数据集名称（如：旁白-常态）" value={name} onChange={(e) => setName(e.target.value)} />
          <input ref={fileRef} type="file" accept="audio/*" multiple hidden
            onChange={(e) => void upload(e.target.files)} />
          <button className="primary" disabled={busy} onClick={() => fileRef.current?.click()}>
            选择音频并上传
          </button>
          <div className="hint">支持 wav/mp3/flac/ogg/m4a；单段建议 1-3 分钟、干净人声。</div>
        </div>

        <div className="card">
          <div className="card-title">数据集列表</div>
          {datasets.map((d) => (
            <div key={d.name} className={`ds-row ${selected === d.name ? 'sel' : ''}`} onClick={() => void openLabel(d.name)}>
              <div className="ds-name">{d.name}</div>
              <div className="ds-stat">
                原始 {d.raw} · 清洗 {d.clean} · 切分 {d.sliced} · {d.labeled ? '已标注' : '未标注'} · ≈{d.duration_hint}h
              </div>
            </div>
          ))}
          {!datasets.length && <div className="hint">还没有数据集，先上传素材</div>}
        </div>

        <div className="card">
          <div className="card-title">处理流水线</div>
          <div className="pipeline">
            <button disabled={busy || !selected} onClick={() => void runUvr5()}>① UVR5 清洗</button>
            <span className="arrow">→</span>
            <button disabled={busy || !selected} onClick={() => void runSlice()}>② 切分</button>
            <span className="arrow">→</span>
            <button disabled={busy || !selected} onClick={() => void runAsr()}>③ ASR 打标</button>
            <span className="arrow">→</span>
            <button disabled={!selected} onClick={() => setViewTrain()}>④ 去训练</button>
          </div>
          <div className="hint">
            UVR5 三步：人声提取（bs_roformer）→ 去混响（onnx_dereverb）→ 去回声（VR-DeEchoAggressive）。
            产物在 GSV 的 output/uvr5_opt/&lt;数据集&gt;/，清洗后的 clean 人声回到数据集目录。
          </div>
          <div className="hint">
            <b>请把所有素材一次传完再点 UVR5。</b>重跑 UVR5 会重新处理 raw/ 的全部文件，
            并清空现有的切分结果与标注（避免标注和音频错位）。
          </div>
          <div className="hint">
            切分默认参数（-40dB / 5s 最短 / 30s 最长）。非语言素材（叹气/气口）建议先别切太碎，后续会做专用参数。
          </div>
          <button className="primary" onClick={() => setLog('')}>清空日志</button>
          <pre className="log-box">{log}</pre>
        </div>

        <div className="card wide">
          <div className="card-title">标注文本（可手工修正，格式：wav路径|文本）</div>
          <textarea className="label-area" value={labelText} onChange={(e) => setLabelText(e.target.value)}
            placeholder="选择数据集后显示标注；ASR 结果可在此手工修正" spellCheck={false} />
          <button className="primary" disabled={!selected} onClick={() => void saveLabel()}>保存标注</button>
          <div className="hint">
            标注里不要写笑声/叹气对应的文字——把这类片段从训练集剔除或手工留空，避免 ASR 把笑声学成某个字。
          </div>
          {cur && (
            <div className="hint">
              当前：{cur.name} · 原始 {cur.raw} · 清洗 {cur.clean} · 切分 {cur.sliced}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

function setViewTrain() {
  document.querySelector<HTMLElement>('.rail-item[title="模型训练"]')?.click()
}

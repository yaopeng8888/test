import { useCallback, useEffect, useRef, useState } from 'react'
import LabelEditor from './LabelEditor'

type Dataset = {
  name: string; raw: number; clean: number; denoised: number; sliced: number
  labeled: boolean; nonlang: number; duration_hint: number
}

type UvrModel = { name: string; kind: string; path: string }

type SliceParams = {
  threshold: number; min_length: number; min_interval: number; hop_size: number
  max_sil_kept: number; max_amp: number; alpha: number
}

type Tab = 'data' | 'uvr5' | 'slice' | 'denoise' | 'asr' | 'label'

type PathEntry = { rel: string; abs: string }
type Paths = {
  dataset: Record<string, PathEntry>
  uvr5: {
    root: PathEntry | null
    final: PathEntry | null
    models: PathEntry | null
    chain: { vocal: PathEntry | null; dereverb: PathEntry | null; deecho: PathEntry | null }
  }
}

const SLICE_PRESETS: Record<'speech' | 'nonlang', SliceParams> = {
  speech: {
    threshold: -34, min_length: 4000, min_interval: 300,
    hop_size: 10, max_sil_kept: 500, max_amp: 0.9, alpha: 0.25,
  },
  nonlang: {
    threshold: -50, min_length: 600, min_interval: 150,
    hop_size: 10, max_sil_kept: 150, max_amp: 0.9, alpha: 0.25,
  },
}

const TABS: { id: Tab; label: string }[] = [
  { id: 'data', label: '① 数据集' },
  { id: 'uvr5', label: '② UVR5' },
  { id: 'slice', label: '③ 切分' },
  { id: 'denoise', label: '④ 降噪' },
  { id: 'asr', label: '⑤ ASR' },
  { id: 'label', label: '⑥ 文本标注' },
]

const API = '/api/gsv'

async function req(path: string, init?: RequestInit) {
  const r = await fetch(API + path, init)
  const data = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(data.detail || JSON.stringify(data))
  return data
}

function kindLabel(kind: string) {
  if (kind === 'deecho') return '去延迟/去混响'
  if (kind === 'dereverb') return '去混响'
  return '人声分离'
}

function PathLine({ input, output, inputTitle, outputTitle }: {
  input: string; output: string; inputTitle?: string; outputTitle?: string
}) {
  return (
    <div className="path-line">
      <span><b>输入</b> <code title={inputTitle}>{input}</code></span>
      <span className="arrow">→</span>
      <span><b>输出</b> <code title={outputTitle}>{output}</code></span>
    </div>
  )
}

export default function PrepView() {
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [name, setName] = useState('')
  const [log, setLog] = useState('')
  const [busy, setBusy] = useState(false)
  const [selected, setSelected] = useState<string | null>(null)
  const [cfg, setCfg] = useState<any>(null)
  const [tab, setTab] = useState<Tab>('data')
  const [preset, setPreset] = useState<'speech' | 'nonlang'>('speech')
  const [sliceSource, setSliceSource] = useState<'raw' | 'clean'>('raw')
  const [params, setParams] = useState<SliceParams>(SLICE_PRESETS.speech)
  const [asrSource, setAsrSource] = useState<'sliced' | 'denoised'>('sliced')
  const [asrLang, setAsrLang] = useState('zh')
  const [asrOnlyNew, setAsrOnlyNew] = useState(true)
  const [sliceFiles, setSliceFiles] = useState<string[]>([])
  const [sliceSelectedFiles, setSliceSelectedFiles] = useState<string[]>([])
  const [uvrModels, setUvrModels] = useState<UvrModel[]>([])
  const [uvrModel, setUvrModel] = useState('')
  const [uvrSource, setUvrSource] = useState<'raw' | 'clean'>('raw')
  const [uvrFiles, setUvrFiles] = useState<string[]>([])
  const [uvrSelectedFiles, setUvrSelectedFiles] = useState<string[]>([])
  const [importPath, setImportPath] = useState('')
  const [dragOver, setDragOver] = useState(false)
  const [paths, setPaths] = useState<Paths | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)
  const folderRef = useRef<HTMLInputElement>(null)
  const logRef = useRef<HTMLPreElement>(null)

  const refresh = useCallback(async () => {
    try {
      const [list, config] = await Promise.all([req('/datasets'), req('/config')])
      setDatasets(list); setCfg(config)
    } catch (e: any) { setLog(e.message) }
  }, [])

  useEffect(() => { void refresh() }, [refresh])

  useEffect(() => {
    req('/uvr5/models').then((r) => {
      setUvrModels(r.models || [])
      setUvrModel((prev) => prev || r.models?.[0]?.name || '')
    }).catch((e: any) => setLog(e.message))
  }, [])

  useEffect(() => {
    if (!selected) { setPaths(null); return }
    req(`/datasets/${encodeURIComponent(selected)}/paths`)
      .then((p) => setPaths(p))
      .catch(() => setPaths(null))
  }, [selected])

  useEffect(() => {
    if (!selected) { setUvrFiles([]); setUvrSelectedFiles([]); return }
    req(`/datasets/${encodeURIComponent(selected)}/uvr5/files?source=${uvrSource}`)
      .then((r) => { setUvrFiles(r.files || []); setUvrSelectedFiles([]) })
      .catch((e: any) => setLog(e.message))
  }, [selected, uvrSource])

  useEffect(() => {
    if (!selected) { setSliceFiles([]); setSliceSelectedFiles([]); return }
    req(`/datasets/${encodeURIComponent(selected)}/uvr5/files?source=${sliceSource}`)
      .then((r) => { setSliceFiles(r.files || []); setSliceSelectedFiles([]) })
      .catch((e: any) => setLog(e.message))
  }, [selected, sliceSource])

  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight
  }, [log])

  function choosePreset(p: 'speech' | 'nonlang') {
    setPreset(p); setParams(SLICE_PRESETS[p])
  }

  function setParam(k: keyof SliceParams, v: number) {
    setParams((prev) => ({ ...prev, [k]: Number.isFinite(v) ? v : 0 }))
  }

  async function upload(files: FileList | File[] | null) {
    const target = name.trim() || selected || ''
    if (!files || !files.length || !target) { setLog('请先填数据集名称并选择音频'); return }
    setBusy(true); setLog(`上传 ${files.length} 个文件…`)
    try {
      const fd = new FormData()
      for (const f of Array.from(files)) fd.append('files', f)
      const r = await req(`/datasets/${encodeURIComponent(target)}/upload`, { method: 'POST', body: fd })
      setLog(`已上传 ${r.count} 个文件`); setName(target); setSelected(target); void refresh()
    } catch (e: any) { setLog(`上传失败：${e.message}`) } finally { setBusy(false) }
  }

  async function importFolder() {
    const target = name.trim() || selected || ''
    if (!target) { setLog('请先填数据集名称'); return }
    if (!importPath.trim()) { setLog('请填写本机文件夹路径'); return }
    setBusy(true); setLog(`从 ${importPath} 导入…`)
    try {
      const r = await req(`/datasets/${encodeURIComponent(target)}/import`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: importPath }),
      })
      setLog(`已导入 ${r.count} 个文件`); setName(target); setSelected(target); void refresh()
    } catch (e: any) { setLog(`导入失败：${e.message}`) } finally { setBusy(false) }
  }

  function onDrop(e: React.DragEvent) {
    e.preventDefault(); setDragOver(false)
    if (e.dataTransfer.files?.length) void upload(e.dataTransfer.files)
  }

  function pushLog(line: string) {
    setLog((prev) => {
      const next = prev ? prev + '\n' + line : line
      const lines = next.split('\n')
      return lines.length > 600 ? lines.slice(-600).join('\n') : next
    })
  }

  async function runJob(path: string, body: any, label: string) {
    if (!selected) return
    setBusy(true); setLog('')
    try {
      const r = await req(path, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      })
      const jobId = r.job_id
      if (!jobId) { pushLog(`${label} 已提交`); setBusy(false); void refresh(); return }
      const es = new EventSource(`${API}/jobs/${jobId}/stream`)
      let finished = false
      const finish = (payload: any) => {
        if (finished) return
        finished = true
        es.close()
        if (payload?.status === 'error') pushLog(`[失败] ${payload.error || '未知错误'}`)
        else pushLog(`[完成] ${label}`)
        setBusy(false); void refresh()
      }
      es.onmessage = (ev) => {
        try { const d = JSON.parse(ev.data); if (d.line) pushLog(d.line) } catch { /* ignore */ }
      }
      es.addEventListener('done', (ev) => {
        try { finish(JSON.parse((ev as MessageEvent).data)) } catch { finish({ status: 'done' }) }
      })
      es.onerror = () => {
        if (finished) return
        es.close()
        pushLog('[SSE 断开，改用轮询]')
        const poll = async () => {
          try {
            const j = await req(`/jobs/${jobId}`)
            if (j.lines) setLog(j.lines.join('\n'))
            if (j.status === 'done' || j.status === 'error') { finish(j); return }
          } catch (e: any) { pushLog(`[轮询失败] ${e.message}`) }
          setTimeout(poll, 1000)
        }
        void poll()
      }
    } catch (e: any) { setLog(`提交失败：${e.message}`); setBusy(false) }
  }

  async function runUvr5(single: boolean) {
    if (!selected) { setLog('请先选择数据集'); return }
    if (single && !uvrModel) { setLog('请选择 UVR5 模型'); return }
    if (single && !uvrSelectedFiles.length) { setLog('请至少勾选一个素材文件'); return }
    const selectedCount = uvrSelectedFiles.length
    const what = single
      ? `模型 ${uvrModel}（输入 ${uvrSource}/，已勾选 ${selectedCount} 个）`
      : `一键三步（输入 ${uvrSource}/，${selectedCount ? `仅已勾选的 ${selectedCount} 个` : '全部文件'}；含去回声 Aggressive）`
    const impact = selectedCount
      ? `只处理已勾选的 ${selectedCount} 个文件，其他文件及其切分/ASR/标注不会清空。`
      : '会处理当前输入目录的全部文件，并清空下游切分/降噪/ASR/标注。'
    const chainWarning = single ? '' : '\n注意：一键三步里的 VR-DeEchoAggressive 会削弱耳语、气口和弱音；3Dio/ASMR 建议直接用 raw，或只用单模型跑人声分离。'
    if (!window.confirm(`${what}\n${impact}${chainWarning}\n\n继续？`)) return
    await runJob(`/datasets/${encodeURIComponent(selected)}/uvr5`,
      { model: single ? uvrModel : '', source: uvrSource, files: uvrSelectedFiles }, `UVR5：${what}`)
  }

  async function runSlice() {
    if (!selected) { setLog('请先选择数据集'); return }
    const selectedCount = sliceSelectedFiles.length
    const impact = selectedCount
      ? `只切分已勾选的 ${selectedCount} 个素材，保留其他素材的切片、ASR 和标注。`
      : '未勾选时会清空现有切分/降噪/ASR/标注，然后全量重切。'
    if (!window.confirm(`${impact}\n继续？`)) return
    await runJob(`/datasets/${encodeURIComponent(selected)}/slice`, { preset, source: sliceSource, ...params, files: sliceSelectedFiles },
      `切分（${sliceSource}/${preset === 'nonlang' ? '非语言' : '语音'}预设）`)
  }

  async function runDenoise() {
    if (!selected) { setLog('请先选择数据集'); return }
    if (!window.confirm('降噪使用官方 16k 语音增强模型，输出 16k 单声道；对气口、叹气、耳语可能明显削弱。\n重跑降噪会清空现有 ASR 结果与标注。\n\n继续？')) return
    await runJob(`/datasets/${encodeURIComponent(selected)}/denoise`, {}, '降噪')
  }

  async function runAsr() {
    if (!selected) { setLog('请先选择数据集'); return }
    const impact = asrOnlyNew
      ? '只识别尚未出现在 label/nonlang/excluded 里的片段，已有文字与分类会保留。'
      : '会覆盖全部 ASR 文本，并清除 excluded.list。'
    if (!window.confirm(`${impact}\n继续？`)) return
    await runJob(`/datasets/${encodeURIComponent(selected)}/asr`,
      { source: asrSource, lang: asrLang, only_unlabeled: asrOnlyNew },
      `ASR（输入 ${asrSource}/，语言 ${asrLang}）`)
  }

  async function deleteSelected() {
    if (!selected) return
    if (!window.confirm(`将删除数据集“${selected}”及其全部音频和标注，无法撤销。继续？`)) return
    setBusy(true); setLog(`删除 ${selected}…`)
    try {
      await req(`/datasets/${encodeURIComponent(selected)}`, { method: 'DELETE' })
      setDatasets((prev) => prev.filter((d) => d.name !== selected))
      setSelected(''); setName(''); setPaths(null); setLog('数据集已删除')
    } catch (e: any) { setLog(`删除失败：${e.message}`) }
    finally { setBusy(false) }
  }

  const cur = datasets.find((d) => d.name === selected)

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h2>工程准备 · 数据集</h2>
          <p className="sub">数据集 → UVR5 → 切分 → 降噪（可选）→ ASR → 逐句文本标注</p>
        </div>
        <div className="row" style={{ margin: 0 }}>
          <select value={selected ?? ''} onChange={(e) => setSelected(e.target.value || null)}>
            <option value="">选择数据集…</option>
            {datasets.map((d) => <option key={d.name} value={d.name}>{d.name}</option>)}
          </select>
          <div className={`cfg-badge ${cfg?.configured ? 'ok' : 'warn'}`}>
            {cfg?.configured ? 'GSV 已配置' : 'GSV 未配置（去「设置」填写根目录）'}
          </div>
        </div>
      </div>

      <div className="tabs">
        {TABS.map((t) => (
          <button key={t.id} className={`tab ${tab === t.id ? 'active' : ''}`} onClick={() => setTab(t.id)}>
            {t.label}
          </button>
        ))}
      </div>

      {tab === 'data' && (
        <div className="prep-grid">
          <div className="card">
            <div className="card-title">新建数据集 / 上传素材</div>
            <PathLine input="浏览器上传 / 本机路径"
              output={paths?.dataset.raw?.rel || 'projects/voice-studio/backend/data/datasets/<数据集>/raw/'}
              outputTitle={paths?.dataset.raw?.abs} />
            <input className="full" placeholder="数据集名称（如：旁白-常态）" value={name} onChange={(e) => setName(e.target.value)} />
            <div className={`dropzone ${dragOver ? 'over' : ''}`}
              onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
              onDragLeave={() => setDragOver(false)}
              onDrop={onDrop}>
              把音频文件或文件夹拖到这里
            </div>
            <div className="row">
              <button disabled={busy} onClick={() => fileRef.current?.click()}>选择音频文件</button>
              <button disabled={busy} onClick={() => folderRef.current?.click()}>选择文件夹</button>
            </div>
            <input ref={fileRef} type="file" accept="audio/*" multiple hidden
              onChange={(e) => void upload(e.target.files)} />
            <input ref={folderRef} type="file" hidden
              {...({ webkitdirectory: '', directory: '', multiple: true } as any)}
              onChange={(e) => void upload(e.target.files)} />
            <div className="row">
              <input className="full" placeholder="或粘贴本机文件夹路径，如 G:\\素材\\旁白"
                value={importPath} onChange={(e) => setImportPath(e.target.value)} />
              <button disabled={busy} onClick={() => void importFolder()}>从路径导入</button>
            </div>
            <div className="hint">支持 wav/mp3/flac/ogg/m4a；单段建议 1-3 分钟、干净人声。</div>
          </div>

          <div className="card">
            <div className="card-title">数据集列表</div>
            {datasets.map((d) => (
              <div key={d.name} className={`ds-row ${selected === d.name ? 'sel' : ''}`}
                onClick={() => { setSelected(d.name); setName(d.name) }}>
                <div className="ds-name">{d.name}</div>
                <div className="ds-stat">
                  原始 {d.raw} · 清洗 {d.clean} · 切分 {d.sliced} · 降噪 {d.denoised} · 非语言 {d.nonlang} · {d.labeled ? '已标注' : '未标注'}
                </div>
                {selected === d.name && <button onClick={(e) => { e.stopPropagation(); void deleteSelected() }} disabled={busy}>删除数据集</button>}
              </div>
            ))}
            {!datasets.length && <div className="hint">还没有数据集，先上传素材</div>}
          </div>
        </div>
      )}

      {tab === 'uvr5' && (
        <div className="card">
          <div className="card-title">UVR5 · 人声分离 / 去混响 / 去延迟</div>
          <PathLine
            input={`${paths?.dataset.raw?.rel || 'projects/voice-studio/backend/data/datasets/<数据集>/raw/'} 或 clean/`}
            output={paths?.uvr5.root?.rel || 'projects/gpt-sovits/output/uvr5_opt/<数据集>'}
            inputTitle={paths?.dataset.raw?.abs}
            outputTitle={paths?.uvr5.root?.abs} />
          <div className="row">
            <label>模型</label>
            <select value={uvrModel} onChange={(e) => setUvrModel(e.target.value)}>
              {uvrModels.map((m) => (
                <option key={m.name} value={m.name}>{m.name}（{kindLabel(m.kind)}）</option>
              ))}
            </select>
            <label>输入</label>
            <select value={uvrSource} onChange={(e) => setUvrSource(e.target.value as 'raw' | 'clean')}>
              <option value="raw">raw/ 原始素材</option>
              <option value="clean">clean/ 当前人声</option>
            </select>
          </div>
          <div className="hint">勾选文件后，单模型和一键三步都只处理勾选的文件；不勾选时，一键三步会处理整个输入目录（单模型必须先勾选）。</div>
          <div className="row" style={{ flexWrap: 'wrap', maxHeight: 180, overflowY: 'auto' }}>
            <button disabled={!uvrFiles.length} onClick={() => setUvrSelectedFiles(uvrFiles)}>全选</button>
            <button disabled={!uvrSelectedFiles.length} onClick={() => setUvrSelectedFiles([])}>清空选择</button>
            {uvrFiles.map((file) => <label key={file} style={{ minWidth: '45%' }}>
              <input type="checkbox" checked={uvrSelectedFiles.includes(file)}
                onChange={(e) => setUvrSelectedFiles((prev) => e.target.checked ? [...prev, file] : prev.filter((x) => x !== file))} /> {file}
            </label>)}
            {!uvrFiles.length && <span className="hint">当前输入目录没有音频</span>}
          </div>
          <div className="row">
            <button className="primary" style={{ width: 'auto', marginTop: 0 }} disabled={busy || !selected || !uvrSelectedFiles.length}
              onClick={() => void runUvr5(true)}>运行所选模型</button>
            <button disabled={busy || !selected} onClick={() => void runUvr5(false)}>
              {uvrSelectedFiles.length ? '一键三步（仅所选）' : '一键推荐三步（全部）'}
            </button>
            <span className="hint" style={{ margin: 0 }}>
              当前 clean：{cur?.clean ?? 0} 个
            </span>
          </div>
          <div className="hint">
            与官方 UVR5 页面一致：先选模型，再选输入。单模型可以逐步手动跑：raw → 人声 → 去混响 → 去延迟，每一步结果都可作为下一步输入。
            注意：一键三步包含 VR-DeEchoAggressive，它和 3Dio/ASMR 的耳语、气口、弱音不兼容，容易造成大片空白；ASMR 建议直接用 raw，或只用单模型跑人声分离。
            模型权重目录：<code>tools/uvr5/uvr5_weights/</code>。
          </div>
          <div className="hint">
            单模型：<code>{paths?.uvr5.root?.rel || '.../uvr5_opt/<数据集>'}/models/&lt;模型&gt;/&#123;vocals,other&#125;</code>；
            一键三步：<code>.../&#123;1_vocal,2_dereverb,3_deecho&#125;</code>；
            最终回写到 <code>{paths?.dataset.clean?.rel || '.../datasets/<数据集>/clean/'}</code>。
          </div>
          <div className="hint">
            去混响/去延迟会清空切分、降噪、ASR 与标注；人声分离后请重新切分。
          </div>
          <pre className="log-box tall" ref={logRef}>{log}</pre>
        </div>
      )}

      {tab === 'slice' && (
        <div className="card">
          <div className="card-title">切分 · 官方 slicer2（soundfile 解码）</div>
          <PathLine
            input={sliceSource === 'clean'
              ? (paths?.dataset.clean?.rel || '.../datasets/<数据集>/clean/')
              : (paths?.dataset.raw?.rel || '.../datasets/<数据集>/raw/')}
            output={paths?.dataset.sliced?.rel || 'projects/voice-studio/backend/data/datasets/<数据集>/sliced/'}
            inputTitle={sliceSource === 'clean' ? paths?.dataset.clean?.abs : paths?.dataset.raw?.abs}
            outputTitle={paths?.dataset.sliced?.abs} />
          <div className="param-row">
            <label className="param-label">输入目录</label>
            <select value={sliceSource} onChange={(e) => setSliceSource(e.target.value as 'raw' | 'clean')}>
              <option value="raw">raw/ 原始素材（推荐用于原版克隆）</option>
              <option value="clean">clean/ UVR5 输出</option>
            </select>
          </div>
          <div className="param-row">
            <label className="param-label">切分预设</label>
            <select value={preset} onChange={(e) => choosePreset(e.target.value as 'speech' | 'nonlang')}>
              <option value="speech">语音（官方默认）</option>
              <option value="nonlang">非语言（气口 / 叹气 / 耳语）</option>
            </select>
          </div>
          <div className="param-grid">
            <label>静音阈值 dB<input type="number" value={params.threshold} onChange={(e) => setParam('threshold', Number(e.target.value))} /></label>
            <label>最短片段 ms<input type="number" value={params.min_length} onChange={(e) => setParam('min_length', Number(e.target.value))} /></label>
            <label>最短停顿 ms<input type="number" value={params.min_interval} onChange={(e) => setParam('min_interval', Number(e.target.value))} /></label>
            <label>步长 ms<input type="number" value={params.hop_size} onChange={(e) => setParam('hop_size', Number(e.target.value))} /></label>
            <label>保留静音上限 ms<input type="number" value={params.max_sil_kept} onChange={(e) => setParam('max_sil_kept', Number(e.target.value))} /></label>
            <label>归一化上限<input type="number" step="0.05" value={params.max_amp} onChange={(e) => setParam('max_amp', Number(e.target.value))} /></label>
            <label>原动态混合 alpha<input type="number" step="0.05" value={params.alpha} onChange={(e) => setParam('alpha', Number(e.target.value))} /></label>
          </div>
          <div className="row">
            <button disabled={!sliceFiles.length} onClick={() => setSliceSelectedFiles(sliceFiles)}>全选素材</button>
            <button disabled={!sliceSelectedFiles.length} onClick={() => setSliceSelectedFiles([])}>清空选择</button>
            <span className="hint" style={{ margin: 0 }}>
              已选 {sliceSelectedFiles.length} 个；只切所选并保留其他素材的标注；不选则全量重切
            </span>
          </div>
          <div className="row" style={{ flexWrap: 'wrap', maxHeight: 140, overflowY: 'auto' }}>
            {sliceFiles.map((file) => <label key={file} style={{ minWidth: '45%' }}>
              <input type="checkbox" checked={sliceSelectedFiles.includes(file)}
                onChange={(e) => setSliceSelectedFiles((prev) => e.target.checked ? [...prev, file] : prev.filter((x) => x !== file))} /> {file}
            </label>)}
            {!sliceFiles.length && <span className="hint">当前输入目录没有音频</span>}
          </div>
          <div className="row">
            <button className="primary" style={{ width: 'auto', marginTop: 0 }} disabled={busy || !selected}
              onClick={() => void runSlice()}>开始切分</button>
            <span className="hint" style={{ margin: 0 }}>输入：{sliceSource}/</span>
          </div>
          <div className="hint">
            <b>非语言预设</b>：更低的静音阈值（-50dB）、更短的最短片段（600ms）、更短的停顿判定（150ms）
            和更少的静音填充（150ms），避免把轻柔的气口当静音切掉或并进长句。
          </div>
          <pre className="log-box" ref={logRef}>{log}</pre>
        </div>
      )}

      {tab === 'denoise' && (
        <div className="card">
          <div className="card-title">降噪 · 官方 cmd-denoise（可选）</div>
          <PathLine
            input={paths?.dataset.sliced?.rel || 'projects/voice-studio/backend/data/datasets/<数据集>/sliced/'}
            output={paths?.dataset.denoised?.rel || 'projects/voice-studio/backend/data/datasets/<数据集>/denoised/'}
            inputTitle={paths?.dataset.sliced?.abs}
            outputTitle={paths?.dataset.denoised?.abs} />
          <div className="row">
            <button className="primary" style={{ width: 'auto', marginTop: 0 }} disabled={busy || !selected}
              onClick={() => void runDenoise()}>开始降噪</button>
            <span className="hint" style={{ margin: 0 }}>输入：sliced/ → 输出：denoised/</span>
          </div>
          <div className="hint">
            官方降噪是 16k 语音增强模型，会削弱气口 / 叹气 / 耳语。UVR5 已经做过去混响和去回声，
            非语言素材建议跳过降噪；若只用降噪结果打标，训练仍可用 sliced/。
          </div>
          <pre className="log-box" ref={logRef}>{log}</pre>
        </div>
      )}

      {tab === 'asr' && (
        <div className="card">
          <div className="card-title">ASR 打标 · 官方 funasr_asr</div>
          <PathLine
            input={asrSource === 'sliced'
              ? (paths?.dataset.sliced?.rel || '.../datasets/<数据集>/sliced/')
              : (paths?.dataset.denoised?.rel || '.../datasets/<数据集>/denoised/')}
            output={`${paths?.dataset.asr?.rel || '.../datasets/<数据集>/asr/'} → label.list / nonlang.list`}
            inputTitle={asrSource === 'sliced' ? paths?.dataset.sliced?.abs : paths?.dataset.denoised?.abs}
            outputTitle={paths?.dataset.asr?.abs} />
          <div className="row">
            <label>输入</label>
            <select value={asrSource} onChange={(e) => setAsrSource(e.target.value as 'sliced' | 'denoised')}>
              <option value="sliced">切分结果 sliced/</option>
              <option value="denoised">降噪结果 denoised/</option>
            </select>
            <label>语言</label>
            <select value={asrLang} onChange={(e) => setAsrLang(e.target.value)}>
              <option value="zh">中文 zh</option>
              <option value="yue">粤语 yue</option>
              <option value="ja">日语 ja</option>
              <option value="en">英语 en</option>
              <option value="ko">韩语 ko</option>
              <option value="auto">自动 auto</option>
            </select>
            <label className="hint" style={{ margin: 0, display: 'inline-flex', alignItems: 'center', gap: 4 }}>
              <input type="checkbox" checked={asrOnlyNew} onChange={(e) => setAsrOnlyNew(e.target.checked)} />
              只识别未标注片段（保留已有标注）
            </label>
            <button className="primary" style={{ width: 'auto', marginTop: 0 }} disabled={busy || !selected}
              onClick={() => void runAsr()}>开始 ASR</button>
          </div>
          <div className="hint">
            识别为空的片段会自动记入 <code>nonlang.list</code>，不写进 <code>label.list</code>。
            勾选“只识别未标注片段”时，已有 label/nonlang/excluded 会保留，只处理新切片；取消勾选会覆盖全部 ASR 文本并清除 excluded。
            首次运行会加载 Fun-ASR-Nano 模型（已下载）。
          </div>
          <pre className="log-box tall" ref={logRef}>{log}</pre>
        </div>
      )}

      {tab === 'label' && (
        <>
          <PathLine
            input={paths?.dataset.sliced?.rel || '.../datasets/<数据集>/sliced/（或 denoised/）'}
            output={`${paths?.dataset.label?.rel || '.../datasets/<数据集>/label.list'} / nonlang.list / excluded.list`}
            inputTitle={paths?.dataset.sliced?.abs}
            outputTitle={paths?.dataset.label?.abs} />
          <LabelEditor dataset={selected} />
        </>
      )}
    </div>
  )
}

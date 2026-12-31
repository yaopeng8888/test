import { useCallback, useEffect, useRef, useState } from 'react'

type Model = {
  path: string; name: string; size: number
  kind: 'sovits' | 'gpt'
  folder: string
  mtime?: number
}
type Status = { running: boolean; pid: number | null; cmd: string; returncode: number | null; log_size: number; prep_running?: boolean }
type PrepJob = { job_id: string }
type RefItem = { file: string; path: string; rel: string; text: string; status: string }

const API = '/api/gsv'

async function req(path: string, init?: RequestInit) {
  const r = await fetch(API + path, init)
  const data = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(data.detail || JSON.stringify(data))
  return data
}

export default function TrainView({ onVoicesChanged }: { onVoicesChanged?: () => void }) {
  const [datasets, setDatasets] = useState<{ name: string; labeled: boolean }[]>([])
  const [dataset, setDataset] = useState('')
  const [version, setVersion] = useState('v2')
  const [cfg, setCfg] = useState<any>(null)
  const [status, setStatus] = useState<Status | null>(null)
  const [lines, setLines] = useState<string[]>([])
  const [models, setModels] = useState<Model[]>([])
  const [log, setLog] = useState('')
  const [busy, setBusy] = useState(false)
  const [cmds, setCmds] = useState<string[]>([])
  const [prepStage, setPrepStage] = useState('all')
  const [prepGpu, setPrepGpu] = useState('0')
  const [prepJob, setPrepJob] = useState<PrepJob | null>(null)
  const [prepLines, setPrepLines] = useState<string[]>([])
  const [s1Epochs, setS1Epochs] = useState(20)
  const [s2Epochs, setS2Epochs] = useState(8)
  const [trainStage, setTrainStage] = useState('all')
  const [batchSize, setBatchSize] = useState(1)
  const [saveEvery, setSaveEvery] = useState(4)

  // register form
  const [voice, setVoice] = useState('')
  const [sovits, setSovits] = useState('')
  const [gpt, setGpt] = useState('')
  const [refAudio, setRefAudio] = useState('')
  const [promptText, setPromptText] = useState('')
  const [noPromptText, setNoPromptText] = useState(false)
  const [refItems, setRefItems] = useState<RefItem[]>([])
  const [voiceCatalog, setVoiceCatalog] = useState<Record<string, any>>({})
  const [editingVoice, setEditingVoice] = useState('')
  const [whisperRef, setWhisperRef] = useState('')
  const [whisperPrompt, setWhisperPrompt] = useState('')
  const refFileRef = useRef<HTMLInputElement>(null)

  const sovitsModels = models.filter((m) => m.kind === 'sovits')
  const gptModels = models.filter((m) => m.kind === 'gpt')

  // Keep each dropdown pointing at an existing model: default to the newest
  // one of the right kind, and never let a stale path survive a refresh.
  useEffect(() => {
    if (!sovitsModels.some((m) => m.path === sovits)) {
      setSovits(sovitsModels[0]?.path || '')
    }
    if (!gptModels.some((m) => m.path === gpt)) {
      setGpt(gptModels[0]?.path || '')
    }
  }, [models, sovits, gpt])

  useEffect(() => {
    if (!dataset) { setRefItems([]); return }
    req(`/datasets/${encodeURIComponent(dataset)}/items`)
      .then((r) => setRefItems((r.items || []).filter((it: any) => it.status === 'label' && (it.text || '').trim())))
      .catch(() => setRefItems([]))
  }, [dataset])

  const refresh = useCallback(async () => {
    try {
      const [ds, config, st, lg, ms, vs] = await Promise.all([
        req('/datasets'), req('/config'), req('/train/status'),
        req('/train/log?tail=150'), req('/train/models'), req('/voices'),
      ])
      setDatasets(ds.filter((d: any) => d.labeled))
      setCfg(config); setStatus(st); setLines(lg.lines || []); setModels(ms); setVoiceCatalog(vs)
      if (!dataset && ds.length) setDataset(ds.find((d: any) => d.labeled)?.name || '')
    } catch (e: any) { setLog(e.message) }
  }, [dataset])

  useEffect(() => { void refresh() }, [refresh])

  const pollTraining = useCallback(async () => {
    try {
      const [st, lg] = await Promise.all([
        req('/train/status'),
        req('/train/log?tail=150'),
      ])
      setStatus(st); setLines(lg.lines || [])
      if (!st.running) void refresh()
    } catch (e: any) { setLog(e.message) }
  }, [refresh])

  useEffect(() => {
    if (!status?.running) return
    const t = setInterval(() => void pollTraining(), 3000)
    return () => clearInterval(t)
  }, [status?.running, pollTraining])

  async function start() {
    if (!dataset) { setLog('请先选择已标注的数据集'); return }
    setBusy(true)
    try {
      const r = await req('/train/start', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dataset, version, s1_epochs: s1Epochs, s2_epochs: s2Epochs, batch_size: batchSize, save_every_epoch: saveEvery, gpu: prepGpu, from_stage: trainStage }),
      })
      setCmds(r.steps || [])
      setLog('训练已启动（后台）；如尚未完成 1A 格式化，请先运行上方官方 1A 准备。')
      void refresh()
    } catch (e: any) { setLog(`启动失败：${e.message}`) } finally { setBusy(false) }
  }

  async function prepare() {
    if (!dataset) { setLog('请先选择数据集'); return }
    setPrepLines([])
    try {
      const r = await req('/train/prepare', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dataset, version, stage: prepStage, gpu: prepGpu }),
      })
      setPrepJob(r)
      setLog(`已启动官方准备步骤：${prepStage}`)
    } catch (e: any) { setLog(`准备失败：${e.message}`) }
  }

  useEffect(() => {
    if (!prepJob) return
    const t = setInterval(async () => {
      try {
        const r = await req(`/jobs/${prepJob.job_id}`)
        setPrepLines(r.lines || [])
        if (r.status === 'done' || r.status === 'error') {
          setLog(r.status === 'done' ? '官方数据格式化已完成，可以开始 1B 训练' : `格式化失败：${r.error || '请查看日志'}`)
          setPrepJob(null); void refresh()
        }
      } catch (e: any) { setLog(`读取准备日志失败：${e.message}`); setPrepJob(null) }
    }, 1200)
    return () => clearInterval(t)
  }, [prepJob, refresh])

  async function uploadRef(files: FileList | null) {
    const f = files?.[0]
    if (!f) return
    const fd = new FormData()
    fd.append('file', f)
    try {
      const r = await req('/refs/upload', { method: 'POST', body: fd })
      setRefAudio(r.path)
      setLog(`参考音频已选择：${r.name}`)
    } catch (e: any) { setLog(`参考音频上传失败：${e.message}`) }
  }

  function pickRef(item: RefItem) {
    setRefAudio(item.path)
    setPromptText(item.text || '')
    setNoPromptText(false)
    setLog(`已选择参考片段：${item.text}`)
  }

  function loadExistingVoice(key: string) {
    setEditingVoice(key)
    const v = voiceCatalog[key]
    if (!key || !v) return
    setVoice(key)
    setSovits(v.sovits_path || '')
    setGpt(v.gpt_path || '')
    setRefAudio(v.ref_audio_path || '')
    setPromptText(v.prompt_text || '')
    setNoPromptText(!(v.prompt_text || '').trim())
    setWhisperRef(v.whisper_ref_audio_path || '')
    setWhisperPrompt(v.whisper_prompt_text || '')
    setLog(`已载入音色「${v.name || key}」，修改后点注册会覆盖保存`)
  }

  async function register() {
    if (!voice || !sovits || !gpt) { setLog('请填音色名并选择 SoVITS / GPT 模型'); return }
    if (!refAudio.trim()) { setLog('请先选择参考音频（3–10 秒）'); return }
    try {
      const r = await req('/train/register', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          voice, sovits, gpt, ref_audio: refAudio, prompt_text: noPromptText ? '' : promptText,
          whisper_ref: whisperRef, whisper_prompt: whisperPrompt,
        }),
      })
      setLog(`音色「${r.voice}」已注册到音色库`); onVoicesChanged?.(); void refresh()
    } catch (e: any) { setLog(`注册失败：${e.message}`) }
  }

  const refPreviewUrl = refAudio.trim()
    ? `${API}/refs/preview?path=${encodeURIComponent(refAudio.trim())}`
    : ''

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h2>模型训练</h2>
          <p className="sub">官方脚本封装：s1_train.py / s2_train.py；训练进程本地后台运行。</p>
        </div>
        <div className={`cfg-badge ${cfg?.configured ? 'ok' : 'warn'}`}>
          {status?.running ? '训练中' : cfg?.configured ? 'GSV 已配置' : 'GSV 未配置'}
        </div>
      </div>

      <div className="train-grid">
        <div className="card wide">
          <div className="card-title">1A 训练集格式化（官方链路）</div>
          <div className="form-grid">
            <div><label>准备步骤</label><select className="full" value={prepStage} onChange={(e) => setPrepStage(e.target.value)}>
              <option value="all">1Aabc 一键三步</option><option value="text">1Aa 文本与 BERT</option>
              <option value="ssl">1Ab HuBERT / SSL</option><option value="semantic">1Ac 语义 Token</option>
            </select></div>
            <div><label>GPU 编号（多卡用 - 分隔）</label><input className="full" value={prepGpu} onChange={(e) => setPrepGpu(e.target.value)} /></div>
          </div>
          <button className="primary" disabled={!!prepJob || !dataset} onClick={() => void prepare()}>
            {prepJob ? '格式化进行中…' : '运行官方 1A 准备'}
          </button>
          <div className="hint">1Aabc 只做训练集准备，不产出 SoVITS/GPT 模型。输入使用当前数据集的 label.list 和 sliced；非语言/排除素材不在 label.list，不会进入训练。1A 前会校验 label 与 nonlang/excluded 无重叠，1B 前会校验 1A 特征未包含非语言/排除素材；若分类修改过，请重新跑 1Aabc。完成一键三步后会生成官方训练所需的 2-name2text.txt、4-cnhubert、6-name2semantic.tsv、s1.yaml、s2.json。</div>
          {prepLines.length > 0 && <pre className="log-box">{prepLines.join('\n')}</pre>}
        </div>
        <div className="card">
          <div className="card-title">启动训练</div>
          <label>数据集（已标注）</label>
          <select className="full" value={dataset} onChange={(e) => setDataset(e.target.value)}>
            {datasets.map((d) => <option key={d.name} value={d.name}>{d.name}</option>)}
          </select>
          <label>版本</label>
          <select className="full" value={version} onChange={(e) => setVersion(e.target.value)}>
            <option value="v2">v2</option>
            <option value="v2Pro">v2Pro</option>
            <option value="v3">v3 / v4（LoRA）</option>
          </select>
          <label>训练阶段</label>
          <select className="full" value={trainStage} onChange={(e) => setTrainStage(e.target.value)}>
            <option value="all">全部（GPT → SoVITS）</option>
            <option value="s1">仅 GPT 训练（1Bb，s1_train.py）</option>
            <option value="s2">仅 SoVITS 训练（1Ba，s2_train.py）</option>
          </select>
          <div className="form-grid compact">
            <div><label>GPT 训练轮数（1Bb）</label><input className="full" type="number" min="1" value={s1Epochs} onChange={(e) => setS1Epochs(Number(e.target.value))} /></div>
            <div><label>SoVITS 训练轮数（1Ba）</label><input className="full" type="number" min="1" value={s2Epochs} onChange={(e) => setS2Epochs(Number(e.target.value))} /></div>
            <div><label>每卡 batch_size</label><input className="full" type="number" min="1" value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value))} /></div>
            <div><label>保存间隔（epoch）</label><input className="full" type="number" min="1" value={saveEvery} onChange={(e) => setSaveEvery(Number(e.target.value))} /></div>
          </div>
          <button className="primary" disabled={busy || status?.running || !!prepJob || status?.prep_running}
            onClick={() => void start()}>
            {status?.running ? '训练进行中…' : (prepJob || status?.prep_running) ? '1A 准备中…' : '启动所选训练'}
          </button>
          {log && <div className="hint" style={{ whiteSpace: 'pre-wrap' }}>{log}</div>}
          <div className="hint">
            1Aabc 只是训练集特征准备（文本/BERT、HuBERT、语义 token），不产出模型；1Ba 是 SoVITS 训练，1Bb 是 GPT 训练。
            这里可按阶段只跑其中一个，默认“全部”按 GPT → SoVITS 顺序执行；1A 运行期间训练按钮会禁用，避免提前点击。配置会写回数据集目录，便于复盘。
          </div>
          {cmds.length > 0 && (
            <div className="cmd-box">
              <div className="card-title">执行的命令</div>
              {cmds.map((c, i) => <pre key={i}>{c}</pre>)}
              <div className="hint">这些命令也能直接复制到云端服务器执行。</div>
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-title">训练日志</div>
          <div className="status-line">
            {status?.running
              ? `运行中（PID ${status.pid}）`
              : status?.returncode != null
                ? `上次结束：code ${status.returncode}`
                : '未运行'}
          </div>
          <pre className="log-box tall">
            {lines.length ? lines.join('\n') : '暂无日志。训练启动后此处滚动显示官方脚本输出。'}
          </pre>
        </div>

        <div className="card">
          <div className="card-title">可用模型（自动扫描）</div>
          <div className="status-line">
            SoVITS：{sovitsModels.length} 个 · GPT：{gptModels.length} 个
          </div>
          <div className="hint">
            SoVITS 扫描 <code>SoVITS_weights*/*.pth</code>；GPT 扫描 <code>GPT_weights*/*.ckpt</code>。
            {sovitsModels.length > 0 && <><br />SoVITS 目录：{[...new Set(sovitsModels.map((m) => m.folder))].join('、')}</>}
            {gptModels.length > 0 && <><br />GPT 目录：{[...new Set(gptModels.map((m) => m.folder))].join('、')}</>}
          </div>
          <button onClick={() => void refresh()}>刷新模型列表</button>
        </div>

        <div className="card wide">
          <div className="card-title">注册 / 编辑音色</div>
          <label>编辑已有音色（可选）</label>
          <select className="full" value={editingVoice} onChange={(e) => loadExistingVoice(e.target.value)}>
            <option value="">新建音色…</option>
            {Object.entries(voiceCatalog).map(([key, v]: [string, any]) => (
              <option key={key} value={key}>{v.name || key}</option>
            ))}
          </select>
          <div className="hint">选择一个已有音色会载入它的模型、参考音频和文本；修改后以同名保存会覆盖。</div>
          <div className="form-grid">
            <div><label>音色名</label><input className="full" value={voice} onChange={(e) => setVoice(e.target.value)} placeholder="如：旁白-常态" /></div>
            <div>
              <label>SoVITS 模型（.pth）</label>
              <select className="full" value={sovits} disabled={!sovitsModels.length}
                onChange={(e) => setSovits(e.target.value)}>
                <option value="">{sovitsModels.length ? '请选择 SoVITS 权重' : '未找到 SoVITS 权重'}</option>
                {sovitsModels.map((m) => (
                  <option key={m.path} value={m.path}>
                    {m.name}（{m.folder} · {(m.size / 1024 / 1024).toFixed(0)} MB）
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label>GPT 模型（.ckpt）</label>
              <select className="full" value={gpt} disabled={!gptModels.length}
                onChange={(e) => setGpt(e.target.value)}>
                <option value="">{gptModels.length ? '请选择 GPT 权重' : '未找到 GPT 权重'}</option>
                {gptModels.map((m) => (
                  <option key={m.path} value={m.path}>
                    {m.name}（{m.folder} · {(m.size / 1024 / 1024).toFixed(0)} MB）
                  </option>
                ))}
              </select>
            </div>
            <div><label>耳语参考</label><input className="full" value={whisperRef} onChange={(e) => setWhisperRef(e.target.value)} /></div>
            <div><label>耳语参考文本</label><input className="full" value={whisperPrompt} onChange={(e) => setWhisperPrompt(e.target.value)} /></div>
          </div>

          <div style={{ marginTop: 10 }}>
            <label>参考音频（必填，建议 3–10 秒）</label>
            <div className="row" style={{ margin: '4px 0' }}>
              <input className="full" value={refAudio} onChange={(e) => setRefAudio(e.target.value)}
                placeholder="本地 wav 路径，或点击右侧选择文件 / 从数据集选择" />
              <button type="button" onClick={() => refFileRef.current?.click()}>选择文件</button>
            </div>
            <input ref={refFileRef} type="file" accept="audio/*" hidden
              onChange={(e) => void uploadRef(e.target.files)} />
            <div className="hint" style={{ margin: '2px 0 6px' }}>
              也可以从当前数据集选一个已标注的切分片段，自动填入对应文本：
            </div>
            <select className="full"
              value={refItems.find((it) => it.path === refAudio)?.path || ''}
              onChange={(e) => {
                const it = refItems.find((x) => x.path === e.target.value)
                if (it) pickRef(it)
              }}>
              <option value="">{refItems.length ? '从当前数据集选择参考片段…' : '当前数据集没有带文字的可用片段'}</option>
              {refItems.map((it) => (
                <option key={it.path} value={it.path}>
                  {it.text.slice(0, 40)} · {it.file}
                </option>
              ))}
            </select>
            {refAudio && (
              <div style={{ marginTop: 8 }}>
                <div className="hint" style={{ marginBottom: 2 }}>试听参考音频：</div>
                <audio key={refAudio} controls src={refPreviewUrl} style={{ width: '100%' }} />
              </div>
            )}
          </div>

          <div style={{ marginTop: 10 }}>
            <label>参考文本（可留空，v2 支持无参考文本模式）</label>
            <input className="full" value={noPromptText ? '' : promptText} disabled={noPromptText}
              onChange={(e) => setPromptText(e.target.value)}
              placeholder="与参考音频逐字对应的文字；留空=无参考文本模式" />
            <label style={{ display: 'flex', alignItems: 'center', gap: 6, marginTop: 6, cursor: 'pointer' }}>
              <input type="checkbox" checked={noPromptText}
                onChange={(e) => {
                  setNoPromptText(e.target.checked)
                  if (e.target.checked) setPromptText('')
                }} />
              无参考文本模式（v2 可用；v3/v4 不支持）
            </label>
          </div>

          <div className="hint">
            模型按类型自动填入最新一个，可在下拉里切换；SoVITS 与 GPT 分别来自对应权重目录。
          </div>
          <button className="primary" onClick={() => void register()}>注册音色</button>
          <div className="hint">注册后回到时间线页，右上角音色下拉即可选择；耳语模式自动切到耳语参考。</div>
          <pre className="log-box">{log}</pre>
        </div>
      </div>
    </div>
  )
}

import { useCallback, useEffect, useState } from 'react'

type Model = { path: string; name: string; size: number }
type Status = { running: boolean; pid: number | null; cmd: string; returncode: number | null; log_size: number }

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

  // register form
  const [voice, setVoice] = useState('')
  const [sovits, setSovits] = useState('')
  const [gpt, setGpt] = useState('')
  const [refAudio, setRefAudio] = useState('')
  const [promptText, setPromptText] = useState('')
  const [whisperRef, setWhisperRef] = useState('')
  const [whisperPrompt, setWhisperPrompt] = useState('')

  const refresh = useCallback(async () => {
    try {
      const [ds, config, st, lg, ms] = await Promise.all([
        req('/datasets'), req('/config'), req('/train/status'),
        req('/train/log?tail=150'), req('/train/models'),
      ])
      setDatasets(ds.filter((d: any) => d.labeled))
      setCfg(config); setStatus(st); setLines(lg.lines || []); setModels(ms)
      if (!dataset && ds.length) setDataset(ds.find((d: any) => d.labeled)?.name || '')
    } catch (e: any) { setLog(e.message) }
  }, [dataset])

  useEffect(() => { void refresh() }, [refresh])
  useEffect(() => {
    if (!status?.running) return
    const t = setInterval(() => void refresh(), 3000)
    return () => clearInterval(t)
  }, [status?.running, refresh])

  async function start() {
    if (!dataset) { setLog('请先选择已标注的数据集'); return }
    setBusy(true)
    try {
      const r = await req('/train/start', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dataset, version }),
      })
      setCmds(r.steps || [])
      setLog('训练已启动（后台）；训练配置需在 GSV WebUI 中生成。')
      void refresh()
    } catch (e: any) { setLog(`启动失败：${e.message}`) } finally { setBusy(false) }
  }

  async function register() {
    if (!voice || !sovits || !gpt) { setLog('请填音色名并选择 SoVITS / GPT 模型'); return }
    try {
      const r = await req('/train/register', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          voice, sovits, gpt, ref_audio: refAudio, prompt_text: promptText,
          whisper_ref: whisperRef, whisper_prompt: whisperPrompt,
        }),
      })
      setLog(`音色「${r.voice}」已注册到音色库`); onVoicesChanged?.()
    } catch (e: any) { setLog(`注册失败：${e.message}`) }
  }

  const chooseModel = (setter: (v: string) => void, filter: string) => (m: Model) => {
    if (m.name.toLowerCase().includes(filter)) { setter(m.path); return true }
    return false
  }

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
          <button className="primary" disabled={busy || status?.running} onClick={() => void start()}>
            {status?.running ? '训练进行中…' : '启动训练'}
          </button>
          <div className="hint">
            先用 GPT-SoVITS 官方 WebUI 生成数据集配置文件（1A 文本 → 1B 语义 → 修改 config），
            再回到这里启动训练。本页不重写官方的数据格式化流程。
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
          <div className="card-title">模型列表（GSV 权重目录）</div>
          <div className="hint">点击填入右侧注册表单。</div>
          <div className="model-list">
            {models.map((m) => (
              <div key={m.path} className="model-row">
                <button onClick={() => {
                  if (!chooseModel(setSovits, 's2g')(m)) chooseModel(setGpt, 's1')(m)
                }}>{m.name}</button>
                <span className="ds-stat">{(m.size / 1024 / 1024).toFixed(0)} MB</span>
              </div>
            ))}
            {!models.length && <div className="hint">未找到模型；配置好 GSV 根目录后刷新。</div>}
          </div>
        </div>

        <div className="card wide">
          <div className="card-title">注册为新音色</div>
          <div className="form-grid">
            <div><label>音色名</label><input className="full" value={voice} onChange={(e) => setVoice(e.target.value)} placeholder="如：旁白-常态" /></div>
            <div><label>SoVITS 模型</label><input className="full" value={sovits} onChange={(e) => setSovits(e.target.value)} placeholder="点击上方模型填入" /></div>
            <div><label>GPT 模型</label><input className="full" value={gpt} onChange={(e) => setGpt(e.target.value)} placeholder="点击上方模型填入" /></div>
            <div><label>参考音频</label><input className="full" value={refAudio} onChange={(e) => setRefAudio(e.target.value)} placeholder="常态参考 wav 路径" /></div>
            <div><label>参考文本</label><input className="full" value={promptText} onChange={(e) => setPromptText(e.target.value)} /></div>
            <div><label>耳语参考</label><input className="full" value={whisperRef} onChange={(e) => setWhisperRef(e.target.value)} /></div>
            <div><label>耳语参考文本</label><input className="full" value={whisperPrompt} onChange={(e) => setWhisperPrompt(e.target.value)} /></div>
          </div>
          <button className="primary" onClick={() => void register()}>注册音色</button>
          <div className="hint">注册后回到时间线页，右上角音色下拉即可选择；耳语模式自动切到耳语参考。</div>
          <pre className="log-box">{log}</pre>
        </div>
      </div>
    </div>
  )
}

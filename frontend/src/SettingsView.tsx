import { useEffect, useState } from 'react'

const API = '/api/gsv'

async function req(path: string, init?: RequestInit) {
  const r = await fetch(API + path, init)
  const data = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(data.detail || JSON.stringify(data))
  return data
}

export default function SettingsView({ onChanged }: { onChanged?: () => void }) {
  const [root, setRoot] = useState('')
  const [pythonExe, setPythonExe] = useState('')
  const [version, setVersion] = useState('v2')
  const [cfg, setCfg] = useState<any>(null)
  const [log, setLog] = useState('')

  useEffect(() => {
    req('/config').then((c) => {
      setRoot(c.root || ''); setPythonExe(c.python_exe || ''); setVersion(c.version || 'v2'); setCfg(c)
    }).catch((e) => setLog(e.message))
  }, [])

  async function save() {
    try {
      const c = await req('/config', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ root, python_exe: pythonExe, version }),
      })
      setCfg(c); setLog('配置已保存'); onChanged?.()
    } catch (e: any) { setLog(`保存失败：${e.message}`) }
  }

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h2>设置 · GPT-SoVITS 路径</h2>
          <p className="sub">本工具调用你本地的 GPT-SoVITS 官方脚本，不内置模型。</p>
        </div>
      </div>

      <div className="card">
        <div className="card-title">路径配置</div>
        <label>GPT-SoVITS 根目录（含 GPT_SoVITS/ 和 tools/）</label>
        <input className="full" value={root} onChange={(e) => setRoot(e.target.value)}
          placeholder="C:\path\to\GPT-SoVITS" spellCheck={false} />
        <label>Python 解释器（留空=后端当前 python）</label>
        <input className="full" value={pythonExe} onChange={(e) => setPythonExe(e.target.value)}
          placeholder="C:\path\to\venv\Scripts\python.exe" spellCheck={false} />
        <label>默认版本</label>
        <select className="full" value={version} onChange={(e) => setVersion(e.target.value)}>
          <option value="v2">v2</option>
          <option value="v2Pro">v2Pro</option>
          <option value="v3">v3 / v4</option>
        </select>
        <button className="primary" onClick={() => void save()}>保存配置</button>

        <div className="card-title" style={{ marginTop: 16 }}>脚本检测</div>
        <div className="script-checks">
          {cfg?.scripts && Object.entries(cfg.scripts).map(([k, v]) => (
            <div key={k} className={`check ${v ? 'ok' : 'no'}`}>
              <span className="dot" style={{ background: v ? '#34d399' : '#f87171' }} />
              {k}: {v ? '已找到' : '缺失'}
            </div>
          ))}
          {!cfg && <div className="hint">保存配置后显示</div>}
        </div>
        <div className="hint">
          需要 GPT-SoVITS 仓库内存在 tools/run_slice.py、tools/asr/funasr_asr.py、
          tools/cmd-denoise.py、GPT_SoVITS/s1_train.py、GPT_SoVITS/s2_train.py、uvr5_pipeline.py。
          切分走 tools/run_slice.py（封装官方 slicer2.py，用 soundfile 解码，不依赖 ffmpeg CLI）；
          ASR / 降噪 / 训练调用官方脚本；UVR5 调用仓库根目录的 uvr5_pipeline.py。
        </div>
        <pre className="log-box">{log}</pre>
      </div>
    </div>
  )
}

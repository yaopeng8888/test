import { useCallback, useEffect, useRef, useState } from 'react'

type Dataset = {
  name: string; raw: number; clean: number; denoised: number; sliced: number
  labeled: boolean; nonlang: number; duration_hint: number
}

type SliceParams = {
  threshold: number; min_length: number; min_interval: number; hop_size: number
  max_sil_kept: number; max_amp: number; alpha: number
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
  const [preset, setPreset] = useState<'speech' | 'nonlang'>('speech')
  const [params, setParams] = useState<SliceParams>(SLICE_PRESETS.speech)
  const [asrSource, setAsrSource] = useState<'sliced' | 'denoised'>('sliced')
  const fileRef = useRef<HTMLInputElement>(null)

  const refresh = useCallback(async () => {
    try {
      const [list, config] = await Promise.all([req('/datasets'), req('/config')])
      setDatasets(list); setCfg(config)
    } catch (e: any) { setLog(e.message) }
  }, [])

  useEffect(() => { void refresh() }, [refresh])

  function choosePreset(p: 'speech' | 'nonlang') {
    setPreset(p)
    setParams(SLICE_PRESETS[p])
  }

  function setParam(k: keyof SliceParams, v: number) {
    setParams((prev) => ({ ...prev, [k]: Number.isFinite(v) ? v : 0 }))
  }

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
    setBusy(true); setLog(`切分中（${preset === 'nonlang' ? '非语言' : '语音'}预设，调用官方 slice_audio.py）…`)
    try {
      const r = await req(`/datasets/${encodeURIComponent(selected)}/slice`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ preset, ...params }),
      })
      setLog(`切分完成：${r.sliced} 段（预设 ${preset}，阈值 ${r.params.threshold}dB，最短 ${r.params.min_length}ms）`)
      void refresh()
    } catch (e: any) { setLog(`切分失败：${e.message}`) } finally { setBusy(false) }
  }

  async function runDenoise() {
    if (!selected) { setLog('请先选择数据集'); return }
    const ok = window.confirm(
      '降噪使用官方 16k 语音增强模型，输出 16k 单声道；\n' +
      '对气口、叹气、耳语这类非语言声音可能明显削弱。\n' +
      '重跑降噪会清空现有 ASR 结果与标注。\n\n继续？')
    if (!ok) return
    setBusy(true); setLog('降噪中（调用官方 cmd-denoise.py）…')
    try {
      const r = await req(`/datasets/${encodeURIComponent(selected)}/denoise`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}',
      })
      setLog(`降噪完成：${r.denoised}/${r.sliced} 个片段 → denoised/`)
      void refresh()
    } catch (e: any) { setLog(`降噪失败：${e.message}`) } finally { setBusy(false) }
  }

  async function runAsr() {
    if (!selected) { setLog('请先选择数据集'); return }
    setBusy(true); setLog(`ASR 打标中（输入 ${asrSource}/，调用官方 funasr_asr.py；首次会下载模型）…`)
    try {
      const r = await req(`/datasets/${encodeURIComponent(selected)}/asr`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ source: asrSource }),
      })
      setLabelText((await req(`/datasets/${encodeURIComponent(selected)}/label`)).content)
      setLog(`ASR 完成：${r.lines} 行文字标注，${r.nonlang} 条空文本记入 nonlang.list`)
      void refresh()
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
          <p className="sub">UVR5 清洗 → 切分 → 降噪（可选）→ ASR 打标；底层调用 GPT-SoVITS 官方脚本。</p>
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
                原始 {d.raw} · 清洗 {d.clean} · 切分 {d.sliced} · 降噪 {d.denoised} · 非语言 {d.nonlang} · {d.labeled ? '已标注' : '未标注'}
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
            <button disabled={busy || !selected} onClick={() => void runDenoise()}>③ 降噪（可选）</button>
            <span className="arrow">→</span>
            <button disabled={busy || !selected} onClick={() => void runAsr()}>④ ASR 打标</button>
            <span className="arrow">→</span>
            <button disabled={!selected} onClick={() => setViewTrain()}>⑤ 去训练</button>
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

          <div className="param-row">
            <label className="param-label">ASR 输入</label>
            <select value={asrSource} onChange={(e) => setAsrSource(e.target.value as 'sliced' | 'denoised')}>
              <option value="sliced">切分结果 sliced/</option>
              <option value="denoised">降噪结果 denoised/</option>
            </select>
          </div>

          <div className="hint">
            UVR5 三步：人声提取（bs_roformer）→ 去混响（onnx_dereverb）→ 去回声（VR-DeEchoAggressive）。
            产物在 GSV 的 output/uvr5_opt/&lt;数据集&gt;/，清洗后的 clean 人声回到数据集目录。
          </div>
          <div className="hint">
            <b>非语言预设</b>：更低的静音阈值（-50dB）、更短的最短片段（600ms）、更短的停顿判定（150ms）
            和更少的静音填充（150ms）——避免把轻柔的气口当静音切掉，或把它并进长句。
          </div>
          <div className="hint">
            <b>降噪慎用法</b>：官方降噪是 16k 语音增强模型，会削弱气口 / 叹气 / 耳语；
            UVR5 已经做过去混响和去回声，非语言素材建议先不要点降噪。若只用降噪结果打标，训练仍可用 sliced/。
          </div>
          <div className="hint">
            <b>请把所有素材一次传完再点 UVR5。</b>重跑 UVR5 / 切分 / 降噪都会清空对应的下游产物与标注。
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
            空文本的片段不会写进 label.list，而是记入 nonlang.list，作为后续非语言训练 token 的候选。
          </div>
          {cur && (
            <div className="hint">
              当前：{cur.name} · 原始 {cur.raw} · 清洗 {cur.clean} · 切分 {cur.sliced} · 降噪 {cur.denoised} · 非语言 {cur.nonlang}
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

# Voice Studio v0.1

台本 → GPT-SoVITS 数据集准备 / 训练 → 时间线编辑 → 导出。
纯 Web 前端 + 本地 FastAPI 后端。TTS 可切换 **Mock（占位音频）** 或 **GPT-SoVITS（api_v2）**。

## 左侧竖向工作台

| 视图 | 功能 |
|---|---|
| 🎬 **时间线** | 工程编辑（见下） |
| 🧰 **工程准备** | 上传 → UVR5 清洗 → 切分 → 降噪（可选）→ ASR 打标，全部调 GPT-SoVITS 官方脚本 |
| 🧠 **模型训练** | 启动 s1/s2 训练、看日志、列模型、注册音色到音色库 |
| ⚙ **设置** | 配置 GPT-SoVITS 根目录与 Python 解释器，自动检测官方脚本是否齐全 |

## 快速开始

需要 Node 20+、Python 3.12（**不要用 3.14**）。

```powershell
cd C:\Users\YOGA7P\Desktop\yp\dsh_work\projects\voice-studio
.\start-backend.cmd      # 后端 8765；首次自动建 venv 装依赖
.\start-frontend.cmd     # 前端 5173（另一个窗口）
```

打开 http://127.0.0.1:5173。用 `.cmd` 是因为 `dsh_work` 带低完整性标签，`.ps1` 会被 PowerShell 报“未签名”。

默认 `VOICE_STUDIO_ENGINE=auto`：探测到 9880 端口的 GPT-SoVITS 就用它，否则用 Mock。

**要用真人 TTS**（时间线里的“重新生成/试听”走 GPT-SoVITS），再开一个窗口先起官方 api_v2：

```powershell
cd C:\Users\YOGA7P\Desktop\yp\dsh_work\projects\gpt-sovits
.\.venv\Scripts\python.exe serve.py -p 9880
```

`serve.py` 是启动包装（带 torchaudio 的 soundfile 补丁），**不要直接跑 `api_v2.py`**。
不起 api_v2 也能用「工程准备」，只是时间线合成走 Mock 占位音频。

## 工程准备（数据流水线）

调用官方脚本/模型，不重写：

```
上传音频 → ① UVR5 清洗 → ② 切分 → ③ 降噪（可选）→ ④ ASR 打标
        → 手工修标注 → ⑤ 去「模型训练」
```

- 数据集存在 `backend/data/datasets/<名称>/`：
  `raw/` 原始 → `clean/` UVR5 人声 → `sliced/` 切分 → `denoised/` 降噪（可选）
  → `asr/` ASR 输出 → `label.list` 文字标注、`nonlang.list` 空文本（非语言候选）
- UVR5 产物在 `gpt-sovits/output/uvr5_opt/<数据集>/`（三步：人声提取 → 去混响 → 去回声）
- 切分有两套预设：
  - **语音**：-34 dB / 最短 4 s / 停顿 300 ms（官方默认）
  - **非语言**：-50 dB / 最短 600 ms / 停顿 150 ms / 静音保留 150 ms
  参数可在界面上逐个覆盖，实际值写入 `slice_meta.json`
- 切分走 `tools/run_slice.py`（封装官方 `slicer2.py`，用 soundfile 解码，不需要 ffmpeg CLI）
- 降噪调官方 `tools/cmd-denoise.py`，输出 16 kHz 单声道。它是语音增强模型，**会削弱气口/叹气/耳语**，
  非语言素材建议跳过；也可以只把降噪结果当 ASR 输入，训练仍用 `sliced/`
- ASR 调官方 `tools/asr/funasr_asr.py`（Fun-ASR-Nano），可选输入 `sliced/` 或 `denoised/`
- ASR 识别为空的片段自动记入 `nonlang.list`，不进 `label.list`
- 重跑 UVR5 / 切分 / 降噪会清空对应的下游产物与标注（避免标注和音频错位）
- 标注文本可直接编辑保存，格式 `wav路径|文本`（官方格式）

## 模型训练

- 封装 `GPT_SoVITS/s1_train.py`（--config_file）与 `s2_train.py`（--config）
- 后台进程运行，日志在 `backend/data/train.log`，页面轮询显示
- 列出 GSV 权重目录里的 `.pth`/`.ckpt`，点击填入注册表单
- 注册音色写入 `data/voices.json`，回到时间线即可选用

**重要限制**：训练配置文件（`s1.yaml` / `s2.json`）目前需要在 GPT-SoVITS 官方 WebUI 里生成（1A 文本 → 1B 语义 → 修改 config）。本工具封装的是「启动训练 / 看日志 / 注册模型」，**不重写官方的数据格式化流程**。页面会显示实际执行的命令，可复制到云端执行。

版本选择：v2 / v2Pro / v3（v3/v4 走 `s2_train_v3_lora.py`）。

## 时间线视图

**工程**
- 新建 / 保存（`Ctrl+S`）/ 打开工程；本地自动保存（localStorage，刷新恢复）
- 撤销 / 重做（`Ctrl+Z` / `Ctrl+Shift+Z`），快照式，80 步
- 添加 / 删除轨道；台本导入按角色自动建轨

**时间线（`@xzdarcy/react-timeline-editor`）**
- 拖动片段改起点、拖两端裁剪、网格吸附
- 选中后底部检视：重新生成（换种子）/ 同种子 / 试听 / 导出本句 / 改角色模式台词 / 速度 / 重置裁剪 / 删除

**导出**
- 整集：按 trim + speed 混成 48 kHz 立体声 WAV（等功率声像 + 距离衰减）
- 单句：直接下载 WAV

台本格式：`角色：台词`、`角色（whisper）：台词`、`[叹气] 台词` 等。

## 目录

```
voice-studio/
├── frontend/          React + Vite + 竖栏工作台 + 4 个视图
├── backend/
│   ├── app.py         主 API（TTS/工程/导出）
│   ├── gsv_api.py     GPT-SoVITS 胶水层（UVR5/切分/降噪/ASR/训练/注册）
│   ├── data/voices.json / datasets/ / projects/ / audio/ / train.log
│   └── smoke_test.py
├── start-backend.cmd / .ps1
└── start-frontend.cmd / .ps1
```

## 限制

- **训练配置需官方 WebUI 生成**：本工具不是完整复刻 GSV WebUI，是调用层
- **GPT-SoVITS 路径**：设置页已指向本机 `projects/gpt-sovits`；换机器后需重新填写根目录与 Python 解释器
- **变速变调**：speed 用线性重采样（磁带式），非变速不变调
- **撤销是快照式**：不删音频文件，`data/audio` 会累积
- **工程不含音频**：换机器需连同 `data/audio` 一起拷
- 时间线用 `@xzdarcy/react-timeline-editor`（MIT），波形用 `wavesurfer.js`，非语言音仍是 TTS 占位

环境变量：`VOICE_STUDIO_ENGINE=auto|mock|gpt-sovits`、`GPT_SOVITS_URL=http://127.0.0.1:9880`。

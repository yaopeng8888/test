# Voice Studio v0.1

台本 → GPT-SoVITS 数据集准备 / 训练 → 时间线编辑 → 导出。
纯 Web 前端 + 本地 FastAPI 后端。TTS 可切换 **Mock（占位音频）** 或 **GPT-SoVITS（api_v2）**。

## 左侧竖向工作台

| 视图 | 功能 |
|---|---|
| 🎬 **时间线** | 工程编辑（见下） |
| 🧰 **工程准备** | 数据集 / UVR5 / 切分 / 降噪 / ASR / 文本标注 六个子页，对应官方 0a–0d 流程 |
| 🧠 **模型训练** | 启动 s1/s2 训练、看日志、列模型、注册音色到音色库 |
| ⚙ **设置** | 配置 GPT-SoVITS 根目录与 Python 解释器，自动检测官方脚本是否齐全 |

## 快速开始

需要 Node 20+、Python 3.12（**不要用 3.14**）。

```powershell
cd C:\Users\YOGA7P\Desktop\yp\dsh_work\projects\voice-studio
.\start-backend.cmd      # 后端 8765，自动启动 GPT-SoVITS api_v2（9880）
.\start-frontend.cmd     # 前端 5173（另一个窗口）
```

打开 http://127.0.0.1:5173。用 `.cmd` 是因为 `dsh_work` 带低完整性标签，`.ps1` 会被 PowerShell 报“未签名”。

默认 `VOICE_STUDIO_ENGINE=auto`：探测到 9880 端口的 GPT-SoVITS 就用它，否则用 Mock。

`start-backend.cmd` 现在会：
- 检查 9880 是否已有服务；没有的话按 `backend/data/gsv_config.json` 里的 GPT-SoVITS 路径自动启动 `serve.py`
- 等 9880 就绪后再启动后端
- 后端退出时一起关闭自己启动的 api_v2
- 不想启动 TTS：`.\start-backend.cmd -NoTts`，或 `.\start-backend.cmd -Engine mock`
- 想把 TTS 日志放在单独窗口：先手动启动 `serve.py`，脚本发现 9880 已占用就不会重复启动

手动启动 api_v2（单独窗口时）：

```powershell
cd C:\Users\YOGA7P\Desktop\yp\dsh_work\projects\gpt-sovits
.\.venv\Scripts\python.exe serve.py -p 9880
```

`serve.py` 是启动包装（带 torchaudio 的 soundfile 补丁），**不要直接跑 `api_v2.py`**。
不起 api_v2 也能用「工程准备」，只是时间线合成走 Mock 占位音频。

## 工程准备（数据流水线）

按官方 0a–0d 的思路分成六个子页：

```
① 数据集（拖放 / 选择文件 / 选择文件夹 / 本机路径导入）
② UVR5（选模型；可单模型逐步跑；一键三步含去回声，ASMR 慎用）
③ 切分（语音 / 非语言预设）
④ 降噪（可选）
⑤ ASR
⑥ 文本标注（逐句试听 + 修改文字 + 标记非语言 / 排除）
```

- 数据集存在 `backend/data/datasets/<名称>/`：
  `raw/` 原始 → `clean/` UVR5 人声 → `sliced/` 切分 → `denoised/` 降噪（可选）
  → `asr/` ASR 输出 → `label.list` 文字标注、`nonlang.list` 空文本（非语言候选）、
  `excluded.list` 排除片段
- UVR5 产物在 `gpt-sovits/output/uvr5_opt/<数据集>/`：
  - 单模型：`models/<模型名>/vocals` 与 `other`
  - 一键三步：`1_vocal/`、`2_dereverb/`、`3_deecho/`
  - `final/` 为规范化后的 clean 人声（名字 = 原始文件名）
- UVR5 模型列表扫描 `tools/uvr5/uvr5_weights/`，与官方 WebUI 规则一致：
  `HP2_all_vocals`、`HP5_only_main_vocal`、`model_bs_roformer...`、`onnx_dereverb_By_FoxJoy`、
  `VR-DeEchoAggressive / Normal / DeReverb`
- UVR5 单模型模式和“一键三步”都会遵守勾选：勾选后只处理选中的文件；不勾选时一键三步才处理整个输入目录（单模型必须先勾选）
- **ASMR/3Dio 注意**：一键三步里的 `VR-DeEchoAggressive` 会削弱耳语、气口和弱音，可能造成大片空白；建议直接用 `raw/`，或只用单模型跑人声分离。`AudioPreDeEcho` 的人声/伴奏输出在官方实现里是反的，wrapper 已按实际人声归一化；如果旧的 `clean/` 是空白，通常是旧链误取了残差，重跑或从 `3_deecho/other/instrument_*.wav` 恢复
- UVR5 单模型模式输入可选 `raw/` 或当前 `clean/`，可以按官方推荐逐步手动跑：
  人声分离 → 去混响 → 去延迟
- 文本标注页逐句显示 `sliced/`（或 `denoised/`）片段，可试听、改字、标「非语言」或「排除」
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
- 分批追加素材：切分页可勾选只切某些素材，保留其他素材的切片、ASR 和标注；ASR 默认“只识别未标注片段”，已有 label/nonlang/excluded 不会被覆盖，适合先做完一份素材再追加其余素材
- 训练安全校验：非语言/排除素材不会写入 `label.list`；1A 前校验 label 与 nonlang/excluded 无重叠，1B 前校验 1A 特征（2-name2text、6-name2semantic、5-wav32k、3-bert、4-cnhubert）不包含 label.list 之外的素材，发现则拒绝启动。修改分类后必须重新跑 1Aabc
- 逐句标注：每页 10 句、修改自动保存、跨页保存；合并音频会保留并拼接选中片段的文本，支持合并间隔；拆分/裁剪保留标注
- 自定义分类：按“语言/非语言”大类维护类型，默认含常态/欣喜/平淡/沮丧与笑/呼气/啵啵/叹气，可新增类型并随标注保存到 `annotations.json`
- 文本标注时间线：点击时间轴或用片段内点击定位刀口，点“✂ 切开”即可把当前片段一分为二；波形/音频只在选中或播放时加载，刷新不再一次性解码全部音频
- 逐句标注保存后生成 `label.list`（官方格式 `wav路径|说话人|语言|文本`）；
  文字留空按「非语言」处理，标「排除」的片段不参与训练
- 每个子页顶部显示默认的「输入 → 输出」相对路径，鼠标悬停可看绝对路径
- UVR5 / 切分 / 降噪 / ASR 都以后台任务运行，日志实时流式显示（SSE）；
  任务日志同时写到后端控制台和 `backend/data/logs/<job>.log`

## 模型训练

- **1Aabc 一键三步**：官方训练集准备，不是模型训练
  - 1Aa：`GPT_SoVITS/prepare_datasets/1-get-text.py` → 文本音素、BERT 特征
  - 1Ab：`2-get-hubert-wav32k.py` → 32k WAV、HuBERT/SSL 特征
  - 1Ac：`3-get-semantic.py` → 语义 token
  - 生成 `2-name2text.txt`、`3-bert/`、`4-cnhubert/`、`5-wav32k/`、`6-name2semantic.tsv`，并写出 `s1.yaml`/`s2.json`
- **1B 训练**：封装官方 `GPT_SoVITS/s1_train.py`（GPT，1Bb）与 `s2_train.py`（SoVITS，1Ba）；页面可选“全部 / 仅 GPT / 仅 SoVITS”
  - `s1.yaml` 必须带官方 `pretrained_s1`（GPT 底模），否则 GPT 会从随机权重训练，结果会输出短促噪声/静音；1Aabc 会写入，train/start 也会检查补全并清理旧断点
  - `s2.json` 必须带 `pretrained_s2G/s2D`（SoVITS 底模）；当前流程已设置
- 默认“全部”按 GPT → SoVITS 顺序运行；后台进程运行，日志在 `backend/data/train.log`，页面轮询显示
- 不安装 TensorBoard：s1 的 Lightning 在缺失时会跳过日志，s2 使用内置 no-op fallback；不要再放 `runtime_shims/tensorboard`，否则 Lightning 会误以为已安装并在 `tensorboard.compat` 处崩溃
- 注册音色：
  - 可从「编辑已有音色」下拉载入现有配置，修改后同名保存会覆盖
  - SoVITS 权重只列 `SoVITS_weights*/*.pth`，GPT 权重只列 `GPT_weights*/*.ckpt`，自动选中最新一个
  - 参考音频可用「选择文件」上传，或从当前数据集的已标注切分片段中选择；选中片段会自动填入对应文本
  - 参考音频可在注册前直接试听
  - 参考文本可以留空（v2 的无参考文本模式；v3/v4 不支持）；参考音频仍必填
- 注册音色写入 `data/voices.json`，回到时间线后在顶栏「音色」下拉选择即可

**训练前置依赖**：1A 的文本/BERT、HuBERT、语义 token 准备和 s1/s2 训练都调用官方脚本；1A 生成的配置和特征保存在 GPT-SoVITS `logs/<数据集>`。本工具不重写模型算法，页面会显示实际执行的命令，可复制到云端执行。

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

**台本**
- 台本格式：`角色：台词`、`角色（whisper）：台词`、`[叹气] 台词` 等
- **默认角色**：没有写「角色：」前缀的行自动使用这个角色
- **单角色演绎**：勾选后整段不解析「角色：」前缀，所有行都归到默认角色（旁白/独白场景避免正文里的冒号被误判）
- **角色快捷按钮**：列出当前轨道和台本里的角色，点击在光标处插入「角色：」
- 时间线片段的角色输入框也带角色候选项
- **整理为标准格式（按句切分）**：解析当前台本，按句号/问号/感叹号等切成多行，统一成 `角色：台词` 格式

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

- **训练接入**：1A 格式化（文本/BERT、HuBERT、语义 token）与 s1/s2 训练已接官方脚本；1A 的运行时依赖用 `runtime_shims` 代替 gradio/tensorboard，属于最小依赖方案
- **GPT-SoVITS 路径**：设置页已指向本机 `projects/gpt-sovits`；换机器后需重新填写根目录与 Python 解释器
- **变速变调**：speed 用线性重采样（磁带式），非变速不变调
- **撤销是快照式**：不删音频文件，`data/audio` 会累积
- **工程不含音频**：换机器需连同 `data/audio` 一起拷
- 时间线用 `@xzdarcy/react-timeline-editor`（MIT），波形用 `wavesurfer.js`，非语言音仍是 TTS 占位

环境变量：`VOICE_STUDIO_ENGINE=auto|mock|gpt-sovits`、`GPT_SOVITS_URL=http://127.0.0.1:9880`。

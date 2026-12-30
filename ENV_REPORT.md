# GPT-SoVITS v2 本地环境 · 安装报告

日期：2026-12-15
位置：`projects/gpt-sovits/`
状态：**可用**（CUDA 推理、HTTP 服务、Voice Studio 链路均已跑通）

## 版本（关键）

| 项 | 版本 |
|---|---|
| GPT-SoVITS | GitHub main 分支（2026-12-15 拉取），实际使用 **v2 底模** |
| Python | 3.12.10（venv 在 `.venv/`） |
| torch | **2.11.0+cu128**（CUDA 12.8） |
| torchaudio | 2.11.0+cu128 |
| GPU | RTX 5060 Laptop，sm_120，驱动 617.71 |
| 底模 | gsv-v2final（s1bert25hz GPT + s2G2333k SoVITS）、chinese-hubert-base、chinese-roberta-wwm-ext-large、SV |

## 实测数据（v2 底模，RTX 5060）

| 指标 | 实测值 |
|---|---|
| 模型加载 | **1.7–1.9 秒** |
| 加载后显存（nvidia-smi） | **0.68 GB** |
| 推理显存峰值 | **0.68 GB**（长句 9.86s 音频） |
| 进程内存（RSS） | ~4.4 GB |
| 进程内推理 | 3.24s 音频 → **2.41 秒**，RTF **0.75** |
| HTTP api_v2 推理 | 1.46s 音频 → **28–59 秒**（见下方问题） |

**结论：8GB 显卡跑 v2 推理绰绰有余，显存不到 1 GB。**

## 关键发现

### 1. HTTP 服务层慢 10 倍

同一段文本：

- 进程内 `TTS.run()`：**2.4 秒**
- 经 `api_v2.py` HTTP `/tts`：**28 秒**

慢在 api_v2 的服务层（分块/流式逻辑在 Blackwell 上走慢路径），**不是模型问题**。模型本身 RTF 0.75，是实时的。

**对策**：日常编辑用进程内推理更快；HTTP 服务留给 Voice Studio 联调用。后续可优化 api_v2 的 `streaming_mode` / `use_cuda_graph` 参数。

### 2. torchaudio 2.11 需要补丁

torchaudio 2.11 的 `load()` 依赖 torchcodec。我们没装 torchcodec，而是用 soundfile 打补丁：

- `run_check.py`、`serve.py` 顶部都有 `torchaudio.load = _sf_load`（soundfile 实现）
- 所有启动脚本必须经过 `serve.py`，**不要直接跑 `api_v2.py`**

### 3. jieba_fast 用垫片

`tone_sandhi.py` 硬依赖 `jieba_fast`（C 扩展，编译卡住）。用纯 Python 垫片替代：

- `.venv/Lib/site-packages/jieba_fast/`（包，含 `posseg.py`）
- 转发到 jieba，功能等价

### 4. 配置已设为 GPU

`GPT_SoVITS/configs/tts_infer.yaml` 里所有 `device` 已改为 `cuda`、`is_half: true`。

### 5. 切分 / 降噪 / ASR 的数据准备链路（2026-12-18 补）

为 Voice Studio 的「工程准备」补齐了三个环节，全部复用官方算法/脚本：

| 环节 | 实现 | 说明 |
|---|---|---|
| 切分 | `tools/run_slice.py` | 封装官方 `tools/slicer2.py`，只把解码换成 librosa/soundfile。原因：官方 `tools/slice_audio.py` 依赖 `tools/my_utils.py`（gradio + ffmpeg CLI），本机没有 ffmpeg 会直接失败 |
| 降噪 | 官方 `tools/cmd-denoise.py` | FRCRN 语音增强模型，16 kHz 单声道；模型下载到 `tools/denoise-model/speech_frcrn_ans_cirm_16k/` |
| ASR | 官方 `tools/asr/funasr_asr.py` | Fun-ASR-Nano 2512 + VAD，模型下载到 `tools/asr/models/` |

**新增 Python 依赖**（funasr / modelscope 及其运行期依赖）：
`funasr 1.4.29`、`modelscope 1.40.3`、`modelscope-hub`、`datasets 4.8.4`、`pyarrow 21.0.0`、
`pandas 2.2.3`、`dill`、`multiprocess`、`xxhash`、`pytz`、`python-dateutil`、`six`、`tqdm`、
`omegaconf`、`hydra-core`、`tiktoken`、`kaldiio`、`jamo`、`jaconv`、`umap-learn`、`rapidfuzz`、
`torch_complex`、`tensorboardX`、`addict`、`cryptography`、`simplejson`、`sortedcontainers`、`attrs`、`einops`。
> 注意：`pyarrow` 必须 ≥21（`datasets 4.8.4` 依赖 `pyarrow.json_`，15.x 没有）。

**模型缓存**：Windows 上 `~/.cache/modelscope` 和 `~/.modelscope` 可能不可写。
Voice Studio 后端启动子进程时统一设置：

```
MODELSCOPE_CACHE=<GSV>/.cache/modelscope
MODELSCOPE_HOME=<GSV>/.modelscope
HF_HOME=<GSV>/.cache/huggingface
```

手动跑官方脚本时也要设这两个环境变量，否则模型下载会报 `WinError 5`。

**UVR5 模型选择（2026-12-18 补）**：`uvr5_pipeline.py` 新增单模型模式
`--single --model <name>`，输入可选数据集 `raw/` 或 `clean/`，输出到
`output/uvr5_opt/<dataset>/models/<model>/{vocals,other}`；`final/` 仍用原始文件名。
runner 按官方顺序 `_path_audio_(input, other_dir, vocal_dir)` 传参，各模型输出直接落到
vocals/other 两个目录，不再靠文件名猜。一键三步流程保留，内部也改为这套目录传参。

runner 另外增加了 `loading model` / `model loaded` / `processing: <file>` 逐文件日志，
并用 `python -u` 启动，方便 Voice Studio 通过流式任务显示进度。

**实测**：
- 切分 9.6s 样本：语音预设 2 段，非语言预设 5 段（含 0.41s 轻声片段）
- ASR 5 段耗时 114s（含首次模型加载），4 段有文字、1 段空文本（自动进 `nonlang.list`）
- 降噪 5 段耗时 66s，输出 16 kHz 单声道
- UVR5 单模型 HP2 处理 18 MB mp3 成功；一键三步处理 9.6s 样本耗时 92s

**api_v2 启动日志与 GPU（2026-12-29 补）**：
- `api_v2.py` 增加 `GET /`（JSON 状态页）和 `GET /favicon.ico`（204），避免浏览器访问 9880 时刷 404
- `TTS_infer_pack/TTS.py` 只改了权重加载日志：`enc_q`（训练用后验编码器）缺失不再打印庞大的 `_IncompatibleKeys`，非 `enc_q` 的缺失/多余键仍会明确告警；推理行为不变
- `GPT_SoVITS/configs/tts_infer.yaml` 的 `custom` 段从 `device: cpu / is_half: false` 改为 `device: cuda / is_half: true`（该 yaml 被 `.gitignore` 忽略，是本机配置）
- 实测新配置：`device: cuda`、`is_half: True`；`/`=200、`/favicon.ico`=204、`/docs`=200；VITS 权重加载日志只显示 `ok`
- GPU 下首次 TTS 有一次约 75s 的初始化/编译开销，之后同一进程约 0.5s/句；CPU 配置下短句约 2s/句。若重视首次响应可改回 CPU

**onnxruntime-gpu（2026-12-25 补）**：
- 原 `onnxruntime 1.32.0`（CPU）已卸载，换成 `onnxruntime-gpu 1.26.0` + `flatbuffers 26.12.11`
- 选择 1.26.0 的原因：这是最后一个支持 **CUDA 12** 的版本；1.27.0 起改为 CUDA 13，
  而本环境 torch 是 `2.11.0+cu128`
- 实测 CUDA provider 可用，会话创建成功：
  `['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']`
- CUDA 首次推理有约 51s 的 kernel/编译初始化；同一会话后续约 0.4s/次
  （同一模型同样输入，CPU provider 约 3.2s/次）
- 2 分钟音频的 onnx_dereverb 端到端：8 chunks，约 100s tqdm / 116.9s wall，
  包含首次 51s 初始化；CPU 侧的 STFT/ISTFT 仍在，所以不是所有环节都搬到 GPU
- 22 分钟完整 UVR5 链路尚未用 GPU 版重新压测；不要直接把之前的 24 分钟乘以某个系数
- CUDA 推理时显存约 5.7 GB（8 GB 卡），短时与其他模型并行需注意显存

**非语言切分预设**（`gsv_api.py` 的 `SLICE_PRESETS`）：

| 参数 | 语音 | 非语言 |
|---|---|---|
| 静音阈值 | -34 dB | -50 dB |
| 最短片段 | 4000 ms | 600 ms |
| 最短停顿 | 300 ms | 150 ms |
| 静音保留上限 | 500 ms | 150 ms |

> 降噪慎用：官方降噪是语音增强模型，会削弱气口 / 叹气 / 耳语；UVR5 已做过混响/回声，非语言素材默认不要跑降噪。

## 怎么用

**启动 HTTP 服务**（给 Voice Studio 用）：

```powershell
cd C:\Users\YOGA7P\Desktop\yp\dsh_work\projects\gpt-sovits
$env:MPLCONFIGDIR="$PWD\.install\mpl"   # .install 已删，改成任意可写目录
.\.venv\Scripts\python.exe serve.py -p 9880
```

> 注意：`serve.py` 里默认 MPLCONFIGDIR 指向已删除的 `.install/mpl`，matplotlib 会警告但仍能运行。要干净的话把 `serve.py` 里的路径改成 `.mpl` 并建该目录。

**直接推理测试**：

```powershell
.\.venv\Scripts\python.exe run_check.py
```

产出 `result.json`（延迟/显存）和 `sample_output.wav`（9.86 秒合成样本，RMS 0.077，非静音）。

## Voice Studio 联调

已验证链路：`Voice Studio backend (engine=gpt-sovits) → api_v2.py → WAV`

`voice-studio/backend/data/voices.json` 已填参考音频。启动 Voice Studio 后端时设 `VOICE_STUDIO_ENGINE=gpt-sovits` 即可用真人声。

## UVR5 通道/一键三步（2026-12-30 补）

- `AudioPreDeEcho`（`VR-DeEchoAggressive` 等 3 个 VR 模型）的 vocal/instrument 输出语义与 `AudioPre` 相反，官方 `vr.py` 注释为“3个VR模型vocal和ins是反的”；旧的一键三步把 `3_deecho/vocals` 当最终人声，实际那里是残差，真正去回声后的人声在 `3_deecho/other/instrument_...`
- `uvr5_pipeline.py` 的 step runner 已对 DeEcho 模型交换输出目录，单模型和一键三步都会把实际人声放到 `vocals/` 或 `final/`
- 现有（12/30 之前跑的）`clean/` 若出现大片空白，是旧链误取残差；可按上述路径恢复，或重跑。3Dio/ASMR 不建议用 `VR-DeEchoAggressive`，建议直接用 raw，或只用单模型跑人声分离

## 目录说明

```
gpt-sovits/
├── .venv/                  Python 环境（含 torch cu128，7.2 GB）
├── GPT_SoVITS/             源码 + pretrained_models（1.15 GB 底模）
├── tools/                  官方工具（slice_audio.py / asr 等）
├── api_v2.py webui.py      官方文件（未改）
├── serve.py                ★ 启动包装（torchaudio 补丁）
├── run_check.py            ★ 推理测试（补丁 + 计时）
├── run_vram.py             ★ 显存测试
├── ref_synth.wav           合成参考音频（测试用）
├── sample_output.wav       ★ 合成样本（可试听验证音质）
└── result.json/result2.json  实测数据
```

`.install/`（3 GB 安装缓存）已删除。

## 为二次开发（方向 A）准备

环境已具备改造条件：

- 词表/embedding 改造点：`GPT_SoVITS/text/`、`AR/models/t2s_model.py`
- 训练脚本：`GPT_SoVITS/s1_train.py`、`s2_train.py`
- 推理链路：`GPT_SoVITS/TTS_infer_pack/TTS.py`
- 数据工具：`tools/slice_audio.py`、`tools/asr/funasr_asr.py`

下一步（纸面工作）：定控制 token 语法与标注格式，再动源码。

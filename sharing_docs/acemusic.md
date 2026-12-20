# ACE Music V1 Flash 生成 · SheetSage2 扒谱 · PyQt6 GUI（Python 移植）

**🌏 Language / 语言:** **中文** · [English](acemusic.en.md)

本移植整合了三块能力，全部在 [vulkan-torch](../README.md) 的 **Python 侧**（`example/python/`）：

- **ACE Music V1 Flash 生成**（[`acemusic_vt/`](../example/python/acemusic_vt/)）：文本/歌词 → 整首 48 kHz 立体声歌曲
  （循环 Qwen3.5-2B LM + 2B 流匹配 DiT + 频谱解码器），含 **ABC 移调 / 人声移八度**。
- **SheetSage2 扒谱**（[`sheetsage2_vt/`](../example/python/sheetsage2_vt/)）：音乐音频 → ABC 乐谱 / MIDI / 时间标注
  （MERT-v2-FullSong 编码器 + BART 解码器 + 语法约束贪心解码，全部在 vulkantorch 上）。
- **PyQt6 整合 GUI**（`python -m acemusic_vt.gui`）：生成 + 扒谱 + 移调 + 权重生命周期管理。

模型均为标准 **GGUF**，放在仓库 `model/` 下：

```
model/acemusic/
  lm.f16.gguf  dit.f16.gguf  decoder.f32.gguf
  lm.config.json  loop.json  lm.tokenizer.json  dit.config.json  dit.tokenizer.json  decoder.config.json
model/sheetsage2/
  sheetsage2.f32.gguf         (MERT-v2-FullSong + 合并进注意力的 SheetSage2 LoRA + BART 解码器)
  sheetsage2.config.json
```

由源权重转换一次：

```bat
python tools\convert\convert_acemusic_to_gguf.py
python tools\convert\convert_sheetsage2_to_gguf.py
```

- ACE 源：Hugging Face `ACE-Music/ACE-Music-V1-Flash` 的未量化权重（`lm/`、`dit/`、`decoder/`、`config.json`）：
  ```bat
  hf download ACE-Music/ACE-Music-V1-Flash --include "lm/*" --include "dit/*" --include "decoder/*" --include "config.json" --local-dir 移植参考\ACE-Music-V1-Flash\models
  ```
  矩阵 F16（bf16→f16 LUT 按位转换）、norm/bias/conv 核等 F32；`ACEMUSIC_MODEL_DIR` 可覆盖模型目录
  （源目录可用 `--source` / `ACEMUSIC_HF_DIR` 指定）。
- SheetSage2 源：`移植参考/sheetsage2/{SheetSage2,MERT-v2-FullSong}`：
  ```bat
  hf download m-a-p/SheetSage2 --local-dir 移植参考\sheetsage2\SheetSage2 --exclude "render_assets/*"
  hf download m-a-p/MERT-v2-FullSong --local-dir 移植参考\sheetsage2\MERT-v2-FullSong
  ```
  转换器在 float32 下把 SheetSage2 的注意力 LoRA 合并进 MERT 投影（`W += 2·B@A`），全部张量以 F32 存储；
  `SHEETSAGE2_MODEL_DIR` / `SHEETSAGE2_GGUF` 可覆盖路径。
- Python 依赖：`pip install -r example\python\acemusic_vt\requirements.txt` 和
  `pip install -r example\python\sheetsage2_vt\requirements.txt`（numpy、scipy、soundfile、tokenizers、py3langid、
  gguf、mir_eval、pretty_midi；GUI 另需 PyQt6；非 WAV 音频读取需要 PATH 中有 FFmpeg）。
- 许可证：**SheetSage2 与 MERT-v2-FullSong 权重为 CC BY-NC 4.0（仅限非商业用途）**。

---

## 1. 生成歌曲（CLI）

> 提示词（caption / lyrics）写法、长度与参数要求详见 **[acemusic-prompting.md](acemusic-prompting.md)**。

```bat
python -m acemusic_vt.cli ^
  --caption "A cheerful pop song about summer" ^
  --lyrics "[Verse]\nHello world, we sing today" ^
  --duration 30 --seed 42 -o runs\song.wav
```

歌词也可以 `--lyrics-file lyrics.txt`。不给 `--duration` 时由模型的 plan 决定，最长 600 s。
输出 24-bit / 48 kHz 立体声 WAV（−16 LUFS 响度归一 + 4× 过采样软削波，与官方导出相同）。

| 参数 | 默认 | 含义 |
|---|---|---|
| `--caption` | 必填 | 风格/内容描述（与歌词合计 ≤ 4096 字符） |
| `--lyrics` / `--lyrics-file` | 空 | 歌词（纯音乐写 `[Instrumental]`） |
| `--duration` | 模型决定 | 时长（秒，≤600），同时是 LM 音乐 token 预算上限（25 token/s） |
| `--max-duration` | 600 | 时长上限（写进 plan 截断与预算） |
| `--bpm` | 模型决定 | 直接写进 plan 的速度（0.08–300） |
| `--keyscale` | 模型决定 | 写进计划的调性，如 `"D major"` / `"F# minor"` |
| `--timesignature` | 模型决定 | 写进计划的拍号，如 `4`、`3` |
| `--language` | 模型决定 | 人声语言代码，如 `en`、`zh` |
| `--seed` | 42 | 采样与 DiT 噪声的种子 |
| `--abc` | 关 | 先生成 ABC 记谱（可读的旋律/和弦）再生成音乐 token |
| `--score FILE` | — | 按给定 ABC 乐谱生成（翻唱）：先写 plan，再用这份乐谱代替模型自己写的；乐谱里的 K/M/Q 会作为给定的调性/拍号/速度 |
| `--score-semitones N` | 0 | 整谱移调半音（−12..12）：调号、所有声部与和弦一起移动，拼写自动适配新调 |
| `--score-octaves N` | 0 | 人声声部移动八度（−2..2）：只移动人声（按 `V: Vocal/voice` 或第一条旋律），调性与伴奏不变 |
| `--plan-caption TEXT` | 空（不覆盖） | 替换 plan 里的 caption（≤2048 字符）：时长/速度/调性/语言仍按模型或参数，描述文字锁定，用于乐谱、音乐 token 与 DiT 条件 |
| `--plan-caption-prompt` | 关 | 乐谱/音乐 token 阶段的提示词里也用 `--plan-caption` 替换主 caption（官方 `plan_caption_prompt`，需先给 `--plan-caption`） |
| `--sampler` | `midpoint` | DiT 流匹配求解器：`midpoint`（官方默认）/ `ab3` / `euler` / `euler16` / `euler50` |
| `--steps` | 按求解器 | 求解区间数：midpoint 16 → 32 次前向；ab3 15 → 16 次前向；euler 16 |
| `--sampling JSON` | 官方默认 | 分阶段 LM 采样覆盖，如 `'{"music": {"temperature": 0.9, "top_k": 50}}'`（范围：temperature 0.05–2，top_k 1–1000，top_p 0.01–1，penalty 1–2，window 0–100） |
| `--context` | 4096 | LM 上下文（token，上限 16384，非档位值向上取整到 4096/8192/16384）：4096 ≈ 2.5 分钟；8192 ≈ 5 分钟（带转录谱约 3 分钟）；16384 ≈ 10 分钟。音乐 25 token/s，提示词/plan/乐谱也占上下文 |
| `--streaming` | 关 | 流式窗口渲染（官方 768 帧窗口：首窗 30.72 s，之后回看 256 帧 + 新增 512 帧 = 20.48 s；CLI 无实时播放，最终 WAV 仍按 -16 LUFS 母带） |
| `-o` / `--out` | `runs/song.wav` | 输出 WAV |
| `--quiet` | 关 | 不打印日志 |

移调顺序与官方一致：先 `--score-semitones`（整谱），再 `--score-octaves`（人声）；移调同时作用于给定
`--score`，或（无 `--score` 时）模型用 `--abc` 写出的乐谱，移调后的乐谱才是生成与返回结果使用的乐谱。
官方 200 条提示词示例在克隆仓库的 `acemusic/data/examples.json`（可照抄 caption/lyrics）。
注意：`--abc` 先让 LM 写整份乐谱再生成音乐，某些提示词/时长下模型会写出很长的谱（可长达 2000+ token，
耗时 1–2 分钟）才结束，属模型行为；只需要快速出歌时不勾选 `--abc` 即可。

---

## 2. 扒谱（SheetSage2，CLI）

```bat
python -m sheetsage2_vt.cli song.wav --output out\score
```

任意音频（wav/mp3/flac/m4a…；FFmpeg 解码为单声道 24 kHz，不做幅度归一）→ 300 s 滑窗（长歌自动重叠拼接）→
ABC / MIDI / 标注文件。输出目录内容（与官方一致）：

```
score.abc               可编辑的带和弦 ABC（melody_only 时和弦省略）
transcription.mid       旋律 + 和弦伴奏；melody_vocal.mid / melody_instrumental.mid / chords.mid
events.json / events.tsv / *.lab / playback.json
tokens.txt / tokens.json
tensors/window-XXXX/    可选导出（audio.npz, tokens.npz, index.json）
result.json
```

| 参数 | 默认 | 含义 |
|---|---|---|
| `audio` | 必填 | 输入音频文件 |
| `--output` / `-o` | `output` | 输出目录 |
| `--model` | `model\sheetsage2\sheetsage2.f32.gguf` | GGUF 权重 |
| `--preset` | `default` | 滑窗预设：`default`（重叠 200 s / 前瞻 100 s）、`paper`（重叠 100 s / 前瞻 0 s，固定） |
| `--max-seconds` | — | 只处理前 N 秒 |
| `--overlap` / `--lookahead` | 按预设 | 覆盖窗口重叠/右侧前瞻（秒；要求 0 ≤ lookahead ≤ overlap < 300；paper 下不可改） |
| `--prompts NAME...` | 全部六项 | 任务提示：`timestamp`（必需）、`downbeat_meter`、`structure`、`key`、`chord_majmin`/`chord_full`、`melody_vocal`/`melody_full`（同组互斥） |
| `--melody-only` | 关 | 保留人声与器乐两条旋律，ABC 与播放中去掉和弦（原始标注仍保留） |
| `--export-logits` | 关 | 保存每步词表 logits（`tensors/window-XXXX/tokens.npz` 的 `logits`） |
| `--export-scores` | 关 | 保存每步语法屏蔽后的分数（`scores`） |
| `--export-embeddings` | 关 | 保存编码器记忆 `encoder_last_hidden_state`、帧掩码、帧时间与输入隐状态（`audio.npz`） |
| `--all-layers` | 关 | 额外保存全部 24 层 MERT 输出（`audio.npz` 的 `backbone_hidden_states.*`） |
| `--quiet` / `-q` | 关 | 不打印进度 |

说明：

- 输出张量以 NumPy `.npz/.npy` 保存（官方用 safetensors）；`--render-audio` / `--render-score`（钢琴音频、
  PDF/SVG 谱面）**未移植**（官方 `render_assets` 未下载）。
- `--dtype`、`--device`、`--revision`、`--local-files-only` 仅为 CLI 兼容保留；权重以 GGUF 内精度运行。
- 单窗（≤300 s）音频与官方 float32 参考逐 token 完全一致（10 s/153 token、30 s/294 token 测试），
  ABC/MIDI/标注与官方输出逐字节一致；>300 s 多窗时 Vulkan 的 fp32 矩阵核精度地板（~1e-3）可能在长序列后
  让某个时间 token 出现 0.08 s 级差异并向后漂移，结果仍语义一致。

---

## 3. PyQt6 图形界面（ACE Music Studio）

**双击打开**：直接双击 `example/python/acemusic_vt/gui.py`，或桌面快捷方式 `ACE Music Studio.lnk`
（用 `pythonw` 无控制台启动同一个文件；启动失败会弹窗并写日志到 `data/acemusic/gui_error.log`）。
命令行启动等价于：

```bat
python -m acemusic_vt.gui
```

四个页签：

- **生成歌曲**：全部生成参数（caption、**Plan Caption 覆盖**（可选，锁定 plan 改写后的描述；旁边「复制主 Caption」
  「清空」+「同步替换后续提示词」）、歌词/文件、duration/自动、max-duration、bpm、指定调性（下拉选择 12 根音 × 大/小调，也可直接输入其它调性）、timesignature、
  language、seed、abc、score 文件/编辑框、`移调`半音与人声八度及预览、sampler、steps、context、分阶段采样 JSON、
  输出 WAV），右侧实时日志与 plan/乐谱预览。生成完成后显示 plan/ABC/元数据，可打开输出文件夹。
  - **鼠标滚轮不改数值**：随机种子、时长、BPM、移调/八度、steps、context 等数字框与所有下拉框、滑条都忽略了鼠标滚轮——光标停在上面滚动时只会滚动页面，不会误改数值；数值仍可用键盘输入、上下箭头或点开下拉框选择。
  - **流式输出（边生成边播放）**：默认开启（需要 QtMultimedia）。LM 写出首窗 768 帧（30.72 s）音乐 token 后
    立即渲染并开始试听，之后每窗回看 256 帧（10.24 s）重叠、新增 512 帧（20.48 s）；
    旁边有试听音量滑条（只影响试听，最终 WAV 仍按官方 -16 LUFS 母带处理）。
    关闭勾选则回到原来的整曲渲染（LM 全部写完后一次 DiT + 解码）。
    流式需要 LM 与 DiT/解码器同时驻留（约 10 GiB 权重 + 小窗图），显存吃紧时请取消勾选。
  - **播放进度条**：生成进度条下方多了一行播放控制 —— `▶ 播放结果 / 暂停 / ▶ 继续`、`■` 停止、
    进度滑条和时间（如 `1:12.4 / 3:28.0`）。流式生成时它实时显示正在试听的音频位置（此时滑条只读，
    总长是目标时长）；生成结束后可点「▶ 播放结果」重播刚保存的 WAV（与试听共用音量滑条），
    播放 WAV 时滑条可拖动跳转。进度按音频设备**实际已播放**时间计算，与生成进度条相互独立。
- **扒谱（SheetSage2）**：音频与输出目录、preset、max-seconds、overlap/lookahead、任务提示组合
  （timestamp/downbeat_meter/structure/key/和弦任务/旋律任务）、melody-only、导出选项；右侧日志与可编辑 ABC，
  支持保存 ABC 与“**发送到生成页作为翻唱乐谱**”。
- **模型管理**：设备与已载入权重状态、逐模型载入/卸载、载入全部音乐权重、卸载全部；两个生命周期开关：
  - **常驻载入权重（常态载入）**：生成/扒谱结束后权重保留在显存，重复生成无需再次加载；可在启动时自动载入。
  - **扒谱前自动卸载音乐模型权重**：开始扒谱时若 LM/DiT/解码器已载入，先自动卸载腾出显存给 SheetSage2；
    下一次生成时按需重新载入（常驻模式下同样生效）。
- **设置**：四个 GGUF 路径、默认采样器/步数/上下文/输出目录、许可与说明（SheetSage2/MERT 权重 CC BY-NC 4.0）。

界面参数与状态通过 QSettings 保存；所有模型推理在单一后台线程（持有一个 vulkantorch Runtime 与
`ModelManager`）串行执行，界面不会阻塞。

---

## 4. 流程（与官方一致）

**生成**：LM 三阶段（plan ≤1024 token → 可选 ABC ≤8192 → 音乐 token 25/s，词表 32 768）→ DiT 条件文本塔
（1024 维）+ 24 层双向主干（奇数 GDN 反向扫描，18–23 层带 refiner）→ 流匹配 ODE（midpoint 16 步=32 次前向，
ab3 15 步=16 次）→ 128 通道 latent → 解码器（bottleneck + 7 级上采样 + 居中 iSTFT，分块 128 帧/重叠 32）。

**流式输出（官方同款）**：首窗 768 帧（30.72 s）；之后每窗从上一窗末尾回看 256 帧（10.24 s），
锁定其中 240 帧、只重去噪 16 帧（`redo=16`），并新增 512 帧（20.48 s）。每窗都用同一 seed 的噪声，
上一窗 latent 作为 reference；解码后的 PCM 只提交稳定前缀（非末窗 `end − 256 帧`），尾部 256 帧
与下一窗开头做线性交叉淡入后再提交，窗口衔接听不到接缝。LM 约 96 token/s，而播放只消耗 25 token/s，
因此 LM 与窗口渲染通常都跑在播放前面。

**扒谱**：mel 前端（2048 FFT / hop 240 / 128 mel，CPU 精确复现 torchaudio）→ ConvNext×3 下采样
（128/512/1024，stride 1/2/2，GRN）→ 24 层 Conformer（1024 维、16 头×64、NEOX RoPE、深度可分离卷积 k31）→
`layer_weight` softmax 加权混合 + 投影（512）→ 滑窗与重叠前缀 → BART 6 层解码器 + 提示词语法约束贪心
（词表 31 678，含时间/节拍/段结构/调性/和弦/音高/时值 token）→ 事件拼接/时间插值 → 调性感知和弦拼写与
ABC/MIDI/LAB 导出。

---

## 5. 已知范围与验证

- **生成**：整曲 + **官方同款流式窗口输出**（GUI 默认开、CLI 用 `--streaming`）；官方未移植：retake（从某帧重写）、
  LoRA、DSpark 草稿、并发队列、官方 HTTP/桌面服务（此处提供 CLI + 本 GUI）。
  采样用 numpy PCG64，分布一致但同 seed 不保证与官方逐 token 相同（LM logits 对官方 float32 参考 rel ~3e-5
  （prefill）/ ~1e-4（单步））；同 seed 也不保证与更早版本（`7a17931` 及以前）逐 token 相同。
- **重复 token 保护**：音乐阶段若连续写出同一个 token（采样有 penalty 时 16 次、无 penalty 时 250 次），
  会自动退回到这段之前、换 seed 续写（官方 `RepeatGuard`，每首歌最多 3 次，日志有一条 warning）。
- **流式显存**：流式期间 LM + DiT + 解码器同时驻留（权重约 10 GiB）。实测 RX 7900 XTX（含桌面等约 3.5 GiB
  基线）整卡独占显存峰值 **~18 GiB**（35 s 长歌词流式测试，LM 上下文 8192）；
  上下文调大会线性增加 KV 缓存（KV 存 F16：16384 比 8192 多约 0.3 GB），24 GB 卡可跑；显存吃紧请关流式或降上下文。
- **流式耗时**：DiT 768 帧窗口约 2.5–2.8 s（短提示）/ 4.4 s（长歌词）、解码约 1.9 s，与 LM 后续 token 重叠。
  LM 前缀 prefill 为批量因果块（128 token/块，余数 32/8 块，<8 token 走单 token）：1000 token 前缀约 0.34 s
  （原逐 token 约 10 s）。35 s 长歌词测试首窗 ~23 s、总计 ~28.5 s；40 s 短提示首声 ~21 s、总计 ~26 s；
  10 s 单窗 ~16 s。
- 生成相对官方 float32 参考的误差：LM logits rel 3e-5（prefill）~1e-4（单步）、DiT 速度 ~1e-3、文本塔 ~7e-4、解码器 PCM ~1e-3
  （官方 BF16 参考自身有 ~1% 量化噪声）。
- **SheetSage2**：mel 1e-8、下采样 4e-4、编码器记忆 6e-3、解码器 logits 3e-4；单窗结果与官方逐字节一致
  （见上）；多窗差异见第 2 节说明。渲染（`render_audio`/`render_score`）未移植。
- 权重以 GGUF 存储：ACE 为 F16+F32 累加；SheetSage2 全 F32。单块 `vt.Memory` 不超过 1.7 GB（Vulkan 2 GiB 单缓冲上限）。
- 显存占用（估算权重）：LM 3.8 GB + DiT 5.5 GB + 解码器 0.7 GB + SheetSage2 2.5 GB；非常驻模式按阶段加载释放。

## 实测量级（RX 7900 XTX）

| 任务 | 耗时 |
|---|---|
| 生成 10 s / 30 s / 156 s | ~18 s / ~32 s / ~88 s（非常驻模式，含各阶段加载） |
| SheetSage2 载入 + 10 s 音频扒谱（CLI） | 1.5–2.3 s + ~1.5 s 推理，总 ~3.7 s（官方 CPU 参考 ~18 s） |
| SheetSage2 312 s 音频（2 窗） | ~11.6 s |
| 生成 10 s（流式，单末窗） | ~16 s（LM 阶段 6 s + 加载 DiT/解码器 4.8 s + 单窗渲染/解码，与 LM 尾部重叠） |
| 生成 40 s（流式 2 窗，短提示） | 首段音频 ~21 s 出现，总 ~26 s（窗 1：768 帧 DiT 2.8 s + 解码 1.9 s） |
| 生成 35 s（流式 2 窗，长歌词） | 首窗 ~23 s（窗 1：DiT 4.4 s + 解码 1.9 s），总 ~28.5 s（LM 阶段 21 s，含窗渲染） |
| GUI 常驻模式下的重复生成 | 省去每阶段权重加载（LM 2.9 s、DiT 3.6 s、解码器 0.4 s）；流式还需 DiT/解码器与 LM 同驻 |

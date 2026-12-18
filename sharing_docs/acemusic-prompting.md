# ACE Music V1 Flash 提示词写法（Caption / Lyrics / 参数）

**🌏 Language / 语言:** **中文** · [English](acemusic-prompting.en.md)

本文整理官方 `PROMPTING.md` 与移植代码（`acemusic_vt/contract.py`、`cli.py`）的提示词要求：
模型实际读到什么、caption 和 lyrics 怎么写、哪些东西应该直接用参数指定。
200 条官方提示词示例在 `ACE-Music-V1-Flash/acemusic/data/examples.json`。

## 模型实际读到的内容

语言模型收到的 user prompt 是固定格式：

```text
# Caption
{你的描述}

# Lyric
{你的歌词，每行去掉首尾空格}
```

外层再套 `<|im_start|>system ... <|im_start|>user ... <|im_start|>assistant` 的对话模板。
模型先写 **plan**（`bpm / caption / duration / keyscale / language / timesignature`），
可选再写 ABC 乐谱，最后写音乐 token；plan 之后的一切都跟着 plan 走。
CLI/GUI 里显式给出的 `bpm / keyscale / timesignature / language / duration` 会作为"给定值"
直接写进 plan（模型若写偏了会被纠正重采样），所以这些值重要时请用参数指定，不要只写在描述里。

**硬性规则**

- Caption **必填**；caption 与歌词合计 **≤ 4096 字符**（GUI 文本区下方有实时计数）。
- 歌词为空，或只有 `[Intro]` / `[Guitar Solo]` 这类方括号标签（没有唱词）→ 视为
  `[Instrumental]`：纯音乐，无人声。
- 歌词按行处理：每行去掉首尾空格，统一换行符。
- `keyscale` / `timesignature` 等参数是单行纯文本，不要包含换行、`<think>`、`<|...|>` 等模型标记。
- `language` 用小写 2–3 字母代码（如 `en`、`zh`、`ko`）；不指定时由模型从歌词判断。
- `bpm` 范围 0.08–300；`duration` / `max_duration` 最大 600 秒；不指定 `duration` 时模型自动选时长，
  **最短 30 秒**。
- **Context 与时长**：音乐 token 速率 25 token/s，context 里还要放提示词、plan（约 400–1000 token），
  翻唱还要放 ABC 乐谱（约 1000–2500 token）。上限 **16384**（界面/`--context` 都允许到这个值）：
  4096 ≈ 2.5 分钟；8192 ≈ 5 分钟（带转录谱约 3 分钟）；16384 ≈ 10 分钟（时长上限 600 s）。
  非档位的值会向上取到 4096/8192/16384（比如 12288 实际按 16384 跑）。
  想生成 4–5 分钟的歌（尤其带转录谱/长歌词），把 `LM 上下文 Context` 设成 **16384**。
  注意改 context 后 LM 会在下次生成时重新载入；context 越大 KV 缓存越大（KV 存 F16：16384 比 8192 多约 0.3 GB 显存）。

## Caption（描述）怎么写

写**听众能听到的东西**，训练数据的描述就是这样写的。两种写法都可以：

**一段话**：

```text
Classic barroom country: bright lead, shuffling drums and upright-style bass walking on the 2 and 4.
Fiddle answers the vocal lines, steel guitar swells in the turnarounds. Male vocals, tight stacked
harmonies on the hook. Energy builds from toe-tap to full line-dance by the final chorus.
```

**一串标签**：

```text
Retrowave, punch drums, crunch guitars, female expressive vocal, background voices,
brass orchestra, saxophone solo, electric guitar solo, staccato strings
```

按影响从大到小写这些内容：

1. **曲风和风格**：越具体越好（`90s R&B slow jam`、`new jack swing`、`honky tonk`、`synthwave`；
   混合风格也可以）。参考歌手/乐队名可以当风格修饰（官方示例也有 `Toto-style`、`Steve Perry–style`），
   但**一定要同时写具体的声音特征**，模型训练时跟随的是这些描述声音的词。
2. **人声**：性别、音域、唱法、和声（`tender male tenor with smooth falsetto lifts`、
   `lush four-part male vocal harmonies`、`breathy whispered female vocal`、`gospel choir backing`）。
   纯音乐写 `instrumental` 并把歌词留空。
3. **乐器**：撑起歌曲的乐器（`warm Rhodes electric piano, finger snaps, fretless bass, saxophone fills`）。
4. **情绪与能量变化**：`bittersweet, romantic, nostalgic`；怎么推进（`intimate intro, soft verse,
   pre-chorus build, big harmony-filled chorus, stripped-back bridge, soaring final chorus`）。
5. **制作**：`silky early-90s analog production`、`wide polished mix`、`lo-fi`、`vinyl crackle`。
6. **速度**：`slow 76 BPM groove` 可以写，但要固定速度请直接用 `bpm` 参数。

建议：

- 描述长度示例约 30–600 字符，中位数约 350；一两句具体的细节通常就够了。
- 不要自相矛盾（如 `slow, high-energy dance track`），模型会只选一边。
- 描述大多用英文、歌词用歌曲本身语言，是最稳妥的组合；描述也可以用任意语言。
- 写的越长，留给歌词的 4096 字符额度越少。

## Lyrics（歌词）怎么写

按行写、分段落，每段以方括号标签开头；**破折号后加简短编曲说明**（训练歌词就是这样标注的，
也是控制每一段最直接的方式）：

```text
[Intro - Rhodes Piano, Soft Finger Snaps]

[Verse 1 - Tender Male Lead, Warm Rhodes, Sparse Finger Snaps]
Seventeen on the gravel road beneath the county lights
You wore your hair pulled back, a denim jacket, hand in mine

[Pre-Chorus - Soft Bass Enters, Gentle Strings]
And I walked you to the station on that gray October day

[Chorus - Full Band, Lush Four-Part Male Harmonies]
Small town girl, don't let those city lights change you
```

常用段落标签：`[Intro]`、`[Verse 1]`、`[Verse 2]`、`[Pre-Chorus]`、`[Chorus]`、`[Post-Chorus]`、
`[Bridge]`、`[Breakdown]`、`[Instrumental Break]`、`[Guitar Solo]`、`[Sax Solo]`、`[Interlude]`、
`[Final Chorus]`、`[Outro]`。要点：

- **没有唱词的段落就是器乐段**：单独一行标签即可，如 `[Guitar Break - Mellow Clean Electric Guitar, Saxophone Fills]`。
- **主歌编号**（`[Verse 1]`、`[Verse 2]`）；**每次出现的副歌都要把歌词完整写出来**——
  模型只唱写下来的词，不会自己重复只写了一遍的副歌。
- **和声与即兴唱放在括号里**：`(Ooh...)`、`(I'll be waiting here for you)`。
- **拟声写出来**：`Ooh`、`Mm-hmm`、`Whoa-oh`、`Na na na`。
- **好唱**：同一段内各行长度相近，别写特别长的行（会唱得很赶）。
- **不要写**：不属于标签的舞台说明、行首编号、表情符号、不该唱出来的字符。
- **长度匹配时长**：3 分钟流行/R&B 歌通常是 2 段主歌、1 段预副歌、2–3 次副歌、1 段桥段（加 Intro/Outro）；
  歌词太多会赶或唱不完，太少会留下很长的器乐段。不指定时长时，歌词与段落数量决定歌的时长（最短 30 s）。

## 用参数固定（CLI / GUI 对应项）

文字描述只是给 plan 的建议；下面这些参数会把值直接写进 plan：

| 内容 | 生成页 / CLI | 说明 |
|---|---|---|
| 描述 | `--caption` / Caption | 必填；与歌词合计 ≤ 4096 字符 |
| 歌词 | `--lyrics` / `--lyrics-file` / Lyrics | 可为空（`[Instrumental]`） |
| 时长 | `--duration` / 时长（取消"时长自动"） | 秒，0.08–600；给定后音乐 token 预算 = 25×时长 |
| 时长上限 | `--max-duration` / 最大时长上限 | 写进 plan 截断与预算，默认 600 |
| 速度 | `--bpm` / 指定 BPM | 0.08–300，写进 plan |
| 调性 | `--keyscale` / 指定调性 | 如 `"D major"`、`"Eb major"`、`"F# minor"` |
| 拍号 | `--timesignature` / 指定拍号 | 每小节拍数，如 `4`、`3`、`6` |
| 语言 | `--language` / 演唱语言 | 2–3 字母代码，如 `en`、`zh`、`ko` |
| 种子 | `--seed` / 随机种子 Seed | 同 seed 不同 seed 是不同歌；提示词满意时先换 seed 试 |
| 先写谱 | `--abc` / 让模型先写乐谱 | LM 先写整份 ABC 再生成音乐（耗时更长，某些提示会写很长） |
| 按谱生成 | `--score FILE` / 乐谱框 | 翻唱/改写：用给定 ABC 代替模型写谱；谱里的 K/M/Q 成为给定调性/拍号/速度 |
| 移调 | `--score-semitones` / `--score-octaves` / 移调控件 | 整谱 ±12 半音、人声 ±2 八度；先整谱后移人声 |
| 求解器 | `--sampler` / `--steps` / DiT 求解器 | 默认 `midpoint` 16 区间（32 次前向）；`ab3` 15 区间（16 次） |
| LM 采样 | `--sampling JSON` / 分阶段采样 JSON | `plan`/`abc`/`music` 三阶段覆盖：temperature 0.05–2，top_k 1–1000，top_p 0.01–1，penalty 1–2，window 0–100 |
| 上下文 | `--context` / LM 上下文 Context | 默认 4096（≈2.5 min）；4–5 分钟（带谱）设 16384；上限 16384（≈10 min） |

补充：

- `bpm / keyscale / timesignature / language` 的重要值直接指定，不要只写在描述里。
- 模型可能比要求的时长稍早结束；结果里看到的是实际长度。
- `--abc` 先让 LM 写整份乐谱，某些提示/时长下会写 2000+ token（1–2 分钟），只需要快速出歌时别勾。
- 采样默认值是评测设置，通常不用改；music 阶段 temperature 调低更稳更重复，调高变化多也更容易出错。
- 翻唱流程：先用 SheetSage2 扒谱得到 ABC → 在 GUI 里「发送到生成页作为翻唱乐谱」→ 描述只写新风格/人声/乐器；
  不要和弦就勾 `melody-only`。

## 检查清单

- [ ] Caption 写了曲风、人声、主要乐器、情绪（以及可选的制作/速度），没有自相矛盾。
- [ ] 歌词分了段、带方括号标签，主要段落有简短编曲说明。
- [ ] 每次出现的副歌都完整写出来了。
- [ ] 歌词量够得上想要的时长，或者设置了 `duration`（并相应调大 context）。
- [ ] 必须准确的速度、调性、拍号、语言用参数指定，而不是靠描述。
- [ ] Caption + 歌词合计 ≤ 4096 字符。
- [ ] 提示词差不多对时，先多换几个 seed，再改写。

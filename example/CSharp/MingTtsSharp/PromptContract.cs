using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace MingTts;

public sealed record TaskSpec(
    string Name,
    string Conditioning,
    bool IncludeTargetLanguage,
    string InstructionKind,
    string ReferenceCount,
    string PromptTextMode);

public sealed record ResolvedRequest(
    string Task,
    string Text,
    string? Instruction,
    string[]? PromptWavs,
    string? PromptText,
    string? TargetLanguage,
    bool IncludeTargetLanguage,
    string Conditioning);

/// <summary>User-facing synthesis request parameters across all 10 Ming-3.0-tts tasks.</summary>
public sealed class MingRequest
{
    public string Task { get; set; } = "seed";
    public string Text { get; set; } = "";
    public string[]? PromptWavs { get; set; }
    public string[]? PromptTexts { get; set; }
    public string? PromptWav
    {
        get => PromptWavs is { Length: > 0 } ? PromptWavs[0] : null;
        set => PromptWavs = string.IsNullOrWhiteSpace(value) ? null : new[] { value };
    }
    public string? PromptText
    {
        get => PromptTexts is { Length: > 0 } ? PromptTexts[0] : null;
        set => PromptTexts = value is null ? null : new[] { value };
    }
    public string? TargetLanguage { get; set; }
    public string? Instruction { get; set; }
    public string? Dialect { get; set; }
    public string? Emotion { get; set; }
    public string? Style { get; set; }
    public string? Speed { get; set; }
    public string? Pitch { get; set; }
    public string? Volume { get; set; }
    public string? Ip { get; set; }
}

/// <summary>
/// Prompt contract and task resolver matching <c>ming_tiny/prompt_contract.py</c>
/// and <c>ming_tiny/task_protocol.py</c> token-for-token across all 10 tasks.
/// </summary>
public sealed class MingPromptBuilder
{
    private const string BaseDescriptionPrefix =
        "<role>HUMAN</role>Please generate speech based on the following description.\n";
    private const string BaseTextPrefix = "\n Text input:\n";
    private const string BaseAssistantPrefix = "<role>ASSISTANT</role>";

    private static readonly Regex ChineseRe = new(@"[\u3400-\u4dbf\u4e00-\u9fff]", RegexOptions.Compiled);
    private static readonly Regex InlineCtrlRe = new(@"\[[^\]\n]{1,128}\]|\([A-Za-z][A-Za-z _-]{0,127}\)", RegexOptions.Compiled);
    private static readonly Regex SpkLabelRe = new(@"^\s*speaker[_ ]?\d+\s*[:\uff1a]\s*", RegexOptions.Compiled | RegexOptions.IgnoreCase | RegexOptions.Multiline);
    private static readonly Regex PodcastLineRe = new(@"^\s*speaker_(\d+)\s*:", RegexOptions.Compiled);

    private static readonly Dictionary<string, string> TargetLanguageNames = new(StringComparer.OrdinalIgnoreCase)
    {
        ["arabic"] = "Arabic", ["ar"] = "Arabic",
        ["canton"] = "Canton", ["cantonese"] = "Canton", ["zh-hk"] = "Canton",
        ["chinese"] = "Chinese", ["zh"] = "Chinese", ["zh-cn"] = "Chinese",
        ["czech"] = "Czech", ["cs"] = "Czech",
        ["dutch"] = "Dutch", ["nl"] = "Dutch",
        ["english"] = "English", ["en"] = "English",
        ["finnish"] = "Finnish", ["fi"] = "Finnish",
        ["french"] = "French", ["fr"] = "French",
        ["german"] = "German", ["de"] = "German",
        ["greek"] = "Greek", ["el"] = "Greek",
        ["hindi"] = "Hindi", ["hi"] = "Hindi",
        ["indonesian"] = "Indonesian", ["id"] = "Indonesian",
        ["italian"] = "Italian", ["it"] = "Italian",
        ["japanese"] = "Japanese", ["ja"] = "Japanese",
        ["korean"] = "Korean", ["ko"] = "Korean",
        ["polish"] = "Polish", ["pl"] = "Polish",
        ["portuguese"] = "Portuguese", ["pt"] = "Portuguese",
        ["romanian"] = "Romanian", ["ro"] = "Romanian",
        ["russian"] = "Russian", ["ru"] = "Russian",
        ["spanish"] = "Spanish", ["es"] = "Spanish",
        ["thai"] = "Thai", ["th"] = "Thai",
        ["turkish"] = "Turkish", ["tr"] = "Turkish",
        ["ukrainian"] = "Ukrainian", ["uk"] = "Ukrainian",
        ["vietnamese"] = "Vietnamese", ["vi"] = "Vietnamese",
    };

    private static readonly Dictionary<string, string> DialectAliases = new(StringComparer.OrdinalIgnoreCase)
    {
        ["cantonese"] = "广粤话", ["canton"] = "广粤话", ["粤语"] = "广粤话", ["广州话"] = "广粤话",
        ["sichuan"] = "川渝话", ["sichuanese"] = "川渝话", ["chuanyu"] = "川渝话", ["四川话"] = "川渝话", ["重庆话"] = "川渝话",
    };

    private static readonly Dictionary<string, string> EmotionAliases = new(StringComparer.OrdinalIgnoreCase)
    {
        ["happy"] = "高兴", ["sad"] = "悲伤", ["angry"] = "愤怒", ["neutral"] = "中性",
        ["surprised"] = "惊讶", ["surprise"] = "惊讶", ["fearful"] = "恐惧", ["fear"] = "恐惧",
        ["disgusted"] = "厌恶", ["disgust"] = "厌恶",
    };

    private static readonly Dictionary<string, string> TaskAliases = new(StringComparer.OrdinalIgnoreCase)
    {
        ["tts"] = "seed", ["clone"] = "seed", ["zero_shot"] = "seed",
        ["basic_attributes"] = "basic", ["basic_attribute"] = "basic",
        ["emotion_cv3"] = "emotion", ["emotion_cv3n"] = "emotion",
        ["style"] = "voice_design", ["voice"] = "voice_design",
        ["voice_actor"] = "ip", ["nvbench"] = "paralinguistic",
    };

    private static readonly Dictionary<string, TaskSpec> TaskSpecs = new(StringComparer.OrdinalIgnoreCase)
    {
        ["seed"] = new("seed", "prompt_latent", true, "none", "one", "one"),
        ["multilingual"] = new("multilingual", "prompt_latent", true, "none", "one", "one"),
        ["paralinguistic"] = new("paralinguistic", "prompt_latent", true, "none", "one", "one"),
        ["podcast"] = new("podcast", "multi_speaker", true, "none", "many", "many"),
        ["basic"] = new("basic", "speaker_only", false, "basic", "one", "none"),
        ["emotion"] = new("emotion", "speaker_only", false, "emotion", "one", "none"),
        ["dialect"] = new("dialect", "speaker_only", false, "dialect", "one", "none"),
        ["voice_design"] = new("voice_design", "masked_speaker", false, "style", "none", "none"),
        ["ip"] = new("ip", "masked_speaker", false, "ip", "none", "none"),
        ["freeform"] = new("freeform", "masked_speaker", false, "freeform", "optional_one", "none"),
    };

    private readonly MingTokenizer _tok;
    private readonly TtsConfig _cfg;

    public MingPromptBuilder(MingTokenizer tok, TtsConfig cfg)
    {
        _tok = tok;
        _cfg = cfg;
    }

    public int[] Encode(string text) => _tok.Encode(text);

    /// <summary>Matches Python <c>json.dumps(..., ensure_ascii=False)</c> spacing (": " and ", ").</summary>
    public static string BuildControlJson(
        string? dialect = null,
        string? emotion = null,
        string? style = null,
        string? speed = null,
        string? pitch = null,
        string? volume = null,
        string? ip = null,
        bool emotionOrder = false)
    {
        if (dialect != null)
        {
            string k = dialect.Trim();
            dialect = DialectAliases.TryGetValue(k, out var d) ? d : k;
        }
        if (emotion != null)
        {
            string k = emotion.Trim();
            emotion = EmotionAliases.TryGetValue(k, out var em) ? em : k;
        }
        style = string.IsNullOrWhiteSpace(style) ? null : style.Trim();
        ip = string.IsNullOrWhiteSpace(ip) ? null : ip.Trim();

        static string JStr(string? s)
            => s is null ? "null" : JsonSerializer.Serialize(s, JsonOpts);

        const string bgm = "{\"Genre\": null, \"Mood\": null, \"Instrument\": null, \"Theme\": null, \"ENV\": null, \"SNR\": null}";
        string item = emotionOrder
            ? $"{{\"序号\": 1, \"说话人\": \"speaker_1\", \"方言\": {JStr(dialect)}, \"风格\": {JStr(style)}, \"语速\": {JStr(speed)}, \"基频\": {JStr(pitch)}, \"音量\": {JStr(volume)}, \"情感\": {JStr(emotion)}, \"BGM\": {bgm}, \"IP\": {JStr(ip)}}}"
            : $"{{\"序号\": 1, \"说话人\": \"speaker_1\", \"方言\": {JStr(dialect)}, \"情感\": {JStr(emotion)}, \"风格\": {JStr(style)}, \"语速\": {JStr(speed)}, \"基频\": {JStr(pitch)}, \"音量\": {JStr(volume)}, \"BGM\": {bgm}, \"IP\": {JStr(ip)}}}";
        return $"{{\"audio_sequence\": [{item}]}}";
    }

    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    public static ResolvedRequest ResolveTask(MingRequest req)
    {
        string rawTask = (req.Task ?? "seed").Trim().ToLowerInvariant().Replace('-', '_');
        string tname = TaskAliases.TryGetValue(rawTask, out var mapped) ? mapped : rawTask;
        if (!TaskSpecs.TryGetValue(tname, out var spec))
            throw new ArgumentException($"Unsupported task '{req.Task}'; expected one of: {string.Join(", ", TaskSpecs.Keys.OrderBy(x => x))}");

        string? resolvedInst = null;
        switch (spec.InstructionKind)
        {
            case "freeform":
            {
                string inst = (req.Instruction ?? "").Trim();
                if (inst.Length == 0) throw new ArgumentException("freeform requires non-empty Instruction");
                resolvedInst = inst.StartsWith("Speaking instruction:", StringComparison.Ordinal)
                    ? inst
                    : $"Speaking instruction: Speak in this style: {inst}";
                break;
            }
            case "basic":
                if (string.IsNullOrWhiteSpace(req.Speed) || string.IsNullOrWhiteSpace(req.Pitch) || string.IsNullOrWhiteSpace(req.Volume))
                    throw new ArgumentException("basic requires Speed, Pitch, and Volume");
                resolvedInst = BuildControlJson(speed: req.Speed, pitch: req.Pitch, volume: req.Volume);
                break;
            case "emotion":
                if (string.IsNullOrWhiteSpace(req.Emotion)) throw new ArgumentException("emotion requires Emotion");
                resolvedInst = BuildControlJson(emotion: req.Emotion, emotionOrder: true);
                break;
            case "dialect":
                if (string.IsNullOrWhiteSpace(req.Dialect)) throw new ArgumentException("dialect requires Dialect");
                resolvedInst = BuildControlJson(dialect: req.Dialect);
                break;
            case "style":
            {
                string? s = !string.IsNullOrWhiteSpace(req.Style) ? req.Style : req.Instruction;
                if (string.IsNullOrWhiteSpace(s)) throw new ArgumentException("voice_design requires Style (or Instruction)");
                resolvedInst = BuildControlJson(style: s);
                break;
            }
            case "ip":
                if (string.IsNullOrWhiteSpace(req.Ip)) throw new ArgumentException("ip requires Ip");
                resolvedInst = BuildControlJson(ip: req.Ip);
                break;
        }

        string cond = spec.Conditioning;
        string[]? resolvedWavs = null;
        string? resolvedPtxt = null;
        string targetText = req.Text ?? "";

        switch (spec.ReferenceCount)
        {
            case "optional_one":
                if (req.PromptWavs is { Length: > 0 } && !string.IsNullOrWhiteSpace(req.PromptWavs[0]))
                {
                    resolvedWavs = new[] { req.PromptWavs[0] };
                    cond = "speaker_only";
                }
                break;
            case "one":
                if (req.PromptWavs is null || req.PromptWavs.Length == 0 || string.IsNullOrWhiteSpace(req.PromptWavs[0]))
                    throw new ArgumentException($"task '{tname}' requires PromptWav");
                resolvedWavs = new[] { req.PromptWavs[0] };
                if (spec.PromptTextMode == "one")
                {
                    if (req.PromptTexts is null || req.PromptTexts.Length == 0 || string.IsNullOrWhiteSpace(req.PromptTexts[0]))
                        throw new ArgumentException($"task '{tname}' requires PromptText");
                    resolvedPtxt = req.PromptTexts[0].Trim();
                }
                break;
            case "many":
            {
                if (req.PromptWavs is null || req.PromptWavs.Length == 0)
                    throw new ArgumentException("podcast requires PromptWavs");
                if (req.PromptTexts is null || req.PromptTexts.Length != req.PromptWavs.Length)
                    throw new ArgumentException("podcast requires one PromptText per PromptWav");
                resolvedWavs = req.PromptWavs.ToArray();
                resolvedPtxt = string.Concat(req.PromptTexts.Select((t, i) => $" speaker_{i + 1}:{t.Trim()}\n"));
                var turns = new List<string>();
                foreach (var line in targetText.Trim().Split('\n'))
                {
                    if (string.IsNullOrWhiteSpace(line)) continue;
                    var m = PodcastLineRe.Match(line);
                    if (!m.Success) throw new ArgumentException("Every podcast line must start with speaker_N:");
                    int spkIdx = int.Parse(m.Groups[1].Value);
                    turns.Add($" speaker_{spkIdx}:{line[m.Length..].Trim()}\n");
                }
                targetText = string.Concat(turns);
                break;
            }
        }

        string? lang = null;
        if (!string.IsNullOrWhiteSpace(req.TargetLanguage))
        {
            string key = req.TargetLanguage.Trim().ToLowerInvariant().Replace('_', '-');
            if (!TargetLanguageNames.TryGetValue(key, out lang))
                throw new ArgumentException($"Unsupported TargetLanguage '{req.TargetLanguage}'");
        }

        return new ResolvedRequest(
            Task: tname,
            Text: targetText,
            Instruction: resolvedInst,
            PromptWavs: resolvedWavs,
            PromptText: resolvedPtxt,
            TargetLanguage: lang,
            IncludeTargetLanguage: spec.IncludeTargetLanguage,
            Conditioning: cond);
    }

    private string TargetLanguageLine(string targetText, string? targetLanguage, bool includeTargetLanguage)
    {
        if (!includeTargetLanguage || !_cfg.EnableTtsTargetLanguage) return "";
        if (targetLanguage != null) return $"Target language: {targetLanguage}.\n";
        string lexical = InlineCtrlRe.Replace(SpkLabelRe.Replace(targetText, ""), "");
        string lang = ChineseRe.IsMatch(lexical) ? "Chinese" : "English";
        return $"Target language: {lang}.\n";
    }

    public (int[] TokenIds, int[] SpeakerPositions) Build(
        ResolvedRequest req,
        int promptLatentTokens = 0,
        bool assistantInstruction = true)
    {
        string langLine = TargetLanguageLine(req.Text, req.TargetLanguage, req.IncludeTargetLanguage);
        string descPrefix = BaseDescriptionPrefix + langLine;

        var ids = new List<int>(256);
        var spkPositions = new List<int>(4);

        if (req.Conditioning == "multi_speaker")
        {
            int nSpk = req.PromptWavs!.Length;
            ids.AddRange(Encode(descPrefix));
            for (int idx = 1; idx <= nSpk; idx++)
            {
                string prefix = (idx == 1 ? "" : "\n") + $"  speaker_{idx}:";
                ids.AddRange(Encode(prefix));
                ids.Add(_cfg.SpeakerStartTokenId);
                spkPositions.Add(ids.Count);
                ids.Add(_cfg.AudioPatchTokenId);
                ids.Add(_cfg.SpeakerEndTokenId);
            }
            ids.AddRange(Encode(BaseTextPrefix));
            if (!string.IsNullOrEmpty(req.PromptText)) ids.AddRange(Encode(req.PromptText));
            ids.AddRange(Encode(req.Text));
            ids.AddRange(Encode(BaseAssistantPrefix));
            ids.Add(_cfg.AudioStartTokenId);
            for (int i = 0; i < promptLatentTokens; i++) ids.Add(_cfg.AudioPatchTokenId);
            return (ids.ToArray(), spkPositions.ToArray());
        }

        string userPrefix = (req.Instruction != null && !assistantInstruction)
            ? descPrefix + req.Instruction + "\n  speaker_1:"
            : descPrefix + "  speaker_1:";

        ids.AddRange(Encode(userPrefix));
        ids.Add(_cfg.SpeakerStartTokenId);
        spkPositions.Add(ids.Count);
        ids.Add(_cfg.AudioPatchTokenId);
        ids.Add(_cfg.SpeakerEndTokenId);
        ids.AddRange(Encode(BaseTextPrefix));
        if (!string.IsNullOrEmpty(req.PromptText)) ids.AddRange(Encode(req.PromptText));
        ids.AddRange(Encode(req.Text));
        ids.AddRange(Encode(BaseAssistantPrefix));
        if (req.Instruction != null && assistantInstruction)
        {
            ids.AddRange(Encode(req.Instruction));
            ids.Add(_cfg.PromptEosTokenId);
        }
        ids.Add(_cfg.AudioStartTokenId);
        for (int i = 0; i < promptLatentTokens; i++) ids.Add(_cfg.AudioPatchTokenId);
        return (ids.ToArray(), spkPositions.ToArray());
    }
}

using System;
using System.IO;
using System.Text.Json;

namespace MingTts;

/// <summary>
/// Parsed <c>config.json</c> for Ming-3.0-tts-tiny (<c>LingV3TTSForConditionalGeneration</c>).
/// </summary>
public sealed class MingConfig
{
    public LlmConfig Llm { get; init; } = new();
    public FlowConfig Flow { get; init; } = new();
    public AggregatorConfig Aggregator { get; init; } = new();
    public AudioConfig Audio { get; init; } = new();
    public TtsConfig Tts { get; init; } = new();

    public static MingConfig Load(string configJsonPath)
        => LoadFromJson(File.ReadAllText(configJsonPath));

    public static MingConfig LoadFromJson(string jsonText)
    {
        using var doc = JsonDocument.Parse(jsonText);
        var root = doc.RootElement;
        return new MingConfig
        {
            Llm = ParseLlm(root.GetProperty("llm_config")),
            Flow = ParseFlow(root.GetProperty("flow_config")),
            Aggregator = ParseAggregator(root.GetProperty("aggregator_config")),
            Audio = ParseAudio(root.GetProperty("audio_config")),
            Tts = ParseTts(root.GetProperty("tts_config")),
        };
    }

    public static MingConfig? TryFromGguf(string ggufPath)
    {
        var meta = VulkanTorch.GgufMetadata.Read(ggufPath, "ming3_tts.config_json");
        return meta.TryGetValue("ming3_tts.config_json", out var v) && v is string s && s.Length > 0
            ? LoadFromJson(s)
            : null;
    }

    private static int Int(JsonElement e, string key, int def)
        => e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : def;

    private static float Flt(JsonElement e, string key, float def)
        => e.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? (float)v.GetDouble() : def;

    private static bool Bool(JsonElement e, string key, bool def)
        => e.TryGetProperty(key, out var v) && (v.ValueKind == JsonValueKind.True || v.ValueKind == JsonValueKind.False)
            ? v.GetBoolean() : def;

    private static LlmConfig ParseLlm(JsonElement e) => new()
    {
        VocabSize = Int(e, "vocab_size", 157184),
        HiddenSize = Int(e, "hidden_size", 1536),
        IntermediateSize = Int(e, "intermediate_size", 4608),
        NumHiddenLayers = Int(e, "num_hidden_layers", 24),
        LayerGroupSize = Int(e, "layer_group_size", 4),
        NumAttentionHeads = Int(e, "num_attention_heads", 16),
        HeadDim = Int(e, "head_dim", 128),
        QLoraRank = Int(e, "q_lora_rank", 256),
        KvLoraRank = Int(e, "kv_lora_rank", 512),
        QkNopeHeadDim = Int(e, "qk_nope_head_dim", 128),
        QkRopeHeadDim = Int(e, "qk_rope_head_dim", 64),
        VHeadDim = Int(e, "v_head_dim", 128),
        RopeTheta = Flt(e, "rope_theta", 10000f),
        RmsNormEps = Flt(e, "rms_norm_eps", 1e-6f),
        KdaLowerBound = Flt(e, "kda_lower_bound", -5.0f),
        ShortConvKernelSize = Int(e, "short_conv_kernel_size", 4),
        FirstKDenseReplace = Int(e, "first_k_dense_replace", 1),
        NumExperts = Int(e, "num_experts", 128),
        NumExpertsPerTok = Int(e, "num_experts_per_tok", 8),
        NGroup = Int(e, "n_group", 8),
        TopkGroup = Int(e, "topk_group", 4),
        RoutedScalingFactor = Flt(e, "routed_scaling_factor", 2.5f),
    };

    private static FlowConfig ParseFlow(JsonElement e) => new()
    {
        ZChannels = Int(e, "z_channels", 64),
        HiddenSize = Int(e, "hidden_size", 1024),
        Depth = Int(e, "depth", 16),
        NumHeads = Int(e, "num_heads", 16),
    };

    private static AggregatorConfig ParseAggregator(JsonElement e) => new()
    {
        InChannels = Int(e, "in_channels", 64),
        HiddenSize = Int(e, "hidden_size", 1024),
        Depth = Int(e, "depth", 8),
        NumHeads = Int(e, "num_heads", 16),
    };

    private static Qwen2BackboneConfig ParseQwen2(JsonElement e) => new()
    {
        HiddenSize = Int(e, "hidden_size", 896),
        NumHiddenLayers = Int(e, "num_hidden_layers", 24),
        NumAttentionHeads = Int(e, "num_attention_heads", 14),
        NumKeyValueHeads = Int(e, "num_key_value_heads", 2),
        RopeTheta = Flt(e, "rope_theta", 1_000_000f),
        SlidingWindow = Int(e, "sliding_window", 64),
        RmsNormEps = Flt(e, "rms_norm_eps", 1e-6f),
    };

    private static AudioConfig ParseAudio(JsonElement e)
    {
        var enc = e.GetProperty("enc_kwargs");
        var dec = e.GetProperty("dec_kwargs");
        return new AudioConfig
        {
            SampleRate = Int(e, "sample_rate", 44100),
            PatchSize = Int(e, "patch_size", 4),
            EncInputDim = Int(enc, "input_dim", 882),
            EncHopSize = Int(enc, "hop_size", 882),
            EncLatentDim = Int(enc, "latent_dim", 64),
            EncBackbone = ParseQwen2(enc.GetProperty("backbone")),
            DecLatentDim = Int(dec, "latent_dim", 64),
            DecOutputDim = Int(dec, "output_dim", 882),
            DecBackbone = ParseQwen2(dec.GetProperty("backbone")),
        };
    }

    private static TtsConfig ParseTts(JsonElement e) => new()
    {
        SampleRate = Int(e, "sample_rate", 44100),
        SpeakerEmbeddingDim = Int(e, "speaker_embedding_dim", 192),
        LatentDim = Int(e, "latent_dim", 64),
        EnableTtsTargetLanguage = Bool(e, "enable_tts_target_language", true),
        PromptEosTokenId = Int(e, "prompt_eos_token_id", 156895),
        AudioPatchTokenId = Int(e, "audio_patch_token_id", 157164),
        AudioStartTokenId = Int(e, "audio_start_token_id", 157165),
        AudioEndTokenId = Int(e, "audio_end_token_id", 157166),
        SpeakerStartTokenId = Int(e, "speaker_start_token_id", 157175),
        SpeakerEndTokenId = Int(e, "speaker_end_token_id", 157176),
        StopThreshold = Flt(e, "stop_threshold", 0.5f),
        MinimumDecodeSteps = Int(e, "minimum_decode_steps", 13),
        MaximumDecodeSteps = Int(e, "maximum_decode_steps", 250),
    };
}

public sealed class LlmConfig
{
    public int VocabSize { get; init; } = 157184;
    public int HiddenSize { get; init; } = 1536;
    public int IntermediateSize { get; init; } = 4608;
    public int NumHiddenLayers { get; init; } = 24;
    public int LayerGroupSize { get; init; } = 4;
    public int NumAttentionHeads { get; init; } = 16;
    public int HeadDim { get; init; } = 128;
    public int QLoraRank { get; init; } = 256;
    public int KvLoraRank { get; init; } = 512;
    public int QkNopeHeadDim { get; init; } = 128;
    public int QkRopeHeadDim { get; init; } = 64;
    public int VHeadDim { get; init; } = 128;
    public float RopeTheta { get; init; } = 10000f;
    public float RmsNormEps { get; init; } = 1e-6f;
    public float KdaLowerBound { get; init; } = -5.0f;
    public int ShortConvKernelSize { get; init; } = 4;
    public int FirstKDenseReplace { get; init; } = 1;
    public int NumExperts { get; init; } = 128;
    public int NumExpertsPerTok { get; init; } = 8;
    public int NGroup { get; init; } = 8;
    public int TopkGroup { get; init; } = 4;
    public float RoutedScalingFactor { get; init; } = 2.5f;

    public int QkHeadDim => QkNopeHeadDim + QkRopeHeadDim;
    public int ProjDim => NumAttentionHeads * HeadDim;
}

public sealed class FlowConfig
{
    public int ZChannels { get; init; } = 64;
    public int HiddenSize { get; init; } = 1024;
    public int Depth { get; init; } = 16;
    public int NumHeads { get; init; } = 16;
    public int HeadDim => HiddenSize / NumHeads;
}

public sealed class AggregatorConfig
{
    public int InChannels { get; init; } = 64;
    public int HiddenSize { get; init; } = 1024;
    public int Depth { get; init; } = 8;
    public int NumHeads { get; init; } = 16;
    public int HeadDim => HiddenSize / NumHeads;
}

public sealed class Qwen2BackboneConfig
{
    public int HiddenSize { get; init; } = 896;
    public int NumHiddenLayers { get; init; } = 24;
    public int NumAttentionHeads { get; init; } = 14;
    public int NumKeyValueHeads { get; init; } = 2;
    public float RopeTheta { get; init; } = 1_000_000f;
    public int SlidingWindow { get; init; } = 64;
    public float RmsNormEps { get; init; } = 1e-6f;
    public int HeadDim => HiddenSize / NumAttentionHeads;
}

public sealed class AudioConfig
{
    public int SampleRate { get; init; } = 44100;
    public int PatchSize { get; init; } = 4;
    public int EncInputDim { get; init; } = 882;
    public int EncHopSize { get; init; } = 882;
    public int EncLatentDim { get; init; } = 64;
    public Qwen2BackboneConfig EncBackbone { get; init; } = new();
    public int DecLatentDim { get; init; } = 64;
    public int DecOutputDim { get; init; } = 882;
    public Qwen2BackboneConfig DecBackbone { get; init; } = new();
    public int PadAlignSamples => EncHopSize * (PatchSize > 0 ? PatchSize : 1);
}

public sealed class TtsConfig
{
    public int SampleRate { get; init; } = 44100;
    public int SpeakerEmbeddingDim { get; init; } = 192;
    public int LatentDim { get; init; } = 64;
    public bool EnableTtsTargetLanguage { get; init; } = true;
    public int PromptEosTokenId { get; init; } = 156895;
    public int AudioPatchTokenId { get; init; } = 157164;
    public int AudioStartTokenId { get; init; } = 157165;
    public int AudioEndTokenId { get; init; } = 157166;
    public int SpeakerStartTokenId { get; init; } = 157175;
    public int SpeakerEndTokenId { get; init; } = 157176;
    public float StopThreshold { get; init; } = 0.5f;
    public int MinimumDecodeSteps { get; init; } = 13;
    public int MaximumDecodeSteps { get; init; } = 250;
}

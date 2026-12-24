using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using Microsoft.ML.Tokenizers;

namespace MingTts;

/// <summary>
/// Byte-level BPE tokenizer for Ming-3.0-tts-tiny loaded directly from HF <c>tokenizer.json</c>.
/// Matches Python <c>tokenizers.Tokenizer.from_file(path).encode(text, add_special_tokens=False)</c>.
/// </summary>
public sealed class MingTokenizer
{
    private readonly BpeTokenizer _tok;
    public IReadOnlyDictionary<string, int> SpecialTokens { get; }

    public MingTokenizer(string tokenizerJsonPath)
        : this(File.ReadAllText(tokenizerJsonPath, Encoding.UTF8), isRawJson: true) { }

    public static MingTokenizer FromJson(string jsonText) => new(jsonText, isRawJson: true);

    public static MingTokenizer? TryFromGguf(string ggufPath)
    {
        var meta = VulkanTorch.GgufMetadata.Read(ggufPath, "ming3_tts.tokenizer_json");
        return meta.TryGetValue("ming3_tts.tokenizer_json", out var v) && v is string s && s.Length > 0
            ? FromJson(s)
            : null;
    }

    private MingTokenizer(string jsonText, bool isRawJson)
    {
        _ = isRawJson;
        using var doc = JsonDocument.Parse(jsonText);
        var root = doc.RootElement;

        var model = root.GetProperty("model");
        var vocab = new Dictionary<string, int>(160_000, StringComparer.Ordinal);
        foreach (var kv in model.GetProperty("vocab").EnumerateObject())
            vocab[kv.Name] = kv.Value.GetInt32();

        var merges = new List<string>(160_000);
        foreach (var m in model.GetProperty("merges").EnumerateArray())
        {
            if (m.ValueKind == JsonValueKind.Array)
                merges.Add(m[0].GetString() + " " + m[1].GetString());
            else
                merges.Add(m.GetString()!);
        }

        var special = new Dictionary<string, int>(512, StringComparer.Ordinal);
        if (root.TryGetProperty("added_tokens", out var added))
        {
            foreach (var at in added.EnumerateArray())
                special[at.GetProperty("content").GetString()!] = at.GetProperty("id").GetInt32();
        }

        string? pattern = null;
        if (root.TryGetProperty("pre_tokenizer", out var ptRoot) &&
            ptRoot.TryGetProperty("pretokenizers", out var pts))
        {
            foreach (var pt in pts.EnumerateArray())
            {
                if (pt.TryGetProperty("pattern", out var p) && p.TryGetProperty("Regex", out var rx))
                {
                    pattern = rx.GetString();
                    break;
                }
            }
        }
        if (string.IsNullOrEmpty(pattern))
            throw new InvalidDataException("Could not find Regex pre_tokenizer in tokenizer.json");

        // Convert Rust-style possessive quantifiers (?+ / ++) to standard .NET atomic groups if needed.
        string dotnetPattern = TranslatePossessiveQuantifiers(pattern);
        var regex = new Regex(dotnetPattern, RegexOptions.Compiled);

        _tok = BpeTokenizer.Create(new BpeOptions(vocab)
        {
            Merges = merges,
            ByteLevel = true,
            SpecialTokens = special,
            PreTokenizer = new RegexPreTokenizer(regex, special),
        });
        SpecialTokens = special;
    }

    /// <summary>
    /// .NET Regex does not accept PCRE/Rust <c>?+</c> or <c>++</c> syntax directly;
    /// rewrite <c>X?+</c> to <c>(?&gt;X?)</c> and <c>X++</c> to <c>(?&gt;X+)</c> for character classes.
    /// </summary>
    private static string TranslatePossessiveQuantifiers(string pattern)
    {
        var sb = new StringBuilder(pattern.Length + 16);
        int i = 0;
        while (i < pattern.Length)
        {
            if (pattern[i] == '[')
            {
                int start = i;
                i++;
                if (i < pattern.Length && pattern[i] == '^') i++;
                if (i < pattern.Length && pattern[i] == ']') i++;
                while (i < pattern.Length && pattern[i] != ']')
                {
                    if (pattern[i] == '\\' && i + 1 < pattern.Length) i += 2;
                    else i++;
                }
                if (i < pattern.Length) i++; // include ']'
                string cls = pattern.Substring(start, i - start);
                if (i + 1 < pattern.Length && (pattern[i] == '?' || pattern[i] == '+' || pattern[i] == '*') && pattern[i + 1] == '+')
                {
                    sb.Append("(?>").Append(cls).Append(pattern[i]).Append(')');
                    i += 2;
                }
                else
                {
                    sb.Append(cls);
                }
            }
            else
            {
                sb.Append(pattern[i]);
                i++;
            }
        }
        return sb.ToString();
    }

    /// <summary>Encode text with NFC normalization (matching tokenizer.json normalizer: NFC).</summary>
    public int[] Encode(string text)
        => _tok.EncodeToIds(text.Normalize(NormalizationForm.FormC)).ToArray();
}

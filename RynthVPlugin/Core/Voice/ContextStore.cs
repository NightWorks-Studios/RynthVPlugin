using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace RynthVPlugin.Core.Voice;

/// <summary>
/// Manages optional SV2 model context (`context.json`) compatible with upstream `cubeww/rynthv`.
/// Supports importing RynthV's `context.json` or manual entry, and defaults to identity = 0 when not configured.
/// </summary>
public sealed class VoiceContextEntry
{
    [JsonPropertyName("voiceName")]
    public string VoiceName { get; set; } = string.Empty;

    [JsonPropertyName("modelVersion")]
    public byte ModelVersion { get; set; } = 2;

    [JsonPropertyName("identity")]
    public ulong Identity { get; set; }

    [JsonPropertyName("machineFingerprint")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? MachineFingerprint { get; set; }
}

public sealed class VoiceContextFile
{
    [JsonPropertyName("voices")]
    public List<VoiceContextEntry> Voices { get; set; } = new();
}

public static class ContextStore
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true
    };

    public static string GetContextPath(string pluginDataDir) => Path.Combine(pluginDataDir, "context.json");

    public static VoiceContextFile Load(string pluginDataDir)
    {
        string path = GetContextPath(pluginDataDir);
        if (!File.Exists(path)) return new VoiceContextFile();
        try
        {
            string json = File.ReadAllText(path, Encoding.UTF8);
            var parsed = JsonSerializer.Deserialize<VoiceContextFile>(json, JsonOpts);
            return parsed ?? new VoiceContextFile();
        }
        catch
        {
            return new VoiceContextFile();
        }
    }

    public static void Save(string pluginDataDir, VoiceContextFile file)
    {
        Directory.CreateDirectory(pluginDataDir);
        string path = GetContextPath(pluginDataDir);
        string json = JsonSerializer.Serialize(file, JsonOpts);
        File.WriteAllText(path, json, new UTF8Encoding(false));
    }

    /// <summary>
    /// Resolves the 64-bit model identity for a voice; returns 0 when not explicitly configured.
    /// </summary>
    public static ulong GetIdentityOrDefault(string pluginDataDir, string voiceName, byte modelVersion)
    {
        var file = Load(pluginDataDir);
        var match = file.Voices.FirstOrDefault(v =>
            string.Equals(v.VoiceName, voiceName, StringComparison.Ordinal) &&
            v.ModelVersion == modelVersion);
        return match?.Identity ?? 0UL;
    }

    public static int ImportJsonFile(string pluginDataDir, string sourceJsonPath)
    {
        string json = File.ReadAllText(sourceJsonPath, Encoding.UTF8);
        return ImportJsonText(pluginDataDir, json);
    }

    public static int ImportJsonText(string pluginDataDir, string json)
    {
        var incoming = JsonSerializer.Deserialize<VoiceContextFile>(json, JsonOpts)
            ?? throw new VoiceException("context.json 格式无效，缺少 voices 数组。");
        var current = Load(pluginDataDir);
        int imported = 0;

        foreach (var entry in incoming.Voices)
        {
            if (string.IsNullOrWhiteSpace(entry.VoiceName) || (entry.ModelVersion != 1 && entry.ModelVersion != 2))
                continue;

            current.Voices.RemoveAll(v =>
                string.Equals(v.VoiceName, entry.VoiceName, StringComparison.Ordinal) &&
                v.ModelVersion == entry.ModelVersion);

            // Portable on mobile: strip source Windows machineFingerprint so it works across devices
            current.Voices.Add(new VoiceContextEntry
            {
                VoiceName = entry.VoiceName.Trim(),
                ModelVersion = entry.ModelVersion,
                Identity = entry.Identity,
                MachineFingerprint = null
            });
            imported++;
        }

        Save(pluginDataDir, current);
        return imported;
    }

    public static void UpsertManual(string pluginDataDir, string voiceName, byte modelVersion, string identityText)
    {
        if (string.IsNullOrWhiteSpace(voiceName))
            throw new VoiceException("声库名称不能为空。");
        if (modelVersion != 1 && modelVersion != 2)
            throw new VoiceException("模型版本仅支持 1 或 2。");

        ulong identity = ParseIdentity(identityText);
        var current = Load(pluginDataDir);
        current.Voices.RemoveAll(v =>
            string.Equals(v.VoiceName, voiceName.Trim(), StringComparison.Ordinal) &&
            v.ModelVersion == modelVersion);
        current.Voices.Add(new VoiceContextEntry
        {
            VoiceName = voiceName.Trim(),
            ModelVersion = modelVersion,
            Identity = identity,
            MachineFingerprint = null
        });
        Save(pluginDataDir, current);
    }

    public static bool Remove(string pluginDataDir, string voiceName, byte modelVersion)
    {
        var current = Load(pluginDataDir);
        int removed = current.Voices.RemoveAll(v =>
            string.Equals(v.VoiceName, voiceName, StringComparison.Ordinal) &&
            v.ModelVersion == modelVersion);
        if (removed > 0) Save(pluginDataDir, current);
        return removed > 0;
    }

    public static ulong ParseIdentity(string text)
    {
        string s = (text ?? string.Empty).Trim();
        if (s.Length == 0) return 0UL;
        if (s.StartsWith("0x", StringComparison.OrdinalIgnoreCase))
        {
            if (ulong.TryParse(s[2..], NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out ulong hexVal))
                return hexVal;
            throw new VoiceException("无效的十六进制 identity（需为 64 位无符号整数）。");
        }
        if (ulong.TryParse(s, NumberStyles.None, CultureInfo.InvariantCulture, out ulong decVal))
            return decVal;
        throw new VoiceException("无效的十进制 identity（需为 64 位无符号整数）。");
    }
}

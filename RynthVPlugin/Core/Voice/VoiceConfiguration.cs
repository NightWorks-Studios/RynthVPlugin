using System.Globalization;
using System.Text;

namespace RynthVPlugin.Core.Voice;

/// <summary>
/// Parsed voice metadata configuration (exact port of voice/config.rs + r3_config.rs).
/// </summary>
public sealed class VoiceConfiguration
{
    public required VoiceFamily Family { get; init; }
    public required byte ModelVersion { get; init; }
    public float? F0Enhancement { get; init; }
    public Sv1F0ModelConfig Sv1F0Config { get; init; } = new();
    public R3Settings R3 { get; init; } = new();
    public required string Name { get; init; }
    public required string Version { get; init; }
    public required string Vendor { get; init; }
    public required string DefaultLanguage { get; init; }
    public required IReadOnlyList<string> SupportedLanguages { get; init; }
    public required IReadOnlyList<string> Styles { get; init; }
    public int AdditionalFields { get; init; }

    public static VoiceConfiguration ParseDnni(ReadOnlySpan<byte> bytes)
    {
        string text;
        try
        {
            text = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false, throwOnInvalidBytes: true).GetString(bytes);
        }
        catch (DecoderFallbackException)
        {
            throw new VoiceException("Voice configuration is not valid UTF-8.");
        }

        var fields = new Dictionary<string, string>(StringComparer.Ordinal);
        using var reader = new StringReader(text);
        string? line;
        while ((line = reader.ReadLine()) is not null)
        {
            int space = line.IndexOf(' ');
            if (space <= 0)
                throw new VoiceException("Unsupported voice configuration line grammar.");
            string key = line[..space];
            string value = space + 1 < line.Length ? line[(space + 1)..] : string.Empty;
            if (string.IsNullOrEmpty(key) || (string.IsNullOrEmpty(value) && key != "style_config"))
                throw new VoiceException("Unsupported voice configuration line grammar.");
            if (!fields.TryAdd(key, value))
                throw new VoiceException($"Duplicate voice configuration field '{key}' is unsupported.");
        }

        byte modelVersion;
        if (!fields.Remove("model-version", out var mv) || mv == "1")
            modelVersion = 1;
        else if (mv == "2")
            modelVersion = 2;
        else
            throw new VoiceException($"Unsupported voice model-version '{mv}'.");

        string Take(string key)
        {
            if (!fields.Remove(key, out var val))
                throw new VoiceException($"Missing voice configuration field: {key}");
            return val;
        }

        string name = Take("name");
        string version = Take("version");
        string vendor = Take("vendor");
        string defaultLang = Take("default_language");
        var supportedLangs = Take("supported_languages")
            .Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)
            .ToList();

        List<string> styles;
        if (fields.Remove("style_config", out var styleRaw) && !string.IsNullOrWhiteSpace(styleRaw))
        {
            styles = styleRaw.Split(',').Select(s => s.Trim()).ToList();
        }
        else
        {
            styles = [];
        }

        if (!supportedLangs.Contains(defaultLang, StringComparer.Ordinal) || styles.Any(string.IsNullOrEmpty))
            throw new VoiceException("Invalid voice language or style metadata.");

        // Parse SV2 2.3.1 / R3 settings and extended vocal-mode overrides
        var r3 = R3Settings.Parse(fields);
        if (styles.Count > 0)
        {
            r3.ParseModes(styles);
        }

        return new VoiceConfiguration
        {
            Family = modelVersion == 1 ? VoiceFamily.Sv2Compatible : VoiceFamily.Sv2,
            ModelVersion = modelVersion,
            F0Enhancement = null,
            R3 = r3,
            Name = name,
            Version = version,
            Vendor = vendor,
            DefaultLanguage = defaultLang,
            SupportedLanguages = supportedLangs,
            Styles = styles,
            AdditionalFields = fields.Count
        };
    }

    public static VoiceConfiguration FromNofsMetadata(IReadOnlyDictionary<string, string> metadata)
    {
        var remaining = new Dictionary<string, string>(metadata, StringComparer.Ordinal);

        string RequireNonEmpty(string key)
        {
            if (!remaining.Remove(key, out var val) || string.IsNullOrWhiteSpace(val))
                throw new VoiceException($"Missing required SV1 metadata key '{key}'.");
            return val;
        }

        string type = RequireNonEmpty(".type");
        if (type != "mu")
            throw new VoiceException($"Unsupported SV1 voice .type '{type}' (expected 'mu').");

        remaining.Remove("f0model-configs", out var f0CfgRaw);
        var sv1F0Config = Sv1F0ModelConfig.Parse(f0CfgRaw);

        string name = RequireNonEmpty(".name");
        string version = RequireNonEmpty(".version");
        string vendor = RequireNonEmpty(".vendor");
        string defaultLang = RequireNonEmpty(".language");

        List<string> supportedLangs;
        if (remaining.Remove(".multi", out var multiVal) && !string.IsNullOrWhiteSpace(multiVal))
        {
            supportedLangs = multiVal.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).ToList();
        }
        else
        {
            supportedLangs = [defaultLang];
        }

        if (!supportedLangs.Contains(defaultLang, StringComparer.Ordinal))
            supportedLangs.Add(defaultLang);

        List<string> styles = [];
        if (remaining.Remove(".timbre_styles", out var stylesVal) && !string.IsNullOrWhiteSpace(stylesVal))
        {
            styles = stylesVal.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).ToList();
        }

        float? f0Enhancement = null;
        if (remaining.Remove(".feature_f0_enhancement", out var f0Val))
        {
            if (string.IsNullOrEmpty(f0Val))
            {
                f0Enhancement = 1.0f;
            }
            else if (float.TryParse(f0Val, NumberStyles.Float, CultureInfo.InvariantCulture, out float parsed)
                     && float.IsFinite(parsed) && parsed >= 0.0f)
            {
                f0Enhancement = parsed;
            }
            else
            {
                throw new VoiceException($"Invalid .feature_f0_enhancement '{f0Val}'.");
            }
        }

        return new VoiceConfiguration
        {
            Family = VoiceFamily.Sv1,
            ModelVersion = 1,
            F0Enhancement = f0Enhancement,
            Sv1F0Config = sv1F0Config,
            Name = name,
            Version = version,
            Vendor = vendor,
            DefaultLanguage = defaultLang,
            SupportedLanguages = supportedLangs,
            Styles = styles,
            AdditionalFields = remaining.Count
        };
    }

    public static VoiceConfiguration FromMaterialized(
        string name,
        string version,
        string vendor,
        string language,
        float f0Enhancement,
        IReadOnlyList<string>? supportedLanguages = null,
        IReadOnlyList<string>? styles = null)
    {
        var langs = supportedLanguages is { Count: > 0 }
            ? supportedLanguages.ToList()
            : [language];
        if (!langs.Contains(language, StringComparer.Ordinal))
            langs.Add(language);

        return new VoiceConfiguration
        {
            Family = VoiceFamily.Sv1,
            ModelVersion = 1,
            F0Enhancement = float.IsFinite(f0Enhancement) && f0Enhancement >= 0f ? f0Enhancement : 1.0f,
            Name = string.IsNullOrWhiteSpace(name) ? "SV Flat Voice" : name,
            Version = string.IsNullOrWhiteSpace(version) ? "0" : version,
            Vendor = string.IsNullOrWhiteSpace(vendor) ? "Flat" : vendor,
            DefaultLanguage = language,
            SupportedLanguages = langs,
            Styles = styles is not null ? styles.ToList() : [],
            AdditionalFields = 0
        };
    }
}

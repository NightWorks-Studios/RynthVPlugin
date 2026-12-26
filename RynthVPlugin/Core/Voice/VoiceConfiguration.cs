using System.Globalization;
using System.Text;

namespace RynthVPlugin.Core.Voice;

/// <summary>
/// Parsed voice metadata configuration (exact port of voice/config.rs).
/// </summary>
public sealed class VoiceConfiguration
{
    public required VoiceFamily Family { get; init; }
    public required byte ModelVersion { get; init; }
    public float? F0Enhancement { get; init; }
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
            if (space <= 0 || space >= line.Length - 1)
                throw new VoiceException("Unsupported voice configuration line grammar.");
            string key = line[..space];
            string value = line[(space + 1)..];
            if (string.IsNullOrEmpty(key) || string.IsNullOrEmpty(value))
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
        var styles = Take("style_config")
            .Split(',')
            .ToList();

        if (!supportedLangs.Contains(defaultLang, StringComparer.Ordinal) || styles.Any(string.IsNullOrEmpty))
            throw new VoiceException("Invalid voice language or style metadata.");
        if (styles.Any(s => s.Contains('=')))
            throw new VoiceException("Extended voice style configuration grammar is not implemented.");

        return new VoiceConfiguration
        {
            Family = modelVersion == 1 ? VoiceFamily.Sv2Compatible : VoiceFamily.Sv2,
            ModelVersion = modelVersion,
            F0Enhancement = null,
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

        string f0Cfg = RequireNonEmpty("f0model-configs");
        if (f0Cfg != "_ _ _ _ _ _ _ _")
            throw new VoiceException($"Unsupported SV1 f0model-configs '{f0Cfg}'.");

        string name = RequireNonEmpty(".name");
        string version = RequireNonEmpty(".version");
        if (!uint.TryParse(version, NumberStyles.None, CultureInfo.InvariantCulture, out _))
            throw new VoiceException($"Invalid SV1 .version '{version}'.");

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
            throw new VoiceException($"Default language '{defaultLang}' is not in supported languages.");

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
            Name = name,
            Version = version,
            Vendor = vendor,
            DefaultLanguage = defaultLang,
            SupportedLanguages = supportedLangs,
            Styles = styles,
            AdditionalFields = remaining.Count
        };
    }
}

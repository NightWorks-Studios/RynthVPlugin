using System.Globalization;

namespace RynthVPlugin.Core.Voice;

/// <summary>
/// SV2 2.3.1 / R3 voice configuration settings and vocal-mode overrides (exact port of voice/r3_config.rs).
/// Supports both published SV2 2.3.1 field IDs and readable option names.
/// </summary>
public sealed class R3Settings
{
    public Dictionary<string, R3VocalMode> Modes { get; } = new(StringComparer.Ordinal);
    public float? DurationTemperature { get; init; }
    public float? F0ControlInputWeight { get; init; }
    public float? F0DiffusionTemperature { get; init; }
    public float? F0Guidance { get; init; }
    public float? F0OrnamentationGuidance { get; init; }
    public int? F0PitchMax { get; init; }
    public int? F0PitchMin { get; init; }
    public float? F0RapTemperatureMultiplier { get; init; }
    public float? F0StyleGuidance { get; init; }
    public float? F0Temperature { get; init; }
    public float? F0VibratoGuidanceMultiplier { get; init; }
    public float? F0VibratoModulationOffset { get; init; }
    public bool? F0EnableSpreadSeed { get; init; }
    public float? TimbreDiffusionTemperaturePpg { get; init; }
    public float? TimbreDiffusionTemperatureTim { get; init; }
    public float? TimbreGuidancePpg { get; init; }
    public float? TimbreGuidanceTim { get; init; }
    public int? TimbrePitchMax { get; init; }
    public int? TimbrePitchMin { get; init; }
    public float? TimbreSourceTemperaturePpg { get; init; }
    public float? TimbreSourceTemperatureTim { get; init; }
    public bool? TimbreEnableSpreadSeed { get; init; }
    public float[]? VocoderEqHarmonic { get; init; }
    public float[]? VocoderEqResidualVoiced { get; init; }
    public float? VocoderFormantScale { get; init; }
    public float? OffsetPredictorDurationTemperature { get; init; }
    public float? OffsetPredictorPitchTemperature { get; init; }

    public static string FieldId(string key) => key switch
    {
        "duration_temperature" => "05ab11cf0277c5ad1f749e211cc8ca5b3",
        "f0_control_input_weight" => "1dcad393ba50bab5b36208b6e1d71b095",
        "f0_diffusion_temperature" => "1948ec3470084220fcdfb2edd5689e27a",
        "f0_guidance" => "1e6c6ea1981a0e22d2f9c0e8190bb7235",
        "f0_ornamentation_guidance" => "1cf9fbd3166281e462158216b6ce949d2",
        "f0_pitch_max" => "1fc524584b4ec74406ae783f0540639ea",
        "f0_pitch_min" => "18a1b630d3e8ea500c7a07ecbf9b6469f",
        "f0_rap_temperature_multiplier" => "1816377ee14def76a905764710644b09f",
        "f0_style_guidance" => "154ff87d38b12c2fd5d3c807cd0fb7c30",
        "f0_temperature" => "14574a466aa32b392571bb33d877f891d",
        "f0_vibrato_guidance_multiplier" => "1e308bb514a452036a8ca5d12c306011d",
        "f0_vibrato_modulation_offset" => "17a100069e86b61f94c0e8d02a8e3dc2f",
        "f0_enable_spread_seed" => "14d8cb6b55965a72866f2f0ed73fb654f",
        "timbre_diffusion_temperature_ppg" => "28cd0c004628699bffe6fac4bf2d6d889",
        "timbre_diffusion_temperature_tim" => "2e5550f1eda3c31c4be892c6d10722b6b",
        "timbre_guidance_ppg" => "2ac4a7ae25770b98f528f746fc51a4230",
        "timbre_guidance_tim" => "26e9701b4bf91cfdde35201df7709bcf9",
        "timbre_pitch_max" => "29674f3b3f566bab1b7f5256d4b192136",
        "timbre_pitch_min" => "24ec84ca48fc94efa89114e09b2d30b0e",
        "timbre_source_temperature_ppg" => "2e921898fb6bf34894341c49e9ddb316d",
        "timbre_source_temperature_tim" => "28d5535aefcb33a4fc49fe864f8b23032",
        "timbre_enable_spread_seed" => "29ddad4598affd23ecee21c28e4a3425c",
        "vocoder_eq_harmonic" => "38f1bc18195766833479e8fbc9bf0d6e0",
        "vocoder_eq_residual_voiced" => "3aecf803c2e42a5a00148b91199754fc3",
        "vocoder_formant_scale" => "398961fb3272ed003baf183a1749da75b",
        "offset_predictor_duration_temperature" => "4c94c55d92462bbd775a3c0c2a7d2b15a",
        "offset_predictor_pitch_temperature" => "4b331f9ea32c91278e83ad29b5ae0ad9f",
        _ => key,
    };

    public static R3Settings Parse(IReadOnlyDictionary<string, string> fields)
    {
        string? Lookup(string key)
        {
            if (fields.TryGetValue(FieldId(key), out var published)) return published;
            if (fields.TryGetValue(key, out var readable)) return readable;
            return null;
        }

        int? ParseInt(string key, int max)
        {
            string? raw = Lookup(key);
            if (raw is null) return null;
            if (!int.TryParse(raw.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int n) || n < 0 || n > max)
                throw new VoiceException($"Invalid R3 setting {key}");
            return n;
        }

        float? ParseFloat(string key, float min, float max)
        {
            string? raw = Lookup(key);
            if (raw is null) return null;
            if (!float.TryParse(raw.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out float n)
                || !float.IsFinite(n) || n < min || n > max)
                throw new VoiceException($"Invalid R3 setting {key}");
            return n;
        }

        float[]? ParseEq(string key)
        {
            string? raw = Lookup(key);
            if (raw is null) return null;
            string[] parts = raw.Split(',');
            var values = new float[parts.Length];
            for (int i = 0; i < parts.Length; i++)
            {
                if (!float.TryParse(parts[i].Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out float n) || !float.IsFinite(n))
                    throw new VoiceException($"Invalid R3 setting {key}");
                values[i] = n;
            }
            if ((values.Length & 1) != 0)
                throw new VoiceException($"Invalid R3 setting {key}");
            for (int i = 0; i < values.Length; i += 2)
            {
                float hz = values[i];
                float db = values[i + 1];
                if (db < -200.0f || db > 60.0f)
                    throw new VoiceException($"Invalid R3 setting {key}");
                if (i >= 2 && hz <= values[i - 2])
                    throw new VoiceException($"Invalid R3 setting {key}");
            }
            return values;
        }

        int? f0Spread = ParseInt("f0_enable_spread_seed", 1);
        int? timSpread = ParseInt("timbre_enable_spread_seed", 1);

        return new R3Settings
        {
            DurationTemperature = ParseFloat("duration_temperature", 0f, 10f),
            F0ControlInputWeight = ParseFloat("f0_control_input_weight", 0f, 10f),
            F0DiffusionTemperature = ParseFloat("f0_diffusion_temperature", 0f, 10f),
            F0Guidance = ParseFloat("f0_guidance", 0f, 10f),
            F0OrnamentationGuidance = ParseFloat("f0_ornamentation_guidance", 0f, 10f),
            F0PitchMax = ParseInt("f0_pitch_max", 100),
            F0PitchMin = ParseInt("f0_pitch_min", 100),
            F0RapTemperatureMultiplier = ParseFloat("f0_rap_temperature_multiplier", 0f, 10f),
            F0StyleGuidance = ParseFloat("f0_style_guidance", 0f, 10f),
            F0Temperature = ParseFloat("f0_temperature", 0f, 10f),
            F0VibratoGuidanceMultiplier = ParseFloat("f0_vibrato_guidance_multiplier", 0f, 10f),
            F0VibratoModulationOffset = ParseFloat("f0_vibrato_modulation_offset", -10f, 10f),
            F0EnableSpreadSeed = f0Spread.HasValue ? f0Spread.Value != 0 : null,
            TimbreDiffusionTemperaturePpg = ParseFloat("timbre_diffusion_temperature_ppg", 0f, 10f),
            TimbreDiffusionTemperatureTim = ParseFloat("timbre_diffusion_temperature_tim", 0f, 10f),
            TimbreGuidancePpg = ParseFloat("timbre_guidance_ppg", 0f, 10f),
            TimbreGuidanceTim = ParseFloat("timbre_guidance_tim", 0f, 10f),
            TimbrePitchMax = ParseInt("timbre_pitch_max", 100),
            TimbrePitchMin = ParseInt("timbre_pitch_min", 100),
            TimbreSourceTemperaturePpg = ParseFloat("timbre_source_temperature_ppg", 0f, 10f),
            TimbreSourceTemperatureTim = ParseFloat("timbre_source_temperature_tim", 0f, 10f),
            TimbreEnableSpreadSeed = timSpread.HasValue ? timSpread.Value != 0 : null,
            VocoderEqHarmonic = ParseEq("vocoder_eq_harmonic"),
            VocoderEqResidualVoiced = ParseEq("vocoder_eq_residual_voiced"),
            VocoderFormantScale = ParseFloat("vocoder_formant_scale", 0.01f, 100f),
            OffsetPredictorDurationTemperature = ParseFloat("offset_predictor_duration_temperature", 0f, 10f),
            OffsetPredictorPitchTemperature = ParseFloat("offset_predictor_pitch_temperature", 0f, 10f),
        };
    }

    public void ParseModes(List<string> styles)
    {
        var originals = new HashSet<string>(StringComparer.Ordinal);
        for (int idx = 0; idx < styles.Count; idx++)
        {
            string[] parts = styles[idx].Split(':');
            string original = parts[0].Trim();
            if (string.IsNullOrEmpty(original) || original.Contains('=') || !originals.Add(original))
                throw new VoiceException("Invalid or duplicate original vocal-mode name");

            string modeName = original;
            float scaleF0 = 1.0f;
            float scalePpg = 1.0f;
            float scaleTim = 1.0f;
            float gain = 0.0f;

            var seen = new HashSet<string>(StringComparer.Ordinal);
            for (int p = 1; p < parts.Length; p++)
            {
                string part = parts[p].Trim();
                int eq = part.IndexOf('=');
                if (eq <= 0)
                    throw new VoiceException("Expected vocal-mode key=value");

                string key = part[..eq].Trim();
                string value = part[(eq + 1)..].Trim();
                if (!seen.Add(key) || string.IsNullOrEmpty(value) || value.Contains('='))
                    throw new VoiceException("Invalid or duplicate vocal-mode override");

                float ParseNumber()
                {
                    if (!float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out float v) || !float.IsFinite(v))
                        throw new VoiceException($"Invalid vocal-mode {key}");
                    return v;
                }

                float ParseScale()
                {
                    float v = ParseNumber();
                    if (v < 0.0f || v >= 5.0f)
                        throw new VoiceException("Invalid vocal-mode scale");
                    return v;
                }

                switch (key)
                {
                    case "name":
                        modeName = value;
                        break;
                    case "scale_f0":
                        scaleF0 = ParseScale();
                        break;
                    case "scale_ppg":
                        scalePpg = ParseScale();
                        break;
                    case "scale_tim":
                        scaleTim = ParseScale();
                        break;
                    case "gain":
                        gain = ParseNumber();
                        if (MathF.Abs(gain) > 60.0f)
                            throw new VoiceException("Invalid vocal-mode gain");
                        break;
                    default:
                        throw new VoiceException($"Unknown vocal-mode override: {key}");
                }
            }

            if (seen.Count > 0)
            {
                Modes[original] = new R3VocalMode(modeName, scaleF0, scalePpg, scaleTim, gain);
            }
            styles[idx] = modeName;
        }
    }
}

public sealed record R3VocalMode(string Name, float ScaleF0, float ScalePpg, float ScaleTim, float Gain);

/// <summary>
/// Flexible SV1 `f0model-configs` parser (exact port of Sv1F0ModelConfig in voice/config.rs).
/// </summary>
public sealed class Sv1F0ModelConfig
{
    public float Temperature { get; set; } = 0.8f;
    public float PositionScale { get; set; } = 1.0f;
    public float FlaggedTemperatureScale { get; set; } = 0.7f;
    public float ExpressivenessOffset { get; set; } = 0.0f;
    public float ExpressivenessScale { get; set; } = 1.0f;
    public int MinMidi { get; set; } = 36;
    public int MaxMidi { get; set; } = 79;
    public float PositionA { get; set; } = 0.995f;
    public float? TemperatureOverride { get; set; }
    public float? PositionScaleOverride { get; set; }
    public float? FlaggedTemperatureScaleOverride { get; set; }

    public static Sv1F0ModelConfig Parse(string? raw)
    {
        var cfg = new Sv1F0ModelConfig();
        if (string.IsNullOrWhiteSpace(raw)) return cfg;

        string[] tokens = raw.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        if (tokens.Length > 8)
            throw new VoiceException("SV1 f0model-configs has too many fields.");

        static float ParseF32(string token, bool nonNeg, string label)
        {
            if (!float.TryParse(token, NumberStyles.Float, CultureInfo.InvariantCulture, out float v)
                || !float.IsFinite(v) || (nonNeg && v < 0.0f))
                throw new VoiceException($"Invalid SV1 {label} config value: {token}");
            return v;
        }

        static int ParseI32(string token, string label)
        {
            if (!int.TryParse(token, NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) || v < 0 || v > 127)
                throw new VoiceException($"Out-of-range SV1 {label} config value: {token}");
            return v;
        }

        for (int i = 0; i < tokens.Length; i++)
        {
            string tok = tokens[i];
            if (tok == "_") continue;
            switch (i)
            {
                case 0:
                    cfg.Temperature = ParseF32(tok, true, "f0model-configs[0]");
                    cfg.TemperatureOverride = cfg.Temperature;
                    break;
                case 1:
                    cfg.PositionScale = ParseF32(tok, true, "f0model-configs[1]");
                    cfg.PositionScaleOverride = cfg.PositionScale;
                    break;
                case 2:
                    cfg.FlaggedTemperatureScale = ParseF32(tok, true, "f0model-configs[2]");
                    cfg.FlaggedTemperatureScaleOverride = cfg.FlaggedTemperatureScale;
                    break;
                case 3:
                    cfg.ExpressivenessOffset = ParseF32(tok, false, "f0model-configs[3]");
                    break;
                case 4:
                    cfg.ExpressivenessScale = ParseF32(tok, true, "f0model-configs[4]");
                    break;
                case 5:
                    cfg.MinMidi = ParseI32(tok, "f0model-configs[5]");
                    break;
                case 6:
                    cfg.MaxMidi = ParseI32(tok, "f0model-configs[6]");
                    break;
                case 7:
                    cfg.PositionA = ParseF32(tok, true, "f0model-configs[7]");
                    break;
            }
        }

        if (cfg.MinMidi > cfg.MaxMidi)
            throw new VoiceException("SV1 f0model-configs min MIDI exceeds max MIDI.");
        return cfg;
    }
}

using System.Collections.Concurrent;
using RynthVPlugin.Core.Score;
using RynthVPlugin.Core.Stages;
using RynthVPlugin.Core.Vocoder;
using RynthVPlugin.Core.Voice;

namespace RynthVPlugin.Core.Engine;

/// <summary>
/// Unified loaded SynthV voice engine supporting:
/// - SV1 (voice.nofs)
/// - SV2-Compatible (.dnni, model-version = 1)
/// - SV2 (.dnni, model-version = 2)
/// Thread-safe cached per voice path/directory.
/// </summary>
public sealed class Sv1VoiceEngine
{
    public VoiceConfiguration Config { get; }
    public VoiceFamily Family => Config.Family;
    public ulong Identity { get; }

    // SV1 / SV2-Compatible stages
    private readonly Sv1DurationStage? _sv1Duration;
    private readonly CompatibleDurationStage? _compatDuration;
    private readonly Sv1F0Stage? _sv1F0;
    private readonly Sv1TimbreStage? _sv1Timbre;

    // SV2 stages
    private readonly Sv2DurationStage? _sv2Duration;
    private readonly Sv2F0Stage? _sv2F0;
    private readonly Sv2TimbreStage? _sv2Timbre;

    // Shared vocoder (supports both SV1 and SV2 PositionalGru)
    public Sv1VocoderStage Vocoder { get; }

    private Sv1VoiceEngine(NofsVoicePackage pkg)
    {
        Config = pkg.Configuration;
        Identity = 0;
        _sv1Duration = new Sv1DurationStage(pkg.DurationModel);
        _sv1F0 = new Sv1F0Stage(pkg.F0Model);
        _sv1Timbre = new Sv1TimbreStage(pkg.TimbreModel);
        Vocoder = new Sv1VocoderStage(pkg.VocoderModel);
    }

    private Sv1VoiceEngine(DnniVoicePackage pkg, ulong identity)
    {
        Config = pkg.Configuration;
        Identity = identity;
        Vocoder = new Sv1VocoderStage(pkg.VocoderTree);

        if (pkg.Configuration.Family == VoiceFamily.Sv2)
        {
            _sv2Duration = new Sv2DurationStage(pkg.DurationTree, identity);
            _sv2F0 = new Sv2F0Stage(pkg.F0Tree);
            _sv2Timbre = new Sv2TimbreStage(pkg.TimbreTree);
        }
        else
        {
            _compatDuration = new CompatibleDurationStage(pkg.DurationTree, identity);
            _sv1F0 = new Sv1F0Stage(pkg.F0Tree);
            _sv1Timbre = new Sv1TimbreStage(pkg.TimbreTree);
        }
    }

    public static Sv1VoiceEngine Load(string voicePathOrDir, string? pluginDataDir = null)
    {
        if (Directory.Exists(voicePathOrDir))
        {
            var pkg = DnniVoicePackage.Load(voicePathOrDir);
            ulong identity = string.IsNullOrEmpty(pluginDataDir)
                ? 0UL
                : ContextStore.GetIdentityOrDefault(pluginDataDir, pkg.Configuration.Name, pkg.Configuration.ModelVersion);
            return new Sv1VoiceEngine(pkg, identity);
        }

        if (voicePathOrDir.EndsWith(".dnni", StringComparison.OrdinalIgnoreCase))
        {
            string dir = Path.GetDirectoryName(Path.GetFullPath(voicePathOrDir))
                ?? throw new VoiceException("Invalid .dnni file path.");
            var pkg = DnniVoicePackage.Load(dir);
            ulong identity = string.IsNullOrEmpty(pluginDataDir)
                ? 0UL
                : ContextStore.GetIdentityOrDefault(pluginDataDir, pkg.Configuration.Name, pkg.Configuration.ModelVersion);
            return new Sv1VoiceEngine(pkg, identity);
        }

        return new Sv1VoiceEngine(NofsVoicePackage.Load(voicePathOrDir));
    }

    /// <summary>
    /// Synthesizes a phrase to 44,100 Hz mono float PCM (resampled from native 48,000 Hz vocoder output).
    /// </summary>
    public float[] RenderPhrase44k(IReadOnlyList<PhraseNoteInput> notes, float[]? pitchOverrideMidi = null)
    {
        if (notes.Count == 0) return [];

        if (Family == VoiceFamily.Sv2)
        {
            var durRes = _sv2Duration!.Predict(notes);
            if (durRes.Duration.TotalFrames < 4) return [];

            var f0 = _sv2F0!.Predict(notes, durRes.Duration, pitchOverrideMidi);
            var phys72 = _sv2Timbre!.Execute(
                notes,
                durRes.Duration.Phones,
                f0,
                durRes.ImpulseValues,
                durRes.ImpulsePositions);
            var pcm48k = Vocoder.RenderMono48k(phys72);
            return Resample48kTo44100(pcm48k);
        }

        // SV1 or SV2-Compatible
        var dur = Family == VoiceFamily.Sv2Compatible
            ? _compatDuration!.Predict(notes)
            : _sv1Duration!.Predict(notes);
        if (dur.TotalFrames < 4) return [];

        var f0Sv1 = _sv1F0!.Predict(notes, dur, Config.F0Enhancement ?? 0.0f);
        if (pitchOverrideMidi is not null)
        {
            int len = Math.Min(f0Sv1.Length, pitchOverrideMidi.Length);
            for (int i = 0; i < len; i++)
            {
                if (float.IsFinite(pitchOverrideMidi[i]) && pitchOverrideMidi[i] > 0.0f)
                    f0Sv1[i] = pitchOverrideMidi[i];
            }
        }

        var phys72Sv1 = _sv1Timbre!.Render(notes, dur, f0Sv1);
        var pcm48kSv1 = Vocoder.RenderMono48k(phys72Sv1);
        return Resample48kTo44100(pcm48kSv1);
    }

    /// <summary>
    /// High-quality Catmull-Rom cubic Hermite resampler from 48,000 Hz to 44,100 Hz.
    /// </summary>
    public static float[] Resample48kTo44100(float[] input48k)
    {
        if (input48k.Length == 0) return [];
        const double ratio = 48000.0 / 44100.0;
        int outLen = (int)Math.Ceiling(input48k.Length / ratio);
        var output = new float[outLen];
        int maxIdx = input48k.Length - 1;

        for (int i = 0; i < outLen; i++)
        {
            double pos = i * ratio;
            int idx = (int)Math.Floor(pos);
            float t = (float)(pos - idx);

            float y0 = input48k[Math.Clamp(idx - 1, 0, maxIdx)];
            float y1 = input48k[Math.Clamp(idx, 0, maxIdx)];
            float y2 = input48k[Math.Clamp(idx + 1, 0, maxIdx)];
            float y3 = input48k[Math.Clamp(idx + 2, 0, maxIdx)];

            float a0 = -0.5f * y0 + 1.5f * y1 - 1.5f * y2 + 0.5f * y3;
            float a1 = y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3;
            float a2 = -0.5f * y0 + 0.5f * y2;
            float a3 = y1;
            output[i] = ((a0 * t + a1) * t + a2) * t + a3;
        }
        return output;
    }
}

public static class Sv1EngineCache
{
    private static readonly ConcurrentDictionary<string, Lazy<Sv1VoiceEngine>> VoiceCache = new(StringComparer.Ordinal);
    private static readonly ConcurrentDictionary<string, Lazy<SvDictionaryFrontend>> DictCache = new(StringComparer.Ordinal);

    public static Sv1VoiceEngine GetOrLoadVoice(string voicePathOrDir, string? pluginDataDir = null)
    {
        string full = Path.GetFullPath(voicePathOrDir);
        string key = string.IsNullOrEmpty(pluginDataDir) ? full : $"{full}|{Path.GetFullPath(pluginDataDir)}";
        return VoiceCache.GetOrAdd(key, _ => new Lazy<Sv1VoiceEngine>(() => Sv1VoiceEngine.Load(full, pluginDataDir))).Value;
    }

    public static SvDictionaryFrontend GetOrLoadDictionary(string pluginDataDir)
    {
        string clfDir = Path.Combine(pluginDataDir, "sv-dicts", "clf-data");
        return DictCache.GetOrAdd(clfDir, d => new Lazy<SvDictionaryFrontend>(() => SvDictionaryFrontend.Load(d))).Value;
    }

    public static void InvalidateDictionaries() => DictCache.Clear();

    public static void InvalidateVoices() => VoiceCache.Clear();
}

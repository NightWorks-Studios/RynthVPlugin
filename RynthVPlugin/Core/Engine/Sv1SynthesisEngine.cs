using System.Collections.Concurrent;
using RynthVPlugin.Core.Score;
using RynthVPlugin.Core.Stages;
using RynthVPlugin.Core.Vocoder;
using RynthVPlugin.Core.Voice;

namespace RynthVPlugin.Core.Engine;

/// <summary>
/// Unified loaded SynthV voice engine supporting:
/// - SV1 (voice.nofs)
/// - R2 AI Flat / SV Flat (.nofs JSON/SVDB + .dnni models, or materialized manifest.json)
/// - SV2-Compatible (.dnni, model-version = 1, with optional shared external duration model)
/// - SV2 / SV2 2.3.1 (.dnni, model-version = 2, compact R3 vocoder, shared external duration model)
/// Thread-safe cached per voice path/directory.
/// </summary>
public sealed class Sv1VoiceEngine
{
    public VoiceConfiguration Config { get; }
    public VoiceFamily Family => Config.Family;
    public ulong Identity { get; }

    // SV1 / SV Flat / SV2-Compatible stages
    private readonly Sv1DurationStage? _sv1Duration;
    private readonly CompatibleDurationStage? _compatDuration;
    private readonly Sv1F0Stage? _sv1F0;
    private readonly Sv1TimbreStage? _sv1Timbre;

    // SV2 stages
    private readonly Sv2DurationStage? _sv2Duration;
    private readonly Sv2F0Stage? _sv2F0;
    private readonly Sv2TimbreStage? _sv2Timbre;

    // Shared vocoder (supports SV1, SV2 PositionalGru, and SV2 2.3.1 Compact R3)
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

    private Sv1VoiceEngine(SvFlatVoicePackage pkg)
    {
        Config = pkg.Configuration;
        Identity = 0;
        _sv1Duration = new Sv1DurationStage(pkg.DurationTree);
        _sv1F0 = new Sv1F0Stage(pkg.F0Tree);
        _sv1Timbre = new Sv1TimbreStage(pkg.TimbreTree);
        Vocoder = new Sv1VocoderStage(pkg.VocoderTree);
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
        // 1. Materialized Flat (manifest.json)
        if (SvFlatVoicePackage.IsMaterializedFlat(voicePathOrDir))
        {
            return new Sv1VoiceEngine(SvFlatVoicePackage.Load(voicePathOrDir, pluginDataDir));
        }

        // 2. R2 AI Flat profile (.nofs with SVDB or JSON header)
        if (SvFlatVoicePackage.IsFlatProfile(voicePathOrDir))
        {
            return new Sv1VoiceEngine(SvFlatVoicePackage.Load(voicePathOrDir, pluginDataDir));
        }

        // 3. Directory: could be Flat profile directory, SV1 directory, or SV2 .dnni directory
        if (Directory.Exists(voicePathOrDir))
        {
            string? flatProfile = SvFlatVoicePackage.ResolveFlatProfileFile(voicePathOrDir);
            if (flatProfile is not null)
                return new Sv1VoiceEngine(SvFlatVoicePackage.Load(flatProfile, pluginDataDir));

            var pkg = DnniVoicePackage.Load(voicePathOrDir, pluginDataDir);
            ulong identity = string.IsNullOrEmpty(pluginDataDir)
                ? 0UL
                : ContextStore.GetIdentityOrDefault(pluginDataDir, pkg.Configuration.Name, pkg.Configuration.ModelVersion);
            return new Sv1VoiceEngine(pkg, identity);
        }

        // 4. Single .dnni file inside an SV2 directory
        if (voicePathOrDir.EndsWith(".dnni", StringComparison.OrdinalIgnoreCase))
        {
            string dir = Path.GetDirectoryName(Path.GetFullPath(voicePathOrDir))
                ?? throw new VoiceException("Invalid .dnni file path.");
            var pkg = DnniVoicePackage.Load(dir, pluginDataDir);
            ulong identity = string.IsNullOrEmpty(pluginDataDir)
                ? 0UL
                : ContextStore.GetIdentityOrDefault(pluginDataDir, pkg.Configuration.Name, pkg.Configuration.ModelVersion);
            return new Sv1VoiceEngine(pkg, identity);
        }

        // 5. Standard SV1 voice.nofs
        return new Sv1VoiceEngine(NofsVoicePackage.Load(voicePathOrDir));
    }

    /// <summary>
    /// Exact port of upstream rynthvx/src/synthesis/score/records.rs::onset_prefix_len.
    /// Computes how many leading onset consonant phonemes before the syllable nucleus (vowel/diphthong)
    /// belong to the tail of the preceding note (SynthV preutterance convention).
    /// </summary>
    public static int ComputeOnsetPrefixLen(
        IReadOnlyList<(string? SourceClass, bool Sv2Break)> classes,
        VoiceFamily family,
        bool sv1F0Vibmod = false)
    {
        bool hasCore = false;
        int? firstStop = null;
        for (int i = 0; i < classes.Count; i++)
        {
            var (cls, sv2Break) = classes[i];
            bool vowel = cls is "vowel" or "diphthong";
            bool core = family == VoiceFamily.Sv1
                ? vowel
                : (vowel || sv2Break);
            bool stop = core
                || (family == VoiceFamily.Sv1
                    && !sv1F0Vibmod
                    && i > 0
                    && cls == "semivowel");
            if (core) hasCore = true;
            if (stop && !firstStop.HasValue) firstStop = i;
        }
        return hasCore ? (firstStop ?? 0) : 0;
    }

    /// <summary>
    /// Exact port of upstream rynthvx/src/synthesis/score/records.rs::redistribute_onsets_with_sv1_vibmod.
    /// Moves each note's leading onset consonants to the end of the preceding note so every note starts
    /// with its sustained nucleus (index 0) and ends with the next note's onset consonant, matching the
    /// exact training layout of both SV1 and SV2 duration/F0/timbre models.
    /// </summary>
    public static List<PhraseNoteInput> RedistributeOnsets(
        IReadOnlyList<PhraseNoteInput> notes,
        IReadOnlyList<PhoneSet> languagePhoneSets,
        PhoneSet unifiedPhoneSet,
        VoiceFamily family,
        bool sv1F0Vibmod = false)
    {
        var working = new List<PhraseNoteInput>(notes.Count);
        var prefixes = new int[notes.Count];

        for (int i = 0; i < notes.Count; i++)
        {
            var note = notes[i];
            working.Add(note);
            if (note.PhoneTokens.Length <= 1)
            {
                prefixes[i] = 0;
                continue;
            }

            var classes = new (string? SourceClass, bool Sv2Break)[note.PhoneTokens.Length];
            for (int p = 0; p < note.PhoneTokens.Length; p++)
            {
                string tok = note.PhoneTokens[p];
                var resolved = PhoneSet.ResolveExplicit(languagePhoneSets, unifiedPhoneSet, note.Language, tok);
                bool sv2Break = tok is "sil" or "pau" || resolved.SourceClass is "silence" or "breath";
                classes[p] = (resolved.SourceClass, sv2Break);
            }
            prefixes[i] = ComputeOnsetPrefixLen(classes, family, sv1F0Vibmod);
        }

        int? previous = null;
        for (int i = 0; i < working.Count; i++)
        {
            if (working[i].Kind == 2 || (working[i].Kind == 0 && working[i].PhoneTokens.Length == 0))
                continue;

            int drain = prefixes[i];
            if (previous.HasValue && drain > 0 && drain < working[i].PhoneTokens.Length)
            {
                int prevIdx = previous.Value;
                var prevTokens = working[prevIdx].PhoneTokens;
                var curTokens = working[i].PhoneTokens;

                var mergedPrev = new string[prevTokens.Length + drain];
                Array.Copy(prevTokens, 0, mergedPrev, 0, prevTokens.Length);
                Array.Copy(curTokens, 0, mergedPrev, prevTokens.Length, drain);

                var remainCur = new string[curTokens.Length - drain];
                Array.Copy(curTokens, drain, remainCur, 0, remainCur.Length);

                working[prevIdx] = working[prevIdx] with { PhoneTokens = mergedPrev };
                working[i] = working[i] with { PhoneTokens = remainCur };
            }
            previous = i;
        }

        return working;
    }

    /// <summary>
    /// Synthesizes a phrase to 44,100 Hz mono float PCM (resampled from native 48,000 Hz vocoder output).
    /// </summary>
    public float[] RenderPhrase44k(IReadOnlyList<PhraseNoteInput> notes, float[]? pitchOverrideMidi = null)
    {
        if (notes.Count == 0) return [];

        if (Family == VoiceFamily.Sv2)
        {
            var alignedNotes = RedistributeOnsets(
                notes, _sv2Duration!.LanguagePhoneSets, _sv2Duration.UnifiedPhoneSet, Family);
            var durRes = _sv2Duration.Predict(alignedNotes);
            if (durRes.Duration.TotalFrames < 4) return [];

            var f0 = _sv2F0!.Predict(alignedNotes, durRes.Duration, pitchOverrideMidi);
            var phys72 = _sv2Timbre!.Execute(
                alignedNotes,
                durRes.Duration.Phones,
                f0,
                durRes.ImpulseValues,
                durRes.ImpulsePositions);
            var pcm48k = Vocoder.RenderMono48k(phys72);
            return Resample48kTo44100(pcm48k);
        }

        // SV1, SV Flat, or SV2-Compatible
        var langSets = Family == VoiceFamily.Sv2Compatible
            ? _compatDuration!.LanguagePhoneSets
            : _sv1Duration!.LanguagePhoneSets;
        var unifiedSet = Family == VoiceFamily.Sv2Compatible
            ? _compatDuration!.UnifiedPhoneSet
            : _sv1Duration!.UnifiedPhoneSet;
        var alignedSv1 = RedistributeOnsets(notes, langSets, unifiedSet, Family);

        var dur = Family == VoiceFamily.Sv2Compatible
            ? _compatDuration!.Predict(alignedSv1)
            : _sv1Duration!.Predict(alignedSv1);
        if (dur.TotalFrames < 4) return [];

        var f0Sv1 = _sv1F0!.Predict(alignedSv1, dur, Config.F0Enhancement ?? 0.0f);
        if (pitchOverrideMidi is not null)
        {
            int len = Math.Min(f0Sv1.Length, pitchOverrideMidi.Length);
            for (int i = 0; i < len; i++)
            {
                if (float.IsFinite(pitchOverrideMidi[i]) && pitchOverrideMidi[i] > 0.0f)
                    f0Sv1[i] = pitchOverrideMidi[i];
            }
        }

        var phys72Sv1 = _sv1Timbre!.Render(alignedSv1, dur, f0Sv1);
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

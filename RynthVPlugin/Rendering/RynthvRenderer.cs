using OpenUtau.Core.Render;
using OpenUtau.Core.Ustx;
using RynthVPlugin.Core.Engine;
using RynthVPlugin.Core.Stages;
using RynthVPlugin.Provider;

namespace RynthVPlugin.Rendering;

/// <summary>
/// 100% pure-C# in-process SV1 &amp; SV2 synthesis IRenderer (port of cubeww/rynthv / ItsPoofy/rynthvx)
/// registered via [Renderer] for OpenUtau Mobile V2 (Contract v7). No external server or native .so required.
/// </summary>
[Renderer(PluginIds.RendererId, PluginIds.BridgeType)]
public sealed class RynthvRenderer : IRenderer
{
    // Upstream rynthvx/score/context.rs wraps every SV1/SV2 phrase with 0.5s leading & trailing `sil`.
    // Because SynthV onset redistribution moves the first note's leading consonant into the end of the
    // leading `sil` pad (preutterance), we keep 0.25s of lead-in via `Layout.leadingMs` so the first
    // consonant plays naturally before `phrase.positionMs` and the vowel lands right on the beat.
    private const double ContextPadSeconds = 0.5;
    private const double LeadKeepSeconds = 0.25;
    private const double TailKeepSeconds = 0.15;
    private const int OutputSampleRate = 44_100;

    public USingerType SingerType => PluginIds.BridgeType;
    public bool SupportsRenderPitch => false;
    public bool SupportsExpression(UExpressionDescriptor descriptor) => false;

    public RenderResult Layout(RenderPhrase phrase) => new()
    {
        leadingMs = phrase.leadingMs + LeadKeepSeconds * 1000.0,
        positionMs = phrase.positionMs,
        estimatedLengthMs = phrase.durationMs + phrase.leadingMs + (LeadKeepSeconds + TailKeepSeconds) * 1000.0,
    };

    public Task<RenderResult> Render(
        RenderPhrase phrase,
        Progress progress,
        int trackNo,
        CancellationTokenSource cancellation,
        bool isPreRender = false,
        RenderPhraseEvents? events = null)
    {
        return Task.Run(() =>
        {
            cancellation.Token.ThrowIfCancellationRequested();

            if (phrase.singer is not SvSinger svSinger)
            {
                throw new InvalidOperationException("RynthvRenderer 仅支持 SynthV (RynthV) 歌手。");
            }

            if (!File.Exists(svSinger.VoiceFilePath) && !Directory.Exists(svSinger.VoiceFilePath))
            {
                throw new FileNotFoundException($"找不到声库模型路径：{svSinger.VoiceFilePath}", svSinger.VoiceFilePath);
            }

            var engine = Sv1EngineCache.GetOrLoadVoice(svSinger.VoiceFilePath, svSinger.PluginDataDirectory);
            var dict = Sv1EngineCache.GetOrLoadDictionary(svSinger.PluginDataDirectory);

            var notes = new List<PhraseNoteInput>(phrase.phones.Length + 4);
            float firstTone = phrase.phones.Length > 0 ? phrase.phones[0].tone : 60f;
            float lastTone = phrase.phones.Length > 0 ? phrase.phones[^1].tone : firstTone;

            // Always prepend 0.5s + phrase.leadingMs silence context (outer 0.25s trimmed after synthesis)
            double leadingSilSec = ContextPadSeconds + Math.Max(0.0, phrase.leadingMs / 1000.0);
            notes.Add(new PhraseNoteInput(
                DurationSeconds: leadingSilSec,
                PitchMidi: firstTone,
                PitchOffset: 0f,
                Kind: 1,
                Language: svSinger.Language,
                PhoneTokens: ["sil"]));

            double cursorMs = phrase.positionMs;
            foreach (var phone in phrase.phones)
            {
                cancellation.Token.ThrowIfCancellationRequested();

                // Preserve any inter-note silence gap inside the phrase
                double gapMs = phone.positionMs - cursorMs;
                if (gapMs >= 10.0)
                {
                    notes.Add(new PhraseNoteInput(
                        DurationSeconds: gapMs / 1000.0,
                        PitchMidi: phone.tone,
                        PitchOffset: 0f,
                        Kind: 1,
                        Language: svSinger.Language,
                        PhoneTokens: ["sil"]));
                }

                string raw = (phone.phoneme ?? "").Trim();
                string[] tokens = dict.ResolveLyricToPhones(raw, svSinger.Language);
                bool isSil = tokens.Length == 1 && (tokens[0] == "sil" || tokens[0] == "br");

                double durMs = Math.Max(phone.durationMs, 20.0);
                notes.Add(new PhraseNoteInput(
                    DurationSeconds: durMs / 1000.0,
                    PitchMidi: phone.tone,
                    PitchOffset: 0f,
                    Kind: isSil ? 1 : 0,
                    Language: svSinger.Language,
                    PhoneTokens: tokens));

                cursorMs = Math.Max(cursorMs, phone.endMs);
            }

            // Always append 0.5s trailing silence context for smooth release
            notes.Add(new PhraseNoteInput(
                DurationSeconds: ContextPadSeconds,
                PitchMidi: lastTone,
                PitchOffset: 0f,
                Kind: 1,
                Language: svSinger.Language,
                PhoneTokens: ["sil"]));

            float[] rawSamples44k = engine.RenderPhrase44k(notes);

            // Trim only the outer 0.25s of the 0.5s leading pad (keeping 0.25s + phrase.leadingMs
            // for preutterance onset consonants) and trim excess trailing pad (keeping 0.15s tail).
            int trimLead = (int)Math.Round(Math.Max(0.0, ContextPadSeconds - LeadKeepSeconds) * OutputSampleRate);
            int trimTail = (int)Math.Round(Math.Max(0.0, ContextPadSeconds - TailKeepSeconds) * OutputSampleRate);
            float[] samples44k;
            if (rawSamples44k.Length > trimLead)
            {
                int remaining = rawSamples44k.Length - trimLead;
                int keep = Math.Max(0, remaining - trimTail);
                if (keep == 0) keep = remaining;
                samples44k = new float[keep];
                Array.Copy(rawSamples44k, trimLead, samples44k, 0, keep);
            }
            else
            {
                samples44k = rawSamples44k;
            }

            var result = Layout(phrase);
            result.samples = samples44k;
            return result;
        }, cancellation.Token);
    }

    public RenderPitchResult LoadRenderedPitch(RenderPhrase phrase) => null!;

    public UExpressionDescriptor[] GetSuggestedExpressions(USinger singer, URenderSettings renderSettings) => [];
}

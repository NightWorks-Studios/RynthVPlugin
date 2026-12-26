using OpenUtau.Core.Render;
using OpenUtau.Core.Ustx;
using RynthVPlugin.Core.Engine;
using RynthVPlugin.Core.Stages;
using RynthVPlugin.Provider;

namespace RynthVPlugin.Rendering;

/// <summary>
/// 100% pure-C# in-process SV1 &amp; SV2 synthesis IRenderer (port of cubeww/rynthv) registered via [Renderer]
/// for OpenUtau Mobile V2 (Contract v7). No external server or native .so required.
/// </summary>
[Renderer(PluginIds.RendererId, PluginIds.BridgeType)]
public sealed class RynthvRenderer : IRenderer
{
    public USingerType SingerType => PluginIds.BridgeType;
    public bool SupportsRenderPitch => false;
    public bool SupportsExpression(UExpressionDescriptor descriptor) => false;

    public RenderResult Layout(RenderPhrase phrase) => new()
    {
        leadingMs = phrase.leadingMs,
        positionMs = phrase.positionMs,
        estimatedLengthMs = phrase.durationMs + phrase.leadingMs,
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

            var notes = new List<PhraseNoteInput>(phrase.phones.Length + 2);
            // Leading silence pad for stable acoustic/vocoder context
            if (phrase.leadingMs > 5.0)
            {
                notes.Add(new PhraseNoteInput(
                    DurationSeconds: phrase.leadingMs / 1000.0,
                    PitchMidi: phrase.phones.Length > 0 ? phrase.phones[0].tone : 60f,
                    PitchOffset: 0f,
                    Kind: 1,
                    Language: svSinger.Language,
                    PhoneTokens: ["sil"]));
            }

            foreach (var phone in phrase.phones)
            {
                cancellation.Token.ThrowIfCancellationRequested();
                string raw = (phone.phoneme ?? "").Trim();
                string[] tokens = dict.ResolveLyricToPhones(raw, svSinger.Language);
                bool isSil = tokens.Length == 1 && (tokens[0] == "sil" || tokens[0] == "br");

                notes.Add(new PhraseNoteInput(
                    DurationSeconds: Math.Max(phone.durationMs / 1000.0, 0.02),
                    PitchMidi: phone.tone,
                    PitchOffset: 0f,
                    Kind: isSil ? 1 : 0,
                    Language: svSinger.Language,
                    PhoneTokens: tokens));
            }

            float[] samples44k = engine.RenderPhrase44k(notes);

            var result = Layout(phrase);
            result.samples = samples44k;
            return result;
        }, cancellation.Token);
    }

    public RenderPitchResult LoadRenderedPitch(RenderPhrase phrase) => null!;

    public UExpressionDescriptor[] GetSuggestedExpressions(USinger singer, URenderSettings renderSettings) => [];
}

using System.Buffers.Binary;
using RynthVPlugin.Core.Inference;
using RynthVPlugin.Core.Voice;

namespace RynthVPlugin.Core.Stages;

/// <summary>
/// SV1 Timbre acoustic synthesis stage (exact port of stages/sv1_timbre/*).
/// Outputs 72-channel physical acoustic features at 200 fps (0.005s / frame).
/// </summary>
public sealed class Sv1TimbreStage
{
    public const float FrameSeconds = 0.005f;
    private static readonly float SinusoidalRateNumerator = BitConverter.Int32BitsToSingle(unchecked((int)0xc1d4_9a78));

    private readonly PreparedTree _tree;

    // Frontend
    private readonly int _lingWidth;
    private readonly int _outputWidth;
    private readonly int _aperiodicityStart;
    private readonly float _frameSeconds;
    private readonly RangeNormalizerLayer _lingNorm;
    private readonly RangeNormalizerLayer _pitchNorm;
    private readonly RangeNormalizerLayer _acousticNorm;

    // Context
    private readonly int _phoneProjNode;
    private readonly int _pointwiseNode;
    private readonly int _convNode;
    private readonly float[] _bankVec;
    private readonly EmbeddingLayer? _langEmb;
    private readonly float[] _defaultStyleVec;

    // Sampler (_didsv0)
    private readonly int _noiseCh;
    private readonly int _embCh;
    private readonly float _embScale;
    private readonly int _samplerInAffine;
    private readonly int _samplerCondStack;
    private readonly int _samplerOutNet;

    // Dual-branch decoder
    private readonly int _specCond;
    private readonly int _specHead;
    private readonly int _auxCond;
    private readonly int _auxHead;

    public Sv1TimbreStage(EmbeddedModel model) : this(PreparedTree.Prepare(model)) { }

    public Sv1TimbreStage(PreparedTree tree)
    {
        _tree = tree;
        var root = _tree.RawNodes[_tree.Root];
        if (!root.TypeId.SequenceEqual(Sv1StageTypes.Timbre) || root.Children.Length != 2)
            throw new VoiceException("Invalid SV1 Timbre root (expected TIMBRE_TYPE_ID with 2 children).");

        var program = _tree.RawNodes[root.Children[0]];
        if (!program.TypeId.SequenceEqual(Sv1StageTypes.TimbreSampler) || program.Children.Length != 8)
            throw new VoiceException("Invalid SV1 Timbre program (expected TIMBRE_SAMPLER_TYPE_ID with 8 children).");

        // Program children: [0]=Frontend, [1]=bankVec, [2]=Context, [3]=Sampler, [4..7]=Decoder
        var feNode = _tree.RawNodes[program.Children[0]];
        if (!feNode.TypeId.SequenceEqual(Sv1StageTypes.TimbreFrontend) &&
            !feNode.TypeId.SequenceEqual(Sv1StageTypes.TimbreFrontendV2))
            throw new VoiceException("Invalid SV1 Timbre frontend node type.");
        if (feNode.Children.Length < 6)
            throw new VoiceException("Timbre frontend requires 6 children.");

        if (feNode.Payload.Length < 28)
            throw new VoiceException("Timbre frontend payload too short.");
        _lingWidth = (int)BinaryPrimitives.ReadUInt32LittleEndian(feNode.Payload[..4]);
        _outputWidth = (int)BinaryPrimitives.ReadUInt32LittleEndian(feNode.Payload.Slice(8, 4));
        _aperiodicityStart = (int)BinaryPrimitives.ReadUInt32LittleEndian(feNode.Payload.Slice(16, 4));
        _frameSeconds = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(feNode.Payload.Slice(24, 4)));
        if (!float.IsFinite(_frameSeconds) || _frameSeconds <= 0.0f) _frameSeconds = FrameSeconds;
        if (_aperiodicityStart < 2 || _aperiodicityStart + 5 > _outputWidth) _aperiodicityStart = 66;
        _lingNorm = ((RangeNormalizerModule)_tree.Modules[feNode.Children[3]]).Layer;
        _pitchNorm = ((RangeNormalizerModule)_tree.Modules[feNode.Children[4]]).Layer;
        _acousticNorm = ((RangeNormalizerModule)_tree.Modules[feNode.Children[5]]).Layer;

        if (_tree.Modules[program.Children[1]] is not TensorModule { Tensor: TensorStorage.FloatVector bankFv })
            throw new VoiceException("Timbre program child[1] is not a bank FloatVector.");
        _bankVec = bankFv.Values;

        var ctxNode = _tree.RawNodes[program.Children[2]];
        if (!ctxNode.TypeId.SequenceEqual(Sv1StageTypes.TimbreContext) || ctxNode.Children.Length is < 3 or > 4)
            throw new VoiceException("Invalid SV1 Timbre context node.");
        _phoneProjNode = ctxNode.Children[0];
        _pointwiseNode = ctxNode.Children[1];
        _convNode = ctxNode.Children[2];
        _langEmb = ctxNode.Children.Length == 4 && _tree.Modules[ctxNode.Children[3]] is EmbeddingModule emb
            ? emb.Layer
            : null;

        // Default neutral style vector from root.Children[1] (TimbreStyles)
        _defaultStyleVec = ExtractNeutralStyleVector(root.Children[1]);

        var sampNode = _tree.RawNodes[program.Children[3]];
        if (!sampNode.TypeId.SequenceEqual(Sv1StageTypes.TimbreDiffusion) || sampNode.Payload.Length != 12 || sampNode.Children.Length != 3)
            throw new VoiceException("Invalid SV1 Timbre sampler (_didsv0) node.");
        _noiseCh = (int)BinaryPrimitives.ReadUInt32LittleEndian(sampNode.Payload[..4]);
        _embCh = (int)BinaryPrimitives.ReadUInt32LittleEndian(sampNode.Payload.Slice(4, 4));
        _embScale = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(sampNode.Payload.Slice(8, 4)));
        _samplerInAffine = sampNode.Children[0];
        _samplerCondStack = sampNode.Children[1];
        _samplerOutNet = sampNode.Children[2];

        _specCond = program.Children[4];
        _specHead = program.Children[5];
        _auxCond = program.Children[6];
        _auxHead = program.Children[7];
    }

    private float[] ExtractNeutralStyleVector(int stylesNodeIdx)
    {
        var stylesNode = _tree.RawNodes[stylesNodeIdx];
        if (stylesNode.Children.Length == 0) return [];
        var listNode = _tree.RawNodes[stylesNode.Children[0]];
        if (listNode.Children.Length > 0 &&
            _tree.Modules[listNode.Children[0]] is TensorModule { Tensor: TensorStorage.FloatVector neutral })
        {
            return neutral.Values;
        }
        return [];
    }

    public Sequence Render(
        IReadOnlyList<PhraseNoteInput> notes,
        DurationPrediction duration,
        float[] pitchMidi)
    {
        int totalFrames = duration.TotalFrames;
        var phones = duration.Phones;

        // 1. Linguistic features per phone -> normalized (clip: true) -> projected
        var lingRaw = Sequence.Zeros(phones.Length, _lingWidth);
        for (int i = 0; i < phones.Length; i++)
        {
            Span<float> r = lingRaw.Frame(i);
            int idx = phones[i].Resolved.UnifiedIndex;
            if (idx >= 0 && idx < _lingWidth - 1) r[idx] = 1.0f;
            r[_lingWidth - 1] = MathF.Log(phones[i].Frames * _frameSeconds + 0.05f);
        }
        var lingNormed = _lingNorm.Normalize(lingRaw, clip: true);

        var rt = _tree.CreateRuntime();
        var phoneProj = rt.Execute(_phoneProjNode, lingNormed, flush: true);

        // 2. Pitch -> Hz -> raw_log_hz -> normalized pitch (of raw_log_hz, clip: true)
        var rawLogHz = new float[totalFrames];
        var normPitch = new float[totalFrames];
        for (int t = 0; t < totalFrames; t++)
        {
            float m = pitchMidi[Math.Min(t, pitchMidi.Length - 1)];
            float hz = (float)(440.0 * Math.Pow(2.0, (m - 69.0) / 12.0));
            rawLogHz[t] = (float)Math.Log(hz);
            normPitch[t] = _pitchNorm.NormalizeScalar(0, rawLogHz[t], clip: true);
        }

        // 3. Expand frame context rows: [projected, cos_bank(fraction), cos_bank(norm_pitch), bank_vec, lang_emb?, style_vec]
        int langW = _langEmb?.Features ?? 0;
        int expW = phoneProj.Channels + 4 + 4 + _bankVec.Length + langW + _defaultStyleVec.Length;
        var expanded = Sequence.Zeros(totalFrames, expW);

        int cursor = 0;
        for (int p = 0; p < phones.Length; p++)
        {
            int pf = phones[p].Frames;
            ReadOnlySpan<float> projRow = phoneProj.FrameReadOnly(p);
            for (int k = 0; k < pf && cursor < totalFrames; k++, cursor++)
            {
                Span<float> dst = expanded.Frame(cursor);
                int off = 0;
                projRow.CopyTo(dst.Slice(off, projRow.Length));
                off += projRow.Length;

                float frac = pf == 1 ? 0.5f : k / (float)(pf - 1);
                WriteCosBank(frac, dst.Slice(off, 4));
                off += 4;
                WriteCosBank(normPitch[cursor], dst.Slice(off, 4));
                off += 4;

                _bankVec.AsSpan().CopyTo(dst.Slice(off, _bankVec.Length));
                off += _bankVec.Length;

                if (_langEmb is not null)
                {
                    _langEmb.Lookup(phones[p].Resolved.LanguageIndex).CopyTo(dst.Slice(off, langW));
                    off += langW;
                }
                if (_defaultStyleVec.Length > 0)
                    _defaultStyleVec.AsSpan().CopyTo(dst.Slice(off, _defaultStyleVec.Length));
            }
        }

        // Execute convolution (context) and pointwise (features) separately — NEVER sum them!
        var convOut = rt.Execute(_convNode, expanded, flush: true);
        var pwOut = rt.Execute(_pointwiseNode, expanded, flush: true);
        int ctxFrames = Math.Min(convOut.Frames, pwOut.Frames);
        var context = convOut.Frames == ctxFrames ? convOut : convOut.SliceFrames(0, ctxFrames);
        var features = pwOut.Frames == ctxFrames ? pwOut : pwOut.SliceFrames(0, ctxFrames);

        // 4. Deterministic acoustic noise & single-pass latent sampler
        // Phone 0 keeps initial MT19937 seed 5489u; reseed only on subsequent phone boundaries (p > 0).
        var rng = new Mt19937NormalNoise(5489u);
        int condW = context.Channels + 2 * _embCh + _noiseCh;
        var samplerCond = Sequence.Zeros(ctxFrames, condW);
        var shapeEmbBuf = new float[_embCh];
        var offsetEmbBuf = new float[_embCh];

        int frameIdx = 0;
        string prev = "", prev2 = "";
        for (int p = 0; p < phones.Length && frameIdx < ctxFrames; p++)
        {
            var note = notes[phones[p].NoteIndex];
            uint seed = note.TimbreSeed ?? 0u;
            int noiseId = ResolveNoiseId(lingNormed.FrameReadOnly(p), phones[p].Resolved.UnifiedIndex);
            string idStr = noiseId.ToString();
            string seedStr = $"{prev}_{prev2}_{idStr}_{(int)seed}0";
            uint boundarySeed = SeedSource.ContextHash(seedStr);
            prev2 = prev;
            prev = idStr;

            if (p > 0)
                rng.Reseed(boundarySeed);

            float shapeCtrl = 0.995f;
            float noiseScale = seed == 0u ? 0.5f : 1.0f;
            float offsetCtrl = seed == 0u ? 1.0f : 0.2f;

            WriteSamplerSinusoidal(shapeCtrl, shapeEmbBuf);
            WriteSamplerSinusoidal(offsetCtrl, offsetEmbBuf);

            for (int k = 0; k < phones[p].Frames && frameIdx < ctxFrames; k++, frameIdx++)
            {
                Span<float> dst = samplerCond.Frame(frameIdx);
                int off = 0;
                context.FrameReadOnly(frameIdx).CopyTo(dst.Slice(off, context.Channels));
                off += context.Channels;
                shapeEmbBuf.AsSpan().CopyTo(dst.Slice(off, _embCh));
                off += _embCh;
                offsetEmbBuf.AsSpan().CopyTo(dst.Slice(off, _embCh));
                off += _embCh;
                for (int nc = 0; nc < _noiseCh; nc++)
                    dst[off + nc] = rng.NextSample() * noiseScale;
            }
        }

        // Feed pointwise `features` into `_samplerInAffine`, and convolution `context` into `samplerCond`
        var inFeat = rt.Execute(_samplerInAffine, features, flush: true);
        var sampledLatent = rt.Execute(_samplerOutNet,
            rt.ExecuteConditioned(_samplerCondStack, inFeat, samplerCond, flush: true),
            flush: true);

        // 5. Dual-branch decoder: spectral (64 ch) + auxiliary (7 ch) -> 71 ch
        var spectral = rt.Execute(_specHead,
            rt.ExecuteConditioned(_specCond, context, sampledLatent, flush: true),
            flush: true);
        var auxiliary = rt.Execute(_auxHead,
            rt.ExecuteConditioned(_auxCond, context, spectral, flush: true),
            flush: true);

        int outFrames = Math.Min(Math.Min(spectral.Frames, auxiliary.Frames), totalFrames);
        var combined71 = Sequence.Zeros(outFrames, _outputWidth);
        for (int f = 0; f < outFrames; f++)
        {
            Span<float> dst = combined71.Frame(f);
            ReadOnlySpan<float> aux = auxiliary.FrameReadOnly(f);
            ReadOnlySpan<float> sp = spectral.FrameReadOnly(f);
            dst[0] = aux[0];
            dst[1] = aux[1];
            sp[..64].CopyTo(dst.Slice(2, 64));
            aux.Slice(2, 5).CopyTo(dst.Slice(66, 5));
        }

        // 6. Denormalize 71-ch -> apply physical clamps (sv1_timbre/frontend.rs:166-172) -> insert F0 Hz at ch 1
        var denorm71 = _acousticNorm.Denormalize(combined71);
        var phys72 = Sequence.Zeros(outFrames, 72);
        for (int f = 0; f < outFrames; f++)
        {
            ReadOnlySpan<float> raw = denorm71.FrameReadOnly(f);
            Span<float> dst = phys72.Frame(f);
            dst[0] = raw[0] > 0.5f ? 1.0f : 0.0f;
            dst[1] = MathF.Exp(rawLogHz[f]);
            dst[2] = Math.Clamp(raw[1], 0.01f, 3.0f);
            int specLen = _aperiodicityStart - 2;
            raw.Slice(2, specLen).CopyTo(dst.Slice(3, specLen));
            for (int a = 0; a < 5; a++)
                dst[_aperiodicityStart + 1 + a] = Math.Clamp(raw[_aperiodicityStart + a], 0.0f, 1.0f);
        }

        return phys72;
    }

    private void WriteSamplerSinusoidal(float value, Span<float> dst)
    {
        int half = dst.Length / 2;
        float rate = SinusoidalRateNumerator / dst.Length;
        float scale = _embScale * value;
        for (int i = 0; i < half; i++)
        {
            float angle = MathF.Pow(2.0f, i * rate) * scale;
            dst[i] = MathF.Sin(angle);
            dst[i + half] = MathF.Cos(angle);
        }
    }

    private int ResolveNoiseId(ReadOnlySpan<float> lingNormRow, int fallbackUnifiedIndex)
    {
        int phoneCh = Math.Max(0, _lingWidth - 1);
        int bestIdx = -1;
        float bestVal = 0.0f;
        for (int c = 0; c < phoneCh && c < lingNormRow.Length; c++)
        {
            if (lingNormRow[c] > bestVal)
            {
                bestVal = lingNormRow[c];
                bestIdx = c;
            }
        }
        return bestIdx >= 0 ? bestIdx : fallbackUnifiedIndex;
    }

    private static void WriteCosBank(float v, Span<float> dst)
    {
        ReadOnlySpan<float> phases = [MathF.PI * 0.5f, 0.0f, -MathF.PI * 0.5f, -MathF.PI];
        float angle = v * MathF.Tau;
        for (int i = 0; i < 4; i++)
            dst[i] = (float)(MathF.Cos(angle + phases[i]) * 0.5 + 0.5);
    }
}

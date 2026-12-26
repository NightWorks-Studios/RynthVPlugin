using System.Buffers.Binary;
using RynthVPlugin.Core.Inference;
using RynthVPlugin.Core.Voice;

namespace RynthVPlugin.Core.Stages;

/// <summary>
/// SV2 (model-version 2) F0 pitch prediction stage (exact port of stages/f0/*):
/// - Shared NoteFrontend + StyleBasis + 10-child FeatureNetwork
/// - Two-pass 13-child F0Sampler (preliminary pitch -> vowel-masked slope/offset statistics -> final pitch)
/// - Exact MT19937 noise ("maigca cruva!") + bidirectional 0.95/0.05 smoothing + absolute pitch blending
/// </summary>
public sealed class Sv2F0Stage
{
    public static readonly byte[] RootTypeId =
    [
        0x99, 0xdf, 0xcd, 0x43, 0xff, 0x38, 0x9d, 0x0a, 0x13, 0xbc, 0xf4, 0xe0, 0x76, 0xbc, 0x4a, 0x3a
    ];

    private static readonly byte[] SamplerTypeId =
    [
        0x0e, 0x64, 0x34, 0x36, 0xe9, 0xda, 0xce, 0x03, 0x7f, 0x58, 0x55, 0xa1, 0x67, 0xd4, 0x2f, 0x4a
    ];

    private static readonly uint[] LeftBlendWeights =
    [
        0x3f7d_8a60, 0x3f76_41b0, 0x3f6a_6d99, 0x3f5a_827a, 0x3f47_1cee,
        0x3f30_fbc6, 0x3f18_f8b8, 0x3f00_0000, 0x3ece_0e91, 0x3e9e_0876,
        0x3e63_8c4e, 0x3e15_f61a, 0x3dac_933c, 0x3d1b_e510, 0x3c1d_6840
    ];

    private static readonly uint[] RightBlendWeights =
    [
        0x3f7d_8a5f, 0x3f76_41af, 0x3f6a_6d98, 0x3f5a_8278, 0x3f47_1ceb,
        0x3f30_fbc3, 0x3f18_f8b9, 0x3f00_0000, 0x3ece_0e8e, 0x3e9e_0872,
        0x3e63_8c46, 0x3e15_f612, 0x3dac_933c, 0x3d1b_e508, 0x3c1d_6820
    ];

    private readonly PreparedTree _tree;
    private readonly Sv2NoteFrontend _frontend;
    private readonly Sv2StyleBasis _style;
    private readonly Sv2FeatureNetwork _features;
    private readonly RangeNormalizerLayer _noteNorm;
    private readonly RangeNormalizerLayer _pitchNorm;
    private readonly float[] _fixedStyle;
    private readonly int[] _samplerChildren;
    private readonly int _positionalFeatures;
    private readonly float _positionalScale;

    public string[] StyleNames => _style.Names;

    public Sv2F0Stage(PreparedTree tree)
    {
        _tree = tree;
        var root = _tree.RawNodes[_tree.Root];
        if (!root.TypeId.SequenceEqual(RootTypeId) || root.Children.Length != 5)
            throw new VoiceException("Invalid SV2 F0 root node (expected 5 children).");

        _frontend = Sv2NoteFrontend.Prepare(_tree, root.Children[0]);
        _style = Sv2StyleBasis.Prepare(_tree, root.Children[1]);
        if (_tree.Modules[root.Children[2]] is not TensorModule { Tensor: TensorStorage.FloatVector fixedVec })
            throw new VoiceException("SV2 F0 child 2 is not a FloatVector fixed style.");
        _fixedStyle = fixedVec.Values;
        _features = Sv2FeatureNetwork.Prepare(_tree, root.Children[3]);

        _noteNorm = ((RangeNormalizerModule)_tree.Modules[_frontend.NormalizerNode]).Layer;
        _pitchNorm = ((RangeNormalizerModule)_tree.Modules[_frontend.PitchNormalizerNode]).Layer;

        var samplerNode = _tree.RawNodes[root.Children[4]];
        if (!samplerNode.TypeId.SequenceEqual(SamplerTypeId) || samplerNode.Children.Length != 13 || samplerNode.Payload.Length != 4)
            throw new VoiceException("Invalid SV2 F0 sampler node (expected 13 children, 4-byte config).");
        _samplerChildren = samplerNode.Children;
        _positionalFeatures = BinaryPrimitives.ReadUInt16LittleEndian(samplerNode.Payload[..2]);
        _positionalScale = BinaryPrimitives.ReadUInt16LittleEndian(samplerNode.Payload.Slice(2, 2));
    }

    public float[] Predict(
        IReadOnlyList<PhraseNoteInput> notes,
        DurationPrediction duration,
        float[]? drawnMidiCurve = null)
    {
        if (notes.Count == 0 || duration.TotalFrames == 0) return [];

        // 1. Transposition (maximum_pitch = 79, transpose_up = false)
        int maxPitch = 0;
        for (int i = 0; i < notes.Count; i++)
            maxPitch = Math.Max(maxPitch, (int)MathF.Ceiling(notes[i].PitchMidi + notes[i].PitchOffset));
        float shift = Math.Min(79 - maxPitch, 0);
        var transposePerNote = new float[notes.Count];
        Array.Fill(transposePerNote, shift);

        // 2. Encode notes + normalize + fixed style
        var (rawNotes, noteFrameCounts, notePositions) = _frontend.Encode(notes, transposePerNote);
        int frames = notePositions.Length;
        var normNotesSeq = _noteNorm.Normalize(new Sequence(notes.Count, _frontend.Width, rawNotes), clip: true);

        var fixedStylePerNote = new float[notes.Count * _fixedStyle.Length];
        for (int i = 0; i < notes.Count; i++)
            _fixedStyle.CopyTo(fixedStylePerNote, i * _fixedStyle.Length);

        // 3. Resolve phone IDs, language IDs, vowel mask, and align total phone frames to note frames
        int phoneCount = duration.Phones.Length;
        var phoneIds = new int[phoneCount];
        var langIds = new int[phoneCount];
        var phoneToNote = new int[phoneCount];
        var phoneFrames = new int[phoneCount];
        var tokens = new string[phoneCount];
        var vowelMask = new bool[frames];

        var unified = _tree.UnifiedPhoneSet ?? throw new VoiceException("SV2 F0 missing multiphone PhoneSet.");
        int frameCursor = 0;
        for (int i = 0; i < phoneCount; i++)
        {
            var tp = duration.Phones[i];
            var note = notes[tp.NoteIndex];
            var r = PhoneSet.ResolveExplicit(_tree.LanguagePhoneSets, unified, note.Language, tp.Token);
            bool isVowel = r.UnifiedClass is "vowel" or "diphthong";

            int pf = tp.Frames;
            if (i == phoneCount - 1 && frameCursor + pf != frames)
                pf = Math.Max(0, frames - frameCursor);
            int writeLen = Math.Min(pf, frames - frameCursor);
            for (int k = 0; k < writeLen; k++) vowelMask[frameCursor + k] = isVowel;
            frameCursor += writeLen;

            phoneIds[i] = r.UnifiedIndex;
            langIds[i] = r.LanguageIndex;
            phoneToNote[i] = tp.NoteIndex;
            phoneFrames[i] = writeLen;
            tokens[i] = tp.Token;
        }
        if (frameCursor < frames && phoneCount > 0)
        {
            phoneFrames[phoneCount - 1] += frames - frameCursor;
        }

        // 4. Shared FeatureNetwork: Encode -> Expand -> Project
        var encoding = _features.Encode(normNotesSeq.Values, fixedStylePerNote, phoneToNote, phoneIds, langIds);
        var expanded = _features.Expand(normNotesSeq.Values, fixedStylePerNote, encoding, noteFrameCounts, notePositions, phoneFrames);
        var projected = _features.Project(expanded);
        var sourceCond = projected.Pointwise ?? throw new VoiceException("SV2 F0 FeatureNetwork missing pointwise source branch.");
        var frameCond = projected.Convolutional;

        // 5. Session controls & noise ("maigca cruva!")
        var transposeFrames = new float[frames];
        var tempFrames = new float[frames];
        var exprFrames = new float[frames];
        var strengthFrames = new float[frames];
        var posAFrames = new float[frames];
        var posBFrames = new float[frames];
        var posCFrames = new float[frames];
        var styleWFrames = new float[frames];
        var accentFrames = new float[frames];
        var absCtrlFrames = new float[frames];
        var ctrlWFrames = new float[frames];
        var syllableStarts = new int[notes.Count];
        var syllableEnds = new int[notes.Count];
        var syllableBaselines = new float[notes.Count];

        float defaultPosA = BitConverter.UInt32BitsToSingle(0x3f7e_b852u);
        int cursor = 0;
        for (int n = 0; n < notes.Count; n++)
        {
            int nf = noteFrameCounts[n];
            syllableStarts[n] = cursor;
            syllableEnds[n] = cursor + nf;
            syllableBaselines[n] = notes[n].PitchMidi + notes[n].PitchOffset + transposePerNote[n];

            float vib = Math.Clamp(notes[n].Vibrato, 0.0f, 2.0f) - 1.0f;
            for (int f = 0; f < nf; f++)
            {
                int idx = cursor + f;
                transposeFrames[idx] = transposePerNote[n];
                tempFrames[idx] = 1.0f;
                exprFrames[idx] = vib;
                strengthFrames[idx] = 1.0f;
                posAFrames[idx] = defaultPosA;
                posBFrames[idx] = 0.5f;
                posCFrames[idx] = 0.0f;
                styleWFrames[idx] = 3.0f;
                accentFrames[idx] = 0.0f;
            }
            cursor += nf;
        }

        SmoothBidirectional(transposeFrames);
        SmoothBidirectional(tempFrames);
        SmoothBidirectional(posAFrames);
        SmoothBidirectional(posCFrames);

        if (drawnMidiCurve is not null)
        {
            int len = Math.Min(frames, drawnMidiCurve.Length);
            for (int f = 0; f < len; f++)
            {
                float c = drawnMidiCurve[f];
                if (!float.IsNaN(c) && float.IsFinite(c))
                {
                    absCtrlFrames[f] = _pitchNorm.NormalizeScalar(1, c + transposeFrames[f], clip: true);
                    ctrlWFrames[f] = 2.0f;
                }
            }
        }

        var noteSeeds = new uint[notes.Count];
        for (int n = 0; n < notes.Count; n++) noteSeeds[n] = notes[n].PitchSeed ?? 0u;
        var noteSeedSrc = new SeedSource(noteSeeds, noteFrameCounts);
        var textSeedSrc = SeedSource.FromContext(tokens, phoneFrames, "maigca cruva!", 0);
        uint curNoteSeed = 0, curTextSeed = 0;
        var rng = new Mt19937NormalNoise(5489u);
        var noiseFrames = new float[frames];
        for (int f = 0; f < frames; f++)
        {
            uint? ne = noteSeedSrc.NextEvent();
            uint? te = textSeedSrc.NextEvent();
            if (ne.HasValue) curNoteSeed = ne.Value;
            if (te.HasValue) curTextSeed = te.Value;
            if (ne.HasValue || te.HasValue) rng.ReseedDiscardSpare(curNoteSeed ^ curTextSeed);
            noiseFrames[f] = rng.NextSample() * tempFrames[f];
        }

        var styleSeq = _style.NeutralFrames(frames);

        // 6. Two-pass 13-child F0Sampler
        var positional = BuildPositional(frames, posAFrames, posBFrames, posCFrames, noiseFrames);
        var baseCondition = Sequence.ConcatChannels(frameCond, positional);

        var rt = _tree.CreateRuntime();
        var initial = rt.Execute(_samplerChildren[0], sourceCond, flush: true);
        rt.Reset();
        var hidden = rt.ExecuteConditioned(_samplerChildren[9], initial, baseCondition, flush: true);
        rt.Reset();
        var preliminary = rt.Execute(_samplerChildren[11], hidden, flush: true);

        // Denormalize preliminary pitch (not needed for slope/offset when controls are unspecified/NaN,
        // because inferred_weights(NaN) = control_weight(0.0) = 0.0, so slope/offset contributions are 0.0)
        int width = _features.Config.FrameChannels;
        var embedding = new float[checked(frames * width)];

        // Accumulate projections in exact upstream order:
        // [4] slope (weight=0), [5] offset (weight=0), [1] expressiveness, [2] style * styleWeight,
        // [3] strength, [6] absoluteControl * controlWeight, [7] accent
        var zeros = new float[frames];
        rt.Reset();
        var pExpr = rt.Execute(_samplerChildren[1], new Sequence(frames, 1, exprFrames), flush: true);
        Accumulate(embedding, pExpr.Values, null, width);

        rt.Reset();
        var pStyle = rt.Execute(_samplerChildren[2], styleSeq, flush: true);
        Accumulate(embedding, pStyle.Values, styleWFrames, width);

        rt.Reset();
        var pStrength = rt.Execute(_samplerChildren[3], new Sequence(frames, 1, strengthFrames), flush: true);
        Accumulate(embedding, pStrength.Values, null, width);

        rt.Reset();
        var pAbs = rt.Execute(_samplerChildren[6], new Sequence(frames, 1, absCtrlFrames), flush: true);
        Accumulate(embedding, pAbs.Values, ctrlWFrames, width);

        rt.Reset();
        var pAccent = rt.Execute(_samplerChildren[7], new Sequence(frames, 1, accentFrames), flush: true);
        Accumulate(embedding, pAccent.Values, null, width);

        var projInput = Sequence.ConcatChannels(frameCond, new Sequence(frames, width, embedding));
        rt.Reset();
        var adjusted = rt.Execute(_samplerChildren[8], projInput, flush: true);
        for (int i = 0; i < adjusted.Values.Length; i++)
            adjusted.Values[i] += frameCond.Values[i];

        var finalCond = Sequence.ConcatChannels(adjusted, positional);
        rt.Reset();
        var finalHidden = rt.ExecuteConditioned(_samplerChildren[10], hidden, finalCond, flush: true);
        rt.Reset();
        var normPitch = rt.Execute(_samplerChildren[12], finalHidden, flush: true);

        // 7. Denormalize, undo transposition, clamp [0, 128], and blend drawn pitch controls
        var pitch = new float[frames];
        for (int f = 0; f < frames; f++)
        {
            float denorm = _pitchNorm.DenormalizeScalar(1, normPitch.Values[f]);
            pitch[f] = Math.Clamp(denorm - transposeFrames[f], 0.0f, 128.0f);
        }

        if (drawnMidiCurve is not null)
        {
            MixAbsoluteControls(pitch, drawnMidiCurve);
        }

        return pitch;
    }

    private Sequence BuildPositional(int frames, float[] posA, float[] posB, float[] posC, float[] noise)
    {
        int w = _positionalFeatures;
        int half = w / 2;
        int stride = w * 3 + 1;
        var freqs = new float[half];
        for (int i = 0; i < half; i++)
            freqs[i] = MathF.Pow(10000.0f, (i * 2) / (float)w);

        var outVals = new float[checked(frames * stride)];
        float[][] positions = [posA, posB, posC];
        for (int f = 0; f < frames; f++)
        {
            int rowOff = f * stride;
            for (int p = 0; p < 3; p++)
            {
                float val = positions[p][f] * _positionalScale;
                for (int i = 0; i < half; i++)
                {
                    (float s, float c) = MathF.SinCos(val / freqs[i]);
                    outVals[rowOff + p * w + i] = s;
                    outVals[rowOff + p * w + half + i] = c;
                }
            }
            outVals[rowOff + stride - 1] = noise[f];
        }
        return new Sequence(frames, stride, outVals);
    }

    private static void Accumulate(float[] dest, float[] proj, float[]? weights, int width)
    {
        int frames = dest.Length / width;
        for (int f = 0; f < frames; f++)
        {
            float w = weights is not null ? weights[f] : 1.0f;
            int off = f * width;
            for (int c = 0; c < width; c++)
                dest[off + c] += w * proj[off + c];
        }
    }

    private static void SmoothBidirectional(float[] values)
    {
        float alpha = BitConverter.UInt32BitsToSingle(0x3d4c_ccd0u); // 0.05f exact bits
        for (int i = 1; i < values.Length; i++)
            values[i] = values[i] * 0.95f + values[i - 1] * alpha;
        for (int i = values.Length - 2; i >= 0; i--)
            values[i] = values[i] * 0.95f + values[i + 1] * alpha;
    }

    private static void MixAbsoluteControls(float[] generated, float[] controls)
    {
        int n = Math.Min(generated.Length, controls.Length);
        int first = -1;
        for (int i = 0; i < n; i++)
        {
            if (!float.IsNaN(controls[i]) && float.IsFinite(controls[i])) { first = i; break; }
        }
        if (first < 0) return;

        var weights = new float[n];
        var residuals = new float[n];
        Array.Fill(residuals, float.NaN);

        for (int f = 0; f < n; f++)
        {
            float c = controls[f];
            if (float.IsNaN(c) || !float.IsFinite(c)) continue;
            residuals[f] = c - generated[f];
            weights[f] += 1.0f;
            for (int off = 0; off < RightBlendWeights.Length; off++)
            {
                int t = f + off + 1;
                if (t < n) weights[t] += BitConverter.UInt32BitsToSingle(RightBlendWeights[off]);
            }
            for (int off = 0; off < LeftBlendWeights.Length; off++)
            {
                int t = f - off - 1;
                if (t >= 0) weights[t] += BitConverter.UInt32BitsToSingle(LeftBlendWeights[off]);
            }
        }

        for (int i = 0; i < first; i++) residuals[i] = residuals[first];
        int prev = first;
        for (int f = first + 1; f < n; f++)
        {
            if (float.IsNaN(controls[f]) || !float.IsFinite(controls[f])) continue;
            float start = residuals[prev];
            float diff = residuals[f] - start;
            float span = f - prev;
            for (int off = 1; off < f - prev; off++)
                residuals[prev + off] = (off / span) * diff + start;
            prev = f;
        }
        for (int i = prev + 1; i < n; i++) residuals[i] = residuals[prev];

        for (int f = 0; f < n; f++)
            generated[f] += MathF.Min(weights[f], 1.0f) * residuals[f];
    }
}

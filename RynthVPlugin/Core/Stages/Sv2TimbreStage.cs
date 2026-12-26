using System.Buffers.Binary;
using RynthVPlugin.Core.Inference;
using RynthVPlugin.Core.Voice;

namespace RynthVPlugin.Core.Stages;

/// <summary>
/// Pure-C# SV2 acoustic/timbre stage (exact port of stages/timbre/*).
/// Produces 72-channel physical acoustic features at 5 ms cadence for Sv1VocoderStage.
/// </summary>
public sealed class Sv2TimbreStage
{
    public static readonly byte[] RootTypeId =
    [
        0x60, 0x26, 0xa2, 0x7c, 0xf0, 0x7d, 0xaf, 0xef, 0x12, 0x96, 0xe6, 0xa2, 0x45, 0x6d, 0x84, 0x0c
    ];

    private static readonly byte[] SamplerTypeId =
    [
        0xd8, 0x4b, 0xf4, 0x4a, 0xd0, 0x47, 0xa3, 0xb2, 0x81, 0x0a, 0x61, 0xcc, 0x45, 0x1e, 0x08, 0x9b
    ];

    private static readonly byte[] RefinementTypeId =
    [
        0x03, 0x4c, 0x11, 0x4e, 0x23, 0x87, 0x8d, 0x3f, 0x57, 0x7f, 0x57, 0xeb, 0x57, 0x66, 0xb7, 0xb7
    ];

    private static readonly float DefaultShape = BitConverter.UInt32BitsToSingle(0x3f7e_b852u);
    private const float DefaultIntensity = 0.2f;

    private readonly PreparedTree _tree;
    private readonly int _ppgNoiseChannels;
    private readonly int _timbreNoiseChannels;
    private readonly int _pitchEmbeddingChannels;
    private readonly int _stride;

    private readonly Sv2NoteFrontend _frontend;
    private readonly float[] _styleNeutral;
    private readonly float[][] _styleVariants;
    private readonly RangeNormalizerLayer _acousticNormalizer;
    private readonly float[] _defaultStyle;
    private readonly float[] _defaultSecondaryStyle;
    private readonly Sv2FeatureNetwork _featureNetwork;

    private readonly int _pitchProjection;
    private readonly int _pulseProjection;
    private readonly int _encoder;
    private readonly int _encodedAffine;
    private readonly int _decoder;
    private readonly int _decodedAffine;

    private readonly int _refinementConditional;
    private readonly int _refinementUpsample;
    private readonly int _refinementChannelAffine;

    private readonly int _spectralNetwork;
    private readonly int _spectralHead;
    private readonly int _auxiliaryNetwork;
    private readonly int _auxiliaryHead;

    private readonly int[] _samplerChildren;
    private readonly int _samplerPpgPrior;
    private readonly int _samplerTimbrePrior;
    private readonly int _samplerControls;
    private readonly int _samplerEmbedding;
    private readonly float _samplerEmbeddingScale;
    private readonly int _samplerPpgHidden;

    public Sv2TimbreStage(PreparedTree tree)
    {
        _tree = tree;
        var root = tree.RawNodes[tree.Root];
        if (!root.TypeId.SequenceEqual(RootTypeId) || root.Children.Length != 19 || root.Payload.Length != 8)
            throw new VoiceException("Unsupported SV2 Timbre model root.");

        _ppgNoiseChannels = BinaryPrimitives.ReadUInt16LittleEndian(root.Payload.Slice(0, 2));
        _timbreNoiseChannels = BinaryPrimitives.ReadUInt16LittleEndian(root.Payload.Slice(2, 2));
        _pitchEmbeddingChannels = BinaryPrimitives.ReadUInt16LittleEndian(root.Payload.Slice(4, 2));
        _stride = BinaryPrimitives.ReadUInt16LittleEndian(root.Payload.Slice(6, 2));
        if (_ppgNoiseChannels == 0 || _timbreNoiseChannels == 0 || _pitchEmbeddingChannels == 0 || _stride == 0)
            throw new VoiceException("SV2 Timbre dimensions and stride must be nonzero.");

        var c = root.Children;
        _frontend = Sv2NoteFrontend.Prepare(tree, c[0]);

        // Styles node: 2 children; children[0] holds list of float vector tensors ([0]=neutral, [1..]=variants)
        var styleNode = tree.RawNodes[c[1]];
        if (styleNode.Children.Length != 2)
            throw new VoiceException("Invalid SV2 Timbre styles node.");
        var vecNodes = tree.RawNodes[styleNode.Children[0]].Children;
        if (vecNodes.Length == 0)
            throw new VoiceException("SV2 Timbre style map has no neutral row.");
        _styleNeutral = GetFloatVector(tree, vecNodes[0]);
        _styleVariants = new float[vecNodes.Length - 1][];
        for (int i = 1; i < vecNodes.Length; i++)
            _styleVariants[i - 1] = GetFloatVector(tree, vecNodes[i]);

        _acousticNormalizer = GetRangeNormalizer(tree, c[3]);
        _defaultStyle = GetFloatVector(tree, c[4]);
        _defaultSecondaryStyle = GetFloatVector(tree, c[5]);
        _featureNetwork = Sv2FeatureNetwork.Prepare(tree, c[6]);

        _pitchProjection = c[7];
        _pulseProjection = c[8];
        _encoder = c[9];
        _encodedAffine = c[10];
        _decoder = c[11];
        _decodedAffine = c[12];

        // Refinement (3 children: conditional, upsample sequential, channel affine)
        var refNode = tree.RawNodes[c[13]];
        if (!refNode.TypeId.SequenceEqual(RefinementTypeId) || refNode.Children.Length != 3)
            throw new VoiceException("Invalid SV2 Timbre refinement node.");
        _refinementConditional = refNode.Children[0];
        _refinementUpsample = refNode.Children[1];
        _refinementChannelAffine = refNode.Children[2];

        _spectralNetwork = c[14];
        _spectralHead = c[15];
        _auxiliaryNetwork = c[16];
        _auxiliaryHead = c[17];

        // AcousticSampler (6 children, 20-byte payload)
        var sampNode = tree.RawNodes[c[18]];
        if (!sampNode.TypeId.SequenceEqual(SamplerTypeId) || sampNode.Children.Length != 6 || sampNode.Payload.Length != 20)
            throw new VoiceException("Invalid SV2 Timbre acoustic sampler node.");
        _samplerChildren = sampNode.Children;
        ReadOnlySpan<byte> sp = sampNode.Payload;
        int spPpgNoise = BinaryPrimitives.ReadUInt16LittleEndian(sp.Slice(0, 2));
        int spTimbreNoise = BinaryPrimitives.ReadUInt16LittleEndian(sp.Slice(2, 2));
        _samplerPpgPrior = BinaryPrimitives.ReadUInt16LittleEndian(sp.Slice(4, 2));
        _samplerTimbrePrior = BinaryPrimitives.ReadUInt16LittleEndian(sp.Slice(6, 2));
        _samplerControls = BinaryPrimitives.ReadUInt16LittleEndian(sp.Slice(8, 2));
        _samplerEmbedding = BinaryPrimitives.ReadUInt16LittleEndian(sp.Slice(10, 2));
        _samplerEmbeddingScale = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(sp.Slice(12, 4)));
        _samplerPpgHidden = BinaryPrimitives.ReadUInt16LittleEndian(sp.Slice(16, 2));

        if (spPpgNoise != _ppgNoiseChannels || spTimbreNoise != _timbreNoiseChannels || _samplerControls != 2)
            throw new VoiceException("SV2 Timbre sampler dimensions disagree with root.");
    }

    public Sequence Execute(
        IReadOnlyList<PhraseNoteInput> notes,
        IReadOnlyList<TimedPhone> phones,
        float[] midiPitch,
        double[]? impulseValues = null,
        float[]? impulsePositions = null,
        float[]? transpose = null)
    {
        float[] tr = transpose ?? new float[notes.Count];
        var (noteVals, frameCounts, framePositions) = _frontend.Encode(notes, tr);
        int totalFrames = framePositions.Length;
        if (totalFrames < _stride)
            throw new VoiceException("SV2 Timbre phrase is shorter than temporal stride.");
        if (midiPitch.Length != totalFrames)
            throw new VoiceException("SV2 Timbre F0 length differs from note/phone frame count.");

        var normNotes = GetRangeNormalizer(_tree, _frontend.NormalizerNode).Normalize(new Sequence(notes.Count, _frontend.Width, noteVals), clip: true).Values;

        int phoneCount = phones.Count;
        var phoneIds = new int[phoneCount];
        var langIds = new int[phoneCount];
        var phoneToNote = new int[phoneCount];
        var phoneDurs = new int[phoneCount];
        var tokens = new string[phoneCount];

        var unified = _tree.UnifiedPhoneSet ?? throw new VoiceException("SV2 Timbre missing multiphone PhoneSet.");
        int frameCursor = 0;
        for (int i = 0; i < phoneCount; i++)
        {
            var p = phones[i];
            var note = notes[p.NoteIndex];
            var resolved = PhoneSet.ResolveExplicit(_tree.LanguagePhoneSets, unified, note.Language, p.Token);
            phoneIds[i] = resolved.UnifiedIndex;
            langIds[i] = resolved.LanguageIndex;
            phoneToNote[i] = p.NoteIndex;
            int pf = p.Frames;
            if (i == phoneCount - 1 && frameCursor + pf != totalFrames)
                pf = Math.Max(0, totalFrames - frameCursor);
            int writeLen = Math.Min(pf, totalFrames - frameCursor);
            phoneDurs[i] = writeLen;
            tokens[i] = p.Token;
            frameCursor += writeLen;
        }
        if (frameCursor < totalFrames && phoneCount > 0)
            phoneDurs[phoneCount - 1] += totalFrames - frameCursor;

        // 1. FeatureNetwork -> 128-ch frameFeatures
        var encodedFeats = _featureNetwork.Encode(normNotes, null, phoneToNote, phoneIds, langIds);
        var expandedFeats = _featureNetwork.Expand(normNotes, null, encodedFeats, frameCounts, framePositions, phoneDurs, null);
        var frameCond = _featureNetwork.Project(expandedFeats);
        var frameFeatures = frameCond.Convolutional;

        // 2. Normalized pitch, raw Hz, impulses, and deterministic noise
        var pitchNormalizer = GetRangeNormalizer(_tree, _frontend.PitchNormalizerNode);
        var normalizedPitch = new float[totalFrames];
        var rawHz = new float[totalFrames];
        for (int f = 0; f < totalFrames; f++)
        {
            float midi = midiPitch[f];
            float clampedMidi = Math.Clamp(midi, 0.0f, 127.0f);
            normalizedPitch[f] = pitchNormalizer.NormalizeScalar(1, clampedMidi, clip: true);
            rawHz[f] = (float)(440.0 * Math.Pow(2.0, (midi - 69.0) / 12.0));
        }

        var impulses = BuildPhoneImpulses(phones, totalFrames, impulseValues, impulsePositions);
        int lowFrames = totalFrames / _stride;

        var ppgNoise = GenerateLowRateNoise(notes, frameCounts, tokens, phoneDurs, totalFrames, _ppgNoiseChannels, "pingpongpingpong");
        var timbreNoise = GenerateLowRateNoise(notes, frameCounts, tokens, phoneDurs, totalFrames, _timbreNoiseChannels, "non terrae plus ultra");

        var controls = Sequence.Zeros(totalFrames, 2);

        // 3. Acoustic forward pass (single full-phrase pass with flush=true)
        var rt = _tree.CreateRuntime();

        var pitchEmb = new Sequence(totalFrames, _pitchEmbeddingChannels, BuildPitchEmbedding(normalizedPitch, _pitchEmbeddingChannels));
        var pitchProj = rt.Execute(_pitchProjection, pitchEmb, flush: true);
        var pulseProj = rt.Execute(_pulseProjection, new Sequence(totalFrames, 1, impulses), flush: true);

        var sumVals = new float[frameFeatures.Values.Length];
        for (int i = 0; i < sumVals.Length; i++)
            sumVals[i] = (frameFeatures.Values[i] + pitchProj.Values[i]) + pulseProj.Values[i];
        var sumSeq = new Sequence(totalFrames, frameFeatures.Channels, sumVals);

        var enc = rt.Execute(_encoder, sumSeq, flush: true);
        enc = rt.Execute(_encodedAffine, enc, flush: true);
        var downControls = rt.Execute(_samplerChildren[2], controls, flush: true);

        int ppgLen = Math.Min(enc.Frames, downControls.Frames);
        if (enc.Frames != ppgLen) enc = enc.SliceFrames(0, ppgLen);
        if (downControls.Frames != ppgLen) downControls = downControls.SliceFrames(0, ppgLen);
        var ppgNoiseSlice = ppgNoise.Frames == ppgLen ? ppgNoise : ppgNoise.SliceFrames(0, ppgLen);

        var primaryStyle = RepeatVector(_styleNeutral, ppgLen);
        var ppgPrior = Sequence.ConcatChannels(enc, RepeatVector(_defaultStyle, ppgLen), primaryStyle);
        var ppgCond = BuildPpgCondition(ppgPrior, ppgNoiseSlice, downControls);

        var ppgHidden = rt.ExecuteConditioned(_samplerChildren[0], ppgNoiseSlice, ppgCond, flush: true);
        var ppgLatent = rt.Execute(_samplerChildren[1], ppgHidden, flush: true);

        int refLen = ppgLatent.Frames;
        var secondaryStyle = RepeatVector(_styleNeutral, refLen);
        var refInput = Sequence.ConcatChannels(ppgLatent, RepeatVector(_defaultSecondaryStyle, refLen), secondaryStyle);
        var refLatent = rt.ExecuteConditioned(_refinementConditional, refInput, refInput, flush: true);
        var refExpanded = TailHoldExtend(rt.Execute(_refinementUpsample, refLatent, flush: true), totalFrames, trim: false);
        var refined = rt.Execute(_refinementChannelAffine, refExpanded, flush: true);

        int timbreLen = Math.Min(refLatent.Frames, ppgHidden.Frames);
        var refLatentSlice = refLatent.Frames == timbreLen ? refLatent : refLatent.SliceFrames(0, timbreLen);
        var ppgHiddenSlice = ppgHidden.Frames == timbreLen ? ppgHidden : ppgHidden.SliceFrames(0, timbreLen);
        var timbreNoiseSlice = timbreNoise.Frames == timbreLen ? timbreNoise : timbreNoise.SliceFrames(0, timbreLen);

        var (timbreData, timbreCond) = BuildTimbreCondition(refLatentSlice, timbreNoiseSlice, ppgHiddenSlice);
        var timbreHidden = rt.ExecuteConditioned(_samplerChildren[4], timbreData, timbreCond, flush: true);
        var timbreLatent = rt.Execute(_samplerChildren[5], timbreHidden, flush: true);
        var decoded = TailHoldExtend(rt.Execute(_decoder, timbreLatent, flush: true), totalFrames, trim: false);
        decoded = rt.Execute(_decodedAffine, decoded, flush: true);

        int specLen = Math.Min(refined.Frames, decoded.Frames);
        var refinedSpec = refined.Frames == specLen ? refined : refined.SliceFrames(0, specLen);
        var decodedSpec = decoded.Frames == specLen ? decoded : decoded.SliceFrames(0, specLen);

        var spectral = rt.ExecuteConditioned(_spectralNetwork, refinedSpec, decodedSpec, flush: true);
        spectral = rt.Execute(_spectralHead, spectral, flush: true);

        int auxLen = Math.Min(refined.Frames, spectral.Frames);
        var refinedAux = refined.Frames == auxLen ? refined : refined.SliceFrames(0, auxLen);
        var spectralAux = spectral.Frames == auxLen ? spectral : spectral.SliceFrames(0, auxLen);

        var auxiliary = rt.ExecuteConditioned(_auxiliaryNetwork, refinedAux, spectralAux, flush: true);
        auxiliary = rt.Execute(_auxiliaryHead, auxiliary, flush: true);

        int outFrames = Math.Min(spectral.Frames, auxiliary.Frames);
        var normalized71 = AssembleNormalizedAcoustics(spectral.Values, auxiliary.Values, outFrames);
        var denorm71 = _acousticNormalizer.Denormalize(new Sequence(outFrames, 71, normalized71)).Values;

        var vocoder72 = InsertVocoderPitch(denorm71, rawHz, outFrames);
        return new Sequence(outFrames, 72, vocoder72);
    }

    private Sequence BuildPpgCondition(Sequence prior, Sequence noise, Sequence downControls)
    {
        int frames = prior.Frames;
        int width = _samplerPpgPrior + 2 * _samplerEmbedding + _ppgNoiseChannels + _samplerControls;
        var vals = new float[checked(frames * width)];

        var shapeEmb = new float[_samplerEmbedding];
        var intensityEmb = new float[_samplerEmbedding];
        WriteSinusoidalEmbedding(DefaultShape, shapeEmb);
        WriteSinusoidalEmbedding(DefaultIntensity, intensityEmb);

        for (int f = 0; f < frames; f++)
        {
            int dst = f * width;
            prior.FrameReadOnly(f).CopyTo(vals.AsSpan(dst, _samplerPpgPrior));
            dst += _samplerPpgPrior;
            shapeEmb.CopyTo(vals.AsSpan(dst, _samplerEmbedding));
            dst += _samplerEmbedding;
            intensityEmb.CopyTo(vals.AsSpan(dst, _samplerEmbedding));
            dst += _samplerEmbedding;
            noise.FrameReadOnly(f).CopyTo(vals.AsSpan(dst, _ppgNoiseChannels));
            dst += _ppgNoiseChannels;
            downControls.FrameReadOnly(f).CopyTo(vals.AsSpan(dst, _samplerControls));
        }
        return new Sequence(frames, width, vals);
    }

    private (Sequence Data, Sequence Condition) BuildTimbreCondition(Sequence prior, Sequence noise, Sequence ppgHidden)
    {
        int frames = prior.Frames;
        int dataW = _timbreNoiseChannels + _samplerPpgHidden;
        int condW = _samplerTimbrePrior + _samplerEmbedding + _timbreNoiseChannels;
        var dataVals = new float[checked(frames * dataW)];
        var condVals = new float[checked(frames * condW)];

        var shapeEmb = new float[_samplerEmbedding];
        WriteSinusoidalEmbedding(DefaultShape, shapeEmb);

        for (int f = 0; f < frames; f++)
        {
            int dOff = f * dataW;
            noise.FrameReadOnly(f).CopyTo(dataVals.AsSpan(dOff, _timbreNoiseChannels));
            ppgHidden.FrameReadOnly(f).CopyTo(dataVals.AsSpan(dOff + _timbreNoiseChannels, _samplerPpgHidden));

            int cOff = f * condW;
            prior.FrameReadOnly(f).CopyTo(condVals.AsSpan(cOff, _samplerTimbrePrior));
            cOff += _samplerTimbrePrior;
            shapeEmb.CopyTo(condVals.AsSpan(cOff, _samplerEmbedding));
            cOff += _samplerEmbedding;
            noise.FrameReadOnly(f).CopyTo(condVals.AsSpan(cOff, _timbreNoiseChannels));
        }

        return (new Sequence(frames, dataW, dataVals), new Sequence(frames, condW, condVals));
    }

    private void WriteSinusoidalEmbedding(float value, Span<float> target)
    {
        int half = _samplerEmbedding / 2;
        float scaled = value * _samplerEmbeddingScale;
        for (int i = 0; i < half; i++)
        {
            float divisor = MathF.Pow(10000.0f, (i * 2) / (float)_samplerEmbedding);
            var (sin, cos) = MathF.SinCos(scaled / divisor);
            target[i] = sin;
            target[i + half] = cos;
        }
    }

    private Sequence GenerateLowRateNoise(
        IReadOnlyList<PhraseNoteInput> notes,
        int[] noteFrameCounts,
        string[] phoneTokens,
        int[] phoneDurs,
        int totalFrames,
        int width,
        string salt)
    {
        var noteSeeds = new uint[notes.Count];
        var noteSeedSrc = new SeedSource(noteSeeds, noteFrameCounts);
        var textSeedSrc = SeedSource.FromContext(phoneTokens, phoneDurs, salt, 0);

        int lowFrames = totalFrames / _stride;
        var output = new float[checked(lowFrames * width)];
        var rng = new Mt19937NormalNoise(5489u);
        uint curNote = 0;
        uint curText = 0;
        int outPos = 0;

        for (int f = 0; f < totalFrames; f++)
        {
            uint? ne = noteSeedSrc.NextEvent();
            uint? te = textSeedSrc.NextEvent();
            if (ne.HasValue) curNote = ne.Value;
            if (te.HasValue) curText = te.Value;
            if (ne.HasValue || te.HasValue)
                rng.ReseedDiscardSpare(curNote ^ curText);

            bool retain = (f % _stride) == (_stride - 1);
            for (int c = 0; c < width; c++)
            {
                float sample = rng.NextSample();
                if (retain && outPos < output.Length)
                    output[outPos++] = sample;
            }
        }
        return new Sequence(lowFrames, width, output);
    }

    private static float[] BuildPhoneImpulses(
        IReadOnlyList<TimedPhone> phones,
        int totalFrames,
        double[]? impulseValues,
        float[]? impulsePositions)
    {
        var values = new float[totalFrames];
        if (impulseValues is null || impulsePositions is null)
            return values;

        int start = 0;
        int count = Math.Min(phones.Count, Math.Min(impulseValues.Length, impulsePositions.Length));
        for (int i = 0; i < count; i++)
        {
            int frames = phones[i].Frames;
            if (frames > 0 && double.IsFinite(impulseValues[i]) && float.IsFinite(impulsePositions[i]))
            {
                double pos = Math.Clamp(impulsePositions[i], 0.0, 1.0);
                int offset = Math.Min((int)Math.Round(frames * pos, MidpointRounding.AwayFromZero), frames - 1);
                values[start + offset] = (float)impulseValues[i];
            }
            start += frames;
        }
        return values;
    }

    private static float[] BuildPitchEmbedding(float[] normalizedPitch, int channels)
    {
        var output = new float[checked(normalizedPitch.Length * channels)];
        float chF = channels;
        for (int f = 0; f < normalizedPitch.Length; f++)
        {
            float p = normalizedPitch[f];
            int rowOff = f * channels;
            for (int c = 0; c < channels; c++)
            {
                float phase = (p - (c - 1.0f) / chF) * MathF.Tau;
                output[rowOff + c] = MathF.Cos(phase) * 0.5f + 0.5f;
            }
        }
        return output;
    }

    private static Sequence RepeatVector(float[] vector, int frames)
    {
        int ch = vector.Length;
        var vals = new float[checked(frames * ch)];
        for (int f = 0; f < frames; f++)
            Array.Copy(vector, 0, vals, f * ch, ch);
        return new Sequence(frames, ch, vals);
    }

    private static Sequence TailHoldExtend(Sequence rows, int targetFrames, bool trim)
    {
        if (rows.Frames == targetFrames)
            return rows;
        if (rows.Frames > targetFrames)
        {
            if (!trim)
                throw new VoiceException("SV2 Timbre upsampler exceeded source timeline.");
            return rows.SliceFrames(0, targetFrames);
        }
        if (rows.Frames == 0)
            throw new VoiceException("SV2 Timbre upsampler produced zero frames.");

        int ch = rows.Channels;
        var extended = new float[checked(targetFrames * ch)];
        Array.Copy(rows.Values, 0, extended, 0, rows.Values.Length);
        ReadOnlySpan<float> last = rows.FrameReadOnly(rows.Frames - 1);
        for (int f = rows.Frames; f < targetFrames; f++)
            last.CopyTo(extended.AsSpan(f * ch, ch));
        return new Sequence(targetFrames, ch, extended);
    }

    private static float[] AssembleNormalizedAcoustics(float[] spectral64, float[] auxiliary7, int frames)
    {
        var output = new float[checked(frames * 71)];
        for (int f = 0; f < frames; f++)
        {
            int dst = f * 71;
            int sOff = f * 64;
            int aOff = f * 7;
            output[dst + 0] = auxiliary7[aOff + 0];
            output[dst + 1] = auxiliary7[aOff + 1];
            Array.Copy(spectral64, sOff, output, dst + 2, 64);
            Array.Copy(auxiliary7, aOff + 2, output, dst + 66, 5);
        }
        return output;
    }

    private static float[] InsertVocoderPitch(float[] acoustics71, float[] pitchHz, int frames)
    {
        var output = new float[checked(frames * 72)];
        for (int f = 0; f < frames; f++)
        {
            int dst = f * 72;
            int src = f * 71;
            output[dst + 0] = acoustics71[src + 0];
            output[dst + 1] = pitchHz[f];
            Array.Copy(acoustics71, src + 1, output, dst + 2, 70);
        }
        return output;
    }

    private static float[] GetFloatVector(PreparedTree tree, int nodeIndex)
    {
        if (tree.Modules[nodeIndex] is TensorModule { Tensor: TensorStorage.FloatVector fv })
            return fv.Values;
        throw new VoiceException($"Node {nodeIndex} is not a FloatVector tensor.");
    }

    private static RangeNormalizerLayer GetRangeNormalizer(PreparedTree tree, int nodeIndex)
    {
        if (tree.Modules[nodeIndex] is RangeNormalizerModule rnm)
            return rnm.Layer;
        throw new VoiceException($"Node {nodeIndex} is not a RangeNormalizer module.");
    }
}

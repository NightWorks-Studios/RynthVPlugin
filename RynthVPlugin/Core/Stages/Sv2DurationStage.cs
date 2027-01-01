using System.Buffers.Binary;
using RynthVPlugin.Core.Inference;
using RynthVPlugin.Core.Voice;

namespace RynthVPlugin.Core.Stages;

/// <summary>
/// Output of SV2 and SV2-compatible duration prediction, including impulse values/positions for SV2 Timbre.
/// </summary>
public sealed class Sv2DurationResult
{
    public required List<PhoneFeatureEntry> Phones { get; init; }
    public required float[] Scalars { get; init; }
    public required double[] ImpulseValues { get; init; }
    public required float[] ImpulsePositions { get; init; }
    public required DurationPrediction Duration { get; init; }
}

public sealed record PhoneFeatureEntry(
    ResolvedPhone Resolved,
    int LeftIndex,
    int RightIndex,
    float Pitch,
    float Duration,
    int RecordIndex);

/// <summary>
/// SV2 (model-version 2) Duration stage (exact port of stages/duration/*).
/// </summary>
public sealed class Sv2DurationStage
{
    public static readonly byte[] RootTypeId =
    [
        0xa0, 0xeb, 0x6b, 0x03, 0xbb, 0xf1, 0x14, 0xa8, 0xbd, 0xcb, 0x9b, 0xe3, 0x75, 0x87, 0xce, 0xe8
    ];

    public static readonly byte[] FrontendTypeId =
    [
        0x94, 0xe2, 0xba, 0x14, 0x8e, 0xe1, 0xf6, 0x8d, 0x07, 0x43, 0x4d, 0xcb, 0xf5, 0xa4, 0x04, 0xab
    ];

    private readonly PreparedTree _tree;
    private readonly int[] _children;
    private readonly int _langWidth;
    private readonly int _phoneWidth;
    private readonly int _posWidth;
    private readonly int _durWidth;
    private readonly int _pitchWidth;
    private readonly int _impulseValueBins;
    private readonly int _impulsePosBins;
    private readonly float[] _constant;
    private readonly float[] _identityBias;

    public PhoneSet UnifiedPhoneSet => _tree.UnifiedPhoneSet
        ?? throw new VoiceException("SV2 Duration model missing multiphone PhoneSet.");
    public IReadOnlyList<PhoneSet> LanguagePhoneSets => _tree.LanguagePhoneSets;

    public Sv2DurationStage(PreparedTree tree, ulong identity)
    {
        _tree = tree;
        var root = _tree.RawNodes[_tree.Root];
        if (!root.TypeId.SequenceEqual(RootTypeId) || root.Children.Length != 14)
            throw new VoiceException("Invalid SV2 Duration root node (expected 14 children).");
        if (root.Payload.Length != 16)
            throw new VoiceException("SV2 Duration root payload must be 16 bytes (8 u16 fields).");

        _children = root.Children;
        ushort[] fields = new ushort[8];
        for (int i = 0; i < 8; i++)
            fields[i] = BinaryPrimitives.ReadUInt16LittleEndian(root.Payload.Slice(i * 2, 2));

        _langWidth = fields[0];
        _phoneWidth = fields[1];
        _posWidth = fields[2];
        _durWidth = fields[3];
        _pitchWidth = fields[4];
        _impulseValueBins = fields[6];
        _impulsePosBins = fields[7];

        if (_tree.Modules[_children[1]] is not TensorModule { Tensor: TensorStorage.FloatVector cv })
            throw new VoiceException("SV2 Duration child 1 is not a FloatVector constant.");
        _constant = cv.Values;

        // Expand 64-bit identity MSB-first through child 6
        var idBits = new float[64];
        for (int i = 0; i < 64; i++)
            idBits[i] = ((identity >> (63 - i)) & 1UL) != 0 ? 1.0f : 0.0f;

        var rt = _tree.CreateRuntime();
        var biasSeq = rt.Execute(_children[6], new Sequence(1, 64, idBits), flush: true);
        _identityBias = biasSeq.Values;
    }

    public Sv2DurationResult Predict(IReadOnlyList<PhraseNoteInput> notes)
    {
        var phones = PrepareExplicit(_tree, FrontendTypeId, notes);
        if (phones.Count == 0)
        {
            return new Sv2DurationResult
            {
                Phones = phones,
                Scalars = [],
                ImpulseValues = [],
                ImpulsePositions = [],
                Duration = new DurationPrediction([], new double[notes.Count], 0)
            };
        }

        var features = EncodeFeatures(_tree, _children, _constant, _phoneWidth, _langWidth, _posWidth, _durWidth, _pitchWidth, phones);
        int width = _identityBias.Length;
        var rt = _tree.CreateRuntime();
        var encoded = rt.Execute(_children[5], features, flush: true);
        for (int f = 0; f < encoded.Frames; f++)
        {
            Span<float> row = encoded.Frame(f);
            for (int c = 0; c < width; c++)
                row[c] += _identityBias[c];
        }

        var ctxList = _tree.RawNodes[_children[7]].Children;
        foreach (int ctxNode in ctxList)
        {
            encoded = Sv2ContextEncoder.EncodeBlock(_tree, ctxNode, encoded);
        }

        // Deterministic default scalar head (children[8])
        rt.Reset();
        var scalarSeq = rt.Execute(_children[8], encoded, flush: true);
        float[] scalars = scalarSeq.Values;

        // Project scalars back into context space (children[11]) + context residual
        rt.Reset();
        var headInput = rt.Execute(_children[11], new Sequence(phones.Count, 1, scalars), flush: true);
        headInput = Sv2ContextEncoder.Add(headInput, encoded);

        rt.Reset();
        var boundary = rt.Execute(_children[12], headInput, flush: true);
        rt.Reset();
        var transition = rt.Execute(_children[13], headInput, flush: true);

        double[] impulseValues = ComputeMaximumIndex(boundary.Values, _impulseValueBins, phones.Count);
        float[] impulsePositions = ComputeExpectedIndex(transition.Values, _impulsePosBins, phones.Count);

        var duration = Postprocess(_tree, FrontendTypeId, notes, scalars, phones, isSv2: true);
        return new Sv2DurationResult
        {
            Phones = phones,
            Scalars = scalars,
            ImpulseValues = impulseValues,
            ImpulsePositions = impulsePositions,
            Duration = duration
        };
    }

    internal static List<PhoneFeatureEntry> PrepareExplicit(
        PreparedTree tree,
        byte[] expectedFrontendType,
        IReadOnlyList<PhraseNoteInput> notes)
    {
        var root = tree.RawNodes[tree.Root];
        var feNode = tree.RawNodes[root.Children[0]];
        if (!feNode.TypeId.SequenceEqual(expectedFrontendType) || feNode.Children.Length != 4 || feNode.Payload.Length != 8)
            throw new VoiceException("Invalid SV2 Duration frontend node.");

        int low = BinaryPrimitives.ReadInt32LittleEndian(feNode.Payload[..4]);
        int high = BinaryPrimitives.ReadInt32LittleEndian(feNode.Payload.Slice(4, 4));
        if (tree.Modules[feNode.Children[2]] is not RangeNormalizerModule durNorm)
            throw new VoiceException("SV2 Duration frontend missing RangeNormalizer at child 2.");

        var unified = tree.UnifiedPhoneSet ?? throw new VoiceException("Missing multiphone PhoneSet.");
        var result = new List<PhoneFeatureEntry>();

        for (int noteIdx = 0; noteIdx < notes.Count; noteIdx++)
        {
            var note = notes[noteIdx];
            if (note.PhoneTokens.Length == 0) continue;

            double seconds = RoundedFrames(note.DurationSeconds / 0.005) * 0.005;
            float pitch = ((note.PitchMidi + note.PitchOffset) - low) / (float)(high - low);
            float durNormVal = durNorm.Layer.NormalizeScalar(0, (float)Math.Log(seconds + 0.01), clip: true);

            for (int p = 0; p < note.PhoneTokens.Length; p++)
            {
                var r = PhoneSet.ResolveExplicit(tree.LanguagePhoneSets, unified, note.Language, note.PhoneTokens[p]);
                result.Add(new PhoneFeatureEntry(
                    r,
                    p,
                    note.PhoneTokens.Length - p - 1,
                    pitch,
                    durNormVal,
                    noteIdx));
            }
        }
        return result;
    }

    internal static Sequence EncodeFeatures(
        PreparedTree tree,
        int[] children,
        float[] constant,
        int phoneWidth,
        int langWidth,
        int posWidth,
        int durWidth,
        int pitchWidth,
        IReadOnlyList<PhoneFeatureEntry> phones)
    {
        var phoneEmb = ((EmbeddingModule)tree.Modules[children[3]]).Layer;
        var langEmb = ((EmbeddingModule)tree.Modules[children[2]]).Layer;
        var posEmb = ((EmbeddingModule)tree.Modules[children[4]]).Layer;

        int featWidth = phoneWidth + langWidth + posWidth * 2 + durWidth + pitchWidth + constant.Length;
        var buf = new List<float>(phones.Count * featWidth);

        foreach (var ph in phones)
        {
            AppendSpan(buf, phoneEmb.Lookup(ph.Resolved.UnifiedIndex));
            AppendSpan(buf, langEmb.Lookup(ph.Resolved.LanguageIndex));
            AppendSpan(buf, posEmb.Lookup(Math.Min(ph.LeftIndex, 7)));
            AppendSpan(buf, posEmb.Lookup(Math.Min(ph.RightIndex, 7)));
            Sv2ContextEncoder.AppendSinusoidal(ph.Duration, durWidth, buf);
            Sv2ContextEncoder.AppendSinusoidal(ph.Pitch, pitchWidth, buf);
            buf.AddRange(constant);
        }

        return new Sequence(phones.Count, featWidth, buf.ToArray());
    }

    /// <summary>
    /// Default SV2 duration-logit bias (ln(0.8)) applied to obstruents (stop/affricate/fricative/aspirate)
    /// before per-record softmax (exact port of rynthvx stages/duration/frontend.rs).
    /// </summary>
    public const float ObstruentBias = -0.22314355f;

    public static float ToSv2AllocationScalar(float rawScalar) => rawScalar * 0.5f + 0.5f;

    public static bool IsObstruentClass(string? sourceClass)
        => sourceClass is "stop" or "affricate" or "fricative" or "aspirate";

    internal static DurationPrediction Postprocess(
        PreparedTree tree,
        byte[] expectedFrontendType,
        IReadOnlyList<PhraseNoteInput> notes,
        float[] rawScalars,
        IReadOnlyList<PhoneFeatureEntry> phoneFeatures,
        bool isSv2 = true)
    {
        var root = tree.RawNodes[tree.Root];
        var feNode = tree.RawNodes[root.Children[0]];
        if (!feNode.TypeId.SequenceEqual(expectedFrontendType) || feNode.Children.Length != 4)
            throw new VoiceException("Invalid SV2 Duration frontend node.");
        if (tree.Modules[feNode.Children[3]] is not RangeNormalizerModule outNorm)
            throw new VoiceException("SV2 Duration frontend missing output RangeNormalizer at child 3.");

        var transformed = new float[rawScalars.Length];
        for (int i = 0; i < rawScalars.Length; i++)
        {
            float scalar = isSv2 ? ToSv2AllocationScalar(rawScalars[i]) : rawScalars[i];
            float logit = outNorm.Layer.DenormalizeScalar(0, scalar);
            if (isSv2 && i < phoneFeatures.Count)
            {
                var pf = phoneFeatures[i];
                string tok = notes[pf.RecordIndex].PhoneTokens[pf.LeftIndex];
                if (tok != "sil" && IsObstruentClass(pf.Resolved.SourceClass))
                {
                    logit += ObstruentBias;
                }
            }
            transformed[i] = logit;
        }

        const double step = 0.005;
        var timed = new List<TimedPhone>(rawScalars.Length);
        var noteSeconds = new double[notes.Count];
        int cursor = 0;
        for (int noteIdx = 0; noteIdx < notes.Count; noteIdx++)
        {
            var note = notes[noteIdx];
            double totalFrames = RoundedFrames(note.DurationSeconds / step);
            noteSeconds[noteIdx] = totalFrames * step;
            int count = note.PhoneTokens.Length;
            if (count == 0) continue;

            var weights = new float[count];
            Array.Copy(transformed, cursor, weights, 0, count);
            SoftmaxOp.ExecuteInPlace(weights);

            double accumulated = 0.0;
            int prev = 0;
            for (int p = 0; p < count; p++)
            {
                var pf = phoneFeatures[cursor + p];
                accumulated += totalFrames * weights[p];
                int end = (int)(p + 1 == count ? totalFrames : RoundedFrames(accumulated));
                int frames = Math.Max(0, end - prev);
                prev = end;
                timed.Add(new TimedPhone(
                    noteIdx,
                    note.PhoneTokens[p],
                    pf.Resolved,
                    frames * step,
                    frames));
            }
            cursor += count;
        }

        // Apply boundary frame normalization (controls.rs::apply_frames with zero offsets)
        double secAcc = 0.0;
        int prevEnd = 0;
        for (int i = 0; i < timed.Count; i++)
        {
            secAcc += timed[i].DurationSeconds;
            double boundary = RoundedFrames(secAcc / step);
            int minimum = i == 0 ? 0 : prevEnd + 1;
            int end = Math.Max((int)Math.Max(boundary, 0.0), minimum);
            int frames = end - prevEnd;
            prevEnd = end;
            timed[i] = timed[i] with { Frames = frames };
        }
        return new DurationPrediction(timed.ToArray(), noteSeconds, prevEnd);
    }

    internal static double RoundedFrames(double value)
    {
        double bias = BitConverter.Int64BitsToDouble(0x3fdf_ffff_ffff_ffffL);
        return Math.Truncate(value + Math.CopySign(bias, value));
    }

    private static double[] ComputeMaximumIndex(float[] values, int bins, int frames)
    {
        var result = new double[frames];
        for (int f = 0; f < frames; f++)
        {
            int off = f * bins;
            int best = 0;
            for (int b = 1; b < bins; b++)
                if (values[off + b] > values[off + best]) best = b;
            result[f] = best / (double)(bins - 1);
        }
        return result;
    }

    private static float[] ComputeExpectedIndex(float[] values, int bins, int frames)
    {
        var result = new float[frames];
        var weights = new float[bins];
        for (int f = 0; f < frames; f++)
        {
            Array.Copy(values, f * bins, weights, 0, bins);
            SoftmaxOp.ExecuteInPlace(weights);
            float sum = 0.0f;
            for (int b = 0; b < bins; b++) sum += weights[b] * b;
            result[f] = sum / (bins - 1);
        }
        return result;
    }

    private static void AppendSpan(List<float> list, ReadOnlySpan<float> span)
    {
        for (int i = 0; i < span.Length; i++) list.Add(span[i]);
    }
}

/// <summary>
/// SV2-Compatible (model-version 1 in .dnni) Duration stage (exact port of stages/compatible_duration.rs).
/// </summary>
public sealed class CompatibleDurationStage
{
    public static readonly byte[] RootTypeId =
    [
        0x58, 0x3c, 0xe1, 0x32, 0x9c, 0xb9, 0x16, 0x54, 0x0a, 0xa0, 0x16, 0xe5, 0xcc, 0x96, 0xc1, 0x62
    ];

    public static readonly byte[] FrontendTypeId =
    [
        0x21, 0x11, 0x61, 0x7b, 0x6d, 0x9f, 0x86, 0x56, 0x1d, 0x5a, 0xa0, 0xbb, 0x63, 0x3b, 0x37, 0x10
    ];

    private readonly PreparedTree _tree;
    private readonly int[] _children;
    private readonly int _langWidth;
    private readonly int _phoneWidth;
    private readonly int _posWidth;
    private readonly int _durWidth;
    private readonly int _pitchWidth;
    private readonly float[] _constant;
    private readonly float[] _identityBias;

    public PhoneSet UnifiedPhoneSet => _tree.UnifiedPhoneSet
        ?? throw new VoiceException("Compatible Duration model missing multiphone PhoneSet.");
    public IReadOnlyList<PhoneSet> LanguagePhoneSets => _tree.LanguagePhoneSets;

    public CompatibleDurationStage(PreparedTree tree, ulong identity)
    {
        _tree = tree;
        var root = _tree.RawNodes[_tree.Root];
        if (!root.TypeId.SequenceEqual(RootTypeId) || root.Children.Length != 9)
            throw new VoiceException("Invalid SV2-Compatible Duration root node (expected 9 children).");
        if (root.Payload.Length != 12)
            throw new VoiceException("SV2-Compatible Duration payload must be 12 bytes (6 u16 fields).");

        _children = root.Children;
        _langWidth = BinaryPrimitives.ReadUInt16LittleEndian(root.Payload.Slice(0, 2));
        _phoneWidth = BinaryPrimitives.ReadUInt16LittleEndian(root.Payload.Slice(2, 2));
        _posWidth = BinaryPrimitives.ReadUInt16LittleEndian(root.Payload.Slice(4, 2));
        _durWidth = BinaryPrimitives.ReadUInt16LittleEndian(root.Payload.Slice(6, 2));
        _pitchWidth = BinaryPrimitives.ReadUInt16LittleEndian(root.Payload.Slice(8, 2));

        if (_tree.Modules[_children[1]] is not TensorModule { Tensor: TensorStorage.FloatVector cv })
            throw new VoiceException("SV2-Compatible Duration child 1 is not a FloatVector constant.");
        _constant = cv.Values;

        var idBits = new float[64];
        for (int i = 0; i < 64; i++)
            idBits[i] = ((identity >> (63 - i)) & 1UL) != 0 ? 1.0f : 0.0f;

        var rt = _tree.CreateRuntime();
        _identityBias = rt.Execute(_children[6], new Sequence(1, 64, idBits), flush: true).Values;
    }

    public DurationPrediction Predict(IReadOnlyList<PhraseNoteInput> notes)
    {
        var phones = Sv2DurationStage.PrepareExplicit(_tree, FrontendTypeId, notes);
        if (phones.Count == 0) return new DurationPrediction([], new double[notes.Count], 0);

        var features = Sv2DurationStage.EncodeFeatures(
            _tree, _children, _constant, _phoneWidth, _langWidth, _posWidth, _durWidth, _pitchWidth, phones);

        int width = _identityBias.Length;
        var rt = _tree.CreateRuntime();
        var encoded = rt.Execute(_children[5], features, flush: true);
        for (int f = 0; f < encoded.Frames; f++)
        {
            Span<float> row = encoded.Frame(f);
            for (int c = 0; c < width; c++)
                row[c] += _identityBias[c];
        }

        foreach (int ctxNode in _tree.RawNodes[_children[7]].Children)
        {
            encoded = Sv2ContextEncoder.EncodeBlock(_tree, ctxNode, encoded);
        }

        rt.Reset();
        var scalars = rt.Execute(_children[8], encoded, flush: true).Values;
        return Sv2DurationStage.Postprocess(_tree, FrontendTypeId, notes, scalars, phones, isSv2: false);
    }
}

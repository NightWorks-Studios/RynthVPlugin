using System.Buffers.Binary;
using System.Text;
using RynthVPlugin.Core.Inference;
using RynthVPlugin.Core.Voice;

namespace RynthVPlugin.Core.Stages;

/// <summary>
/// Shared SV2 note frontend, vocal-mode style basis, and 10-child note/phone FeatureNetwork
/// (exact port of stages/f0/frontend.rs, stages/f0/style.rs, and stages/f0/features/*).
/// Used identically by both SV2 F0 and SV2 Timbre stages.
/// </summary>
public sealed class Sv2NoteFrontend
{
    public static readonly byte[] TypeId =
    [
        0xc8, 0x66, 0x33, 0x90, 0x32, 0x8f, 0xfd, 0xad, 0x9d, 0x6a, 0x2c, 0xd8, 0x16, 0x42, 0x63, 0x22
    ];

    public double FrameSeconds { get; }
    public string[] Tags { get; }
    public int Width => 5 + Tags.Length;
    public int NormalizerNode { get; }
    public int PitchNormalizerNode { get; }

    private Sv2NoteFrontend(double frameSeconds, string[] tags, int normalizerNode, int pitchNormalizerNode)
    {
        FrameSeconds = frameSeconds;
        Tags = tags;
        NormalizerNode = normalizerNode;
        PitchNormalizerNode = pitchNormalizerNode;
    }

    public static Sv2NoteFrontend Prepare(PreparedTree tree, int nodeIndex)
    {
        var node = tree.RawNodes[nodeIndex];
        if (!node.TypeId.SequenceEqual(TypeId) || node.Children.Length != 4)
            throw new VoiceException("Invalid SV2 NoteFrontend node.");
        ReadOnlySpan<byte> payload = node.Payload;
        if (payload.Length < 14)
            throw new VoiceException("SV2 NoteFrontend payload is truncated.");

        double frameSeconds = BitConverter.Int64BitsToDouble(BinaryPrimitives.ReadInt64LittleEndian(payload[..8]));
        int width = BinaryPrimitives.ReadUInt16LittleEndian(payload.Slice(8, 2));
        int baseWidth = BinaryPrimitives.ReadUInt16LittleEndian(payload.Slice(10, 2));
        int count = BinaryPrimitives.ReadUInt16LittleEndian(payload.Slice(12, 2));
        if (!double.IsFinite(frameSeconds) || frameSeconds <= 0.0 || baseWidth != 5 || width != baseWidth + count || payload.Length != 14 + count * 4)
            throw new VoiceException("Invalid SV2 NoteFrontend configuration.");

        var tags = new string[count];
        for (int i = 0; i < count; i++)
        {
            ReadOnlySpan<byte> chunk = payload.Slice(14 + i * 4, 4);
            int len = chunk.IndexOf((byte)0);
            if (len < 0) len = 4;
            tags[i] = Encoding.UTF8.GetString(chunk[..len]);
        }
        return new Sv2NoteFrontend(frameSeconds, tags, node.Children[2], node.Children[3]);
    }

    public static int RoundedFrames(double value)
    {
        double bias = BitConverter.Int64BitsToDouble(0x3fdf_ffff_ffff_ffffL);
        return (int)Math.Truncate(Math.Max(0.0, value) + bias);
    }

    public (float[] Values, int[] FrameCounts, uint[] FramePositions) Encode(
        IReadOnlyList<PhraseNoteInput> notes,
        ReadOnlySpan<float> transpose)
    {
        int w = Width;
        var values = new float[checked(notes.Count * w)];
        var frameCounts = new int[notes.Count];
        var positions = new List<uint>();

        for (int i = 0; i < notes.Count; i++)
        {
            var note = notes[i];
            int count = RoundedFrames(note.DurationSeconds / FrameSeconds);
            double durSec = count * FrameSeconds;
            float pitch = note.PitchMidi + note.PitchOffset + transpose[i];

            int off = i * w;
            bool isSilence = note.PhoneTokens.Length == 1
                && (note.Kind == 1 || note.PhoneTokens[0] is "br" or "sil" or "pau");
            values[off + 0] = isSilence ? 1.0f : 0.0f;
            values[off + 1] = note.Kind == 2 ? 1.0f : 0.0f;
            values[off + 2] = pitch;
            values[off + 3] = (float)Math.Log(Math.Min(durSec + 0.001, 5.0));
            values[off + 4] = 0.0f; // flag

            frameCounts[i] = count;
            for (int f = 0; f < count; f++) positions.Add((uint)f);
        }

        return (values, frameCounts, positions.ToArray());
    }
}

public sealed class Sv2StyleBasis
{
    private static readonly byte[] StyleTypeId =
    [
        0x04, 0x12, 0x46, 0xa2, 0xe5, 0x5c, 0xb3, 0x12, 0x2b, 0xb6, 0xb8, 0x27, 0x1c, 0x2a, 0x10, 0xff
    ];

    private static readonly byte[] ListTypeId =
    [
        0x48, 0xe2, 0xd2, 0x83, 0xee, 0xc6, 0x08, 0x1c, 0xb5, 0x6f, 0x7f, 0xb7, 0x9b, 0x51, 0xb9, 0xc3
    ];

    public string[] Names { get; }
    public int Dimensions { get; }
    public float[] BaseVector { get; }
    public float[][] Offsets { get; }

    private Sv2StyleBasis(string[] names, float[] baseVector, float[][] offsets)
    {
        Names = names;
        Dimensions = baseVector.Length;
        BaseVector = baseVector;
        Offsets = offsets;
    }

    public static Sv2StyleBasis Prepare(PreparedTree tree, int nodeIndex)
    {
        var node = tree.RawNodes[nodeIndex];
        if (!node.TypeId.SequenceEqual(StyleTypeId) || node.Children.Length != 2)
            throw new VoiceException("Invalid SV2 StyleBasis node.");
        ReadOnlySpan<byte> payload = node.Payload;
        int off = 0;
        int count = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(payload.Slice(off, 4)));
        off += 4;
        var names = new string[count];
        for (int i = 0; i < count; i++)
        {
            int len = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(payload.Slice(off, 4)));
            off += 4;
            names[i] = Encoding.UTF8.GetString(payload.Slice(off, len));
            off += len;
        }

        var listNode = tree.RawNodes[node.Children[0]];
        if (!listNode.TypeId.SequenceEqual(ListTypeId) || listNode.Children.Length != count + 1)
            throw new VoiceException("SV2 StyleBasis vector list mismatch.");

        float[] GetVec(int idx) => tree.Modules[idx] is TensorModule { Tensor: TensorStorage.FloatVector fv }
            ? fv.Values
            : throw new VoiceException("SV2 StyleBasis child is not a FloatVector.");

        float[] baseVec = GetVec(listNode.Children[0]);
        var offsets = new float[count][];
        for (int i = 0; i < count; i++) offsets[i] = GetVec(listNode.Children[i + 1]);
        return new Sv2StyleBasis(names, baseVec, offsets);
    }

    public Sequence NeutralFrames(int frames)
    {
        var outVals = new float[checked(frames * Dimensions)];
        for (int f = 0; f < frames; f++)
            BaseVector.CopyTo(outVals, f * Dimensions);
        return new Sequence(frames, Dimensions, outVals);
    }
}

public sealed record Sv2FeatureConfig(
    int StyleChannels,
    int ConditionChannels,
    int PhoneEmbChannels,
    int LangEmbChannels,
    int NoteChannels,
    int PhoneChannels,
    int PositionChannels,
    int FrameChannels);

public sealed record Sv2FeatureEncoding(
    int NoteCount,
    int NoteChannels,
    float[] Notes,
    int PhoneCount,
    int PhoneChannels,
    float[] Phones);

public sealed record Sv2ExpandedFeatures(
    int Frames,
    int FullWidth,
    float[] Full,
    int SecondWidth,
    float[] Second);

public sealed record Sv2FrameConditioning(
    int Frames,
    Sequence? Pointwise,
    Sequence Convolutional);

public sealed class Sv2FeatureNetwork
{
    public static readonly byte[] FeatureTypeId =
    [
        0xc9, 0x73, 0x5a, 0xd3, 0xe2, 0x78, 0x74, 0xcf, 0x5f, 0x28, 0x2c, 0x5f, 0xdf, 0x8e, 0xff, 0x6a
    ];

    public static readonly byte[] EmptySlotTypeId =
    [
        0xd8, 0x9e, 0x1b, 0x8a, 0x6c, 0x01, 0xd9, 0x3d, 0x18, 0xa8, 0xd1, 0xa7, 0x40, 0x1e, 0x1c, 0x0e
    ];

    private readonly PreparedTree _tree;
    private readonly int[] _children;
    private readonly int _noteInputChannels;
    private readonly EmbeddingLayer _phoneEmb;
    private readonly EmbeddingLayer _langEmb;

    public Sv2FeatureConfig Config { get; }

    private Sv2FeatureNetwork(
        PreparedTree tree,
        int[] children,
        Sv2FeatureConfig config,
        int noteInputChannels,
        EmbeddingLayer phoneEmb,
        EmbeddingLayer langEmb)
    {
        _tree = tree;
        _children = children;
        Config = config;
        _noteInputChannels = noteInputChannels;
        _phoneEmb = phoneEmb;
        _langEmb = langEmb;
    }

    public static bool IsEmptySlot(PreparedTree tree, int nodeIndex)
    {
        var node = tree.RawNodes[nodeIndex];
        return node.TypeId.SequenceEqual(EmptySlotTypeId);
    }

    public static Sv2FeatureNetwork Prepare(PreparedTree tree, int nodeIndex)
    {
        var node = tree.RawNodes[nodeIndex];
        if (!node.TypeId.SequenceEqual(FeatureTypeId) || node.Children.Length != 10 || node.Payload.Length != 16)
            throw new VoiceException("Invalid SV2 FeatureNetwork node.");

        var w = new int[8];
        for (int i = 0; i < 8; i++)
            w[i] = BinaryPrimitives.ReadUInt16LittleEndian(node.Payload.Slice(i * 2, 2));

        var cfg = new Sv2FeatureConfig(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
        var phoneEmb = ((EmbeddingModule)tree.Modules[node.Children[0]]).Layer;
        var langEmb = ((EmbeddingModule)tree.Modules[node.Children[1]]).Layer;
        var noteProj = ((AffineModule)tree.Modules[node.Children[2]]).Layer;

        return new Sv2FeatureNetwork(tree, node.Children, cfg, noteProj.InputChannels, phoneEmb, langEmb);
    }

    public Sv2FeatureEncoding Encode(
        float[] normalizedNotes,
        float[]? stylePerNote,
        int[] phoneToNote,
        int[] phoneIds,
        int[] langIds)
    {
        int noteCount = normalizedNotes.Length / _noteInputChannels;
        int phoneCount = phoneToNote.Length;
        int noteCh = Config.NoteChannels;
        int phoneCh = Config.PhoneChannels;

        var rt = _tree.CreateRuntime();
        Sequence? styleProj = null;
        if (Config.StyleChannels > 0 && stylePerNote is not null)
        {
            styleProj = rt.Execute(_children[3], new Sequence(noteCount, Config.StyleChannels, stylePerNote), flush: true);
            rt.Reset();
        }

        var projected = rt.Execute(_children[2], new Sequence(noteCount, _noteInputChannels, normalizedNotes), flush: true);
        var notesSeq = projected.Clone();
        if (styleProj is not null)
        {
            for (int i = 0; i < notesSeq.Values.Length; i++)
                notesSeq.Values[i] += styleProj.Values[i];
        }

        foreach (int ctxNode in _tree.RawNodes[_children[5]].Children)
        {
            notesSeq = Sv2ContextEncoder.EncodeBlock(_tree, ctxNode, notesSeq);
        }
        for (int i = 0; i < notesSeq.Values.Length; i++)
            notesSeq.Values[i] += projected.Values[i];

        int pEmbW = _phoneEmb.Features;
        int lEmbW = _langEmb.Features;
        int combW = pEmbW + lEmbW + noteCh;
        var combVals = new float[checked(phoneCount * combW)];

        for (int i = 0; i < phoneCount; i++)
        {
            int dstOff = i * combW;
            _phoneEmb.Lookup(phoneIds[i]).CopyTo(combVals.AsSpan(dstOff, pEmbW));
            _langEmb.Lookup(langIds[i]).CopyTo(combVals.AsSpan(dstOff + pEmbW, lEmbW));
            int nIdx = phoneToNote[i];
            notesSeq.FrameReadOnly(nIdx).CopyTo(combVals.AsSpan(dstOff + pEmbW + lEmbW, noteCh));
        }

        rt.Reset();
        var phonesSeq = rt.Execute(_children[4], new Sequence(phoneCount, combW, combVals), flush: true);
        if (styleProj is not null)
        {
            for (int i = 0; i < phoneCount; i++)
            {
                Span<float> pRow = phonesSeq.Frame(i);
                ReadOnlySpan<float> sRow = styleProj.FrameReadOnly(phoneToNote[i]);
                for (int c = 0; c < phoneCh; c++) pRow[c] += sRow[c];
            }
        }

        foreach (int ctxNode in _tree.RawNodes[_children[6]].Children)
        {
            phonesSeq = Sv2ContextEncoder.EncodeBlock(_tree, ctxNode, phonesSeq);
        }

        return new Sv2FeatureEncoding(noteCount, noteCh, notesSeq.Values, phoneCount, phoneCh, phonesSeq.Values);
    }

    public Sv2ExpandedFeatures Expand(
        float[] normalizedNotes,
        float[]? stylePerNote,
        Sv2FeatureEncoding encoding,
        int[] noteDurations,
        uint[] notePositions,
        int[] phoneDurations,
        float[]? frameCondition = null)
    {
        int frames = 0;
        for (int i = 0; i < phoneDurations.Length; i++) frames += phoneDurations[i];

        int posCh = Config.PositionChannels;
        int secondWidth = encoding.PhoneChannels + posCh;
        int fullWidth = encoding.NoteChannels + _noteInputChannels + posCh + secondWidth + Config.StyleChannels + Config.ConditionChannels;

        var full = new float[checked(frames * fullWidth)];
        var second = new float[checked(frames * secondWidth)];

        int frame = 0;
        for (int u = 0; u < noteDurations.Length; u++)
        {
            int dur = noteDurations[u];
            for (int k = 0; k < dur; k++)
            {
                int rowOff = frame * fullWidth;
                int col = 0;
                Array.Copy(encoding.Notes, u * encoding.NoteChannels, full, rowOff + col, encoding.NoteChannels);
                col += encoding.NoteChannels;
                Array.Copy(normalizedNotes, u * _noteInputChannels, full, rowOff + col, _noteInputChannels);
                col += _noteInputChannels;
                FillRaisedCosinePosition(full.AsSpan(rowOff + col, posCh), notePositions[frame], (uint)dur);
                col += posCh + secondWidth;
                if (stylePerNote is not null && Config.StyleChannels > 0)
                {
                    Array.Copy(stylePerNote, u * Config.StyleChannels, full, rowOff + col, Config.StyleChannels);
                }
                frame++;
            }
        }

        int secondOffset = encoding.NoteChannels + _noteInputChannels + posCh;
        frame = 0;
        for (int u = 0; u < phoneDurations.Length; u++)
        {
            int dur = phoneDurations[u];
            for (int pos = 0; pos < dur; pos++)
            {
                int sOff = frame * secondWidth;
                Array.Copy(encoding.Phones, u * encoding.PhoneChannels, second, sOff, encoding.PhoneChannels);
                FillRaisedCosinePosition(second.AsSpan(sOff + encoding.PhoneChannels, posCh), (uint)pos, (uint)dur);
                Array.Copy(second, sOff, full, frame * fullWidth + secondOffset, secondWidth);
                frame++;
            }
        }

        if (Config.ConditionChannels > 0)
        {
            if (frameCondition is null || frameCondition.Length != frames * Config.ConditionChannels)
                throw new VoiceException("SV2 FeatureNetwork frame condition missing or shape mismatch.");
            int condOff = fullWidth - Config.ConditionChannels;
            for (int f = 0; f < frames; f++)
            {
                Array.Copy(frameCondition, f * Config.ConditionChannels, full, f * fullWidth + condOff, Config.ConditionChannels);
            }
        }

        return new Sv2ExpandedFeatures(frames, fullWidth, full, secondWidth, second);
    }

    public Sv2FrameConditioning Project(Sv2ExpandedFeatures expanded)
    {
        var rt = _tree.CreateRuntime();
        var projected = rt.Execute(_children[7], new Sequence(expanded.Frames, expanded.FullWidth, expanded.Full), flush: true);

        Sequence? pointwise = null;
        if (!IsEmptySlot(_tree, _children[8]))
        {
            rt.Reset();
            pointwise = rt.Execute(_children[8], projected, flush: true);
        }

        rt.Reset();
        var conv = rt.Execute(_children[9], projected, flush: true);
        return new Sv2FrameConditioning(expanded.Frames, pointwise, conv);
    }

    private static void FillRaisedCosinePosition(Span<float> dst, uint position, uint duration)
    {
        float relative = duration > 1 ? position / (float)(duration - 1) : 0.5f;
        float channels = dst.Length;
        for (int c = 0; c < dst.Length; c++)
        {
            float phase = (relative - (c - 1.0f) / channels) * MathF.Tau;
            dst[c] = MathF.Cos(phase) * 0.5f + 0.5f;
        }
    }
}

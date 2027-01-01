using System.Buffers.Binary;
using RynthVPlugin.Core.Inference;
using RynthVPlugin.Core.Voice;

namespace RynthVPlugin.Core.Stages;

/// <summary>
/// Shared SV2 transformer context encoder &amp; windowed overlapping attention
/// (exact port of stages/duration/context.rs &amp; stages/duration/attention.rs, also used by SV2 F0).
/// </summary>
public static class Sv2ContextEncoder
{
    private static readonly byte[] StreamingEncoderTypeId =
    [
        0xe5, 0xac, 0xe7, 0x39, 0x6c, 0x2c, 0x56, 0x26, 0x6b, 0x76, 0xca, 0x93, 0xb6, 0x54, 0x62, 0xcc
    ];

    private static readonly byte[] DenseEncoderTypeId =
    [
        0x46, 0xd3, 0x17, 0x2c, 0x00, 0xf5, 0x24, 0x7e, 0xfa, 0x34, 0x42, 0x3a, 0x9a, 0x98, 0x99, 0xfa
    ];

    private static readonly byte[] WindowedAttentionTypeId =
    [
        0x6d, 0xb0, 0x2c, 0xd2, 0x46, 0xac, 0xe5, 0xc4, 0xfe, 0x03, 0x48, 0x76, 0x37, 0x9d, 0xe3, 0x2f
    ];

    public static Sequence EncodeBlock(PreparedTree tree, int nodeIndex, Sequence input)
    {
        var node = tree.RawNodes[nodeIndex];
        ReadOnlySpan<byte> payload = node.Payload;
        bool flag = payload.Length switch
        {
            0 => true,
            1 => payload[0] != 0,
            _ => throw new VoiceException("Invalid SV2 context block payload length.")
        };

        if (node.TypeId.SequenceEqual(StreamingEncoderTypeId))
        {
            if (node.Children.Length != 4)
                throw new VoiceException("Streaming context block requires 4 children.");
            int attention = node.Children[0];
            int feedForward = node.Children[1];
            int firstNorm = node.Children[2];
            int secondNorm = node.Children[3];

            var attended = ExecuteWindowedAttention(tree, attention, input, cropInteriorQueries: flag);
            var residual1 = Add(input, attended);
            var rt = tree.CreateRuntime();
            var hidden = rt.Execute(firstNorm, residual1, flush: true);
            rt.Reset();
            var transformed = rt.Execute(feedForward, hidden, flush: true);
            var residual2 = Add(hidden, transformed);
            rt.Reset();
            return rt.Execute(secondNorm, residual2, flush: true);
        }

        if (node.TypeId.SequenceEqual(DenseEncoderTypeId))
        {
            if (node.Children.Length != 6)
                throw new VoiceException("Dense context block requires 6 children.");
            int attention = node.Children[0];
            int linearIn = node.Children[1];
            int linearOut = node.Children[2];
            int firstNorm = node.Children[3];
            int secondNorm = node.Children[4];
            int activation = node.Children[5];

            var rt = tree.CreateRuntime();
            if (flag)
            {
                var norm1 = rt.Execute(firstNorm, input, flush: true);
                rt.Reset();
                var attnPre = rt.Execute(attention, norm1, flush: true);
                var res1 = Add(input, attnPre);
                rt.Reset();
                var norm2 = rt.Execute(secondNorm, res1, flush: true);
                rt.Reset();
                var projPre = rt.Execute(linearIn, norm2, flush: true);
                rt.Reset();
                var actPre = rt.Execute(activation, projPre, flush: true);
                rt.Reset();
                var transPre = rt.Execute(linearOut, actPre, flush: true);
                return Add(res1, transPre);
            }
            var attended = rt.Execute(attention, input, flush: true);
            var residual1 = Add(input, attended);
            rt.Reset();
            var hidden = rt.Execute(firstNorm, residual1, flush: true);
            rt.Reset();
            var projected = rt.Execute(linearIn, hidden, flush: true);
            rt.Reset();
            var activated = rt.Execute(activation, projected, flush: true);
            rt.Reset();
            var transformed = rt.Execute(linearOut, activated, flush: true);
            var residual2 = Add(hidden, transformed);
            rt.Reset();
            return rt.Execute(secondNorm, residual2, flush: true);
        }

        throw new VoiceException($"Unsupported SV2 context block type {Convert.ToHexString(node.TypeId)}.");
    }

    public static Sequence ExecuteWindowedAttention(
        PreparedTree tree,
        int nodeIndex,
        Sequence input,
        bool cropInteriorQueries)
    {
        var node = tree.RawNodes[nodeIndex];
        if (!node.TypeId.SequenceEqual(WindowedAttentionTypeId) || node.Children.Length != 1)
            throw new VoiceException("Invalid SV2 windowed attention module.");
        ReadOnlySpan<byte> payload = node.Payload;
        if (payload.Length != 12)
            throw new VoiceException("Attention window requires 12 payload bytes.");
        uint flags = BinaryPrimitives.ReadUInt32LittleEndian(payload[..4]);
        if (flags != 1)
            throw new VoiceException($"Unsupported attention window flags 0x{flags:X}.");
        int winLength = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(payload.Slice(4, 4)));
        int hop = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(payload.Slice(8, 4)));
        if (hop <= 0 || hop > winLength / 2)
            throw new VoiceException("Invalid attention window length or hop.");

        int frames = input.Frames;
        int features = input.Channels;
        if (frames == 0) return Sequence.Empty(features);

        int attnNode = node.Children[0];
        var rt = tree.CreateRuntime();
        if (frames < winLength)
        {
            return rt.ExecuteMultiHeadAttention(attnNode, input, input, input);
        }

        int paddedFrames = checked(frames + (hop - frames % hop));
        int windowCount = (paddedFrames - winLength) / hop + 1;
        var winVals = new float[checked(winLength * features)];
        var padMask = new float[winLength];
        var outVals = new float[input.Values.Length];

        for (int index = 0; index < windowCount; index++)
        {
            int start = index * hop;
            int valid = Math.Min(frames - start, winLength);
            Array.Clear(winVals);
            Array.Copy(input.Values, start * features, winVals, 0, valid * features);
            Array.Clear(padMask, 0, valid);
            for (int k = valid; k < winLength; k++) padMask[k] = 1.0f;

            bool first = index == 0;
            bool last = index + 1 == windowCount;
            int queryStart = (cropInteriorQueries && !first && !last) ? (winLength / 2 - hop) : 0;
            int queryEnd = (cropInteriorQueries && !first && !last) ? (winLength / 2 + hop) : winLength;
            int queryFrames = queryEnd - queryStart;

            var winSeq = new Sequence(winLength, features, winVals);
            var querySlice = new float[queryFrames * features];
            Array.Copy(winVals, queryStart * features, querySlice, 0, querySlice.Length);
            var querySeq = new Sequence(queryFrames, features, querySlice);

            var rendered = rt.ExecuteMultiHeadAttention(
                attnNode,
                querySeq,
                winSeq,
                winSeq,
                window: winLength - hop,
                positionOffset: queryStart,
                keyPaddingMask: valid < winLength ? padMask : null);

            int localEnd = Math.Min(queryEnd, valid);
            for (int local = queryStart; local < localEnd; local++)
            {
                float weight = WindowWeight(winLength, hop, local, first, last);
                ReadOnlySpan<float> src = rendered.FrameReadOnly(local - queryStart);
                Span<float> dst = outVals.AsSpan((start + local) * features, features);
                for (int c = 0; c < features; c++)
                    dst[c] += src[c] * weight;
            }
        }

        return new Sequence(frames, features, outVals);
    }

    private static float WindowWeight(int length, int hop, int frame, bool first, bool last)
    {
        if (first && last) return 1.0f;
        int center = length / 2;
        if (frame < center)
        {
            if (first) return 1.0f;
            if (frame < center - hop) return 0.0f;
            return (frame - (center - hop)) / (float)hop;
        }
        if (last) return 1.0f;
        if (frame >= center + hop) return 0.0f;
        return 1.0f - (frame - center) / (float)hop;
    }

    public static Sequence Add(Sequence left, Sequence right)
    {
        if (left.Frames != right.Frames || left.Channels != right.Channels)
            throw new VoiceException($"Residual shape mismatch: ({left.Frames},{left.Channels}) vs ({right.Frames},{right.Channels}).");
        var outVals = new float[left.Values.Length];
        for (int i = 0; i < outVals.Length; i++)
            outVals[i] = left.Values[i] + right.Values[i];
        return new Sequence(left.Frames, left.Channels, outVals);
    }

    public static void AppendSinusoidal(float value, int width, List<float> output)
    {
        if (!float.IsFinite(value) || width < 2 || (width & 1) != 0)
            throw new VoiceException("Invalid SV2 sinusoidal feature parameters.");
        int start = output.Count;
        for (int i = 0; i < width; i++) output.Add(0.0f);
        int half = width / 2;
        for (int i = 0; i < half; i++)
        {
            float divisor = MathF.Pow(10000.0f, (2 * i) / (float)width);
            (float s, float c) = MathF.SinCos(value / divisor);
            output[start + i] = s;
            output[start + half + i] = c;
        }
    }
}

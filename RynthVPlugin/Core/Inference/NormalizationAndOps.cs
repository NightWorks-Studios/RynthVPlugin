using System.Buffers.Binary;
using RynthVPlugin.Core.Voice;

namespace RynthVPlugin.Core.Inference;

public sealed class EmbeddingLayer
{
    public int Entries { get; }
    public int Features { get; }
    public float[] TransposedValues { get; } // [Entries, Features]

    public EmbeddingLayer(DenseMatrix matrix)
    {
        // Input matrix is [Features, Entries]; transpose to [Entries, Features]
        Features = matrix.Rows;
        Entries = matrix.Columns;
        TransposedValues = new float[checked(Entries * Features)];
        for (int e = 0; e < Entries; e++)
        {
            for (int f = 0; f < Features; f++)
            {
                TransposedValues[e * Features + f] = matrix.Values[f * Entries + e];
            }
        }
    }

    public ReadOnlySpan<float> Lookup(int index)
    {
        int clamped = Math.Clamp(index, 0, Entries - 1);
        return TransposedValues.AsSpan(clamped * Features, Features);
    }

    public Sequence Execute(Sequence indices)
    {
        int total = indices.Values.Length;
        var outVals = new float[checked(total * Features)];
        for (int i = 0; i < total; i++)
        {
            float raw = indices.Values[i];
            if (!float.IsFinite(raw))
                throw new VoiceException("Embedding received non-finite index.");
            int entry = (int)Math.Clamp(MathF.Round(raw, MidpointRounding.AwayFromZero), 0.0f, (float)(Entries - 1));
            TransposedValues.AsSpan(entry * Features, Features).CopyTo(outVals.AsSpan(i * Features, Features));
        }
        return new Sequence(indices.Frames, indices.Channels * Features, outVals);
    }
}

public sealed class LayerNormLayer
{
    public float Epsilon { get; }
    public int Channels { get; }
    public bool Affine { get; }
    public float[]? Gain { get; }
    public float[]? Bias { get; }

    public LayerNormLayer(float epsilon, int channels, bool affine, float[]? gain, float[]? bias)
    {
        Epsilon = epsilon;
        Channels = channels;
        Affine = affine;
        Gain = gain;
        Bias = bias;
    }

    public static (float Epsilon, bool Affine, int Channels) ParseConfig(ReadOnlySpan<byte> payload)
    {
        if (payload.Length != 8 || payload[5] != 1)
            throw new VoiceException("Invalid LayerNormConfig payload.");
        float eps = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(payload[..4]));
        bool affine = payload[4] != 0;
        int ch = BinaryPrimitives.ReadUInt16LittleEndian(payload.Slice(6, 2));
        if (!float.IsFinite(eps) || eps < 0.0f || ch <= 0)
            throw new VoiceException("Invalid LayerNormConfig values.");
        return (eps, affine, ch);
    }

    public Sequence Execute(Sequence input)
    {
        if (input.Channels != Channels)
            throw new VoiceException("LayerNorm channel mismatch.");
        int ch = Channels;
        var outVals = new float[input.Values.Length];
        float invC = 1.0f / ch;
        int vectorEnd = ch & ~3;

        for (int f = 0; f < input.Frames; f++)
        {
            ReadOnlySpan<float> src = input.FrameReadOnly(f);
            Span<float> dst = outVals.AsSpan(f * ch, ch);

            float sum = 0.0f;
            float sq = 0.0f;
            for (int i = 0; i < ch; i++)
            {
                float v = src[i];
                sum += v;
                sq += v * v;
            }
            float mean = sum * invC;
            float std = MathF.Sqrt((sq * invC + Epsilon) - mean * mean);
            float invStd = 1.0f / std;

            for (int c = 0; c < ch; c++)
            {
                float centered = src[c] - mean;
                float val;
                if (c < vectorEnd)
                {
                    val = Gain is not null ? (Gain[c] * invStd) * centered : centered * invStd;
                }
                else
                {
                    float scaled = Gain is not null ? centered * Gain[c] : centered;
                    val = (c == vectorEnd && (ch & 1) != 0 && (Gain is not null || Bias is not null))
                        ? scaled / std
                        : scaled * invStd;
                }
                if (Bias is not null) val += Bias[c];
                dst[c] = val;
            }
        }
        return new Sequence(input.Frames, ch, outVals);
    }
}

public sealed class ChannelAffineLayer
{
    public float[] Gain { get; }
    public float[] Bias { get; }
    public int Channels => Gain.Length;

    public ChannelAffineLayer(float[] gain, float[] bias)
    {
        if (gain.Length == 0 || gain.Length != bias.Length)
            throw new VoiceException("ChannelAffine gain/bias mismatch.");
        Gain = gain;
        Bias = bias;
    }

    public Sequence Execute(Sequence input)
    {
        if (input.Channels != Channels)
            throw new VoiceException("ChannelAffine channel mismatch.");
        int ch = Channels;
        var outVals = new float[input.Values.Length];
        for (int f = 0; f < input.Frames; f++)
        {
            ReadOnlySpan<float> src = input.FrameReadOnly(f);
            Span<float> dst = outVals.AsSpan(f * ch, ch);
            for (int c = 0; c < ch; c++)
                dst[c] = src[c] * Gain[c] + Bias[c];
        }
        return new Sequence(input.Frames, ch, outVals);
    }
}

public sealed class StandardNormalizerLayer
{
    public float[] Mean { get; }
    public float[] Std { get; }
    public int Channels => Mean.Length;

    public StandardNormalizerLayer(float[] mean, float[] std)
    {
        if (mean.Length == 0 || mean.Length != std.Length)
            throw new VoiceException("StandardNormalizer length mismatch.");
        Mean = mean;
        Std = std;
    }

    public float NormalizeScalar(int ch, float value)
        => (value - Mean[ch]) / MathF.Max(Std[ch], 1e-5f);

    public float DenormalizeScalar(int ch, float value)
        => Mean[ch] + Std[ch] * value;

    public Sequence Normalize(Sequence input)
    {
        if (input.Channels != Channels)
            throw new VoiceException("StandardNormalizer channel mismatch.");
        int ch = Channels;
        var outVals = new float[input.Values.Length];
        for (int f = 0; f < input.Frames; f++)
        {
            ReadOnlySpan<float> src = input.FrameReadOnly(f);
            Span<float> dst = outVals.AsSpan(f * ch, ch);
            for (int c = 0; c < ch; c++) dst[c] = NormalizeScalar(c, src[c]);
        }
        return new Sequence(input.Frames, ch, outVals);
    }
}

public sealed class RangeNormalizerLayer
{
    public float[] Min { get; }
    public float[] Max { get; }
    public float OutMin { get; }
    public float OutMax { get; }
    public int Channels => Min.Length;

    public RangeNormalizerLayer(float[] min, float[] max, float[] bounds)
    {
        if (min.Length == 0 || min.Length != max.Length || bounds.Length != 2)
            throw new VoiceException("RangeNormalizer vector mismatch.");
        Min = min;
        Max = max;
        OutMin = bounds[0];
        OutMax = bounds[1];
    }

    public float NormalizeScalar(int ch, float value, bool clip)
    {
        float ratio = (value - Min[ch]) / ((Max[ch] - Min[ch]) + 1e-5f);
        if (clip)
        {
            ratio = ratio < -1.0f ? -1.0f : (ratio <= 1.0f ? ratio : 1.0f);
        }
        return (OutMax - OutMin) * ratio + OutMin;
    }

    public float DenormalizeScalar(int ch, float value)
        => ((Max[ch] - Min[ch]) * (value - OutMin)) / (OutMax - OutMin) + Min[ch];

    public Sequence Normalize(Sequence input, bool clip)
    {
        if (input.Channels != Channels)
            throw new VoiceException("RangeNormalizer channel mismatch.");
        int ch = Channels;
        var outVals = new float[input.Values.Length];
        for (int f = 0; f < input.Frames; f++)
        {
            ReadOnlySpan<float> src = input.FrameReadOnly(f);
            Span<float> dst = outVals.AsSpan(f * ch, ch);
            for (int c = 0; c < ch; c++) dst[c] = NormalizeScalar(c, src[c], clip);
        }
        return new Sequence(input.Frames, ch, outVals);
    }

    public Sequence Denormalize(Sequence input)
    {
        if (input.Channels != Channels)
            throw new VoiceException("RangeNormalizer channel mismatch.");
        int ch = Channels;
        var outVals = new float[input.Values.Length];
        for (int f = 0; f < input.Frames; f++)
        {
            ReadOnlySpan<float> src = input.FrameReadOnly(f);
            Span<float> dst = outVals.AsSpan(f * ch, ch);
            for (int c = 0; c < ch; c++) dst[c] = DenormalizeScalar(c, src[c]);
        }
        return new Sequence(input.Frames, ch, outVals);
    }
}

public static class SoftmaxOp
{
    public static void ExecuteInPlace(Span<float> values)
    {
        if (values.Length == 0) return;
        if (values.Length == 1) { values[0] = 1.0f; return; }

        float max = values[0];
        for (int i = 1; i < values.Length; i++)
            if (values[i] > max) max = values[i];

        float sum = 0.0f;
        for (int i = 0; i < values.Length; i++)
            sum += MathF.Exp(values[i] - max);

        if (sum == 0.0f)
        {
            float inv = 1.0f / values.Length;
            values.Fill(inv);
            return;
        }

        float normalizer = max + MathF.Log(sum);
        for (int i = 0; i < values.Length; i++)
            values[i] = MathF.Exp(values[i] - normalizer);
    }
}

public sealed class RelativeAttentionLayer
{
    private static readonly float MaskValue = BitConverter.UInt32BitsToSingle(0xD01502F9u);
    public float[]? RelKey { get; }   // [Entries, KeyHeadCh]
    public float[]? RelValue { get; } // [Entries, ValHeadCh]
    public int Entries { get; }
    public int KeyCh { get; }
    public int ValCh { get; }

    public RelativeAttentionLayer(DenseMatrix? relKey = null, DenseMatrix? relValue = null)
    {
        if (relKey is not null && relValue is not null)
        {
            Entries = relKey.Columns;
            KeyCh = relKey.Rows;
            ValCh = relValue.Rows;
            RelKey = new float[Entries * KeyCh];
            RelValue = new float[Entries * ValCh];
            for (int e = 0; e < Entries; e++)
            {
                for (int c = 0; c < KeyCh; c++) RelKey[e * KeyCh + c] = relKey.Values[c * Entries + e];
                for (int c = 0; c < ValCh; c++) RelValue[e * ValCh + c] = relValue.Values[c * Entries + e];
            }
        }
    }

    public Sequence Execute(Sequence q, Sequence k, Sequence v, int heads, int keyHeadCh, int valHeadCh,
        int? window = null, int positionOffset = 0, float[]? keyPaddingMask = null)
    {
        int qFrames = q.Frames;
        int kFrames = k.Frames;
        float scale = 1.0f / MathF.Sqrt(keyHeadCh);
        var outVals = new float[checked(qFrames * heads * valHeadCh)];
        var scores = new float[kFrames];

        for (int qi = 0; qi < qFrames; qi++)
        {
            for (int h = 0; h < heads; h++)
            {
                ReadOnlySpan<float> qVec = q.Values.AsSpan(qi * heads * keyHeadCh + h * keyHeadCh, keyHeadCh);
                for (int ki = 0; ki < kFrames; ki++)
                {
                    ReadOnlySpan<float> kVec = k.Values.AsSpan(ki * heads * keyHeadCh + h * keyHeadCh, keyHeadCh);
                    float dot = 0.0f;
                    for (int c = 0; c < keyHeadCh; c++) dot += qVec[c] * kVec[c];
                    float score = dot * scale;

                    if (keyPaddingMask is not null && keyPaddingMask[ki] > 0.5f)
                        score = MaskValue;
                    long dist = (long)qi + positionOffset - ki;
                    if (window is > 0 && Math.Abs(dist) > window.Value)
                        score = MaskValue;
                    if (RelKey is not null)
                    {
                        int pos = (int)Math.Clamp(dist + Entries / 2, 0, Entries - 1);
                        ReadOnlySpan<float> rk = RelKey.AsSpan(pos * KeyCh, KeyCh);
                        float rdot = 0.0f;
                        for (int c = 0; c < KeyCh; c++) rdot += qVec[c] * rk[c];
                        score += rdot;
                    }
                    scores[ki] = score;
                }

                SoftmaxOp.ExecuteInPlace(scores);

                Span<float> oVec = outVals.AsSpan(qi * heads * valHeadCh + h * valHeadCh, valHeadCh);
                for (int ki = 0; ki < kFrames; ki++)
                {
                    float w = scores[ki];
                    ReadOnlySpan<float> vVec = v.Values.AsSpan(ki * heads * valHeadCh + h * valHeadCh, valHeadCh);
                    for (int c = 0; c < valHeadCh; c++) oVec[c] += w * vVec[c];
                }
                if (RelValue is not null)
                {
                    for (int ki = 0; ki < kFrames; ki++)
                    {
                        float w = scores[ki];
                        long dist = (long)qi + positionOffset - ki;
                        int pos = (int)Math.Clamp(dist + Entries / 2, 0, Entries - 1);
                        ReadOnlySpan<float> rv = RelValue.AsSpan(pos * ValCh, ValCh);
                        for (int c = 0; c < ValCh; c++) oVec[c] += w * rv[c];
                    }
                }
            }
        }
        return new Sequence(qFrames, heads * valHeadCh, outVals);
    }
}

public sealed class MultiHeadAttentionLayer
{
    public int Heads { get; }
    public int KeyHeadCh { get; }
    public int ValHeadCh { get; }
    public AffineLayer QProj { get; }
    public AffineLayer KProj { get; }
    public AffineLayer VProj { get; }
    public AffineLayer OutProj { get; }
    public RelativeAttentionLayer RelAttn { get; }

    public MultiHeadAttentionLayer(int heads, int keyHeadCh, int valHeadCh,
        AffineLayer q, AffineLayer k, AffineLayer v, AffineLayer o, RelativeAttentionLayer rel)
    {
        Heads = heads;
        KeyHeadCh = keyHeadCh;
        ValHeadCh = valHeadCh;
        QProj = q;
        KProj = k;
        VProj = v;
        OutProj = o;
        RelAttn = rel;
    }

    public static (int Heads, int KeyHeadCh, int ValHeadCh) ParseConfig(ReadOnlySpan<byte> payload)
    {
        if (payload.Length != 32)
            throw new VoiceException("MultiHeadAttention config must be 32 bytes.");
        uint flags = BinaryPrimitives.ReadUInt32LittleEndian(payload[..4]);
        if (flags != 0x78 && flags != 0x7C)
            throw new VoiceException($"Unsupported MultiHeadAttention flags 0x{flags:X}.");
        int keyHeadCh = (int)BinaryPrimitives.ReadUInt32LittleEndian(payload.Slice(20, 4));
        int valHeadCh = (int)BinaryPrimitives.ReadUInt32LittleEndian(payload.Slice(24, 4));
        int heads = (int)BinaryPrimitives.ReadUInt32LittleEndian(payload.Slice(28, 4));
        return (heads, keyHeadCh, valHeadCh);
    }

    public Sequence Execute(
        Sequence query,
        Sequence key,
        Sequence value,
        int? window = null,
        int positionOffset = 0,
        float[]? keyPaddingMask = null)
    {
        var q = QProj.ExecuteBatch(query);
        var k = KProj.ExecuteBatch(key);
        var v = VProj.ExecuteBatch(value);
        var ctx = RelAttn.Execute(q, k, v, Heads, KeyHeadCh, ValHeadCh, window, positionOffset, keyPaddingMask);
        return OutProj.ExecuteBatch(ctx);
    }
}

public readonly record struct GatedConfig(int InputChannels, int OutputChannels, int ConditionChannels)
{
    public static GatedConfig Parse(ReadOnlySpan<byte> payload)
    {
        if (payload.Length != 12) throw new VoiceException("GatedConfig must be 12 bytes.");
        return new GatedConfig(
            (int)BinaryPrimitives.ReadUInt32LittleEndian(payload[..4]),
            (int)BinaryPrimitives.ReadUInt32LittleEndian(payload.Slice(4, 4)),
            (int)BinaryPrimitives.ReadUInt32LittleEndian(payload.Slice(8, 4)));
    }
}

public readonly record struct ConditionalConfig(int InputChannels, int OutputChannels, int ConditionChannels)
{
    public static ConditionalConfig Parse(ReadOnlySpan<byte> payload)
    {
        if (payload.Length != 12) throw new VoiceException("ConditionalConfig must be 12 bytes.");
        return new ConditionalConfig(
            (int)BinaryPrimitives.ReadUInt32LittleEndian(payload[..4]),
            (int)BinaryPrimitives.ReadUInt32LittleEndian(payload.Slice(4, 4)),
            (int)BinaryPrimitives.ReadUInt32LittleEndian(payload.Slice(8, 4)));
    }
}

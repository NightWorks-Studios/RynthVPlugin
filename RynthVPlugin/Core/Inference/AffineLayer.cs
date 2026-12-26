using System.Runtime.CompilerServices;
using RynthVPlugin.Core.Voice;

namespace RynthVPlugin.Core.Inference;

/// <summary>
/// Linear / Affine operator with exact 4-lane dot reduction order (inference/affine.rs).
/// </summary>
public sealed class AffineLayer
{
    public DenseMatrix Matrix { get; }
    public float[]? Bias { get; }
    public int InputChannels => Matrix.Columns;
    public int OutputChannels => Matrix.Rows;

    public AffineLayer(DenseMatrix matrix, float[]? bias)
    {
        if (bias is not null && bias.Length != matrix.Rows)
            throw new VoiceException($"Affine bias length {bias.Length} != output channels {matrix.Rows}.");
        Matrix = matrix;
        Bias = bias;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotFrom(ReadOnlySpan<float> w, ReadOnlySpan<float> x, float initialSum)
    {
        float sum = initialSum;
        int len = w.Length;
        int i = 0;
        for (; i + 4 <= len; i += 4)
        {
            float p0 = w[i] * x[i];
            float p1 = w[i + 1] * x[i + 1];
            float p2 = w[i + 2] * x[i + 2];
            float p3 = w[i + 3] * x[i + 3];
            sum = p3 + ((p2 + p1) + (p0 + sum));
        }
        for (; i < len; i++)
        {
            sum += w[i] * x[i];
        }
        return sum;
    }

    public void Execute(ReadOnlySpan<float> input, Span<float> output)
    {
        int outCh = OutputChannels;
        int inCh = InputChannels;
        float[] weights = Matrix.Values;
        float[]? bias = Bias;
        for (int ch = 0; ch < outCh; ch++)
        {
            float sum = DotFrom(weights.AsSpan(ch * inCh, inCh), input, 0.0f);
            output[ch] = bias is not null ? sum + bias[ch] : sum;
        }
    }

    public void ExecuteAccumulate(ReadOnlySpan<float> input, Span<float> output)
    {
        int outCh = OutputChannels;
        int inCh = InputChannels;
        float[] weights = Matrix.Values;
        float[]? bias = Bias;
        for (int ch = 0; ch < outCh; ch++)
        {
            float sum = DotFrom(weights.AsSpan(ch * inCh, inCh), input, output[ch]);
            output[ch] = bias is not null ? sum + bias[ch] : sum;
        }
    }

    public Sequence ExecuteBatch(Sequence input)
    {
        if (input.Channels != InputChannels)
            throw new VoiceException($"Affine input channels {input.Channels} != expected {InputChannels}.");
        int frames = input.Frames;
        var outValues = new float[checked(frames * OutputChannels)];
        int inCh = InputChannels;
        int outCh = OutputChannels;

        if (frames >= 8 && (long)frames * inCh * outCh >= 2 * 1024 * 1024)
        {
            Parallel.For(0, frames, f =>
            {
                Execute(input.Values.AsSpan(f * inCh, inCh), outValues.AsSpan(f * outCh, outCh));
            });
        }
        else
        {
            for (int f = 0; f < frames; f++)
            {
                Execute(input.Values.AsSpan(f * inCh, inCh), outValues.AsSpan(f * outCh, outCh));
            }
        }
        return new Sequence(frames, outCh, outValues);
    }
}

using System.Buffers.Binary;
using RynthVPlugin.Core.Voice;

namespace RynthVPlugin.Core.Inference;

public readonly record struct QuantizationMeta(uint Bits, int InputExponent);

/// <summary>
/// Row-major [Rows (out), Columns (in)] dense float32 matrix (exact port of inference/matrix.rs).
/// Quantized matrices are stored column-major [in, out] in the binary resource and dequantized once on load.
/// </summary>
public sealed class DenseMatrix
{
    public int Rows { get; }
    public int Columns { get; }
    public float[] Values { get; }
    public QuantizationMeta? Quantization { get; }

    public DenseMatrix(int rows, int columns, float[] values, QuantizationMeta? quantization = null)
    {
        if (rows <= 0 || columns <= 0)
            throw new VoiceException($"Invalid matrix dimensions {rows}x{columns}.");
        if (values.Length != checked(rows * columns))
            throw new VoiceException($"Matrix value count {values.Length} != {rows}*{columns}.");
        Rows = rows;
        Columns = columns;
        Values = values;
        Quantization = quantization;
    }

    public static DenseMatrix FromFloat(int rows, int columns, float[] values)
        => new(rows, columns, values);

    public static DenseMatrix FromQuantized(int rows, int columns, uint bits, int inputExponent, ReadOnlySpan<byte> raw, ReadOnlySpan<float> scales)
    {
        if (rows <= 0 || columns <= 0)
            throw new VoiceException($"Invalid quantized matrix dimensions {rows}x{columns}.");
        int bytesPerElem = bits switch
        {
            8 => 1,
            16 => 2,
            _ => throw new VoiceException($"Unsupported quantization bit width {bits}.")
        };
        float divisor = bits == 8 ? (1.0f / 128.0f) : (1.0f / 32768.0f);
        if (scales.Length != rows)
            throw new VoiceException($"Quantized matrix scale count {scales.Length} != rows {rows}.");
        if (raw.Length != checked(rows * columns * bytesPerElem))
            throw new VoiceException($"Quantized matrix byte count mismatch.");

        var decoded = new float[checked(rows * columns)];
        for (int output = 0; output < rows; output++)
        {
            float s = scales[output];
            if (!float.IsFinite(s) || s < 0.0f)
                throw new VoiceException($"Invalid quantized scale {s} at row {output}.");
            float factor = s * divisor;
            int dstRow = output * columns;
            if (bits == 8)
            {
                for (int input = 0; input < columns; input++)
                {
                    int srcIndex = input * rows + output;
                    decoded[dstRow + input] = (sbyte)raw[srcIndex] * factor;
                }
            }
            else
            {
                for (int input = 0; input < columns; input++)
                {
                    int srcIndex = (input * rows + output) * 2;
                    short v = BinaryPrimitives.ReadInt16LittleEndian(raw.Slice(srcIndex, 2));
                    decoded[dstRow + input] = v * factor;
                }
            }
        }

        return new DenseMatrix(rows, columns, decoded, new QuantizationMeta(bits, inputExponent));
    }

    public static DenseMatrix FromTensor(TensorStorage tensor) => tensor switch
    {
        TensorStorage.FloatMatrix fm => FromFloat(fm.Rows, fm.Columns, fm.Values),
        TensorStorage.QuantizedMatrix qm => FromQuantized(qm.Rows, qm.Columns, qm.Bits, qm.InputExponent, qm.Values, qm.Scales),
        _ => throw new VoiceException($"Expected matrix tensor, got {tensor.GetType().Name}.")
    };

    public ReadOnlySpan<float> Row(int r) => Values.AsSpan(r * Columns, Columns);
}

/// <summary>
/// Frame-major [Frames, Channels] tensor (exact port of inference/sequence.rs).
/// </summary>
public sealed class Sequence
{
    public int Frames { get; }
    public int Channels { get; }
    public float[] Values { get; }

    public Sequence(int frames, int channels, float[] values)
    {
        if (channels <= 0)
            throw new VoiceException($"Sequence channels must be > 0, got {channels}.");
        if (frames < 0 || values.Length != checked(frames * channels))
            throw new VoiceException($"Sequence length {values.Length} != {frames}*{channels}.");
        Frames = frames;
        Channels = channels;
        Values = values;
    }

    public static Sequence Zeros(int frames, int channels)
        => new(frames, channels, new float[checked(frames * channels)]);

    public static Sequence Empty(int channels)
        => new(0, channels, []);

    public Span<float> Frame(int f) => Values.AsSpan(f * Channels, Channels);
    public ReadOnlySpan<float> FrameReadOnly(int f) => Values.AsSpan(f * Channels, Channels);

    public Sequence Clone() => new(Frames, Channels, (float[])Values.Clone());

    public Sequence SliceFrames(int startFrame, int frameCount)
    {
        if (startFrame < 0 || frameCount < 0 || startFrame + frameCount > Frames)
            throw new VoiceException($"SliceFrames({startFrame}, {frameCount}) out of range for {Frames} frames.");
        var dst = new float[checked(frameCount * Channels)];
        Values.AsSpan(startFrame * Channels, dst.Length).CopyTo(dst);
        return new Sequence(frameCount, Channels, dst);
    }

    public static Sequence ConcatChannels(params ReadOnlySpan<Sequence> inputs)
    {
        if (inputs.Length == 0)
            throw new VoiceException("ConcatChannels requires at least one sequence.");
        int frames = inputs[0].Frames;
        int totalCh = 0;
        for (int i = 0; i < inputs.Length; i++)
        {
            if (inputs[i].Frames != frames)
                throw new VoiceException($"ConcatChannels frame mismatch: {inputs[i].Frames} != {frames}.");
            totalCh += inputs[i].Channels;
        }
        var output = new float[checked(frames * totalCh)];
        for (int f = 0; f < frames; f++)
        {
            int dst = f * totalCh;
            for (int i = 0; i < inputs.Length; i++)
            {
                int ch = inputs[i].Channels;
                inputs[i].Values.AsSpan(f * ch, ch).CopyTo(output.AsSpan(dst, ch));
                dst += ch;
            }
        }
        return new Sequence(frames, totalCh, output);
    }
}

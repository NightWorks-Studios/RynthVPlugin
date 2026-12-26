using System.Buffers.Binary;

namespace RynthVPlugin.Core.Voice;

public sealed record TensorLayout(
    string Storage,
    int Rows,
    int Columns,
    int Elements,
    int Scales,
    uint StoredBits);

public abstract record TensorStorage
{
    public sealed record FloatMatrix(int Rows, int Columns, float[] Values) : TensorStorage;
    public sealed record FloatVector(float[] Values) : TensorStorage;
    public sealed record QuantizedMatrix(
        int Rows,
        int Columns,
        uint Bits,
        int InputExponent,
        float[] Scales,
        byte[] Values) : TensorStorage;

    private static ReadOnlySpan<byte> FloatMatrixId =>
        [0x16, 0xff, 0x49, 0x6e, 0xfa, 0x84, 0x6a, 0x4f, 0xd8, 0xf6, 0xcb, 0xce, 0x85, 0x85, 0x6b, 0x3d];

    private static ReadOnlySpan<byte> FloatVectorId =>
        [0x19, 0xd7, 0x8b, 0x4c, 0x9d, 0x82, 0x95, 0xbe, 0x5d, 0x83, 0x3b, 0x1e, 0x99, 0x97, 0x82, 0x44];

    private static ReadOnlySpan<byte> QuantizedId =>
        [0xce, 0x8d, 0x62, 0x7e, 0x89, 0x87, 0xe6, 0x38, 0xf9, 0x4d, 0xeb, 0xca, 0xa7, 0x70, 0x46, 0xdc];

    public static bool IsKnown(ReadOnlySpan<byte> prefix)
    {
        if (prefix.Length < 16) return false;
        var kind = prefix[..16];
        return kind.SequenceEqual(FloatMatrixId) ||
               kind.SequenceEqual(FloatVectorId) ||
               kind.SequenceEqual(QuantizedId);
    }

    public static TensorLayout ParseLayout(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length < 16) throw new VoiceException("DNNI byte range exceeds its buffer");
        var kind = bytes[..16];
        var payload = bytes[16..];

        if (kind.SequenceEqual(FloatMatrixId))
        {
            int rows = checked((int)BinaryGuards.ReadU32(payload, 0));
            int cols = checked((int)BinaryGuards.ReadU32(payload, 4));
            int elements = BinaryGuards.CheckedProduct(rows, cols);
            ExactLength(payload, BinaryGuards.CheckedSum(8, BinaryGuards.CheckedProduct(elements, 4)));
            return new TensorLayout("float32_matrix", rows, cols, elements, 0, 32);
        }

        if (kind.SequenceEqual(FloatVectorId))
        {
            int elements = checked((int)BinaryGuards.ReadU32(payload, 0));
            ExactLength(payload, BinaryGuards.CheckedSum(4, BinaryGuards.CheckedProduct(elements, 4)));
            return new TensorLayout("float32_vector", 1, elements, elements, 0, 32);
        }

        if (kind.SequenceEqual(QuantizedId))
        {
            uint bits = BinaryGuards.ReadU32(payload, 0);
            if ((bits != 8 && bits != 16) || BinaryGuards.ReadU32(payload, 8) != 0)
                throw new VoiceException("Invalid observed integer matrix header");

            int scales = checked((int)BinaryGuards.ReadU32(payload, 12));
            int matrixOffset = BinaryGuards.CheckedSum(16, BinaryGuards.CheckedProduct(scales, 4));
            int rows = checked((int)BinaryGuards.ReadU32(payload, matrixOffset));
            int cols = checked((int)BinaryGuards.ReadU32(payload, BinaryGuards.CheckedSum(matrixOffset, 4)));
            if (rows != scales)
                throw new VoiceException("Integer matrix row/scale count mismatch");

            int elements = BinaryGuards.CheckedProduct(rows, cols);
            int expected = BinaryGuards.CheckedSum(
                BinaryGuards.CheckedSum(matrixOffset, 8),
                BinaryGuards.CheckedProduct(elements, (int)(bits / 8)));
            ExactLength(payload, expected);

            for (int off = 16; off < matrixOffset; off += 4)
            {
                float scale = BinaryGuards.ReadF32(payload, off);
                if (!float.IsFinite(scale) || scale < 0f)
                    throw new VoiceException("Integer matrix contains an invalid scale");
            }

            return new TensorLayout("integer_matrix_with_row_scales", rows, cols, elements, scales, bits);
        }

        throw new VoiceException("Unknown tensor storage identity");
    }

    public static TensorStorage Load(ReadOnlySpan<byte> bytes)
    {
        var layout = ParseLayout(bytes);
        var kind = bytes[..16];
        var payload = bytes[16..];

        if (kind.SequenceEqual(FloatMatrixId))
        {
            return new FloatMatrix(layout.Rows, layout.Columns, ReadFloats(payload[8..]));
        }
        if (kind.SequenceEqual(FloatVectorId))
        {
            return new FloatVector(ReadFloats(payload[4..]));
        }
        if (kind.SequenceEqual(QuantizedId))
        {
            int matrixOffset = BinaryGuards.CheckedSum(16, BinaryGuards.CheckedProduct(layout.Scales, 4));
            int inputExp = unchecked((int)BinaryGuards.ReadU32(payload, 4));
            float[] scales = ReadFloats(payload[16..matrixOffset]);
            byte[] rawValues = payload[(matrixOffset + 8)..].ToArray();
            return new QuantizedMatrix(layout.Rows, layout.Columns, layout.StoredBits, inputExp, scales, rawValues);
        }

        throw new VoiceException("Unknown tensor storage identity");
    }

    private static float[] ReadFloats(ReadOnlySpan<byte> span)
    {
        int count = span.Length / 4;
        float[] result = new float[count];
        for (int i = 0; i < count; i++)
        {
            result[i] = BinaryPrimitives.ReadSingleLittleEndian(span.Slice(i * 4, 4));
        }
        return result;
    }

    private static void ExactLength(ReadOnlySpan<byte> payload, int expected)
    {
        if (payload.Length != expected)
            throw new VoiceException("Tensor storage does not exactly consume its resource");
    }
}

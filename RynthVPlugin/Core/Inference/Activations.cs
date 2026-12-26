using System.Runtime.CompilerServices;

namespace RynthVPlugin.Core.Inference;

public enum UnaryOpKind
{
    Identity,
    Relu,
    Tanh,
    Sigmoid,
    Silu
}

/// <summary>
/// Exact activation functions matching rynthv/src/synthesis/inference/activation.rs &amp; mod.rs.
/// </summary>
public static class Activations
{
    private static readonly float[] Numerator =
    [
        BitConverter.UInt32BitsToSingle(0x43040000u),
        BitConverter.UInt32BitsToSingle(0x46061000u),
        BitConverter.UInt32BitsToSingle(0x48aff500u),
        BitConverter.UInt32BitsToSingle(0x4b24f5b0u),
        BitConverter.UInt32BitsToSingle(0x4d66f190u),
        BitConverter.UInt32BitsToSingle(0x4f7560a9u),
        BitConverter.UInt32BitsToSingle(0x51452dacu),
        BitConverter.UInt32BitsToSingle(0x52ea263du),
        BitConverter.UInt32BitsToSingle(0x54431fddu),
        BitConverter.UInt32BitsToSingle(0x554ce175u),
        BitConverter.UInt32BitsToSingle(0x55cce175u),
    ];

    private static readonly float[] Denominator =
    [
        BitConverter.UInt32BitsToSingle(0x43840000u),
        BitConverter.UInt32BitsToSingle(0x492ff500u),
        BitConverter.UInt32BitsToSingle(0x4de6f190u),
        BitConverter.UInt32BitsToSingle(0x51c52dacu),
        BitConverter.UInt32BitsToSingle(0x54c31fddu),
        BitConverter.UInt32BitsToSingle(0x564ce175u),
    ];

    public static UnaryOpKind? TryFromTypeId(ReadOnlySpan<byte> typeId)
    {
        if (typeId.SequenceEqual(OpTypeIds.Identity)) return UnaryOpKind.Identity;
        if (typeId.SequenceEqual(OpTypeIds.Relu)) return UnaryOpKind.Relu;
        if (typeId.SequenceEqual(OpTypeIds.Tanh)) return UnaryOpKind.Tanh;
        if (typeId.SequenceEqual(OpTypeIds.Sigmoid)) return UnaryOpKind.Sigmoid;
        if (typeId.SequenceEqual(OpTypeIds.Silu)) return UnaryOpKind.Silu;
        return null;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float RationalSigmoid(float x)
    {
        float z = x * x;
        float num = x + Numerator[0];
        for (int i = 1; i < 11; i++) num = num * x + Numerator[i];
        float den = z * Denominator[0] + Denominator[1];
        for (int i = 2; i < 6; i++) den = den * z + Denominator[i];
        float ratio = num / den;
        float nonneg = ratio > 0.0f ? ratio : 0.0f;
        return nonneg < 1.0f ? nonneg : 1.0f;
    }

    public static void ExecuteUnary(UnaryOpKind kind, ReadOnlySpan<float> input, Span<float> output)
    {
        switch (kind)
        {
            case UnaryOpKind.Identity:
                input.CopyTo(output);
                break;
            case UnaryOpKind.Relu:
                for (int i = 0; i < input.Length; i++)
                    output[i] = input[i] > 0.0f ? input[i] : 0.0f;
                break;
            case UnaryOpKind.Tanh:
                for (int i = 0; i < input.Length; i++)
                    output[i] = MathF.Tanh(input[i]);
                break;
            case UnaryOpKind.Sigmoid:
                for (int i = 0; i < input.Length; i++)
                    output[i] = RationalSigmoid(input[i]);
                break;
            case UnaryOpKind.Silu:
                for (int i = 0; i < input.Length; i++)
                    output[i] = RationalSigmoid(input[i]) * input[i];
                break;
        }
    }

    public static void ExecuteLeakyRelu(float negativeSlope, ReadOnlySpan<float> input, Span<float> output)
    {
        for (int i = 0; i < input.Length; i++)
        {
            float x = input[i];
            output[i] = (x > 0.0f ? 1.0f : negativeSlope) * x;
        }
    }
}

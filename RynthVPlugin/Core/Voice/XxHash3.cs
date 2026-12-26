using System.Buffers.Binary;
using System.Numerics;

namespace RynthVPlugin.Core.Voice;

/// <summary>
/// Pure-C# zero-dependency implementation of XXH3 128-bit (matching xxhash-rust / official XXH3 spec v0.8.2).
/// Used to verify DNNI v3 header signatures, index digests, and per-resource integrity digests.
/// </summary>
public static class XxHash3
{
    private const ulong Prime32_1 = 0x9E3779B1UL;
    private const ulong Prime32_2 = 0x85EBCA77UL;
    private const ulong Prime32_3 = 0xC2B2AE3DUL;
    private const ulong Prime64_1 = 0x9E3779B185EBCA87UL;
    private const ulong Prime64_2 = 0xC2B2AE3D27D4EB4FUL;
    private const ulong Prime64_3 = 0x165667B19E3779F9UL;
    private const ulong Prime64_4 = 0x85EBCA77C2B2AE63UL;
    private const ulong Prime64_5 = 0x27D4EB2F165667C5UL;
    private const ulong PrimeMx1 = 0x165667919E3779F9UL;
    private const ulong PrimeMx2 = 0x9FB21C651E98DF25UL;

    private static readonly byte[] DefaultSecret =
    [
        0xb8, 0xfe, 0x6c, 0x39, 0x23, 0xa4, 0x4b, 0xbe, 0x7c, 0x01, 0x81, 0x2c, 0xf7, 0x21, 0xad, 0x1c,
        0xde, 0xd4, 0x6d, 0xe9, 0x83, 0x90, 0x97, 0xdb, 0x72, 0x40, 0xa4, 0xa4, 0xb7, 0xb3, 0x67, 0x1f,
        0xcb, 0x79, 0xe6, 0x4e, 0xcc, 0xc0, 0xe5, 0x78, 0x82, 0x5a, 0xd0, 0x7d, 0xcc, 0xff, 0x72, 0x21,
        0xb8, 0x08, 0x46, 0x74, 0xf7, 0x43, 0x24, 0x8e, 0xe0, 0x35, 0x90, 0xe6, 0x81, 0x3a, 0x26, 0x4c,
        0x3c, 0x28, 0x52, 0xbb, 0x91, 0xc3, 0x00, 0xcb, 0x88, 0xd0, 0x65, 0x8b, 0x1b, 0x53, 0x2e, 0xa3,
        0x71, 0x64, 0x48, 0x97, 0xa2, 0x0d, 0xf9, 0x4e, 0x38, 0x19, 0xef, 0x46, 0xa9, 0xde, 0xac, 0xd8,
        0xa8, 0xfa, 0x76, 0x3f, 0xe3, 0x9c, 0x34, 0x3f, 0xf9, 0xdc, 0xbb, 0xc7, 0xc7, 0x0b, 0x4f, 0x1d,
        0x8a, 0x51, 0xe0, 0x4b, 0xcd, 0xb4, 0x59, 0x31, 0xc8, 0x9f, 0x7e, 0xc9, 0xd9, 0x78, 0x73, 0x64,
        0xea, 0xc5, 0xac, 0x83, 0x34, 0xd3, 0xeb, 0xc3, 0xc5, 0x81, 0xa0, 0xff, 0xfa, 0x13, 0x63, 0xeb,
        0x17, 0x0d, 0xdd, 0x51, 0xb7, 0xf0, 0xda, 0x49, 0xd3, 0x16, 0x55, 0x26, 0x29, 0xd4, 0x68, 0x9e,
        0x2b, 0x16, 0xbe, 0x58, 0x7d, 0x47, 0xa1, 0xfc, 0x8f, 0xf8, 0xb8, 0xd1, 0x7a, 0xd0, 0x31, 0xce,
        0x45, 0xcb, 0x3a, 0x8f, 0x95, 0x16, 0x04, 0x28, 0xaf, 0xd7, 0xfb, 0xca, 0xbb, 0x4b, 0x40, 0x7e,
    ];

    public static byte[] Hash128Bytes(ReadOnlySpan<byte> input)
    {
        var (lo, hi) = Hash128(input);
        byte[] result = new byte[16];
        BinaryPrimitives.WriteUInt64LittleEndian(result.AsSpan(0, 8), lo);
        BinaryPrimitives.WriteUInt64LittleEndian(result.AsSpan(8, 8), hi);
        return result;
    }

    public static (ulong Low, ulong High) Hash128(ReadOnlySpan<byte> input)
    {
        int len = input.Length;
        if (len <= 16) return Hash128_0to16(input);
        if (len <= 128) return Hash128_17to128(input);
        if (len <= 240) return Hash128_129to240(input);
        return Hash128Long(input);
    }

    private static (ulong Low, ulong High) Hash128_0to16(ReadOnlySpan<byte> input)
    {
        int len = input.Length;
        if (len > 8)
        {
            ulong bitflipl = BinaryPrimitives.ReadUInt64LittleEndian(DefaultSecret.AsSpan(32, 8))
                           ^ BinaryPrimitives.ReadUInt64LittleEndian(DefaultSecret.AsSpan(40, 8));
            ulong bitfliph = BinaryPrimitives.ReadUInt64LittleEndian(DefaultSecret.AsSpan(48, 8))
                           ^ BinaryPrimitives.ReadUInt64LittleEndian(DefaultSecret.AsSpan(56, 8));
            ulong inputLo = BinaryPrimitives.ReadUInt64LittleEndian(input[..8]);
            ulong inputHi = BinaryPrimitives.ReadUInt64LittleEndian(input.Slice(len - 8, 8));
            (ulong mLo, ulong mHi) = Mul128(inputLo ^ inputHi ^ bitflipl, Prime64_1);
            mLo = unchecked(mLo + ((ulong)(len - 1) << 54));
            inputHi ^= bitfliph;
            mHi = unchecked(mHi + inputHi + Mult32To64((uint)inputHi, (uint)Prime32_2 - 1u));
            mLo ^= BinaryPrimitives.ReverseEndianness(mHi);
            (ulong hLo, ulong hHi) = Mul128(mLo, Prime64_2);
            hHi = unchecked(hHi + mHi * Prime64_2);
            return (Avalanche(hLo), Avalanche(hHi));
        }
        if (len >= 4)
        {
            ulong inputLo = BinaryPrimitives.ReadUInt32LittleEndian(input[..4]);
            ulong inputHi = BinaryPrimitives.ReadUInt32LittleEndian(input.Slice(len - 4, 4));
            ulong input64 = inputLo + (inputHi << 32);
            ulong bitflip = BinaryPrimitives.ReadUInt64LittleEndian(DefaultSecret.AsSpan(16, 8))
                          ^ BinaryPrimitives.ReadUInt64LittleEndian(DefaultSecret.AsSpan(24, 8));
            ulong keyed = input64 ^ bitflip;
            (ulong lo, ulong hi) = Mul128(keyed, unchecked(Prime64_1 + ((ulong)len << 2)));
            hi = unchecked(hi + (lo << 1));
            lo ^= hi >> 3;
            lo = XorShift64(lo, 35);
            lo = unchecked(lo * PrimeMx2);
            lo = XorShift64(lo, 28);
            hi = Avalanche(hi);
            return (lo, hi);
        }
        if (len > 0)
        {
            byte c1 = input[0];
            byte c2 = input[len >> 1];
            byte c3 = input[len - 1];
            uint combinedl = ((uint)c1 << 16) | ((uint)c2 << 24) | c3 | ((uint)len << 8);
            uint combinedh = BitOperations.RotateLeft(BinaryPrimitives.ReverseEndianness(combinedl), 13);
            ulong bitflipl = BinaryPrimitives.ReadUInt32LittleEndian(DefaultSecret.AsSpan(0, 4))
                           ^ BinaryPrimitives.ReadUInt32LittleEndian(DefaultSecret.AsSpan(4, 4));
            ulong bitfliph = BinaryPrimitives.ReadUInt32LittleEndian(DefaultSecret.AsSpan(8, 4))
                           ^ BinaryPrimitives.ReadUInt32LittleEndian(DefaultSecret.AsSpan(12, 4));
            ulong keyedLo = combinedl ^ bitflipl;
            ulong keyedHi = combinedh ^ bitfliph;
            return (Xxh64Avalanche(keyedLo), Xxh64Avalanche(keyedHi));
        }
        {
            ulong bitflipl = BinaryPrimitives.ReadUInt64LittleEndian(DefaultSecret.AsSpan(64, 8))
                           ^ BinaryPrimitives.ReadUInt64LittleEndian(DefaultSecret.AsSpan(72, 8));
            ulong bitfliph = BinaryPrimitives.ReadUInt64LittleEndian(DefaultSecret.AsSpan(80, 8))
                           ^ BinaryPrimitives.ReadUInt64LittleEndian(DefaultSecret.AsSpan(88, 8));
            return (Xxh64Avalanche(bitflipl), Xxh64Avalanche(bitfliph));
        }
    }

    private static (ulong Low, ulong High) Hash128_17to128(ReadOnlySpan<byte> input)
    {
        int len = input.Length;
        ulong accLo = unchecked((ulong)len * Prime64_1);
        ulong accHi = 0;

        if (len > 32)
        {
            if (len > 64)
            {
                if (len > 96)
                {
                    (accLo, accHi) = Mix32B(accLo, accHi, input.Slice(48, 16), input.Slice(len - 64, 16), DefaultSecret.AsSpan(96, 32));
                }
                (accLo, accHi) = Mix32B(accLo, accHi, input.Slice(32, 16), input.Slice(len - 48, 16), DefaultSecret.AsSpan(64, 32));
            }
            (accLo, accHi) = Mix32B(accLo, accHi, input.Slice(16, 16), input.Slice(len - 32, 16), DefaultSecret.AsSpan(32, 32));
        }
        (accLo, accHi) = Mix32B(accLo, accHi, input[..16], input.Slice(len - 16, 16), DefaultSecret.AsSpan(0, 32));

        ulong low = unchecked(accLo + accHi);
        ulong high = unchecked(accLo * Prime64_1 + accHi * Prime64_4 + ((ulong)len * Prime64_2));
        return (Avalanche(low), unchecked(0UL - Avalanche(high)));
    }

    private static (ulong Low, ulong High) Hash128_129to240(ReadOnlySpan<byte> input)
    {
        int len = input.Length;
        ulong accLo = unchecked((ulong)len * Prime64_1);
        ulong accHi = 0;
        int nbRounds = len / 32;

        for (int i = 0; i < 4; i++)
        {
            (accLo, accHi) = Mix32B(accLo, accHi, input.Slice(32 * i, 16), input.Slice(32 * i + 16, 16), DefaultSecret.AsSpan(32 * i, 32));
        }
        accLo = Avalanche(accLo);
        accHi = Avalanche(accHi);

        for (int i = 4; i < nbRounds; i++)
        {
            (accLo, accHi) = Mix32B(accLo, accHi, input.Slice(32 * i, 16), input.Slice(32 * i + 16, 16), DefaultSecret.AsSpan(32 * (i - 4) + 3, 32));
        }
        (accLo, accHi) = Mix32B(accLo, accHi, input.Slice(len - 16, 16), input.Slice(len - 32, 16), DefaultSecret.AsSpan(136 - 17 - 16, 32));

        ulong low = unchecked(accLo + accHi);
        ulong high = unchecked(accLo * Prime64_1 + accHi * Prime64_4 + ((ulong)len * Prime64_2));
        return (Avalanche(low), unchecked(0UL - Avalanche(high)));
    }

    private static (ulong Low, ulong High) Hash128Long(ReadOnlySpan<byte> input)
    {
        ulong[] acc =
        [
            Prime32_3, Prime64_1, Prime64_2, Prime64_3,
            Prime64_4, Prime32_2, Prime64_5, Prime32_1
        ];

        const int secretLen = 192;
        const int stripeLen = 64;
        const int nbStripesPerBlock = (secretLen - stripeLen) / 8; // 16
        const int blockLen = stripeLen * nbStripesPerBlock; // 1024

        int len = input.Length;
        int nbBlocks = (len - 1) / blockLen;

        for (int n = 0; n < nbBlocks; n++)
        {
            for (int s = 0; s < nbStripesPerBlock; s++)
            {
                Accumulate512(acc, input.Slice(n * blockLen + s * stripeLen, stripeLen), DefaultSecret.AsSpan(s * 8, stripeLen));
            }
            ScrambleAcc(acc, DefaultSecret.AsSpan(secretLen - stripeLen, stripeLen));
        }

        int nbStripes = ((len - 1) - (blockLen * nbBlocks)) / stripeLen;
        for (int s = 0; s < nbStripes; s++)
        {
            Accumulate512(acc, input.Slice(nbBlocks * blockLen + s * stripeLen, stripeLen), DefaultSecret.AsSpan(s * 8, stripeLen));
        }
        Accumulate512(acc, input.Slice(len - stripeLen, stripeLen), DefaultSecret.AsSpan(secretLen - stripeLen - 7, stripeLen));

        ulong low = MergeAccs(acc, DefaultSecret.AsSpan(11, 64), unchecked((ulong)len * Prime64_1));
        ulong high = MergeAccs(acc, DefaultSecret.AsSpan(secretLen - 64 - 11, 64), ~unchecked((ulong)len * Prime64_2));
        return (low, high);
    }

    private static void Accumulate512(ulong[] acc, ReadOnlySpan<byte> stripe, ReadOnlySpan<byte> secret)
    {
        for (int i = 0; i < 8; i++)
        {
            ulong dataVal = BinaryPrimitives.ReadUInt64LittleEndian(stripe.Slice(i * 8, 8));
            ulong dataKey = dataVal ^ BinaryPrimitives.ReadUInt64LittleEndian(secret.Slice(i * 8, 8));
            acc[i ^ 1] = unchecked(acc[i ^ 1] + dataVal);
            acc[i] = unchecked(acc[i] + Mult32To64((uint)dataKey, (uint)(dataKey >> 32)));
        }
    }

    private static void ScrambleAcc(ulong[] acc, ReadOnlySpan<byte> secret)
    {
        for (int i = 0; i < 8; i++)
        {
            ulong key64 = BinaryPrimitives.ReadUInt64LittleEndian(secret.Slice(i * 8, 8));
            ulong acc64 = acc[i];
            acc64 = XorShift64(acc64, 47);
            acc64 ^= key64;
            acc64 = unchecked(acc64 * Prime32_1);
            acc[i] = acc64;
        }
    }

    private static ulong MergeAccs(ulong[] acc, ReadOnlySpan<byte> secret, ulong start)
    {
        ulong result = start;
        for (int i = 0; i < 4; i++)
        {
            result = unchecked(result + Mix2Accs(acc[2 * i], acc[2 * i + 1], secret.Slice(16 * i, 16)));
        }
        return Avalanche(result);
    }

    private static ulong Mix2Accs(ulong a0, ulong a1, ReadOnlySpan<byte> secret)
    {
        ulong s0 = BinaryPrimitives.ReadUInt64LittleEndian(secret[..8]);
        ulong s1 = BinaryPrimitives.ReadUInt64LittleEndian(secret.Slice(8, 8));
        return Mul128Fold64(a0 ^ s0, a1 ^ s1);
    }

    private static (ulong Low, ulong High) Mix32B(ulong accLo, ulong accHi, ReadOnlySpan<byte> input1, ReadOnlySpan<byte> input2, ReadOnlySpan<byte> secret)
    {
        accLo = unchecked(accLo + Mix16B(input1, secret[..16]));
        accLo ^= unchecked(BinaryPrimitives.ReadUInt64LittleEndian(input2[..8]) + BinaryPrimitives.ReadUInt64LittleEndian(input2.Slice(8, 8)));
        accHi = unchecked(accHi + Mix16B(input2, secret.Slice(16, 16)));
        accHi ^= unchecked(BinaryPrimitives.ReadUInt64LittleEndian(input1[..8]) + BinaryPrimitives.ReadUInt64LittleEndian(input1.Slice(8, 8)));
        return (accLo, accHi);
    }

    private static ulong Mix16B(ReadOnlySpan<byte> input, ReadOnlySpan<byte> secret)
    {
        ulong lo = BinaryPrimitives.ReadUInt64LittleEndian(input[..8]);
        ulong hi = BinaryPrimitives.ReadUInt64LittleEndian(input.Slice(8, 8));
        ulong sLo = BinaryPrimitives.ReadUInt64LittleEndian(secret[..8]);
        ulong sHi = BinaryPrimitives.ReadUInt64LittleEndian(secret.Slice(8, 8));
        return Mul128Fold64(lo ^ sLo, hi ^ sHi);
    }

    private static ulong Mul128Fold64(ulong lhs, ulong rhs)
    {
        (ulong lo, ulong hi) = Mul128(lhs, rhs);
        return lo ^ hi;
    }

    private static (ulong Low, ulong High) Mul128(ulong a, ulong b)
    {
        ulong hi = Math.BigMul(a, b, out ulong lo);
        return (lo, hi);
    }

    private static ulong Mult32To64(uint a, uint b) => (ulong)a * (ulong)b;
    private static ulong XorShift64(ulong v, int shift) => v ^ (v >> shift);

    private static ulong Avalanche(ulong h)
    {
        h = XorShift64(h, 37);
        h = unchecked(h * PrimeMx1);
        h = XorShift64(h, 32);
        return h;
    }

    private static ulong Xxh64Avalanche(ulong h)
    {
        h ^= h >> 33;
        h = unchecked(h * Prime64_2);
        h ^= h >> 29;
        h = unchecked(h * Prime64_3);
        h ^= h >> 32;
        return h;
    }
}

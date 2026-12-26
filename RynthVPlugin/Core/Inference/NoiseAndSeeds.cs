using System.Numerics;
using System.Text;

namespace RynthVPlugin.Core.Inference;

/// <summary>
/// MT19937 + Marsaglia polar Normal PRNG (exact port of stages/sv1_noise.rs).
/// </summary>
public sealed class Mt19937NormalNoise
{
    private const int N = 624;
    private const int Offset = 397;
    private const uint MatrixA = 0x9908B0DFu;
    private const uint UpperMask = 0x80000000u;
    private const uint LowerMask = 0x7FFFFFFFu;
    private static readonly float TwoPowMinus31 = MathF.Pow(2.0f, -31);
    private static readonly float TwoLn2 = BitConverter.UInt32BitsToSingle(0x3FB17218u);

    private readonly uint[] _words = new uint[N];
    private int _index;
    private float? _spare;

    public Mt19937NormalNoise(uint seed)
    {
        Reseed(seed);
    }

    /// <summary>Reseeds the Mersenne Twister state while preserving spare (matches sv1_noise.rs).</summary>
    public void Reseed(uint seed)
    {
        _words[0] = seed;
        for (int i = 1; i < N; i++)
        {
            uint prev = _words[i - 1];
            _words[i] = unchecked((prev ^ (prev >> 30)) * 1812433253u + (uint)i);
        }
        _index = 0;
    }

    /// <summary>Reseeds the Mersenne Twister state and discards cached normal partner (SV2).</summary>
    public void ReseedDiscardSpare(uint seed)
    {
        Reseed(seed);
        _spare = null;
    }

    public uint NextWord()
    {
        int i = _index;
        int next = (i + 1) % N;
        int mid = (i + Offset) % N;
        uint y = (_words[i] & UpperMask) | (_words[next] & LowerMask);
        uint mag = (y & 1u) != 0 ? MatrixA : 0u;
        uint w = _words[mid] ^ (y >> 1) ^ mag;
        _words[i] = w;
        _index = next;

        w ^= w >> 11;
        w ^= (w << 7) & 0x9D2C5680u;
        w ^= (w << 15) & 0xEFC60000u;
        w ^= w >> 18;
        return w;
    }

    public float NextSample()
    {
        if (_spare.HasValue)
        {
            float s = _spare.Value;
            _spare = null;
            return s;
        }

        while (true)
        {
            float x = NextWord() * TwoPowMinus31 - 1.0f;
            float y = NextWord() * TwoPowMinus31 - 1.0f;
            float r2 = x * x + y * y;
            if (r2 >= 1.0f || x == 0.0f || y == 0.0f) continue;

            float logR;
            if (r2 <= 0.0001f)
            {
                float largest = MathF.Max(MathF.Abs(x), MathF.Abs(y));
                int exp = (int)((BitConverter.SingleToUInt32Bits(largest) >> 23) & 0xFF) - 127;
                float scale = MathF.ScaleB(1.0f, -exp);
                x *= scale;
                y *= scale;
                r2 = x * x + y * y;
                logR = exp * TwoLn2 + MathF.Log(r2);
            }
            else
            {
                logR = MathF.Log(r2);
            }

            float factor = MathF.Sqrt(logR * -2.0f / r2);
            _spare = y * factor;
            return x * factor;
        }
    }
}

/// <summary>
/// FNV-1a 32-bit signed-byte hash &amp; segment SeedSource (exact port of inference/noise/seeds.rs).
/// </summary>
public sealed class SeedSource
{
    private readonly uint[] _seeds;
    private readonly int[] _boundaries;
    private int _next;
    private int _frame = -1;

    public SeedSource(uint[] seeds, int[] lengths)
    {
        _seeds = seeds;
        _boundaries = new int[lengths.Length];
        int acc = 0;
        for (int i = 0; i < lengths.Length; i++)
        {
            _boundaries[i] = acc;
            acc += lengths[i];
        }
    }

    public uint? NextEvent()
    {
        _frame++;
        if (_next < _boundaries.Length && _frame >= _boundaries[_next])
            return _seeds[_next++];
        return null;
    }

    public static uint ContextHash(ReadOnlySpan<byte> bytes)
    {
        uint h = 0x811C9DC5u;
        for (int i = 0; i < bytes.Length; i++)
        {
            h = unchecked((h ^ (uint)(int)(sbyte)bytes[i]) * 0x01000193u);
        }
        return h == 0 ? ContextHash(" "u8) : h;
    }

    public static uint ContextHash(string text) => ContextHash(Encoding.UTF8.GetBytes(text));

    public static SeedSource FromContext(IReadOnlyList<string> strings, int[] lengths, string prefix, int parameter)
    {
        var seeds = new uint[strings.Count];
        for (int i = 0; i < strings.Count; i++)
        {
            string prev = i > 0 ? strings[i - 1] : "";
            string curr = strings[i];
            string next = i + 1 < strings.Count ? strings[i + 1] : "";
            seeds[i] = ContextHash($"{prefix}{prev}_{curr}_{next}_{parameter}");
        }
        return new SeedSource(seeds, lengths);
    }
}

using System.Buffers.Binary;
using System.Numerics;

namespace RynthVPlugin.Core.Voice;

/// <summary>
/// Bit-exact C# port of `cubeww/rynthv/src/synthesis/voice/stream.rs`:
/// 64-byte, eight-round additive stream transform (not standard XOR).
/// </summary>
public static class DnniStream
{
    public static byte[] Decode(
        ReadOnlySpan<byte> source,
        ReadOnlySpan<byte> constants16,
        ReadOnlySpan<byte> material32,
        ReadOnlySpan<byte> nonce12,
        int offset)
    {
        if (constants16.Length != 16) throw new VoiceException("constants must be 16 bytes");
        if (material32.Length != 32) throw new VoiceException("material must be 32 bytes");
        if (nonce12.Length != 12) throw new VoiceException("nonce must be 12 bytes");
        if (offset < 0) throw new VoiceException("Stream offset negative");

        Span<byte> seed = stackalloc byte[64];
        nonce12[..4].CopyTo(seed[..4]);
        constants16.CopyTo(seed[8..24]);
        material32.CopyTo(seed[24..56]);
        nonce12[4..].CopyTo(seed[56..]);

        Span<uint> state = stackalloc uint[16];
        for (int i = 0; i < 16; i++)
        {
            state[i] = BinaryPrimitives.ReadUInt32LittleEndian(seed.Slice(i * 4, 4));
        }

        ulong initialCounter = state[0];
        long endLong = (long)offset + source.Length;
        if (endLong > int.MaxValue) throw new VoiceException("Stream offset overflow");
        int end = (int)endLong;

        byte[] output = new byte[source.Length];
        int written = 0;
        int firstBlock = offset / 64;
        int lastBlockExclusive = (end + 63) / 64;

        Span<byte> blockBytes = stackalloc byte[64];
        for (int block = firstBlock; block < lastBlockExclusive; block++)
        {
            ulong counter;
            try { counter = checked(initialCounter + (ulong)block); }
            catch (OverflowException ex) { throw new VoiceException("Stream counter overflow", ex); }

            state[0] = (uint)counter;
            state[1] = (uint)(counter >> 32);
            BlockStream(state, blockBytes);

            int skip = block == firstBlock ? offset % 64 : 0;
            for (int i = skip; i < 64 && written < source.Length; i++)
            {
                output[written] = unchecked((byte)(source[written] + blockBytes[i]));
                written++;
            }
        }

        return output;
    }

    private static void BlockStream(ReadOnlySpan<uint> state, Span<byte> output64)
    {
        Span<uint> w = stackalloc uint[16];
        state.CopyTo(w);

        for (int round = 0; round < 4; round++)
        {
            Quarter(w, 0, 4, 8, 12);
            Quarter(w, 1, 5, 9, 13);
            Quarter(w, 2, 6, 10, 14);
            Quarter(w, 3, 7, 11, 15);
            Quarter(w, 0, 5, 10, 15);
            Quarter(w, 1, 6, 11, 12);
            Quarter(w, 2, 7, 8, 13);
            Quarter(w, 3, 4, 9, 14);
        }

        for (int i = 0; i < 16; i++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(output64.Slice(i * 4, 4), unchecked(w[i] + state[i]));
        }
    }

    private static void Quarter(Span<uint> x, int a, int b, int c, int d)
    {
        x[a] = unchecked(x[a] + x[b]);
        x[d] = BitOperations.RotateLeft(x[d] ^ x[a], 16);
        x[c] = unchecked(x[c] + x[d]);
        x[b] = BitOperations.RotateLeft(x[b] ^ x[c], 12);
        x[a] = unchecked(x[a] + x[b]);
        x[d] = BitOperations.RotateLeft(x[d] ^ x[a], 8);
        x[c] = unchecked(x[c] + x[d]);
        x[b] = BitOperations.RotateLeft(x[b] ^ x[c], 7);
    }
}

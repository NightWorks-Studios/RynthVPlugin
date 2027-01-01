using System.Buffers.Binary;

namespace RynthVPlugin.Core.Voice;

/// <summary>
/// Canonical SV1 embedded stage type IDs (exact port of voice/embedded/types.rs &amp; voice/embedded.rs).
/// </summary>
public static class Sv1StageTypes
{
    private static byte[] Sv1Type(ReadOnlySpan<byte> suffix)
    {
        byte[] id = new byte[16];
        id[0] = (byte)'S'; id[1] = (byte)'V'; id[2] = (byte)'1';
        id[3] = (byte)'T'; id[4] = (byte)'Y'; id[5] = (byte)'P';
        id[6] = (byte)'E'; id[7] = 0;
        suffix.CopyTo(id.AsSpan(8, 8));
        return id;
    }

    public static readonly byte[] Duration = Sv1Type([0x9A, 0x59, 0x0F, 0x39, 0xFF, 0xEA, 0x30, 0x4C]);
    public static readonly byte[] DurationFrontend = Sv1Type([0x06, 0xE2, 0x95, 0xE5, 0x74, 0x9E, 0x36, 0xFF]);
    public static readonly byte[] F0Wrapper = Sv1Type([0x37, 0xC8, 0x53, 0x47, 0x0F, 0x24, 0xE2, 0xCC]);
    public static readonly byte[] F0Root = Sv1Type([0x91, 0x8B, 0x97, 0x8C, 0xD1, 0x62, 0x85, 0x5B]);
    public static readonly byte[] F0Frontend = Sv1Type([0x3C, 0x97, 0x97, 0x83, 0xE5, 0x12, 0x69, 0x32]);
    public static readonly byte[] F0Features = Sv1Type([0xED, 0x33, 0xAA, 0x1C, 0x25, 0x21, 0xE3, 0xA5]);
    public static readonly byte[] F0Sampler = Sv1Type([0xA7, 0xC9, 0xE0, 0xB1, 0x69, 0x35, 0x13, 0x67]);
    public static readonly byte[] Vocoder = Sv1Type([0xA1, 0x14, 0x04, 0x9B, 0x90, 0x67, 0xFB, 0x6D]);
    public static readonly byte[] Timbre = Sv1Type([0xB8, 0xE1, 0x2E, 0x0B, 0x63, 0x3B, 0xF8, 0x65]);
    public static readonly byte[] TimbreSampler = Sv1Type([0x5F, 0x6B, 0xE0, 0xDD, 0x62, 0x44, 0xA8, 0x16]);
    public static readonly byte[] TimbreFrontend = Sv1Type([0xDF, 0xA4, 0x4E, 0x10, 0x43, 0xED, 0x5E, 0x1B]);
    public static readonly byte[] TimbreFrontendV2 = Sv1Type([0x2C, 0xA3, 0x4E, 0x10, 0x43, 0xEC, 0x5E, 0x1B]);
    public static readonly byte[] TimbreContext = Sv1Type([0xE8, 0x7E, 0xE1, 0xF9, 0xC2, 0xB3, 0xDE, 0x09]);
    public static readonly byte[] TimbreDiffusion = Sv1Type([0x5D, 0x82, 0x10, 0x70, 0x27, 0xC6, 0xF6, 0x7F]);
    public static readonly byte[] Prim2 = Sv1Type([0x4A, 0x28, 0xD5, 0xA7, 0x52, 0x9D, 0x18, 0x2B]);
}

/// <summary>
/// Parsed embedded DNNI v1/v2 module tree from a SV1 voice.nofs record.
/// Postorder arena where every child index &lt; parent index and Root = Records.Length - 1.
/// </summary>
public sealed class EmbeddedModel
{
    public uint Version { get; }
    public EmbeddedNode[] Nodes { get; }
    public int Root => Nodes.Length - 1;

    public static EmbeddedModel FromNodes(uint version, EmbeddedNode[] nodes) => new(version, nodes);

    private EmbeddedModel(uint version, EmbeddedNode[] nodes)
    {
        Version = version;
        Nodes = nodes;
    }

    public static byte[] ReadRootType(ReadOnlySpan<byte> header)
    {
        if (header.Length < 28)
            throw new VoiceException("Embedded DNNI header is truncated (< 28 bytes).");

        uint sig = BinaryPrimitives.ReadUInt32LittleEndian(header[..4]);
        uint version = BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(4, 4));
        if (sig != 0x7FCA00FFu || (version != 1 && version != 2))
            throw new VoiceException($"Invalid embedded DNNI signature 0x{sig:X8} or version {version}.");

        uint marker = BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(8, 4));
        if (marker != 0x7FCA40FFu && marker != 0x7FCA41FFu)
            throw new VoiceException($"Invalid embedded DNNI root node marker 0x{marker:X8}.");

        ulong alias = version == 1
            ? TagHash(header.Slice(12, 8))
            : BinaryPrimitives.ReadUInt64LittleEndian(header.Slice(12, 8));

        return EmbeddedRegistry.Resolve(alias);
    }

    public static EmbeddedModel Parse(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length < 8)
            throw new VoiceException("Embedded DNNI payload is shorter than 8-byte header.");

        uint sig = BinaryPrimitives.ReadUInt32LittleEndian(bytes[..4]);
        uint version = BinaryPrimitives.ReadUInt32LittleEndian(bytes.Slice(4, 4));
        if (sig != 0x7FCA00FFu || (version != 1 && version != 2))
            throw new VoiceException($"Invalid embedded DNNI signature 0x{sig:X8} or version {version}.");

        var records = new List<EmbeddedNode>();
        var stack = new Stack<BuildFrame>();
        int offset = 8;

        while (true)
        {
            if (offset + 20 > bytes.Length)
                throw new VoiceException($"Truncated embedded DNNI node header at offset {offset}.");

            uint marker = BinaryPrimitives.ReadUInt32LittleEndian(bytes.Slice(offset, 4));
            if (marker != 0x7FCA40FFu && marker != 0x7FCA41FFu)
                throw new VoiceException($"Invalid embedded DNNI node marker 0x{marker:X8} at offset {offset}.");

            ulong alias = version == 1
                ? TagHash(bytes.Slice(offset + 4, 8))
                : BinaryPrimitives.ReadUInt64LittleEndian(bytes.Slice(offset + 4, 8));

            uint storedCount = BinaryPrimitives.ReadUInt32LittleEndian(bytes.Slice(offset + 12, 4));
            uint childCount = version == 1
                ? storedCount
                : unchecked(((uint)alias ^ (uint)(alias >> 32) ^ storedCount) ^ 0xAC5E7BD5u) / 3u;

            uint payloadLen = BinaryPrimitives.ReadUInt32LittleEndian(bytes.Slice(offset + 16, 4));
            int payloadStart = offset + 20;
            if (payloadLen > (uint)(bytes.Length - payloadStart))
                throw new VoiceException($"Embedded DNNI payload length {payloadLen} exceeds bounds at offset {offset}.");

            int payloadEnd = payloadStart + (int)payloadLen;
            int remainingBytes = bytes.Length - payloadEnd;
            if (childCount > (uint)(remainingBytes / 20))
                throw new VoiceException($"Embedded DNNI child count {childCount} exceeds remaining bytes at offset {offset}.");

            byte[] typeId = EmbeddedRegistry.Resolve(alias);
            byte[] fullData = new byte[16 + payloadLen];
            typeId.CopyTo(fullData, 0);
            bytes.Slice(payloadStart, (int)payloadLen).CopyTo(fullData.AsSpan(16));

            offset = payloadEnd;
            stack.Push(new BuildFrame(typeId, fullData, new List<int>((int)childCount), (int)childCount));

            while (stack.Count > 0 && stack.Peek().Remaining == 0)
            {
                var done = stack.Pop();
                int nodeIndex = records.Count;
                records.Add(new EmbeddedNode(done.TypeId, done.FullData, done.Children.ToArray()));
                if (stack.Count == 0)
                {
                    if (offset != bytes.Length)
                        throw new VoiceException($"Embedded DNNI has {bytes.Length - offset} trailing bytes.");
                    return new EmbeddedModel(version, records.ToArray());
                }

                var parent = stack.Peek();
                parent.Children.Add(nodeIndex);
                parent.Remaining--;
            }
        }
    }

    public static ulong TagHash(ReadOnlySpan<byte> tag)
    {
        ulong h = 0x0DCD59189D5A0F24UL;
        int limit = Math.Min(7, tag.Length);
        for (int i = 0; i < limit && tag[i] != 0; i++)
        {
            h = unchecked((h ^ tag[i]) * 0x100000001B3UL);
        }
        return h;
    }

    private sealed class BuildFrame(byte[] typeId, byte[] fullData, List<int> children, int remaining)
    {
        public byte[] TypeId { get; } = typeId;
        public byte[] FullData { get; } = fullData;
        public List<int> Children { get; } = children;
        public int Remaining { get; set; } = remaining;
    }
}

public sealed class EmbeddedNode(byte[] typeId, byte[] fullData, int[] children)
{
    public byte[] TypeId { get; } = typeId;
    public byte[] FullData { get; } = fullData;
    public ReadOnlySpan<byte> Payload => FullData.AsSpan(16);
    public int[] Children { get; } = children;
}

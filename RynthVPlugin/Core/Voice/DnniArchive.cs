using System.Buffers.Binary;
using System.Numerics;
using System.Security.Cryptography;

namespace RynthVPlugin.Core.Voice;

/// <summary>
/// DNNI v3 format constants and RSA public verification modulus (exact port of voice/format.rs).
/// </summary>
public static class DnniFormatV3
{
    public static readonly byte[] StreamConstants =
    [
        0x14, 0x37, 0x24, 0xb5, 0xd5, 0x07, 0x73, 0x76, 0x73, 0x76, 0x84, 0xa2, 0x03, 0x32, 0xae, 0x87,
    ];

    public static readonly byte[] HeaderInitializer =
    [
        0xa1, 0x2f, 0xa7, 0x5e, 0x4d, 0x49, 0x1c, 0xc4, 0xb7, 0xd0, 0x44, 0x78, 0x7e, 0x4c, 0x04, 0xbd,
        0xdd, 0x2c, 0x3a, 0x71, 0x11, 0xd2, 0xfe, 0xf0, 0xe3, 0x27, 0x78, 0x1d, 0xb5, 0xf1, 0xc8, 0xb9,
    ];

    private static readonly byte[] SignatureModulusLe =
    [
        0xc3, 0x86, 0x41, 0xf2, 0xe7, 0x1b, 0x90, 0x3f, 0x06, 0x95, 0xaf, 0x49, 0x58, 0xf6, 0x79, 0x22,
        0x52, 0xa7, 0x78, 0x89, 0x3a, 0x35, 0xd2, 0x97, 0xce, 0x85, 0x85, 0xd0, 0xb6, 0xb4, 0xec, 0x8d,
        0x52, 0xe7, 0x19, 0x99, 0xc6, 0x7e, 0x48, 0x58, 0x47, 0x30, 0xe9, 0x85, 0x9a, 0xc4, 0x1d, 0x8d,
        0x66, 0xb2, 0x45, 0x14, 0x7e, 0x32, 0x2b, 0x6b, 0xca, 0xc6, 0xfd, 0x2c, 0x4f, 0x32, 0x70, 0xa7,
        0x9a, 0x9c, 0x29, 0x63, 0x5d, 0x70, 0xff, 0x59, 0x15, 0x83, 0x71, 0x4f, 0xb9, 0x58, 0x38, 0x6a,
        0x74, 0x45, 0x55, 0x33, 0xc3, 0xbe, 0x34, 0x82, 0x6c, 0x0e, 0x0b, 0x04, 0xc2, 0x12, 0xac, 0xd2,
        0x9e, 0xb4, 0x93, 0xae, 0xcb, 0xba, 0x69, 0x59, 0x63, 0x43, 0x2d, 0xbb, 0x89, 0x79, 0x41, 0x6d,
        0xbe, 0x4f, 0x03, 0x31, 0x66, 0xe0, 0xed, 0x7d, 0x6d, 0x73, 0x55, 0xe4, 0xd1, 0x13, 0x03, 0xfa,
        0xbb, 0xa4, 0x74, 0x88, 0x57, 0x16, 0xa0, 0x7e, 0x86, 0xfa, 0x2a, 0xae, 0x7a, 0x07, 0x01, 0x7b,
        0x63, 0xc8, 0xcb, 0xd2, 0x58, 0x47, 0xec, 0x50, 0xe6, 0x97, 0x2c, 0x30, 0xea, 0xcc, 0x68, 0x11,
        0x88, 0xd9, 0x9e, 0x6a, 0x46, 0x87, 0x05, 0xf8, 0x7c, 0x64, 0xc9, 0x09, 0x41, 0x2f, 0x79, 0x53,
        0xf0, 0x75, 0xbd, 0xf0, 0x06, 0x7b, 0x08, 0x7a, 0xdd, 0x7d, 0xfe, 0x8a, 0xdc, 0x68, 0xa5, 0x78,
        0xd6, 0x2b, 0x81, 0x69, 0x5c, 0x40, 0x2f, 0x2a, 0xff, 0x20, 0x96, 0xbb, 0x38, 0xc7, 0x08, 0x72,
        0x4d, 0x40, 0x7e, 0x5e, 0x6f, 0xf6, 0xc2, 0x1b, 0x83, 0xaf, 0x43, 0x4e, 0xf0, 0x0f, 0xd2, 0xa2,
        0x09, 0x15, 0xd9, 0x92, 0x90, 0xca, 0xa4, 0x41, 0x1e, 0x01, 0xa5, 0x3e, 0xf4, 0xb8, 0xa7, 0x10,
        0xa3, 0x9b, 0xe3, 0xad, 0xd0, 0x05, 0x5f, 0x48, 0x42, 0xd7, 0xf2, 0xcb, 0x53, 0xaf, 0x0c, 0x85,
    ];

    public static readonly BigInteger Modulus = new(SignatureModulusLe, isUnsigned: true, isBigEndian: false);

    public static readonly byte[] ConfigurationId =
    [
        0x21, 0x19, 0x4a, 0xe9, 0x56, 0x77, 0x3e, 0x78, 0x8d, 0x0e, 0x8c, 0xe2, 0xd3, 0x26, 0xbc, 0x44,
    ];
}

public sealed class DnniResource
{
    public required byte[] Id { get; init; }
    public required uint Flag { get; init; }
    public required int Offset { get; init; }
    public required int Length { get; init; }
    public required byte[] Nonce { get; init; }
    public required byte[] Digest { get; init; }
    public bool Verified { get; set; }
}

/// <summary>
/// Exact C# port of `cubeww/rynthv/src/synthesis/voice/archive.rs`:
/// Reads, verifies, and decodes DNNI v3 containers used by SV2 and SV2-compatible voicebanks.
/// </summary>
public sealed class DnniArchive
{
    private static readonly byte[] Magic = [0xff, 0x00, 0xca, 0x7f, 0x03, 0x00, 0x00, 0x00];

    private readonly byte[] _bytes;
    private readonly byte[] _material;
    private readonly Dictionary<string, int> _indices;

    public string FilePath { get; }
    public IReadOnlyList<DnniResource> Resources { get; }

    private DnniArchive(string filePath, byte[] bytes, byte[] material, List<DnniResource> resources, Dictionary<string, int> indices)
    {
        FilePath = filePath;
        _bytes = bytes;
        _material = material;
        Resources = resources;
        _indices = indices;
    }

    public static DnniArchive Load(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        if (bytes.Length < 0x149 || !bytes.AsSpan(0, 8).SequenceEqual(Magic))
            throw new VoiceException("Invalid DNNI v3 magic or truncated header.");

        VerifySignature(bytes);

        byte[] nonce = bytes.AsSpan(0x118, 12).ToArray();
        byte[] material = DnniStream.Decode(
            bytes.AsSpan(0x124, 32),
            DnniFormatV3.StreamConstants,
            DnniFormatV3.HeaderInitializer,
            nonce,
            0);

        byte[] countBytes = DnniStream.Decode(
            bytes.AsSpan(0x144, 4),
            DnniFormatV3.StreamConstants,
            material,
            nonce,
            0);
        int count = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(countBytes));
        if (count < 0 || count > 0x07ff_ffff)
            throw new VoiceException("DNNI resource count exceeds format limit.");

        int tableLen = checked(count * 56);
        if (0x148 + tableLen > bytes.Length)
            throw new VoiceException("DNNI resource table exceeds file length.");

        // Index digest covers [0x18 .. 0x18 + 0x118 + tableLen]
        int checkedLen = checked(0x118 + tableLen);
        if (0x18 + checkedLen > bytes.Length)
            throw new VoiceException("DNNI index digest range out of bounds.");

        byte[] indexBuf = new byte[4 + 12 + 32 + checkedLen + 32 + 12];
        int p = 0;
        BinaryPrimitives.WriteUInt32LittleEndian(indexBuf.AsSpan(p, 4), (uint)checkedLen); p += 4;
        nonce.CopyTo(indexBuf, p); p += 12;
        material.CopyTo(indexBuf, p); p += 32;
        bytes.AsSpan(0x18, checkedLen).CopyTo(indexBuf.AsSpan(p, checkedLen)); p += checkedLen;
        material.CopyTo(indexBuf, p); p += 32;
        nonce.CopyTo(indexBuf, p);
        byte[] expectedIndexDigest = XxHash3.Hash128Bytes(indexBuf);
        if (!expectedIndexDigest.AsSpan().SequenceEqual(bytes.AsSpan(8, 16)))
            throw new VoiceException("DNNI index digest mismatch.");

        byte[] table = DnniStream.Decode(
            bytes.AsSpan(0x148, tableLen),
            DnniFormatV3.StreamConstants,
            material,
            nonce,
            4);

        var resources = new List<DnniResource>(count);
        var indices = new Dictionary<string, int>(count, StringComparer.Ordinal);

        for (int i = 0; i < count; i++)
        {
            ReadOnlySpan<byte> rec = table.AsSpan(i * 56, 56);
            byte[] digest = rec.Slice(0, 16).ToArray();
            byte[] id = rec.Slice(16, 16).ToArray();
            uint flag = BinaryPrimitives.ReadUInt32LittleEndian(rec.Slice(32, 4));
            byte[] resNonce = rec.Slice(36, 12).ToArray();
            int resOff = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(rec.Slice(48, 4)));
            int resLen = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(rec.Slice(52, 4)));

            if (flag > 1 || resOff < 0 || resLen < 0 || resOff + resLen > bytes.Length)
                throw new VoiceException($"Invalid DNNI resource at index {i}.");

            string idKey = Convert.ToHexString(id);
            if (!indices.TryAdd(idKey, i))
                throw new VoiceException($"Duplicate DNNI resource ID at index {i}.");

            resources.Add(new DnniResource
            {
                Id = id,
                Flag = flag,
                Offset = resOff,
                Length = resLen,
                Nonce = resNonce,
                Digest = digest
            });
        }

        return new DnniArchive(path, bytes, material, resources, indices);
    }

    public int? FindIndex(ReadOnlySpan<byte> resourceId)
    {
        return _indices.TryGetValue(Convert.ToHexString(resourceId), out int idx) ? idx : null;
    }

    public bool HasResource(byte[] resourceId) => _indices.ContainsKey(Convert.ToHexString(resourceId));

    public byte[] Read(int index)
    {
        var res = Verify(index);
        ReadOnlySpan<byte> src = _bytes.AsSpan(res.Offset, res.Length);
        if (res.Flag == 0)
            return src.ToArray();
        return DnniStream.Decode(src, DnniFormatV3.StreamConstants, _material, res.Nonce, 0);
    }

    public byte[] Prefix(int index, int maxBytes)
    {
        var res = Verify(index);
        int take = Math.Min(maxBytes, res.Length);
        ReadOnlySpan<byte> src = _bytes.AsSpan(res.Offset, take);
        if (res.Flag == 0)
            return src.ToArray();
        return DnniStream.Decode(src, DnniFormatV3.StreamConstants, _material, res.Nonce, 0);
    }

    private DnniResource Verify(int index)
    {
        if ((uint)index >= (uint)Resources.Count)
            throw new VoiceException($"Unknown DNNI resource index {index}.");
        var res = Resources[index];
        if (res.Verified) return res;

        uint digestLen = checked((uint)res.Length + 20u);
        byte[] buf = new byte[4 + 12 + 32 + 16 + 4 + res.Length + 32 + 12];
        int p = 0;
        BinaryPrimitives.WriteUInt32LittleEndian(buf.AsSpan(p, 4), digestLen); p += 4;
        res.Nonce.CopyTo(buf, p); p += 12;
        _material.CopyTo(buf, p); p += 32;
        res.Id.CopyTo(buf, p); p += 16;
        BinaryPrimitives.WriteUInt32LittleEndian(buf.AsSpan(p, 4), res.Flag); p += 4;
        _bytes.AsSpan(res.Offset, res.Length).CopyTo(buf.AsSpan(p, res.Length)); p += res.Length;
        _material.CopyTo(buf, p); p += 32;
        res.Nonce.CopyTo(buf, p);

        byte[] actual = XxHash3.Hash128Bytes(buf);
        if (!actual.AsSpan().SequenceEqual(res.Digest))
            throw new VoiceException($"DNNI resource digest mismatch at index {index}.");

        res.Verified = true;
        return res;
    }

    private static void VerifySignature(byte[] bytes)
    {
        byte[] message = new byte[48];
        message[0] = 0;
        bytes.AsSpan(0x118, 12).CopyTo(message.AsSpan(1, 12));
        message[13] = 0xff;
        message[14] = 0xfe;
        bytes.AsSpan(0x124, 32).CopyTo(message.AsSpan(15, 32));
        message[47] = 1;

        var sig = new BigInteger(bytes.AsSpan(0x18, 0x100), isUnsigned: true, isBigEndian: false);
        var decoded = BigInteger.ModPow(sig, 3, DnniFormatV3.Modulus);
        byte[] decodedBytes = decoded.ToByteArray(isUnsigned: true, isBigEndian: false);
        byte[] low = new byte[16];
        int copyLen = Math.Min(decodedBytes.Length, 16);
        decodedBytes.AsSpan(0, copyLen).CopyTo(low);

        byte[] expected = XxHash3.Hash128Bytes(message);
        if (!low.AsSpan().SequenceEqual(expected))
            throw new VoiceException("DNNI header signature verification failed.");
    }
}

/// <summary>
/// Loads a directory of SV2 / SV2-compatible `.dnni` files into configuration + role-keyed trees
/// (exact port of voice/inventory.rs + voice/inventory/inspect.rs).
/// </summary>
public sealed class DnniVoicePackage
{
    private static readonly UInt128 EmbeddedF0Id = UInt128.Parse("f82b01e4d6811e3929adc88975d18bdd", System.Globalization.NumberStyles.HexNumber);
    private static readonly UInt128 EmbeddedTimbreId = UInt128.Parse("f1ae8760a5d09483514e0211f299af0f", System.Globalization.NumberStyles.HexNumber);
    private static readonly UInt128 IndexedDurationId = UInt128.Parse("bc72d4467151f7763681c6765678bb13", System.Globalization.NumberStyles.HexNumber);
    private static readonly UInt128 IndexedF0Id = UInt128.Parse("34620edf25443fa373c2ee09ae6de624", System.Globalization.NumberStyles.HexNumber);
    private static readonly UInt128 IndexedTimbreId = UInt128.Parse("a3d15b952e72382824a13092648ea34e", System.Globalization.NumberStyles.HexNumber);
    private static readonly UInt128 IndexedVocoderId = UInt128.Parse("a95bea71e057b1ae3b7924462d6ca9aa", System.Globalization.NumberStyles.HexNumber);

    public required VoiceConfiguration Configuration { get; init; }
    public required RynthVPlugin.Core.Inference.PreparedTree DurationTree { get; init; }
    public required RynthVPlugin.Core.Inference.PreparedTree F0Tree { get; init; }
    public required RynthVPlugin.Core.Inference.PreparedTree TimbreTree { get; init; }
    public required RynthVPlugin.Core.Inference.PreparedTree VocoderTree { get; init; }

    public static DnniVoicePackage Load(string directory, string? pluginDataDir = null)
    {
        var dnniFiles = Directory.EnumerateFiles(directory, "*.dnni", SearchOption.AllDirectories)
            .OrderBy(p => p, StringComparer.Ordinal)
            .ToList();
        if (dnniFiles.Count == 0)
            throw new VoiceException($"No .dnni files found in '{directory}'.");

        VoiceConfiguration? config = null;
        var models = new Dictionary<string, RynthVPlugin.Core.Inference.PreparedTree>(StringComparer.Ordinal);
        Exception? fileFailure = null;

        foreach (string path in dnniFiles)
        {
            DnniArchive archive;
            try
            {
                archive = DnniArchive.Load(path);
            }
            catch (Exception ex)
            {
                fileFailure = ex;
                continue;
            }

            if (archive.FindIndex(DnniFormatV3.ConfigurationId) is int cfgIdx)
            {
                if (config is not null)
                    throw new VoiceException("Multiple voice configurations found across .dnni files.");
                config = VoiceConfiguration.ParseDnni(archive.Read(cfgIdx));
            }

            for (int i = 0; i < archive.Resources.Count; i++)
            {
                var res = archive.Resources[i];
                UInt128 id128 = BinaryPrimitives.ReadUInt128LittleEndian(res.Id);
                byte[] prefix = archive.Prefix(i, 32);

                if (prefix.Length >= 4 && prefix[0] == 0xff && prefix[1] == 0x00 && prefix[2] == 0xca && prefix[3] == 0x7f)
                {
                    string? embRole = id128 == EmbeddedF0Id ? "f0" : (id128 == EmbeddedTimbreId ? "timbre" : null);
                    if (embRole is null)
                        continue;
                    var emb = EmbeddedModel.Parse(archive.Read(i));
                    models[embRole] = RynthVPlugin.Core.Inference.PreparedTree.Prepare(emb);
                    continue;
                }

                string? idxRole = id128 == IndexedDurationId ? "duration"
                    : id128 == IndexedF0Id ? "f0"
                    : id128 == IndexedTimbreId ? "timbre"
                    : id128 == IndexedVocoderId ? "vocoder"
                    : null;

                if (idxRole is not null)
                {
                    var tree = ModuleTree.Parse(archive.Read(i), archive.HasResource);
                    models[idxRole] = RynthVPlugin.Core.Inference.PreparedTree.PrepareIndexed(archive, tree);
                }
            }
        }

        bool completeCore = models.ContainsKey("f0") && models.ContainsKey("timbre") && models.ContainsKey("vocoder");
        if (fileFailure is not null && (config is null || !completeCore))
            throw fileFailure;

        if (config is null)
            throw new VoiceException("SV2 voice directory is missing the voice configuration resource.");

        // If local duration model is missing, attempt automatic resolution from shared external duration pool
        if (!models.ContainsKey("duration") && models.TryGetValue("f0", out var f0Tree) && !string.IsNullOrEmpty(pluginDataDir))
        {
            var sharedDur = DurationModelStore.FindCompatible(pluginDataDir, config.Family, f0Tree);
            if (sharedDur is not null)
                models["duration"] = sharedDur;
        }

        foreach (string req in new[] { "duration", "f0", "timbre", "vocoder" })
        {
            if (!models.ContainsKey(req))
            {
                if (req == "duration")
                    throw new VoiceException("SV2 声库缺少时长模型（duration），且未在插件设置中导入兼容的外置共享时长模型（.dnni）。");
                throw new VoiceException($"SV2 voice is missing required local model: {req}.");
            }
        }

        return new DnniVoicePackage
        {
            Configuration = config,
            DurationTree = models["duration"],
            F0Tree = models["f0"],
            TimbreTree = models["timbre"],
            VocoderTree = models["vocoder"],
        };
    }

    public static VoiceConfiguration? TryReadConfiguration(string directory)
    {
        foreach (string path in Directory.EnumerateFiles(directory, "*.dnni", SearchOption.AllDirectories))
        {
            try
            {
                var archive = DnniArchive.Load(path);
                if (archive.FindIndex(DnniFormatV3.ConfigurationId) is int cfgIdx)
                    return VoiceConfiguration.ParseDnni(archive.Read(cfgIdx));
            }
            catch { }
        }
        return null;
    }
}

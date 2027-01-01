using System.Buffers.Binary;
using System.Globalization;
using System.Numerics;

namespace RynthVPlugin.Core.Voice;

public enum DnniArtworkRole
{
    Avatar,
    Portrait
}

public sealed record DnniExtractedArtwork(byte[]? AvatarBytes, byte[]? PortraitBytes);

/// <summary>
/// Lightweight streaming extractor for SV2 / SV2-compatible `.dnni` embedded PNG artwork
/// (exact port of `rynthvx/src/synthesis/voice/catalog/{artwork.rs, resource.rs, resource/sniff.rs}`).
/// Reads only the DNNI header, resource index table, and targeted artwork/config payloads without
/// loading multi-hundred-MB model files into memory.
/// </summary>
public static class DnniArtworkExtractor
{
    public const int PngHeaderBytes = 33;
    private const int HeaderBytes = 0x148;
    private const int MaxIndexBytes = 16 * 1024 * 1024;
    private const int MaxConfigurationBytes = 64 * 1024;
    private const int MaxArtworkBytes = 8 * 1024 * 1024;

    private static readonly byte[] DnniV3Magic = [0xff, 0x00, 0xca, 0x7f, 0x03, 0x00, 0x00, 0x00];
    private static readonly byte[] PngSignature = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

    // Known SV2 avatar resource IDs (big-endian UInt128, matching rynthvx artwork.rs)
    private static readonly UInt128[] KnownAvatarIds =
    [
        UInt128.Parse("b8ee1171c55fb5927807ea16c297a90b", NumberStyles.HexNumber),
        UInt128.Parse("a6417d1ec535696a90c40e50c2e08b17", NumberStyles.HexNumber),
        UInt128.Parse("99eff93490e55c939ed832f19d9542ec", NumberStyles.HexNumber),
        UInt128.Parse("7605328cd3c57e0a0e271b4c590ef368", NumberStyles.HexNumber),
        UInt128.Parse("db7c34f026a76005fbc94064770cf7a9", NumberStyles.HexNumber),
        UInt128.Parse("550be9026df5898b6e70beebf545946d", NumberStyles.HexNumber),
    ];

    // Known SV2 portrait resource IDs (big-endian UInt128, matching rynthvx artwork.rs)
    private static readonly UInt128[] KnownPortraitIds =
    [
        UInt128.Parse("175803adc810aba27ec51bb4df92d5e3", NumberStyles.HexNumber),
        UInt128.Parse("d9034be2ee55b382bf88c39ef6a56150", NumberStyles.HexNumber),
        UInt128.Parse("6548e7845b2ad4599d1416ed08e96272", NumberStyles.HexNumber),
        UInt128.Parse("691000f1b4fc53217efbb81d34ddccdd", NumberStyles.HexNumber),
    ];

    /// <summary>
    /// Classifies a 16-byte DNNI resource ID into Avatar or Portrait if it matches a known SV2 ID.
    /// </summary>
    public static DnniArtworkRole? ClassifyResourceId(ReadOnlySpan<byte> resourceId)
    {
        if (resourceId.Length != 16)
            return null;

        UInt128 id = BinaryPrimitives.ReadUInt128BigEndian(resourceId);
        foreach (var known in KnownAvatarIds)
        {
            if (id == known) return DnniArtworkRole.Avatar;
        }
        foreach (var known in KnownPortraitIds)
        {
            if (id == known) return DnniArtworkRole.Portrait;
        }
        return null;
    }

    /// <summary>
    /// Validates a PNG header (at least 33 bytes) and extracts its (width, height) from IHDR.
    /// </summary>
    public static bool TryReadPngDimensions(ReadOnlySpan<byte> bytes, out uint width, out uint height)
    {
        width = 0;
        height = 0;
        if (bytes.Length < PngHeaderBytes)
            return false;
        if (!bytes[..8].SequenceEqual(PngSignature))
            return false;
        if (BinaryPrimitives.ReadUInt32BigEndian(bytes.Slice(8, 4)) != 13u)
            return false;
        if (bytes[12] != (byte)'I' || bytes[13] != (byte)'H' || bytes[14] != (byte)'D' || bytes[15] != (byte)'R')
            return false;

        uint w = BinaryPrimitives.ReadUInt32BigEndian(bytes.Slice(16, 4));
        uint h = BinaryPrimitives.ReadUInt32BigEndian(bytes.Slice(20, 4));
        if (w == 0 || h == 0 || w > 8192 || h > 16384 || (ulong)w * h > 32_000_000UL)
            return false;

        width = w;
        height = h;
        return true;
    }

    /// <summary>
    /// Classifies an unknown PNG resource by its aspect ratio:
    /// square (within 5% tolerance) -> Avatar; taller than wide -> Portrait.
    /// </summary>
    public static DnniArtworkRole? ClassifyPngHeader(ReadOnlySpan<byte> header)
    {
        if (!TryReadPngDimensions(header, out uint width, out uint height))
            return null;

        uint diff = width >= height ? width - height : height - width;
        if (diff <= width / 20u)
            return DnniArtworkRole.Avatar;
        return height > width ? DnniArtworkRole.Portrait : null;
    }

    /// <summary>
    /// Lightweight streaming reader for VoiceConfiguration from a directory of `.dnni` files
    /// (avoids loading entire multi-hundred-MB `.dnni` files into RAM).
    /// </summary>
    public static VoiceConfiguration? TryReadConfigurationStreaming(string directory)
    {
        if (!Directory.Exists(directory))
            return null;

        foreach (string path in Directory.EnumerateFiles(directory, "*.dnni", SearchOption.AllDirectories)
                     .OrderBy(p => p, StringComparer.Ordinal))
        {
            try
            {
                using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
                if (!TryReadIndex(fs, out byte[] material, out byte[] table))
                    continue;

                int count = table.Length / 56;
                for (int i = 0; i < count; i++)
                {
                    ReadOnlySpan<byte> rec = table.AsSpan(i * 56, 56);
                    if (rec.Slice(16, 16).SequenceEqual(DnniFormatV3.ConfigurationId))
                    {
                        byte[]? cfgBytes = TryReadPayload(fs, rec, material, MaxConfigurationBytes);
                        if (cfgBytes is not null)
                            return VoiceConfiguration.ParseDnni(cfgBytes);
                    }
                }
            }
            catch
            {
                // Ignore corrupt/non-voice .dnni files during metadata probing
            }
        }
        return null;
    }

    /// <summary>
    /// Extracts embedded Avatar and Portrait PNGs from `.dnni` files in a directory using
    /// streaming header/index reads plus PNG header sniffing fallback.
    /// </summary>
    public static DnniExtractedArtwork ExtractFromDirectory(string directory)
    {
        byte[]? avatar = null;
        byte[]? portrait = null;

        if (!Directory.Exists(directory))
            return new DnniExtractedArtwork(null, null);

        foreach (string path in Directory.EnumerateFiles(directory, "*.dnni", SearchOption.AllDirectories)
                     .OrderBy(p => p, StringComparer.Ordinal))
        {
            if (avatar is not null && portrait is not null)
                break;

            try
            {
                ExtractFromFile(path, ref avatar, ref portrait);
            }
            catch
            {
                // Artwork is cosmetic; skip unreadable .dnni files
            }
        }

        return new DnniExtractedArtwork(avatar, portrait);
    }

    /// <summary>
    /// Extracts embedded artwork from `.dnni` files in <paramref name="directory"/> and saves
    /// `profile.png` (avatar) and `background.png` (portrait) to <paramref name="directory"/>
    /// when missing. Returns paths (if saved) and raw bytes (even if directory is read-only).
    /// </summary>
    public static (string? AvatarPath, string? PortraitPath, byte[]? AvatarBytes, byte[]? PortraitBytes)
        ExtractAndSave(string directory, bool writeCheckedMarker = false)
    {
        string profilePath = Path.Combine(directory, "profile.png");
        string bgPath = Path.Combine(directory, "background.png");

        bool hasProfile = File.Exists(profilePath);
        bool hasBg = File.Exists(bgPath);
        if (hasProfile && hasBg)
            return (profilePath, bgPath, null, null);

        var extracted = ExtractFromDirectory(directory);
        string? savedAvatar = hasProfile ? profilePath : null;
        string? savedPortrait = hasBg ? bgPath : null;

        if (!hasProfile && extracted.AvatarBytes is not null)
        {
            try
            {
                File.WriteAllBytes(profilePath, extracted.AvatarBytes);
                savedAvatar = profilePath;
            }
            catch
            {
                // Directory might be read-only; caller still receives raw AvatarBytes
            }
        }

        if (!hasBg && extracted.PortraitBytes is not null)
        {
            try
            {
                File.WriteAllBytes(bgPath, extracted.PortraitBytes);
                savedPortrait = bgPath;
            }
            catch
            {
                // Directory might be read-only; caller still receives raw PortraitBytes
            }
        }

        if (writeCheckedMarker && savedAvatar is null && savedPortrait is null &&
            extracted.AvatarBytes is null && extracted.PortraitBytes is null)
        {
            try
            {
                File.WriteAllText(Path.Combine(directory, ".artwork-checked"), "1");
            }
            catch
            {
                // Ignore if read-only
            }
        }

        return (savedAvatar, savedPortrait, extracted.AvatarBytes, extracted.PortraitBytes);
    }

    private static void ExtractFromFile(string path, ref byte[]? avatar, ref byte[]? portrait)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        if (!TryReadIndex(fs, out byte[] material, out byte[] table))
            return;

        int count = table.Length / 56;
        var unknownCandidates = new List<int>();

        // Pass 1: Check known SV2 avatar / portrait resource IDs
        for (int i = 0; i < count; i++)
        {
            ReadOnlySpan<byte> rec = table.AsSpan(i * 56, 56);
            ReadOnlySpan<byte> id = rec.Slice(16, 16);
            uint length = BinaryPrimitives.ReadUInt32LittleEndian(rec.Slice(52, 4));

            var role = ClassifyResourceId(id);
            if (role is not null)
            {
                bool needed = (role == DnniArtworkRole.Avatar && avatar is null) ||
                              (role == DnniArtworkRole.Portrait && portrait is null);
                if (!needed)
                    continue;

                byte[]? bytes = TryReadPayload(fs, rec, material, MaxArtworkBytes);
                if (bytes is not null && TryReadPngDimensions(bytes, out _, out _))
                {
                    if (role == DnniArtworkRole.Avatar)
                        avatar = bytes;
                    else
                        portrait = bytes;
                }
            }
            else if (length >= PngHeaderBytes && length <= MaxArtworkBytes &&
                     !id.SequenceEqual(DnniFormatV3.ConfigurationId))
            {
                unknownCandidates.Add(i);
            }
        }

        // Pass 2: Sniff unknown resources for PNG headers (for repackaged SV2 banks)
        if (avatar is null || portrait is null)
        {
            byte[] headerBuf = new byte[PngHeaderBytes];
            foreach (int idx in unknownCandidates)
            {
                if (avatar is not null && portrait is not null)
                    break;

                ReadOnlySpan<byte> rec = table.AsSpan(idx * 56, 56);
                uint offset = BinaryPrimitives.ReadUInt32LittleEndian(rec.Slice(48, 4));
                uint flag = BinaryPrimitives.ReadUInt32LittleEndian(rec.Slice(32, 4));

                if ((long)offset + PngHeaderBytes > fs.Length)
                    continue;

                fs.Seek(offset, SeekOrigin.Begin);
                if (!ReadExact(fs, headerBuf))
                    continue;

                byte[] decodedHeader = flag == 1
                    ? DnniStream.Decode(headerBuf, DnniFormatV3.StreamConstants, material, rec.Slice(36, 12), 0)
                    : headerBuf;

                var role = ClassifyPngHeader(decodedHeader);
                if (role is null)
                    continue;

                bool needed = (role == DnniArtworkRole.Avatar && avatar is null) ||
                              (role == DnniArtworkRole.Portrait && portrait is null);
                if (!needed)
                    continue;

                byte[]? bytes = TryReadPayload(fs, rec, material, MaxArtworkBytes);
                if (bytes is not null && TryReadPngDimensions(bytes, out _, out _))
                {
                    if (role == DnniArtworkRole.Avatar)
                        avatar = bytes;
                    else
                        portrait = bytes;
                }
            }
        }
    }

    private static bool TryReadIndex(FileStream fs, out byte[] material, out byte[] table)
    {
        material = [];
        table = [];
        long fileLen = fs.Length;
        if (fileLen < HeaderBytes)
            return false;

        byte[] header = new byte[HeaderBytes];
        fs.Seek(0, SeekOrigin.Begin);
        if (!ReadExact(fs, header))
            return false;

        if (!header.AsSpan(0, 8).SequenceEqual(DnniV3Magic))
            return false;

        if (!VerifyHeaderSignature(header))
            return false;

        byte[] nonce = header.AsSpan(0x118, 12).ToArray();
        material = DnniStream.Decode(
            header.AsSpan(0x124, 32),
            DnniFormatV3.StreamConstants,
            DnniFormatV3.HeaderInitializer,
            nonce,
            0);

        byte[] countBytes = DnniStream.Decode(
            header.AsSpan(0x144, 4),
            DnniFormatV3.StreamConstants,
            material,
            nonce,
            0);
        uint count = BinaryPrimitives.ReadUInt32LittleEndian(countBytes);
        ulong tableLen64 = (ulong)count * 56UL;
        if (tableLen64 > MaxIndexBytes || (ulong)HeaderBytes + tableLen64 > (ulong)fileLen)
            return false;

        int tableLen = (int)tableLen64;
        byte[] rawTable = new byte[tableLen];
        if (!ReadExact(fs, rawTable))
            return false;

        // Verify index XXH3-128 digest
        int checkedLen = checked(0x118 + tableLen);
        int headerTailLen = header.Length - 0x18; // 0x130
        byte[] indexBuf = new byte[4 + 12 + 32 + checkedLen + 32 + 12];
        int p = 0;
        BinaryPrimitives.WriteUInt32LittleEndian(indexBuf.AsSpan(p, 4), (uint)checkedLen); p += 4;
        nonce.CopyTo(indexBuf, p); p += 12;
        material.CopyTo(indexBuf, p); p += 32;
        int fromHeader = Math.Min(checkedLen, headerTailLen);
        header.AsSpan(0x18, fromHeader).CopyTo(indexBuf.AsSpan(p, fromHeader)); p += fromHeader;
        if (checkedLen > headerTailLen)
        {
            int fromTable = checkedLen - headerTailLen;
            rawTable.AsSpan(0, fromTable).CopyTo(indexBuf.AsSpan(p, fromTable)); p += fromTable;
        }
        material.CopyTo(indexBuf, p); p += 32;
        nonce.CopyTo(indexBuf, p);

        byte[] expectedDigest = XxHash3.Hash128Bytes(indexBuf);
        if (!expectedDigest.AsSpan().SequenceEqual(header.AsSpan(8, 16)))
            return false;

        table = DnniStream.Decode(rawTable, DnniFormatV3.StreamConstants, material, nonce, 4);

        // Basic bounds sanity check for all records
        for (int i = 0; i < (int)count; i++)
        {
            ReadOnlySpan<byte> rec = table.AsSpan(i * 56, 56);
            uint flag = BinaryPrimitives.ReadUInt32LittleEndian(rec.Slice(32, 4));
            ulong offset = BinaryPrimitives.ReadUInt32LittleEndian(rec.Slice(48, 4));
            ulong length = BinaryPrimitives.ReadUInt32LittleEndian(rec.Slice(52, 4));
            if (flag > 1 || offset + length > (ulong)fileLen)
                return false;
        }

        return true;
    }

    private static byte[]? TryReadPayload(FileStream fs, ReadOnlySpan<byte> record, byte[] material, int maxBytes)
    {
        uint length = BinaryPrimitives.ReadUInt32LittleEndian(record.Slice(52, 4));
        if (length > (uint)maxBytes)
            return null;

        uint offset = BinaryPrimitives.ReadUInt32LittleEndian(record.Slice(48, 4));
        if ((ulong)offset + length > (ulong)fs.Length)
            return null;

        byte[] source = new byte[length];
        fs.Seek(offset, SeekOrigin.Begin);
        if (!ReadExact(fs, source))
            return null;

        uint flag = BinaryPrimitives.ReadUInt32LittleEndian(record.Slice(32, 4));
        ReadOnlySpan<byte> nonce = record.Slice(36, 12);
        ReadOnlySpan<byte> id = record.Slice(16, 16);
        ReadOnlySpan<byte> expectedDigest = record.Slice(0, 16);

        uint digestLen = checked(length + 20u);
        byte[] buf = new byte[4 + 12 + 32 + 16 + 4 + source.Length + 32 + 12];
        int p = 0;
        BinaryPrimitives.WriteUInt32LittleEndian(buf.AsSpan(p, 4), digestLen); p += 4;
        nonce.CopyTo(buf.AsSpan(p, 12)); p += 12;
        material.CopyTo(buf, p); p += 32;
        id.CopyTo(buf.AsSpan(p, 16)); p += 16;
        BinaryPrimitives.WriteUInt32LittleEndian(buf.AsSpan(p, 4), flag); p += 4;
        source.CopyTo(buf, p); p += source.Length;
        material.CopyTo(buf, p); p += 32;
        nonce.CopyTo(buf.AsSpan(p, 12));

        byte[] actual = XxHash3.Hash128Bytes(buf);
        if (!actual.AsSpan().SequenceEqual(expectedDigest))
            return null;

        return flag == 1
            ? DnniStream.Decode(source, DnniFormatV3.StreamConstants, material, nonce, 0)
            : source;
    }

    private static bool VerifyHeaderSignature(byte[] header)
    {
        byte[] message = new byte[48];
        message[0] = 0;
        header.AsSpan(0x118, 12).CopyTo(message.AsSpan(1, 12));
        message[13] = 0xff;
        message[14] = 0xfe;
        header.AsSpan(0x124, 32).CopyTo(message.AsSpan(15, 32));
        message[47] = 1;

        var sig = new BigInteger(header.AsSpan(0x18, 0x100), isUnsigned: true, isBigEndian: false);
        var decoded = BigInteger.ModPow(sig, 3, DnniFormatV3.Modulus);
        byte[] decodedBytes = decoded.ToByteArray(isUnsigned: true, isBigEndian: false);
        byte[] low = new byte[16];
        int copyLen = Math.Min(decodedBytes.Length, 16);
        decodedBytes.AsSpan(0, copyLen).CopyTo(low);

        byte[] expected = XxHash3.Hash128Bytes(message);
        return low.AsSpan().SequenceEqual(expected);
    }

    private static bool ReadExact(Stream stream, byte[] buffer)
    {
        int total = 0;
        while (total < buffer.Length)
        {
            int read = stream.Read(buffer, total, buffer.Length - total);
            if (read <= 0)
                return false;
            total += read;
        }
        return true;
    }
}

using System.Buffers.Binary;

namespace RynthVPlugin.Core.Voice;

public readonly record struct NofsRecord(byte[] Key, long StartOffset, long EndOffset)
{
    public long Length => EndOffset - StartOffset;
}

/// <summary>
/// Bit-exact C# port of `cubeww/rynthv/src/synthesis/voice/nofs/container.rs`:
/// Bounded, read-only access to the SV1 AI NOFS key/value container.
/// </summary>
public sealed class NofsArchive : IDisposable
{
    private static ReadOnlySpan<byte> Magic => [0x80, 0xf5, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x00];
    private const int IndexStart = 16;
    private const int IndexBytes = 4096;
    private const int RecordsStart = IndexStart + IndexBytes; // 4112
    private const int IndexEntriesStart = IndexStart + 6;     // 22
    private const int IndexFooter = RecordsStart - 4;         // 4108
    private const long MaxFileBytes = 2L * 1024 * 1024 * 1024;
    private const int MaxMetadataBytes = 64 * 1024;

    private readonly FileStream _file;

    public string Path { get; }
    public long Length { get; }
    public IReadOnlyList<NofsRecord> Records { get; }

    private NofsArchive(string path, long length, List<NofsRecord> records, FileStream file)
    {
        Path = path;
        Length = length;
        Records = records;
        _file = file;
    }

    public static NofsArchive Open(string path)
    {
        var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        try
        {
            long length = file.Length;
            if (length < RecordsStart || length > MaxFileBytes)
                throw new VoiceException("Invalid NOFS file size or file type");

            byte[] header = ReadExact(file, 0, RecordsStart);
            if (!header.AsSpan(0, 8).SequenceEqual(Magic))
                throw new VoiceException("Invalid NOFS signature");

            if (BinaryPrimitives.ReadUInt64LittleEndian(header.AsSpan(8, 8)) != (ulong)length)
                throw new VoiceException("NOFS declared length differs from file size");

            if (BinaryPrimitives.ReadUInt32LittleEndian(header.AsSpan(16, 4)) != IndexBytes ||
                BinaryPrimitives.ReadUInt16LittleEndian(header.AsSpan(20, 2)) != 0x1000 ||
                BinaryPrimitives.ReadUInt32LittleEndian(header.AsSpan(IndexFooter, 4)) != IndexBytes)
            {
                throw new VoiceException("Unsupported NOFS index block layout");
            }

            var indexedOffsets = ParseIndex(header, length);
            var remainingOffsets = new HashSet<long>(indexedOffsets);
            var seenKeys = new HashSet<string>(StringComparer.Ordinal);
            var records = new List<NofsRecord>(indexedOffsets.Count);
            int keyBytesTotal = 0;
            long offset = RecordsStart;

            while (offset < length)
            {
                if (!remainingOffsets.Remove(offset))
                    throw new VoiceException("NOFS index does not cover a record");

                if (length - offset < 16)
                    throw new VoiceException("Truncated NOFS record header");

                byte[] recHdr = ReadExact(file, offset, 8);
                long recordBytes = BinaryPrimitives.ReadUInt32LittleEndian(recHdr.AsSpan(0, 4));
                ushort kind = BinaryPrimitives.ReadUInt16LittleEndian(recHdr.AsSpan(4, 2));
                int keyLength = BinaryPrimitives.ReadUInt16LittleEndian(recHdr.AsSpan(6, 2));

                if (kind != 1 || recordBytes < 16L + keyLength || recordBytes > length - offset)
                    throw new VoiceException("Invalid NOFS record kind or bounds");

                keyBytesTotal += keyLength;
                if (keyBytesTotal > MaxMetadataBytes)
                    throw new VoiceException("NOFS record keys exceed metadata limit");

                byte[] key = new byte[keyLength];
                file.ReadExactly(key);
                string keySig = Convert.ToHexString(key);
                if (!seenKeys.Add(keySig))
                    throw new VoiceException("Duplicate NOFS record key");

                byte[] valLenBytes = ReadExact(file, offset + 8 + keyLength, 4);
                long valueLength = BinaryPrimitives.ReadUInt32LittleEndian(valLenBytes);
                if (recordBytes != 16L + keyLength + valueLength)
                    throw new VoiceException("NOFS record lengths disagree");

                long end = offset + recordBytes;
                byte[] footerBytes = ReadExact(file, end - 4, 4);
                if (BinaryPrimitives.ReadUInt32LittleEndian(footerBytes) != recordBytes)
                    throw new VoiceException("Invalid NOFS record footer");

                records.Add(new NofsRecord(key, offset + 12 + keyLength, end - 4));
                offset = end;
            }

            if (remainingOffsets.Count != 0 || records.Count != indexedOffsets.Count)
                throw new VoiceException("NOFS index contains missing record references");

            if (file.Length != length)
                throw new VoiceException("NOFS file changed while reading its index");

            return new NofsArchive(path, length, records, file);
        }
        catch
        {
            file.Dispose();
            throw;
        }
    }

    public byte[] Read(int index, int maxBytes)
    {
        var rec = GetRecord(index);
        if (rec.Length > maxBytes)
            throw new VoiceException("NOFS value exceeds requested read limit");
        return ReadValue(rec.StartOffset, checked((int)rec.Length));
    }

    public byte[] Prefix(int index, int maxBytes)
    {
        if (maxBytes > MaxMetadataBytes)
            throw new VoiceException("NOFS prefix exceeds metadata read limit");
        var rec = GetRecord(index);
        int len = (int)Math.Min(rec.Length, maxBytes);
        return ReadValue(rec.StartOffset, len);
    }

    private NofsRecord GetRecord(int index)
    {
        if ((uint)index >= (uint)Records.Count)
            throw new VoiceException("Unknown NOFS record index");
        return Records[index];
    }

    private byte[] ReadValue(long offset, int length)
    {
        if (_file.Length != Length)
            throw new VoiceException("NOFS file size changed after inventory");
        return ReadExact(_file, offset, length);
    }

    private static HashSet<long> ParseIndex(byte[] header, long fileLength)
    {
        var offsets = new HashSet<long>();
        int offset = IndexEntriesStart;
        while (offset + 12 <= IndexFooter)
        {
            var entry = header.AsSpan(offset, 12);
            bool allZero = true;
            for (int i = 0; i < 12; i++)
            {
                if (entry[i] != 0) { allZero = false; break; }
            }
            if (allZero) break;

            ulong rawOff = BinaryPrimitives.ReadUInt64LittleEndian(entry.Slice(4, 8));
            if (rawOff < RecordsStart || rawOff >= (ulong)fileLength || !offsets.Add((long)rawOff))
                throw new VoiceException("Invalid or duplicate NOFS index reference");

            offset += 12;
        }

        for (int i = offset; i < IndexFooter; i++)
        {
            if (header[i] != 0)
                throw new VoiceException("Nonzero NOFS index padding");
        }
        return offsets;
    }

    private static byte[] ReadExact(FileStream file, long offset, int count)
    {
        file.Seek(offset, SeekOrigin.Begin);
        byte[] buf = new byte[count];
        file.ReadExactly(buf);
        return buf;
    }

    public void Dispose() => _file.Dispose();
}

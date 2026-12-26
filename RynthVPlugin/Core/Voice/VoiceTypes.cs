using System.Buffers.Binary;

namespace RynthVPlugin.Core.Voice;

public enum VoiceFamily
{
    Sv1,
    Sv2Compatible,
    Sv2,
}

public static class VoiceFamilyExtensions
{
    public static byte ModelVersion(this VoiceFamily family) => family switch
    {
        VoiceFamily.Sv1 or VoiceFamily.Sv2Compatible => 1,
        VoiceFamily.Sv2 => 2,
        _ => 1,
    };

    public static bool RequiresIdentity(this VoiceFamily family) => family != VoiceFamily.Sv1;
}

public sealed class VoiceException : Exception
{
    public VoiceException(string message) : base(message) { }
    public VoiceException(string message, Exception inner) : base(message, inner) { }
}

internal static class BinaryGuards
{
    public static (int Start, int Length) CheckedRange(int start, int length, int total)
    {
        if (start < 0 || length < 0 || (long)start + length > total)
            throw new VoiceException("DNNI byte range exceeds its buffer");
        return (start, length);
    }

    public static uint ReadU32(ReadOnlySpan<byte> bytes, int start)
    {
        CheckedRange(start, 4, bytes.Length);
        return BinaryPrimitives.ReadUInt32LittleEndian(bytes.Slice(start, 4));
    }

    public static ulong ReadU64(ReadOnlySpan<byte> bytes, int start)
    {
        CheckedRange(start, 8, bytes.Length);
        return BinaryPrimitives.ReadUInt64LittleEndian(bytes.Slice(start, 8));
    }

    public static float ReadF32(ReadOnlySpan<byte> bytes, int start)
    {
        CheckedRange(start, 4, bytes.Length);
        return BinaryPrimitives.ReadSingleLittleEndian(bytes.Slice(start, 4));
    }

    public static int CheckedProduct(int a, int b)
    {
        try { return checked(a * b); }
        catch (OverflowException ex) { throw new VoiceException("DNNI size multiplication overflow", ex); }
    }

    public static int CheckedSum(int a, int b)
    {
        try { return checked(a + b); }
        catch (OverflowException ex) { throw new VoiceException("DNNI size addition overflow", ex); }
    }
}

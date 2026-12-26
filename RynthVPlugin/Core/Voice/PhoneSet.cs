using System.Buffers.Binary;
using System.Text;

namespace RynthVPlugin.Core.Voice;

/// <summary>
/// Phoneme inventory and unified multiphone mapping (exact port of voice/phones.rs).
/// </summary>
public sealed class PhoneSet
{
    public static readonly byte[] TypeId =
    [
        0x4F, 0x0A, 0xA7, 0x7C, 0x74, 0xF4, 0xEA, 0x4F,
        0x14, 0x5D, 0xF4, 0x36, 0xAB, 0xA8, 0xCB, 0x04
    ];

    public string Name { get; }
    public string[] Symbols { get; }
    public string[] ClassesBySymbol { get; }
    public string[] MappedSymbols { get; }
    public string[] Classes { get; }

    private readonly Dictionary<string, int> _symbolIndex;
    private readonly Dictionary<string, int> _classIndex;

    private PhoneSet(string name, string[] symbols, string[] classesBySymbol, string[] mappedSymbols, string[] classes)
    {
        Name = name;
        Symbols = symbols;
        ClassesBySymbol = classesBySymbol;
        MappedSymbols = mappedSymbols;
        Classes = classes;
        _symbolIndex = new Dictionary<string, int>(symbols.Length, StringComparer.Ordinal);
        for (int i = 0; i < symbols.Length; i++) _symbolIndex[symbols[i]] = i;
        _classIndex = new Dictionary<string, int>(classes.Length, StringComparer.Ordinal);
        for (int i = 0; i < classes.Length; i++) _classIndex[classes[i]] = i;
    }

    public static PhoneSet Parse(ReadOnlySpan<byte> fullData)
    {
        if (fullData.Length < 16 || !fullData[..16].SequenceEqual(TypeId))
            throw new VoiceException("Invalid PhoneSet type ID.");

        int offset = 16;
        string name = ReadString(fullData, ref offset);
        string[] symbols = ReadStringArray(fullData, ref offset);
        string[] classesBySymbol = ReadStringArray(fullData, ref offset);
        string[] mappedSymbols = ReadStringArray(fullData, ref offset);
        string[] classes = ReadStringArray(fullData, ref offset);

        if (offset != fullData.Length)
            throw new VoiceException($"PhoneSet '{name}' has {fullData.Length - offset} trailing bytes.");
        if (string.IsNullOrEmpty(name) || symbols.Length == 0 || classes.Length == 0)
            throw new VoiceException("PhoneSet name, symbols, or classes is empty.");
        if (symbols.Length != classesBySymbol.Length)
            throw new VoiceException($"PhoneSet '{name}' symbols/classesBySymbol length mismatch.");
        if (mappedSymbols.Length < symbols.Length)
            throw new VoiceException($"PhoneSet '{name}' mappedSymbols shorter than symbols.");

        var classSet = new HashSet<string>(classes, StringComparer.Ordinal);
        if (classSet.Count != classes.Length || classSet.Contains(""))
            throw new VoiceException($"PhoneSet '{name}' has duplicate or empty class entries.");

        var symSet = new HashSet<string>(symbols, StringComparer.Ordinal);
        if (symSet.Count != symbols.Length || symSet.Contains(""))
            throw new VoiceException($"PhoneSet '{name}' has duplicate or empty symbol entries.");

        foreach (var c in classesBySymbol)
        {
            if (!classSet.Contains(c))
                throw new VoiceException($"PhoneSet '{name}' references unknown class '{c}'.");
        }

        return new PhoneSet(name, symbols, classesBySymbol, mappedSymbols, classes);
    }

    public PhoneEntry? Lookup(string symbol)
    {
        if (!_symbolIndex.TryGetValue(symbol, out int idx))
            return null;
        string cls = ClassesBySymbol[idx];
        return new PhoneEntry(idx, symbol, cls, _classIndex[cls], MappedSymbols[idx]);
    }

    public static ResolvedPhone ResolveExplicit(
        IReadOnlyList<PhoneSet> languages,
        PhoneSet unified,
        string languageQuery,
        string token)
    {
        int? selected = null;
        if (!string.IsNullOrEmpty(languageQuery))
        {
            for (int i = 0; i < languages.Count; i++)
            {
                if (languages[i].Name.Contains(languageQuery, StringComparison.Ordinal))
                {
                    selected = i;
                    break;
                }
            }
        }

        PhoneSet source = selected.HasValue ? languages[selected.Value] : unified;
        PhoneEntry? local = source.Lookup(token);
        string mapped = local?.MappedSymbol ?? token;
        PhoneEntry? foundOpt = unified.Lookup(mapped);
        bool usedSilenceFallback = !foundOpt.HasValue;
        PhoneEntry found = foundOpt ?? unified.Lookup("sil")
            ?? throw new VoiceException("Unified PhoneSet is missing fallback symbol 'sil'.");

        return new ResolvedPhone(
            UnifiedIndex: found.Index,
            UnifiedClassIndex: found.ClassIndex,
            UnifiedSymbol: found.Symbol,
            UnifiedClass: found.Class,
            SourceClass: local?.Class ?? found.Class,
            LanguageIndex: selected ?? 0,
            UsedSilenceFallback: usedSilenceFallback);
    }

    private static string ReadString(ReadOnlySpan<byte> data, ref int offset)
    {
        if (offset + 4 > data.Length)
            throw new VoiceException("Truncated string length in PhoneSet.");
        uint len = BinaryPrimitives.ReadUInt32LittleEndian(data.Slice(offset, 4));
        offset += 4;
        if (len > (uint)(data.Length - offset))
            throw new VoiceException("Truncated string bytes in PhoneSet.");
        string s = Encoding.UTF8.GetString(data.Slice(offset, (int)len));
        offset += (int)len;
        return s;
    }

    private static string[] ReadStringArray(ReadOnlySpan<byte> data, ref int offset)
    {
        if (offset + 4 > data.Length)
            throw new VoiceException("Truncated string array count in PhoneSet.");
        uint count = BinaryPrimitives.ReadUInt32LittleEndian(data.Slice(offset, 4));
        offset += 4;
        if (count > 1_000_000)
            throw new VoiceException($"Unreasonable PhoneSet string count {count}.");
        var arr = new string[count];
        for (int i = 0; i < count; i++)
            arr[i] = ReadString(data, ref offset);
        return arr;
    }
}

public readonly record struct PhoneEntry(int Index, string Symbol, string Class, int ClassIndex, string MappedSymbol);

public readonly record struct ResolvedPhone(
    int UnifiedIndex,
    int UnifiedClassIndex,
    string UnifiedSymbol,
    string UnifiedClass,
    string SourceClass,
    int LanguageIndex,
    bool UsedSilenceFallback);

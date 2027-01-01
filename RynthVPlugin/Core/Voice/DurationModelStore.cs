using System.Buffers.Binary;
using System.Security.Cryptography;
using RynthVPlugin.Core.Inference;
using RynthVPlugin.Core.Stages;

namespace RynthVPlugin.Core.Voice;

/// <summary>
/// Manages shared external SV2 / SV2-Compatible `.dnni` duration models in `<pluginDataDir>/sv-duration-models/`
/// (exact port of duration_models.rs + voice/inventory/shared_duration/*).
/// Allows SV2 voicebanks that ship without an embedded duration model to resolve a compatible shared model automatically.
/// </summary>
public static class DurationModelStore
{
    private static readonly UInt128 IndexedDurationId =
        UInt128.Parse("bc72d4467151f7763681c6765678bb13", System.Globalization.NumberStyles.HexNumber);

    private static readonly byte[] Sv2DurationRootTypeId =
    [
        0x79, 0x89, 0x80, 0x56, 0xda, 0x67, 0x05, 0x76, 0xf9, 0x26, 0x2c, 0x16, 0xbe, 0xa8, 0x77, 0x05
    ];

    private static readonly byte[] CompatibleDurationRootTypeId =
    [
        0x48, 0xdf, 0x3a, 0xa0, 0xe8, 0x90, 0x14, 0x83, 0xaa, 0x2f, 0x1f, 0xa3, 0x94, 0x79, 0x4b, 0xeb
    ];

    private static readonly byte[] PhoneticMapTypeId =
    [
        0x8b, 0x27, 0xf0, 0x15, 0x47, 0x0c, 0x68, 0x9d, 0x3c, 0x86, 0x93, 0x9f, 0x6a, 0x0e, 0xd0, 0x1d
    ];

    public sealed record StoredDurationModelInfo(string FileName, long Bytes, string Kind);

    public static string GetDirectory(string pluginDataDir) => Path.Combine(pluginDataDir, "sv-duration-models");

    public static List<StoredDurationModelInfo> ListModels(string pluginDataDir)
    {
        string dir = GetDirectory(pluginDataDir);
        var list = new List<StoredDurationModelInfo>();
        if (!Directory.Exists(dir)) return list;

        foreach (string path in Directory.EnumerateFiles(dir, "*.dnni", SearchOption.AllDirectories)
                     .OrderBy(p => p, StringComparer.Ordinal))
        {
            var fi = new FileInfo(path);
            string kind = InspectDurationKind(path);
            list.Add(new StoredDurationModelInfo(Path.GetRelativePath(dir, path).Replace('\\', '/'), fi.Length, kind));
        }
        return list;
    }

    public static (string TargetPath, bool Added) ImportBytes(string pluginDataDir, byte[] bytes, string? originalName = null)
    {
        if (bytes.Length < 0x149)
            throw new VoiceException("Duration model file is too small to be a valid DNNI v3 archive.");

        string dir = GetDirectory(pluginDataDir);
        Directory.CreateDirectory(dir);

        // Deduplicate by exact byte content
        foreach (string existing in Directory.EnumerateFiles(dir, "*.dnni", SearchOption.TopDirectoryOnly))
        {
            var fi = new FileInfo(existing);
            if (fi.Length == bytes.Length && File.ReadAllBytes(existing).AsSpan().SequenceEqual(bytes))
                return (existing, false);
        }

        string hashHex = Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant()[..16];
        string baseStem = string.IsNullOrWhiteSpace(originalName)
            ? $"duration-{hashHex}"
            : $"{SanitizeStem(Path.GetFileNameWithoutExtension(originalName))}-{hashHex}";

        string target = Path.Combine(dir, $"{baseStem}.dnni");
        int suffix = 1;
        while (File.Exists(target))
        {
            if (File.ReadAllBytes(target).AsSpan().SequenceEqual(bytes))
                return (target, false);
            target = Path.Combine(dir, $"{baseStem}-{suffix++}.dnni");
        }

        // Validate it parses as a DNNI v3 archive containing a duration graph before persisting
        string temp = target + ".tmp";
        try
        {
            File.WriteAllBytes(temp, bytes);
            var trees = ReadDurationTrees(temp);
            if (trees.Count == 0)
                throw new VoiceException("该 .dnni 文件不包含有效的 SV2 / SV2-Compatible 时长模型。");
            File.Move(temp, target, overwrite: true);
            return (target, true);
        }
        finally
        {
            if (File.Exists(temp))
                try { File.Delete(temp); } catch { }
        }
    }

    public static int ImportFromPath(string pluginDataDir, string fileOrDir)
    {
        if (File.Exists(fileOrDir))
        {
            var (_, added) = ImportBytes(pluginDataDir, File.ReadAllBytes(fileOrDir), Path.GetFileName(fileOrDir));
            return added ? 1 : 0;
        }

        if (!Directory.Exists(fileOrDir))
            throw new FileNotFoundException($"找不到路径：{fileOrDir}");

        int addedCount = 0;
        foreach (string path in Directory.EnumerateFiles(fileOrDir, "*.dnni", SearchOption.AllDirectories)
                     .OrderBy(p => p, StringComparer.Ordinal))
        {
            try
            {
                var trees = ReadDurationTrees(path);
                if (trees.Count == 0) continue;
                var (_, added) = ImportBytes(pluginDataDir, File.ReadAllBytes(path), Path.GetFileName(path));
                if (added) addedCount++;
            }
            catch
            {
                // Skip non-duration or corrupt files in a folder scan
            }
        }
        return addedCount;
    }

    public static bool DeleteModel(string pluginDataDir, string relativeFileName)
    {
        string dir = Path.GetFullPath(GetDirectory(pluginDataDir));
        string target = Path.GetFullPath(Path.Combine(dir, relativeFileName));
        if (!target.StartsWith(dir + Path.DirectorySeparatorChar, StringComparison.Ordinal))
            throw new VoiceException("Invalid duration model path.");
        if (!File.Exists(target)) return false;
        File.Delete(target);
        return true;
    }

    /// <summary>
    /// Searches `<pluginDataDir>/sv-duration-models/` for a duration tree compatible with the given voice family and F0 tree.
    /// </summary>
    public static PreparedTree? FindCompatible(string pluginDataDir, VoiceFamily family, PreparedTree f0Tree)
    {
        if (family is not (VoiceFamily.Sv2 or VoiceFamily.Sv2Compatible))
            return null;

        string dir = GetDirectory(pluginDataDir);
        if (!Directory.Exists(dir)) return null;

        foreach (string path in Directory.EnumerateFiles(dir, "*.dnni", SearchOption.AllDirectories)
                     .OrderBy(p => p, StringComparer.Ordinal))
        {
            try
            {
                foreach (var candidate in ReadDurationTrees(path))
                {
                    if (IsCompatible(family, f0Tree, candidate))
                        return candidate;
                }
            }
            catch
            {
                // Ignore invalid candidates in shared pool
            }
        }
        return null;
    }

    public static List<PreparedTree> ReadDurationTrees(string path)
    {
        var archive = DnniArchive.Load(path);
        var result = new List<PreparedTree>();
        for (int i = 0; i < archive.Resources.Count; i++)
        {
            var res = archive.Resources[i];
            UInt128 id128 = BinaryPrimitives.ReadUInt128LittleEndian(res.Id);
            if (id128 != IndexedDurationId) continue;

            var tree = ModuleTree.Parse(archive.Read(i), archive.HasResource);
            var prepared = PreparedTree.PrepareIndexed(archive, tree);
            var root = prepared.RawNodes[prepared.Root];
            if (root.TypeId.SequenceEqual(Sv2DurationRootTypeId) || root.TypeId.SequenceEqual(CompatibleDurationRootTypeId))
            {
                result.Add(prepared);
            }
        }
        return result;
    }

    public static bool IsCompatible(VoiceFamily family, PreparedTree f0Tree, PreparedTree durationTree)
    {
        var root = durationTree.RawNodes[durationTree.Root];
        if (family == VoiceFamily.Sv2)
        {
            if (!root.TypeId.SequenceEqual(Sv2DurationRootTypeId) || root.Children.Length != 14)
                return false;
            try { _ = new Sv2DurationStage(durationTree, 0UL); }
            catch { return false; }

            var leftTables = ExtractPhoneSets(f0Tree);
            var rightTables = ExtractPhoneSets(durationTree);
            if (leftTables.Count != rightTables.Count) return false;
            for (int i = 0; i < leftTables.Count; i++)
            {
                if (!PhoneSetsEqual(leftTables[i], rightTables[i])) return false;
            }

            var leftDesc = ExtractPhoneticMaps(f0Tree);
            var rightDesc = ExtractPhoneticMaps(durationTree);
            if (leftTables.Count == 0 && leftDesc.Count == 0) return false;
            if (leftDesc.Count != rightDesc.Count) return false;
            for (int i = 0; i < leftDesc.Count; i++)
            {
                if (!leftDesc[i].AsSpan().SequenceEqual(rightDesc[i])) return false;
            }
            return true;
        }

        if (family == VoiceFamily.Sv2Compatible)
        {
            if (!root.TypeId.SequenceEqual(CompatibleDurationRootTypeId))
                return false;
            try { _ = new CompatibleDurationStage(durationTree, 0UL); }
            catch { return false; }

            return CoversLegacyPhoneTables(f0Tree, durationTree);
        }

        return false;
    }

    private static string InspectDurationKind(string path)
    {
        try
        {
            var trees = ReadDurationTrees(path);
            if (trees.Count == 0) return "未知";
            var rootType = trees[0].RawNodes[trees[0].Root].TypeId;
            if (rootType.SequenceEqual(Sv2DurationRootTypeId)) return "SV2 (MV2)";
            if (rootType.SequenceEqual(CompatibleDurationRootTypeId)) return "SV2 兼容 (MV1)";
            return "未知";
        }
        catch
        {
            return "无效";
        }
    }

    private static List<PhoneSet> ExtractPhoneSets(PreparedTree tree)
    {
        var list = new List<PhoneSet>();
        foreach (var mod in tree.Modules)
        {
            if (mod is PhoneSetModule psm) list.Add(psm.PhoneSet);
        }
        return list;
    }

    private static List<byte[]> ExtractPhoneticMaps(PreparedTree tree)
    {
        var list = new List<byte[]>();
        foreach (var node in tree.RawNodes)
        {
            if (node.TypeId.SequenceEqual(PhoneticMapTypeId))
                list.Add(node.FullData);
        }
        return list;
    }

    private static bool PhoneSetsEqual(PhoneSet a, PhoneSet b)
    {
        return a.Name == b.Name
            && a.Symbols.SequenceEqual(b.Symbols)
            && a.ClassesBySymbol.SequenceEqual(b.ClassesBySymbol)
            && a.MappedSymbols.SequenceEqual(b.MappedSymbols)
            && a.Classes.SequenceEqual(b.Classes);
    }

    private static bool CoversLegacyPhoneTables(PreparedTree f0Tree, PreparedTree durationTree)
    {
        var required = ExtractPhoneSets(f0Tree);
        var available = ExtractPhoneSets(durationTree);
        if (required.Count == 0) return false;
        foreach (var src in required)
        {
            var dst = available.FirstOrDefault(t => t.Name == src.Name);
            if (dst is null) return false;
            foreach (var sym in src.Symbols)
            {
                var left = src.Lookup(sym);
                var right = dst.Lookup(sym);
                if (left is null || right is null
                    || left.Value.Class != right.Value.Class
                    || left.Value.MappedSymbol != right.Value.MappedSymbol)
                    return false;
            }
        }
        return true;
    }

    private static string SanitizeStem(string stem)
    {
        var chars = stem.Where(c => char.IsLetterOrDigit(c) || c is '_' or '-').ToArray();
        return chars.Length > 0 ? new string(chars) : "duration";
    }
}

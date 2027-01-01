using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using RynthVPlugin.Core.Inference;

namespace RynthVPlugin.Core.Voice;

/// <summary>
/// Full R2 AI Flat (SV Flat) &amp; Materialized Flat voicebank loader
/// (exact port of voice/flat.rs, flat/crypto.rs, flat/defaults.rs, flat/materialize.rs,
/// flat/materialize/phonemes.rs, and voice/materialized_flat.rs).
/// Zero external NuGet dependencies — uses built-in .NET AES-256-CBC (PKCS7).
/// </summary>
public sealed class SvFlatVoicePackage
{
    public const int MaxProfileBytes = 4 * 1024 * 1024 + 256;
    public const int MaxModelBytes = 128 * 1024 * 1024;
    public const int MaxEncryptedBytes = 512 * 1024 * 1024;

    private static readonly byte[] FormatKey =
    [
        0x9a, 0xce, 0x85, 0xbf, 0x9f, 0x6e, 0x4c, 0xde, 0x2f, 0x5a, 0xd2, 0xff, 0xf3, 0x8b, 0xeb, 0xcf,
        0x8e, 0x85, 0x36, 0x87, 0x49, 0xf2, 0x94, 0xe9, 0xef, 0x99, 0xc1, 0xd7, 0x54, 0x28, 0x12, 0xfe,
    ];

    private static readonly byte[] FlatEncryptedMagic = [0xff, 0x00, 0xca, 0x7f, 0x03, 0x00, 0x00, 0x00];
    private static readonly byte[] SvdbMagic = [(byte)'S', (byte)'V', (byte)'D', (byte)'B'];

    public const string DefaultLanguage = "japanese";
    public static readonly string[] DefaultLanguages = ["japanese", "english", "mandarin", "cantonese", "spanish"];
    public const string DefaultAcousticModel = "2c233d8e9b19f1f4dc0276ba3a5542c1";
    public const string DefaultVocoderModel = "35222088c37134c7629d6873c0386d8d";
    public const string DefaultDurationModel = "7b0ea690ada94b4484b50d9d64a21cae";
    public const string DefaultF0Model = "dcee89442f69984189a5b2aedbf9f090";

    public const string DefaultPitchVectorHex =
        "122401BE77023FBE2077153E85489FBDD27D26BDBF8399BDF55A363E1E2AC4BC6EEC0E3D04F9F23DC2963FBDD4FB863D" +
        "2B8D2B3EE14D6B3C4FF08FBC22F78ABDD477A13DCB32363D182E513EBC05E63DD0D5B93E701602BE1B14243E948C283D" +
        "F1FF683E56DCC73CE607D03CDA146D3D104A46BCA012233D9936AC3D6FE4FBBB";

    public const string DefaultDurationVectorHex =
        "4F0C0CBBCEB7813DC2954CBD434BC9BC8BB9863CA9FED4BC614C543B424AA73C17E8A03BDF6FD13CC0F3CD3CA7982F3B" +
        "08BCF93CEEECE43CD2032F3DF5D7213C213AF13C0547C8BD884011BB61DD273DEEA4D7BC13D1D4BC7C7D2BBC6EF15F3C" +
        "EC85CA3CF60BBD3CECF3FC3CC799C2BD325918BD2800F33CA386593BBE3908BC99F80BBD544C6CBD80B054BDBC18E1BB" +
        "74A3D5BCC82E69BC1714543D0BC9EF39710383BC5F442F3DCA751D3DD8128C3B7E70623CFE1A85BBB02DA23CE50076BD" +
        "EC3A433D281EC93C7BD29ABA7FFEC6BBBCA80B3C01F8413BF8C72ABC19E2C13C0F91BD3CD4DDE33CE01D3ABDE3DDC83D" +
        "6485C33BF2BAE43C542A0DBC3FF6C83C952304BD3E3E31BD1BBE7BBCA76FE1BC043A09BE915FB83D5D949ABD794EFC3C" +
        "497B573C89E8143C12F9D33C7346E5BCE1C7153D516FF6BBA79363BD52EE3CBDCBD344BCFE2BA13CCE3D2F39FB43BABC" +
        "BF2570BCFB0D013E52DC2A3C1CCFD63A82A4AB3D44C465BC756D3E3CBE8DF03C2151CABBDEA9E63C43E2CC3BDA4CA73B" +
        "1A6F08BBD7AE42BD35387EBD5D0B1CBC1EB68E3C2C58C2BD4242F5BCEA13043C82F429BCD322FF3C3AFA4ABD0E5F57BD" +
        "87057F3BB373B93D9D43593C0214A7BCC4AB9FBD55D1EB3B88FC3DBC4BD07DBC689CBE3CDDAB3ABBC5E7053D1E5723BD" +
        "8C3CE1BC61EADBBD8A50963C745B4B3DE5B3893CFC200FBCA506E53D66A79BBD";

    private static readonly string[] PhoneClasses =
    [
        "vowel", "diphthong", "coda", "stop", "affricate", "aspirate",
        "fricative", "nasal", "liquid", "semivowel", "silence", "breath", "trill"
    ];

    public required VoiceConfiguration Configuration { get; init; }
    public required PreparedTree DurationTree { get; init; }
    public required PreparedTree F0Tree { get; init; }
    public required PreparedTree TimbreTree { get; init; }
    public required PreparedTree VocoderTree { get; init; }

    public static string GetSharedModelsDirectory(string pluginDataDir) =>
        Path.Combine(pluginDataDir, "sv-flat-models");

    public static byte[] DecryptAes256Cbc(ReadOnlySpan<byte> iv, ReadOnlySpan<byte> ciphertext, ReadOnlySpan<byte> key = default)
    {
        ReadOnlySpan<byte> secret = key.IsEmpty ? FormatKey : key;
        if (secret.Length != 32 || iv.Length != 16 || ciphertext.Length == 0
            || (ciphertext.Length % 16) != 0 || ciphertext.Length > MaxEncryptedBytes)
            throw new VoiceException("Invalid encrypted Flat archive.");

        try
        {
            using var aes = Aes.Create();
            aes.KeySize = 256;
            aes.Key = secret.ToArray();
            return aes.DecryptCbc(ciphertext, iv, PaddingMode.PKCS7);
        }
        catch (CryptographicException ex)
        {
            throw new VoiceException("Flat archive decryption failed (invalid padding).", ex);
        }
    }

    public static byte[] EncryptAes256CbcForTest(ReadOnlySpan<byte> iv, ReadOnlySpan<byte> plaintext, ReadOnlySpan<byte> key = default)
    {
        ReadOnlySpan<byte> secret = key.IsEmpty ? FormatKey : key;
        using var aes = Aes.Create();
        aes.KeySize = 256;
        aes.Key = secret.ToArray();
        return aes.EncryptCbc(plaintext, iv, PaddingMode.PKCS7);
    }

    public static bool IsFlatProfile(string path)
    {
        if (!File.Exists(path) || !path.EndsWith(".nofs", StringComparison.OrdinalIgnoreCase))
            return false;

        try
        {
            using var fs = File.OpenRead(path);
            byte[] buf = new byte[Math.Min(196, fs.Length)];
            int read = fs.Read(buf, 0, buf.Length);
            if (read >= 196 && buf.AsSpan(192, 4).SequenceEqual(SvdbMagic))
                return true;

            int start = 0;
            if (read >= 3 && buf[0] == 0xEF && buf[1] == 0xBB && buf[2] == 0xBF)
                start = 3;
            for (int i = start; i < read; i++)
            {
                byte b = buf[i];
                if (b is (byte)' ' or (byte)'\t' or (byte)'\r' or (byte)'\n') continue;
                return b == (byte)'{';
            }
            return false;
        }
        catch
        {
            return false;
        }
    }

    public static bool IsMaterializedFlat(string pathOrDir)
    {
        string manifest = Directory.Exists(pathOrDir)
            ? Path.Combine(pathOrDir, "manifest.json")
            : pathOrDir;
        if (!File.Exists(manifest) || !Path.GetFileName(manifest).Equals("manifest.json", StringComparison.OrdinalIgnoreCase))
            return false;

        try
        {
            var fi = new FileInfo(manifest);
            if (fi.Length > 1024 * 1024) return false;
            using var doc = JsonDocument.Parse(File.ReadAllBytes(manifest));
            return doc.RootElement.TryGetProperty("format", out var fmt)
                && fmt.ValueKind == JsonValueKind.String
                && fmt.GetString() == "svflat-original-materialized-dds-v1";
        }
        catch
        {
            return false;
        }
    }

    public static VoiceConfiguration? TryReadConfiguration(string pathOrDir)
    {
        try
        {
            if (IsMaterializedFlat(pathOrDir))
            {
                string manifest = Directory.Exists(pathOrDir)
                    ? Path.Combine(pathOrDir, "manifest.json")
                    : pathOrDir;
                return ReadMaterializedMetadata(manifest);
            }

            string? profilePath = ResolveFlatProfileFile(pathOrDir);
            if (profilePath is not null)
                return OpenProfile(profilePath).Configuration;
        }
        catch
        {
        }
        return null;
    }

    public static string? ResolveFlatProfileFile(string pathOrDir)
    {
        if (File.Exists(pathOrDir))
            return IsFlatProfile(pathOrDir) ? pathOrDir : null;
        if (!Directory.Exists(pathOrDir))
            return null;

        foreach (string nofs in Directory.EnumerateFiles(pathOrDir, "*.nofs", SearchOption.AllDirectories)
                     .OrderBy(p => p, StringComparer.Ordinal))
        {
            if (IsFlatProfile(nofs)) return nofs;
        }
        return null;
    }

    public sealed class FlatProfile
    {
        public required JsonDocument Json { get; init; }
        public required string Path { get; init; }
        public required VoiceConfiguration Configuration { get; init; }

        public string ResolveModelPath(string role, string? pluginDataDir)
        {
            (string current, string legacy, string[] folders, string defaultRef) = role switch
            {
                "timbre" => ("acoustic", "base_model", new[] { "acoustic", "base" }, DefaultAcousticModel),
                "duration" => ("duration", "timing_model", new[] { "duration", "timing" }, DefaultDurationModel),
                "f0" => ("f0", "f0_model", new[] { "f0" }, DefaultF0Model),
                "vocoder" => ("vocoder", "pitch_model", new[] { "vocoder", "sing" }, DefaultVocoderModel),
                _ => throw new VoiceException($"Unknown Flat model role: {role}")
            };

            string reference = defaultRef;
            var root = Json.RootElement;
            if (root.TryGetProperty(current, out var curEl) || root.TryGetProperty(legacy, out curEl))
            {
                if (curEl.ValueKind != JsonValueKind.String)
                    throw new VoiceException($"Invalid Flat {role} model reference.");
                reference = curEl.GetString() ?? "";
            }
            if (string.IsNullOrWhiteSpace(reference))
                throw new VoiceException($"R2 AI Flat manifest does not select a {role} model.");

            string fileName = reference.EndsWith(".dnni", StringComparison.OrdinalIgnoreCase)
                ? reference
                : reference + ".dnni";
            if (fileName.Contains('/') || fileName.Contains('\\') || fileName.Contains(".."))
                throw new VoiceException("Invalid Flat model reference.");

            // 1. Local bundled models inside voice directory
            var localCandidates = new List<string>();
            string? voiceDir = System.IO.Path.GetDirectoryName(Path);
            if (!string.IsNullOrEmpty(voiceDir))
            {
                string bundled = System.IO.Path.Combine(voiceDir, "models");
                localCandidates.Add(System.IO.Path.Combine(bundled, fileName));
                foreach (string folder in folders)
                {
                    localCandidates.Add(System.IO.Path.Combine(bundled, folder, fileName));
                    localCandidates.Add(System.IO.Path.Combine(voiceDir, folder, fileName));
                }
                localCandidates.Add(System.IO.Path.Combine(voiceDir, fileName));
            }
            string? found = PickConsistentModel(localCandidates);
            if (found is not null) return found;

            // 2. Shared SV Flat models directory in pluginDataDir and ancestor directories
            var searchBases = new List<string>();
            if (!string.IsNullOrEmpty(pluginDataDir))
                searchBases.Add(GetSharedModelsDirectory(pluginDataDir));

            string? parent = voiceDir;
            for (int depth = 0; depth < 3 && !string.IsNullOrEmpty(parent); depth++)
            {
                parent = System.IO.Path.GetDirectoryName(parent);
                if (!string.IsNullOrEmpty(parent))
                    searchBases.Add(parent);
            }

            var sharedCandidates = new List<string>();
            foreach (string b in searchBases)
            {
                if (!Directory.Exists(b)) continue;
                string[] roots =
                [
                    b,
                    System.IO.Path.Combine(b, "models"),
                    System.IO.Path.Combine(b, "R2 AI Flat", "models"),
                ];
                foreach (string r in roots)
                {
                    if (!Directory.Exists(r)) continue;
                    foreach (string folder in folders)
                        sharedCandidates.Add(System.IO.Path.Combine(r, folder, fileName));
                    sharedCandidates.Add(System.IO.Path.Combine(r, fileName));
                }
            }

            return PickConsistentModel(sharedCandidates)
                ?? throw new VoiceException($"找不到 SV Flat 所需的 {role} 模型（{fileName}）。请将该模型放入声库 models/ 目录，或在插件设置中导入 SV Flat 共享模型。");
        }
    }

    public static FlatProfile OpenProfile(string path)
    {
        byte[] raw = ReadBounded(path, MaxProfileBytes);
        byte[] jsonBytes;
        if (raw.Length >= 196 && raw.AsSpan(192, 4).SequenceEqual(SvdbMagic))
        {
            if (raw.Length < 232)
                throw new VoiceException("Truncated Flat profile.");
            jsonBytes = DecryptAes256Cbc(raw.AsSpan(196, 16), raw.AsSpan(212, raw.Length - 216));
        }
        else
        {
            jsonBytes = raw;
        }

        ReadOnlySpan<byte> span = jsonBytes;
        if (span.Length >= 3 && span[0] == 0xEF && span[1] == 0xBB && span[2] == 0xBF)
            span = span[3..];

        JsonDocument doc;
        try
        {
            doc = JsonDocument.Parse(span.ToArray());
        }
        catch (JsonException ex)
        {
            throw new VoiceException($"Invalid Flat profile JSON: {ex.Message}", ex);
        }

        var root = doc.RootElement;
        if (root.TryGetProperty("enable", out var enableEl) && enableEl.ValueKind == JsonValueKind.False)
            throw new VoiceException("Flat profile is disabled.");

        string GetStr(string key) =>
            root.TryGetProperty(key, out var el) && el.ValueKind == JsonValueKind.String ? (el.GetString() ?? "") : "";

        string language = DefaultLanguage;
        if (root.TryGetProperty("language", out var langEl) && langEl.ValueKind == JsonValueKind.String)
        {
            language = NormalizeLanguage(langEl.GetString() ?? "")
                ?? throw new VoiceException("Flat profile language must identify a recognized native language.");
        }

        float f0Enhancement = 1.0f;
        if (root.TryGetProperty("f0_enhancement", out var f0El) && f0El.ValueKind == JsonValueKind.Number)
            f0Enhancement = (float)f0El.GetDouble();

        var supportedLangs = ParseSupportLanguages(root);
        if (!supportedLangs.Contains(language, StringComparer.Ordinal))
            supportedLangs.Add(language);

        var styles = new List<string>();
        if (root.TryGetProperty("styles", out var stylesEl) && stylesEl.ValueKind == JsonValueKind.Array)
        {
            foreach (var item in stylesEl.EnumerateArray())
            {
                if (item.TryGetProperty("name", out var nEl) && nEl.ValueKind == JsonValueKind.String)
                {
                    string? s = nEl.GetString();
                    if (!string.IsNullOrEmpty(s) && s != "(base)" && s != "(default)")
                        styles.Add(s);
                }
            }
        }

        var config = VoiceConfiguration.FromMaterialized(
            GetStr("name"),
            GetStr("version"),
            GetStr("vendor"),
            language,
            f0Enhancement,
            supportedLangs,
            styles);

        return new FlatProfile { Json = doc, Path = path, Configuration = config };
    }

    public static SvFlatVoicePackage Load(string pathOrDir, string? pluginDataDir = null)
    {
        if (IsMaterializedFlat(pathOrDir))
        {
            string manifest = Directory.Exists(pathOrDir)
                ? Path.Combine(pathOrDir, "manifest.json")
                : pathOrDir;
            return LoadMaterialized(manifest);
        }

        string profilePath = ResolveFlatProfileFile(pathOrDir)
            ?? throw new VoiceException($"No SV Flat profile (.nofs) found at '{pathOrDir}'.");

        var profile = OpenProfile(profilePath);
        try
        {
            return Materialize(profile, pluginDataDir);
        }
        finally
        {
            profile.Json.Dispose();
        }
    }

    public static SvFlatVoicePackage Materialize(FlatProfile profile, string? pluginDataDir = null)
    {
        string? voiceDir = Path.GetDirectoryName(profile.Path);
        string? sharedPhonesDir = string.IsNullOrEmpty(pluginDataDir)
            ? null
            : Path.Combine(GetSharedModelsDirectory(pluginDataDir), "phonesets");

        (string Role, byte[] ExpectedType)[] stages =
        [
            ("duration", Sv1StageTypes.Duration),
            ("f0", Sv1StageTypes.F0Wrapper),
            ("timbre", Sv1StageTypes.Timbre),
            ("vocoder", Sv1StageTypes.Vocoder),
        ];

        var trees = new Dictionary<string, PreparedTree>(StringComparer.Ordinal);
        foreach (var (role, expectedType) in stages)
        {
            string modelPath = profile.ResolveModelPath(role, pluginDataDir);
            byte[] raw = ReadBounded(modelPath, MaxModelBytes);
            byte[] bytes;
            if (raw.Length >= 8 && raw.AsSpan(0, 8).SequenceEqual(FlatEncryptedMagic))
            {
                if (raw.Length < 40)
                    throw new VoiceException("Truncated Flat model.");
                bytes = DecryptAes256Cbc(raw.AsSpan(8, 16), raw.AsSpan(24));
            }
            else
            {
                bytes = raw;
            }

            if (!EmbeddedModel.ReadRootType(bytes).SequenceEqual(expectedType))
                throw new VoiceException($"Flat {role} model has an unexpected architecture.");

            var parsed = EmbeddedModel.Parse(bytes);
            var records = parsed.Nodes
                .Select(n => new MutableRecord(n.FullData.ToArray(), n.Children.ToList()))
                .ToList();

            if (role != "vocoder")
            {
                ApplyPhoneTables(records, voiceDir, sharedPhonesDir, pluginDataDir);
            }

            int root = records.Count - 1;
            switch (role)
            {
                case "duration":
                {
                    string hexStr = GetFieldHex(profile.Json.RootElement, "duration_style", "timing", DefaultDurationVectorHex);
                    if (records[root].Children.Count <= 5)
                        throw new VoiceException("Flat duration condition is missing.");
                    int node = records[root].Children[5];
                    records[node].Bytes = PatchFloatVector(records[node].Bytes, ParseHex(hexStr));
                    break;
                }
                case "f0":
                {
                    string hexStr = GetFieldHex(profile.Json.RootElement, "f0_style", "pitch", DefaultPitchVectorHex);
                    if (records[root].Children.Count < 1)
                        throw new VoiceException("Flat pitch model is empty.");
                    int network = records[root].Children[0];
                    if (records[network].Children.Count <= 1)
                        throw new VoiceException("Flat pitch condition is missing.");
                    int node = records[network].Children[1];
                    records[node].Bytes = PatchFloatVector(records[node].Bytes, ParseHex(hexStr));
                    break;
                }
                case "timbre":
                {
                    ApplyStyles(profile.Json.RootElement, records, root);
                    break;
                }
            }

            var ordered = OrderRecords(records, root);
            var orderedModel = EmbeddedModel.FromNodes(parsed.Version, ordered);
            trees[role] = PreparedTree.Prepare(orderedModel);
        }

        return new SvFlatVoicePackage
        {
            Configuration = profile.Configuration,
            DurationTree = trees["duration"],
            F0Tree = trees["f0"],
            TimbreTree = trees["timbre"],
            VocoderTree = trees["vocoder"],
        };
    }

    public static SvFlatVoicePackage LoadMaterialized(string manifestPath)
    {
        string fullManifest = Path.GetFullPath(manifestPath);
        string dir = Path.GetDirectoryName(fullManifest)
            ?? throw new VoiceException("Materialized Flat manifest has no parent directory.");

        using var doc = JsonDocument.Parse(ReadBounded(fullManifest, 1024 * 1024));
        var root = doc.RootElement;

        var config = ReadMaterializedMetadataFromElement(root);
        if (!root.TryGetProperty("models", out var modelsEl) || modelsEl.ValueKind != JsonValueKind.Array || modelsEl.GetArrayLength() != 4)
            throw new VoiceException("Invalid materialized Flat manifest models.");

        var trees = new Dictionary<string, PreparedTree>(StringComparer.Ordinal);
        foreach (var m in modelsEl.EnumerateArray())
        {
            string role = m.GetProperty("role").GetString() ?? "";
            string file = m.GetProperty("file").GetString() ?? "";
            int expectedBytes = m.GetProperty("bytes").GetInt32();

            byte[] expectedType = role switch
            {
                "duration" => Sv1StageTypes.Duration,
                "f0" => Sv1StageTypes.F0Wrapper,
                "timbre" => Sv1StageTypes.Timbre,
                "vocoder" => Sv1StageTypes.Vocoder,
                _ => throw new VoiceException($"Unknown materialized Flat role: {role}")
            };

            if (file != $"{role}.dnni" || expectedBytes < 28 || expectedBytes > MaxModelBytes)
                throw new VoiceException("Invalid materialized Flat model entry.");

            string modelPath = Path.Combine(dir, file);
            byte[] bytes = ReadBounded(modelPath, expectedBytes);
            if (bytes.Length != expectedBytes)
                throw new VoiceException($"Materialized {role} byte count differs from manifest.");

            if (!EmbeddedModel.ReadRootType(bytes).SequenceEqual(expectedType))
                throw new VoiceException($"Materialized {role} root has the wrong native type.");

            var parsed = EmbeddedModel.Parse(bytes);
            trees[role] = PreparedTree.Prepare(parsed);
        }

        return new SvFlatVoicePackage
        {
            Configuration = config,
            DurationTree = trees["duration"],
            F0Tree = trees["f0"],
            TimbreTree = trees["timbre"],
            VocoderTree = trees["vocoder"],
        };
    }

    private static VoiceConfiguration ReadMaterializedMetadata(string manifestPath)
    {
        using var doc = JsonDocument.Parse(ReadBounded(manifestPath, 1024 * 1024));
        return ReadMaterializedMetadataFromElement(doc.RootElement);
    }

    private static VoiceConfiguration ReadMaterializedMetadataFromElement(JsonElement root)
    {
        string format = root.TryGetProperty("format", out var fEl) ? (fEl.GetString() ?? "") : "";
        string family = root.TryGetProperty("family", out var famEl) ? (famEl.GetString() ?? "") : "";
        string engineProfile = root.TryGetProperty("engineProfile", out var epEl) ? (epEl.GetString() ?? "") : "";
        string name = root.TryGetProperty("name", out var nEl) ? (nEl.GetString() ?? "") : "";
        string version = root.TryGetProperty("voiceVersion", out var vEl) && vEl.ValueKind == JsonValueKind.String ? (vEl.GetString() ?? "") : "";
        string vendor = root.TryGetProperty("vendor", out var vdEl) && vdEl.ValueKind == JsonValueKind.String ? (vdEl.GetString() ?? "") : "";
        string language = root.TryGetProperty("language", out var lEl) && lEl.ValueKind == JsonValueKind.String ? (lEl.GetString() ?? DefaultLanguage) : DefaultLanguage;
        float f0 = root.TryGetProperty("f0Enhancement", out var f0El) && f0El.ValueKind == JsonValueKind.Number ? (float)f0El.GetDouble() : 1.0f;

        if (format != "svflat-original-materialized-dds-v1" || family != "Sv1"
            || engineProfile != "native-flat-1.3.4" || string.IsNullOrWhiteSpace(name) || !float.IsFinite(f0))
            throw new VoiceException("Invalid materialized Flat manifest contract.");

        var styles = new List<string>();
        if (root.TryGetProperty("styleNames", out var stEl) && stEl.ValueKind == JsonValueKind.Array)
        {
            foreach (var s in stEl.EnumerateArray())
            {
                if (s.ValueKind == JsonValueKind.String)
                {
                    string val = s.GetString() ?? "";
                    if (!string.IsNullOrEmpty(val) && val != "(base)" && val != "(default)")
                        styles.Add(val);
                }
            }
        }

        string normLang = NormalizeLanguage(language) ?? DefaultLanguage;
        return VoiceConfiguration.FromMaterialized(name, version, vendor, normLang, f0, null, styles);
    }

    internal static void ApplyStyles(JsonElement rootJson, List<MutableRecord> records, int root)
    {
        if (!rootJson.TryGetProperty("styles", out var stylesEl) || stylesEl.ValueKind != JsonValueKind.Array)
            return;

        if (records[root].Children.Count < 2)
            throw new VoiceException("Flat acoustic model missing network/style map.");
        int network = records[root].Children[0];
        if (records[network].Children.Count < 2)
            throw new VoiceException("Flat speaker vector is missing.");
        int bank = records[network].Children[1];
        int book = records[root].Children[1];
        if (records[book].Children.Count < 2)
            throw new VoiceException("Flat style map children are missing.");
        int list = records[book].Children[0];
        int extras = records[book].Children[1];
        if (records[list].Children.Count < 1)
            throw new VoiceException("Flat default style is missing.");
        int neutral = records[list].Children[0];

        byte[] template = records[neutral].Bytes.ToArray();
        if (template.Length < 20)
            throw new VoiceException("Invalid Flat style template.");
        int vecByteLen = template.Length - 20;

        var rows = new List<byte[]>();
        var names = new List<string>();
        var coeffs = new List<byte>();
        byte[]? defaultVec = null;
        var seen = new HashSet<string>(StringComparer.Ordinal);

        foreach (var style in stylesEl.EnumerateArray())
        {
            if (!style.TryGetProperty("name", out var nameEl) || nameEl.ValueKind != JsonValueKind.String)
                throw new VoiceException("Flat style has no name.");
            string name = nameEl.GetString() ?? "";
            if (string.IsNullOrEmpty(name) || name.Length > 1024 || !seen.Add(name))
                throw new VoiceException("Invalid or duplicate Flat style name.");

            if (!style.TryGetProperty("data", out var dataEl) || dataEl.ValueKind != JsonValueKind.String)
                throw new VoiceException("Flat style has no vector.");
            byte[] data = ParseHex(dataEl.GetString() ?? "");
            if (data.Length != vecByteLen)
                throw new VoiceException("Flat style vector has a different width.");

            if (name == "(base)")
            {
                records[bank].Bytes = PatchFloatVector(records[bank].Bytes, data);
                continue;
            }
            if (name == "(default)")
            {
                defaultVec = data;
                continue;
            }

            names.Add(name);
            rows.Add(data);

            byte[] extra = [0, 0, 0, 0];
            if (style.TryGetProperty("extra", out var extraEl) && extraEl.ValueKind == JsonValueKind.String)
            {
                extra = ParseHex(extraEl.GetString() ?? "");
                if (extra.Length != 4)
                    throw new VoiceException("Invalid Flat style coefficient.");
            }
            coeffs.AddRange(extra);
        }

        if (!seen.Contains("(base)"))
            records[bank].Bytes = PatchFloatVector(records[bank].Bytes, new byte[vecByteLen]);

        defaultVec ??= new byte[vecByteLen];
        var newChildren = new List<int>(1 + rows.Count);
        foreach (byte[] vec in Enumerable.Repeat(defaultVec, 1).Concat(rows))
        {
            newChildren.Add(records.Count);
            records.Add(new MutableRecord(PatchFloatVector(template, vec), []));
        }
        records[list].Children = newChildren;

        using var ms = new MemoryStream();
        ms.Write(records[book].Bytes, 0, 16);
        WriteU32(ms, (uint)names.Count);
        foreach (string n in names)
            WriteString(ms, n);
        records[book].Bytes = ms.ToArray();
        records[extras].Bytes = PatchFloatVector(records[extras].Bytes, coeffs.ToArray());
    }

    private static void ApplyPhoneTables(List<MutableRecord> records, string? voiceDir, string? sharedPhonesDir, string? pluginDataDir)
    {
        foreach (var rec in records)
        {
            if (rec.Bytes.Length < 20 || !rec.Bytes.AsSpan(0, 16).SequenceEqual(PhoneSet.TypeId))
                continue;

            bool embeddedValid = false;
            try { _ = PhoneSet.Parse(rec.Bytes); embeddedValid = true; } catch { }

            uint nameLen = BinaryPrimitives.ReadUInt32LittleEndian(rec.Bytes.AsSpan(16, 4));
            if (20 + nameLen > (uint)rec.Bytes.Length)
                throw new VoiceException("Flat phone table reference is truncated.");
            string name = Encoding.UTF8.GetString(rec.Bytes, 20, (int)nameLen);

            if (!name.Contains("phones", StringComparison.Ordinal))
            {
                if (!embeddedValid)
                    throw new VoiceException($"Invalid embedded PhoneSet '{name}'.");
                continue;
            }

            if (!name.All(c => char.IsAsciiLetterOrDigit(c) || c is '-' or '_'))
                throw new VoiceException("Invalid Flat phone table name.");

            string filename = $"{name}.data";
            string? source = null;
            if (!string.IsNullOrEmpty(voiceDir))
            {
                string bundled = Path.Combine(voiceDir, "phonesets", filename);
                if (File.Exists(bundled)) source = bundled;
            }
            if (source is null && !string.IsNullOrEmpty(sharedPhonesDir))
            {
                string ext = Path.Combine(sharedPhonesDir, filename);
                if (File.Exists(ext)) source = ext;
            }
            if (source is null && !string.IsNullOrEmpty(pluginDataDir))
            {
                string flatRoot = Path.Combine(GetSharedModelsDirectory(pluginDataDir), filename);
                if (File.Exists(flatRoot)) source = flatRoot;
            }

            if (source is null)
            {
                if (!embeddedValid)
                    throw new VoiceException($"Flat phoneme data is missing: {filename}");
                continue;
            }

            using var ms = new MemoryStream();
            ms.Write(rec.Bytes, 0, 16);
            byte[] dataBytes = ReadBounded(source, 4 * 1024 * 1024);
            ms.Write(dataBytes, 0, dataBytes.Length);
            WriteU32(ms, (uint)PhoneClasses.Length);
            foreach (string cls in PhoneClasses)
                WriteString(ms, cls);

            byte[] replacement = ms.ToArray();
            _ = PhoneSet.Parse(replacement);
            rec.Bytes = replacement;
        }
    }

    private static EmbeddedNode[] OrderRecords(List<MutableRecord> records, int root)
    {
        var state = new Dictionary<int, int?>();
        var output = new List<EmbeddedNode>(records.Count);

        int Visit(int idx)
        {
            if (state.TryGetValue(idx, out int? mapped))
                return mapped ?? throw new VoiceException("Flat model has a cycle.");
            if ((uint)idx >= (uint)records.Count)
                throw new VoiceException("Flat model child is absent.");

            state[idx] = null;
            var rec = records[idx];
            var children = new int[rec.Children.Count];
            for (int i = 0; i < rec.Children.Count; i++)
                children[i] = Visit(rec.Children[i]);

            int target = output.Count;
            byte[] typeId = rec.Bytes.AsSpan(0, 16).ToArray();
            output.Add(new EmbeddedNode(typeId, rec.Bytes.ToArray(), children));
            state[idx] = target;
            return target;
        }

        Visit(root);
        return output.ToArray();
    }

    private static string GetFieldHex(JsonElement root, string current, string legacy, string defaultHex)
    {
        if (root.TryGetProperty(current, out var el) || root.TryGetProperty(legacy, out el))
        {
            if (el.ValueKind != JsonValueKind.String)
                throw new VoiceException($"Invalid Flat {current} vector.");
            return el.GetString() ?? "";
        }
        return defaultHex;
    }

    internal static byte[] ParseHex(string hex)
    {
        if ((hex.Length & 1) != 0 || hex.Length > 128 * 1024)
            throw new VoiceException("Invalid Flat condition vector hex.");
        try
        {
            return Convert.FromHexString(hex);
        }
        catch (FormatException ex)
        {
            throw new VoiceException("Invalid Flat condition vector hex.", ex);
        }
    }

    internal static byte[] PatchFloatVector(byte[] template, byte[] data)
    {
        if (template.Length < 20 || (data.Length & 3) != 0)
            throw new VoiceException("Invalid Flat vector data.");
        for (int i = 0; i < data.Length; i += 4)
        {
            float v = BinaryPrimitives.ReadSingleLittleEndian(data.AsSpan(i, 4));
            if (!float.IsFinite(v))
                throw new VoiceException("Non-finite float in Flat vector data.");
        }

        byte[] result = new byte[20 + data.Length];
        Buffer.BlockCopy(template, 0, result, 0, 16);
        BinaryPrimitives.WriteUInt32LittleEndian(result.AsSpan(16, 4), (uint)(data.Length / 4));
        Buffer.BlockCopy(data, 0, result, 20, data.Length);
        return result;
    }

    private static List<string> ParseSupportLanguages(JsonElement root)
    {
        var entries = new List<string>();
        if (root.TryGetProperty("support_languages", out var el) && el.ValueKind == JsonValueKind.Array
            && el.EnumerateArray().All(item => item.ValueKind == JsonValueKind.String))
        {
            foreach (var item in el.EnumerateArray())
                entries.Add(item.GetString() ?? "");
        }
        else
        {
            entries.AddRange(DefaultLanguages);
        }

        var result = new List<string>();
        for (int i = 0; i < entries.Count; i++)
        {
            foreach (string token in entries[i].Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries))
            {
                string norm = NormalizeLanguage(token)
                    ?? throw new VoiceException($"Flat profile support_languages[{i}] contains an unrecognized language: {token}");
                if (!result.Contains(norm, StringComparer.Ordinal))
                    result.Add(norm);
            }
        }
        return result;
    }

    public static string? NormalizeLanguage(string text)
    {
        string lower = text.Trim().ToLowerInvariant();
        if (string.IsNullOrEmpty(lower)) return null;
        return lower switch
        {
            "ja" or "jp" or "japanese" => "japanese",
            "zh" or "cn" or "mandarin" or "chinese" => "mandarin",
            "en" or "english" => "english",
            "ko" or "kr" or "korean" => "korean",
            "yue" or "cantonese" => "cantonese",
            "es" or "spanish" => "spanish",
            "fr" or "french" or "french-xsampa" => "french",
            "de" or "german" => "german",
            "it" or "italian" => "italian",
            "pt" or "portuguese" => "portuguese",
            "vi" or "vietnamese" => "vietnamese",
            _ => null,
        };
    }

    private static string? PickConsistentModel(List<string> candidates)
    {
        var existing = candidates
            .Where(File.Exists)
            .Select(Path.GetFullPath)
            .Distinct(StringComparer.Ordinal)
            .OrderBy(p => p, StringComparer.Ordinal)
            .ToList();
        if (existing.Count == 0) return null;
        if (existing.Count > 1)
        {
            byte[] expected = ReadBounded(existing[0], MaxModelBytes);
            for (int i = 1; i < existing.Count; i++)
            {
                if (!ReadBounded(existing[i], MaxModelBytes).AsSpan().SequenceEqual(expected))
                    throw new VoiceException("Selected Flat model has conflicting source files.");
            }
        }
        return existing[0];
    }

    private static byte[] ReadBounded(string path, int limit)
    {
        var fi = new FileInfo(path);
        if (!fi.Exists)
            throw new FileNotFoundException($"Flat file not found: {path}", path);
        if (fi.Length > limit)
            throw new VoiceException($"Flat source exceeds size limit ({limit} bytes).");
        return File.ReadAllBytes(path);
    }

    private static void WriteU32(Stream s, uint val)
    {
        Span<byte> buf = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32LittleEndian(buf, val);
        s.Write(buf);
    }

    private static void WriteString(Stream s, string text)
    {
        byte[] utf8 = Encoding.UTF8.GetBytes(text);
        WriteU32(s, (uint)utf8.Length);
        s.Write(utf8, 0, utf8.Length);
    }

    internal sealed class MutableRecord(byte[] bytes, List<int> children)
    {
        public byte[] Bytes { get; set; } = bytes;
        public List<int> Children { get; set; } = children;
    }
}

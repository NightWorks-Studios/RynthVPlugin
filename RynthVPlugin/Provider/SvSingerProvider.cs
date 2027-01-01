using System.Collections.Immutable;
using System.Text;
using System.Text.Json;
using OpenUtau.Core.Ustx;
using OpenUtauMobile.Plugin.Abstractions;
using RynthVPlugin.Core.Voice;

namespace RynthVPlugin.Provider;

public sealed class SvSinger : USinger
{
    public override string Id { get; }
    public override string Name { get; }
    public override Dictionary<string, string> LocalizedNames { get; } = new();
    public override USingerType SingerType => PluginIds.BridgeType;
    public override string BasePath { get; }
    public override string Author { get; }
    public override string Voice => Author;
    public override string Location => BasePath;
    public override string Web => string.Empty;
    public override string Version { get; }
    public override string OtherInfo { get; }
    public override IList<string> Errors => _errors;
    public override string Avatar { get; }
    public override byte[] AvatarData { get; }
    public override string Portrait { get; }
    public override float PortraitOpacity => 0.67f;
    public override int PortraitHeight => 0;
    public override string DefaultPhonemizer => string.Empty;
    public override Encoding TextFileEncoding => Encoding.UTF8;
    public override IList<USubbank> Subbanks { get; } = new List<USubbank>();
    public override IList<UOto> Otos { get; } = new List<UOto>();

    public string Language { get; }
    public string VoiceFormat { get; }
    public string VoiceFilePath { get; }
    public string PluginDataDirectory { get; }

    private readonly List<string> _errors = new();
    private readonly byte[]? _portraitDataFallback;

    public SvSinger(
        string id,
        string name,
        string author,
        string version,
        string language,
        string voiceFormat,
        string basePath,
        string voiceFilePath,
        string avatarPath,
        string portraitPath,
        string pluginDataDir,
        string? warningInfo = null,
        byte[]? avatarDataFallback = null,
        byte[]? portraitDataFallback = null)
    {
        Id = id;
        Name = name;
        Author = author;
        Version = version;
        Language = language;
        VoiceFormat = voiceFormat;
        BasePath = basePath;
        VoiceFilePath = voiceFilePath;
        PluginDataDirectory = pluginDataDir;
        Avatar = avatarPath;
        AvatarData = !string.IsNullOrEmpty(avatarPath) && File.Exists(avatarPath)
            ? File.ReadAllBytes(avatarPath)
            : (avatarDataFallback ?? []);
        Portrait = portraitPath;
        _portraitDataFallback = portraitDataFallback;

        string fmtLabel = voiceFormat switch
        {
            "sv2" => "SV2",
            "sv2-compat" => "SV2-Compat",
            "sv-flat" => "SV Flat",
            _ => "SV1"
        };
        OtherInfo = warningInfo is not null
            ? $"SynthV {fmtLabel} ({language}) · {warningInfo}"
            : $"SynthV {fmtLabel} / RynthV ({language})";

        found = File.Exists(voiceFilePath) ||
                (Directory.Exists(voiceFilePath) && (
                    Directory.EnumerateFiles(voiceFilePath, "*.dnni", SearchOption.AllDirectories).Any() ||
                    Directory.EnumerateFiles(voiceFilePath, "*.nofs", SearchOption.AllDirectories).Any() ||
                    File.Exists(Path.Combine(voiceFilePath, "manifest.json"))));
        loaded = found;
    }

    public override bool TryGetOto(string phoneme, out UOto oto)
    {
        oto = UOto.OfDummy(phoneme);
        return true;
    }

    public override byte[] LoadPortrait()
    {
        if (!string.IsNullOrEmpty(Portrait) && File.Exists(Portrait))
            return File.ReadAllBytes(Portrait);
        if (_portraitDataFallback is not null && _portraitDataFallback.Length > 0)
            return _portraitDataFallback;
        return null!;
    }
}

public sealed class SvSingerProvider : ISingerProvider
{
    public string Id => PluginIds.ProviderId;
    public ImmutableArray<string> SingerTypeIds => [PluginIds.SingerTypeId];

    public ValueTask<ImmutableArray<USinger>> DiscoverAsync(
        SingerDiscoveryContext context,
        IProgress<SingerDiscoveryProgress> progress,
        CancellationToken cancellationToken)
    {
        var results = ImmutableArray.CreateBuilder<USinger>();
        string dictDir = Path.Combine(context.Storage.DataDirectory, "sv-dicts", "clf-data");
        bool hasOfficialDict = Directory.Exists(dictDir) && Directory.EnumerateFiles(dictDir).Any();

        if (!hasOfficialDict)
        {
            context.Notifications.PublishWarning(new PluginWarning(
                "rynthv.missing_dict",
                "尚未导入官方 SV 词典（clf-data）。请在插件设置中导入词典包以获得完整发音精度。"));
        }
        else
        {
            context.Notifications.ClearWarning("rynthv.missing_dict");
        }

        foreach (var root in context.Roots)
        {
            if (!Directory.Exists(root.Path)) continue;
            foreach (var dir in Directory.EnumerateDirectories(root.Path))
            {
                cancellationToken.ThrowIfCancellationRequested();
                string manifestPath = Path.Combine(dir, "rynthv-singer.json");
                if (!File.Exists(manifestPath)) continue;

                try
                {
                    var dict = JsonSerializer.Deserialize<Dictionary<string, string>>(File.ReadAllText(manifestPath, Encoding.UTF8));
                    if (dict is null) continue;

                    string id = dict.GetValueOrDefault("id") ?? $"rynthv_{Path.GetFileName(dir)}";
                    string name = dict.GetValueOrDefault("name") ?? Path.GetFileName(dir);
                    string author = dict.GetValueOrDefault("author") ?? "Unknown";
                    string version = dict.GetValueOrDefault("version") ?? "1.0";
                    string lang = dict.GetValueOrDefault("language") ?? "mandarin";
                    string voiceFormat = dict.GetValueOrDefault("voice_format") ?? "sv1";
                    string voiceRel = dict.GetValueOrDefault("voice_file") ?? "voice.nofs";
                    string voicePath = voiceRel is "." or "" ? dir : Path.Combine(dir, voiceRel);

                    bool validVoice = File.Exists(voicePath) ||
                                      (Directory.Exists(voicePath) && (
                                          Directory.EnumerateFiles(voicePath, "*.dnni", SearchOption.AllDirectories).Any() ||
                                          Directory.EnumerateFiles(voicePath, "*.nofs", SearchOption.AllDirectories).Any() ||
                                          File.Exists(Path.Combine(voicePath, "manifest.json"))));
                    if (!validVoice) continue;

                    string avatarRel = dict.GetValueOrDefault("avatar") ?? "";
                    string avatarAbs = ResolveExistingImage(dir, avatarRel, "profile.png", "avatar.png");

                    string portraitRel = dict.GetValueOrDefault("portrait") ?? "";
                    string portraitAbs = ResolveExistingImage(dir, portraitRel, "background.png", "portrait.png");

                    byte[]? avatarBytes = null;
                    byte[]? portraitBytes = null;

                    // Lazily extract embedded PNG avatar & portrait from SV2 `.dnni` archives
                    // (fixes already-installed SV2 voicebanks without requiring reinstall).
                    if ((voiceFormat is "sv2" or "sv2-compat") &&
                        (string.IsNullOrEmpty(avatarAbs) || string.IsNullOrEmpty(portraitAbs)) &&
                        !File.Exists(Path.Combine(dir, ".artwork-checked")))
                    {
                        var extracted = DnniArtworkExtractor.ExtractAndSave(dir, writeCheckedMarker: true);
                        if (string.IsNullOrEmpty(avatarAbs))
                        {
                            if (!string.IsNullOrEmpty(extracted.AvatarPath) && File.Exists(extracted.AvatarPath))
                                avatarAbs = extracted.AvatarPath;
                            else
                                avatarBytes = extracted.AvatarBytes;
                        }
                        if (string.IsNullOrEmpty(portraitAbs))
                        {
                            if (!string.IsNullOrEmpty(extracted.PortraitPath) && File.Exists(extracted.PortraitPath))
                                portraitAbs = extracted.PortraitPath;
                            else
                                portraitBytes = extracted.PortraitBytes;
                        }
                    }

                    if (string.IsNullOrEmpty(portraitAbs) && portraitBytes is null)
                    {
                        portraitAbs = avatarAbs;
                        portraitBytes = avatarBytes;
                    }

                    results.Add(new SvSinger(
                        id, name, author, version, lang, voiceFormat, dir, voicePath, avatarAbs, portraitAbs,
                        context.Storage.DataDirectory,
                        hasOfficialDict ? null : "当前使用内置兜底词典",
                        avatarBytes,
                        portraitBytes));
                }
                catch (Exception ex)
                {
                    context.Log.Write(new PluginDiagnostic("rynthv.singer_load_failed", $"Failed to load RynthV singer at {dir}: {ex.Message}", PluginDiagnosticSeverity.Warning), ex);
                }
            }
        }

        return ValueTask.FromResult(results.ToImmutable());
    }

    private static string ResolveExistingImage(string dir, string manifestRel, params string[] defaultNames)
    {
        if (!string.IsNullOrEmpty(manifestRel))
        {
            string candidate = Path.Combine(dir, manifestRel);
            if (File.Exists(candidate))
                return candidate;
        }
        foreach (string name in defaultNames)
        {
            string candidate = Path.Combine(dir, name);
            if (File.Exists(candidate))
                return candidate;
        }
        return "";
    }

    public bool CanDelete(USinger singer) => singer is SvSinger;

    public ValueTask DeleteAsync(USinger singer, SingerDeletionContext context, CancellationToken cancellationToken)
    {
        if (singer is not SvSinger sv)
        {
            throw new NotSupportedException("非 RynthV 歌手。");
        }

        string fullDir = Path.GetFullPath(sv.BasePath);
        bool allowed = context.Roots.Any(r =>
            r.CanWrite && fullDir.StartsWith(Path.GetFullPath(r.Path) + Path.DirectorySeparatorChar, StringComparison.Ordinal));
        if (!allowed)
        {
            throw new UnauthorizedAccessException("目标歌手所在目录当前不可写，无法删除。");
        }

        if (Directory.Exists(fullDir))
        {
            Directory.Delete(fullDir, recursive: true);
        }
        return ValueTask.CompletedTask;
    }
}

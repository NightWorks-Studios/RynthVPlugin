using System.Collections.Immutable;
using System.IO.Compression;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using OpenUtauMobile.Plugin.Abstractions;
using RynthVPlugin.Core.Voice;

namespace RynthVPlugin.Installation;

/// <summary>
/// Registers a SynthV voicebank installer inside OpenUtau Mobile's "Install Singer" flow,
/// supporting SV1 (.svpk), SV Flat (.sfpk / .zip), and SV2 / SV2-Compatible (.zip containing .dnni or single .dnni).
/// </summary>
public sealed class SvpkPackageInstaller : ISingerPackageInstaller
{
    public SingerInstallerDescriptor Descriptor => new(
        Id: PluginIds.SvpkInstallerId,
        DisplayName: "SynthV 声库 (.svpk / .sfpk / .dnni / .zip)",
        SingerTypeIds: [PluginIds.SingerTypeId],
        Extensions: [".svpk", ".sfpk", ".dnni", ".zip"],
        MimeTypes: ["application/octet-stream", "application/zip"]);

    public ValueTask<ISingerInstallSession> CreateSessionAsync(
        SingerInstallContext context,
        CancellationToken cancellationToken)
    {
        return ValueTask.FromResult<ISingerInstallSession>(new SvpkInstallSession(context));
    }
}

internal sealed class SvpkInstallSession : ISingerInstallSession
{
    private const string StepConfirm = "confirm";
    private const string FieldSingerName = "singer_name";
    private const string FieldLanguage = "language";
    private static readonly Regex SafeDirRegex = new(@"[^a-zA-Z0-9_\-\u4e00-\u9fff\u3040-\u30ff]+", RegexOptions.Compiled);
    private static readonly HashSet<string> SupportedLanguages = new(StringComparer.OrdinalIgnoreCase)
    {
        "mandarin", "japanese", "english", "cantonese", "spanish", "korean"
    };

    private readonly SingerInstallContext _ctx;
    private long _revision = 1;
    private string _stagedRelDir = "staged_voice";
    private string _detectedName = string.Empty;
    private string _detectedAuthor = "Unknown";
    private string _detectedLang = "mandarin";
    private string _detectedVersion = "1.0";
    private string _voiceFormat = "sv1";
    private string _voiceFileRel = "voice.nofs";
    private string? _licenseText;
    private string? _avatarStagedAbs;
    private string? _portraitStagedAbs;
    private string? _portraitRelPath;

    private Guid? _preparedPlanId;
    private PublishRequest? _preparedPublish;
    private SingerReference? _preparedSingerRef;
    private bool _committed;

    public SvpkInstallSession(SingerInstallContext context)
    {
        _ctx = context;
    }

    public async ValueTask<InstallView> AnalyzeAsync(
        IProgress<InstallProgress> progress,
        CancellationToken cancellationToken)
    {
        progress.Report(new InstallProgress(InstallPhase.Analyzing, "正在检查 SynthV 声库包..."));

        string localPkg = await _ctx.Source.GetLocalPathAsync(cancellationToken);
        string displayName = _ctx.Source.DisplayName;
        string ext = Path.GetExtension(displayName).ToLowerInvariant();
        string stageAbs = _ctx.Workspace.CreateDirectory(_stagedRelDir);

        // Case 1: Single .dnni file
        if (ext == ".dnni")
        {
            progress.Report(new InstallProgress(InstallPhase.Extracting, $"正在复制模型文件: {displayName}", 1, 1));
            string destFile = _ctx.Files.ResolveEntryPath(_stagedRelDir, Path.GetFileName(displayName));
            Directory.CreateDirectory(Path.GetDirectoryName(destFile)!);
            File.Copy(localPkg, destFile, overwrite: true);

            DetectDnniMetadata(stageAbs, Path.GetFileNameWithoutExtension(displayName));
            return BuildView();
        }

        // Case 2: .svpk, .sfpk or .zip archive
        long zipOffset = FindZipHeaderOffset(localPkg);
        if (zipOffset < 0)
        {
            throw new SingerInstallException(
                "svpk.encrypted_or_invalid",
                "该声库文件中未找到有效的 ZIP 数据头（可能为损坏或不支持的加密声库）。")
            { IsTerminal = true };
        }

        using var pkgFs = File.OpenRead(localPkg);
        using var zipStream = zipOffset > 0 ? (Stream)new OffsetReadOnlyStream(pkgFs, zipOffset) : pkgFs;
        using var archive = new ZipArchive(zipStream, ZipArchiveMode.Read, leaveOpen: false);
        var entries = archive.Entries;

        var nofsEntry = entries.FirstOrDefault(e =>
            e.FullName.EndsWith(".nofs", StringComparison.OrdinalIgnoreCase));
        bool hasDnni = entries.Any(e =>
            e.FullName.EndsWith(".dnni", StringComparison.OrdinalIgnoreCase));
        bool hasManifest = entries.Any(e =>
            e.Name.Equals("manifest.json", StringComparison.OrdinalIgnoreCase));

        if (nofsEntry is null && !hasDnni && !hasManifest)
        {
            throw new SingerInstallException(
                "svpk.missing_models",
                "声库包中未找到 SV1 (voice.nofs)、SV Flat (.nofs / manifest.json) 或 SV2 (.dnni) 核心模型文件。")
            { IsTerminal = true };
        }

        ParsePackageConfig(entries, Path.GetFileNameWithoutExtension(displayName));

        int total = entries.Count;
        int done = 0;
        string? extractedNofs = null;

        foreach (var entry in entries)
        {
            cancellationToken.ThrowIfCancellationRequested();
            done++;
            progress.Report(new InstallProgress(InstallPhase.Extracting, $"正在解包: {entry.Name}", done, total));

            if (string.IsNullOrEmpty(entry.Name)) continue;

            string entryRel = entry.FullName.Replace('\\', '/').TrimStart('/');
            while (entryRel.StartsWith("./", StringComparison.Ordinal))
            {
                entryRel = entryRel[2..];
            }
            if (string.IsNullOrEmpty(entryRel) || entryRel.EndsWith('/')) continue;

            string dest = _ctx.Files.ResolveEntryPath(_stagedRelDir, entryRel);
            Directory.CreateDirectory(Path.GetDirectoryName(dest)!);
            entry.ExtractToFile(dest, overwrite: true);

            if (entry.Name.Equals("voice.nofs", StringComparison.OrdinalIgnoreCase))
            {
                extractedNofs = dest;
            }
            else if (entry.Name.Equals("profile.png", StringComparison.OrdinalIgnoreCase) ||
                     (string.IsNullOrEmpty(_avatarStagedAbs) && entry.Name.Equals("avatar.png", StringComparison.OrdinalIgnoreCase)))
            {
                _avatarStagedAbs = dest;
            }
            else if (entry.Name.Equals("background.png", StringComparison.OrdinalIgnoreCase) ||
                     (string.IsNullOrEmpty(_portraitStagedAbs) && entry.Name.Equals("portrait.png", StringComparison.OrdinalIgnoreCase)))
            {
                _portraitStagedAbs = dest;
            }
            else if (entry.Name.Equals("license.txt", StringComparison.OrdinalIgnoreCase))
            {
                _licenseText = await File.ReadAllTextAsync(dest, Encoding.UTF8, cancellationToken);
            }
        }

        NormalizeLooseArtwork(stageAbs);

        if (SvFlatVoicePackage.IsMaterializedFlat(stageAbs))
        {
            DetectFlatMetadata(stageAbs, Path.Combine(stageAbs, "manifest.json"), _detectedName);
        }
        else if (SvFlatVoicePackage.ResolveFlatProfileFile(stageAbs) is string flatNofs)
        {
            DetectFlatMetadata(stageAbs, flatNofs, _detectedName);
        }
        else if (extractedNofs is not null)
        {
            _voiceFormat = "sv1";
            _voiceFileRel = "voice.nofs";
            string canonicalNofs = Path.Combine(stageAbs, "voice.nofs");
            if (!string.Equals(extractedNofs, canonicalNofs, StringComparison.Ordinal))
            {
                File.Copy(extractedNofs, canonicalNofs, overwrite: true);
            }
        }
        else
        {
            DetectDnniMetadata(stageAbs, _detectedName);
        }

        UpdatePreviewImageRelPath(stageAbs);

        if (!SupportedLanguages.Contains(_detectedLang))
        {
            _detectedLang = "mandarin";
        }

        return BuildView();
    }

    private void NormalizeLooseArtwork(string stageAbs)
    {
        // Copy subdirectory profile/avatar/background/portrait PNGs to stage root so they are consistently discoverable
        string rootProfile = Path.Combine(stageAbs, "profile.png");
        if (!File.Exists(rootProfile) && !string.IsNullOrEmpty(_avatarStagedAbs) && File.Exists(_avatarStagedAbs))
        {
            try { File.Copy(_avatarStagedAbs, rootProfile, overwrite: true); } catch { }
        }

        string rootBg = Path.Combine(stageAbs, "background.png");
        if (!File.Exists(rootBg) && !string.IsNullOrEmpty(_portraitStagedAbs) && File.Exists(_portraitStagedAbs))
        {
            try { File.Copy(_portraitStagedAbs, rootBg, overwrite: true); } catch { }
        }
    }

    private void UpdatePreviewImageRelPath(string stageAbs)
    {
        string? previewAbs = null;
        string rootBg = Path.Combine(stageAbs, "background.png");
        string rootProfile = Path.Combine(stageAbs, "profile.png");
        string rootAvatar = Path.Combine(stageAbs, "avatar.png");

        if (File.Exists(rootProfile))
            previewAbs = rootProfile;
        else if (File.Exists(rootAvatar))
            previewAbs = rootAvatar;
        else if (File.Exists(rootBg))
            previewAbs = rootBg;
        else if (!string.IsNullOrEmpty(_avatarStagedAbs) && File.Exists(_avatarStagedAbs))
            previewAbs = _avatarStagedAbs;
        else if (!string.IsNullOrEmpty(_portraitStagedAbs) && File.Exists(_portraitStagedAbs))
            previewAbs = _portraitStagedAbs;

        if (!string.IsNullOrEmpty(previewAbs))
        {
            _portraitRelPath = Path.GetRelativePath(_ctx.Workspace.RootPath, previewAbs).Replace('\\', '/');
        }
    }

    private void DetectFlatMetadata(string stageAbs, string profileOrManifestPath, string fallbackName)
    {
        _voiceFormat = "sv-flat";
        _voiceFileRel = Path.GetRelativePath(stageAbs, profileOrManifestPath).Replace('\\', '/');
        if (string.IsNullOrWhiteSpace(_detectedName))
            _detectedName = fallbackName;

        var cfg = SvFlatVoicePackage.TryReadConfiguration(profileOrManifestPath);
        if (cfg is not null)
        {
            if (!string.IsNullOrWhiteSpace(cfg.Name))
                _detectedName = cfg.Name;
            if (!string.IsNullOrWhiteSpace(cfg.Vendor))
                _detectedAuthor = cfg.Vendor;
            if (!string.IsNullOrWhiteSpace(cfg.Version))
                _detectedVersion = cfg.Version;
            if (!string.IsNullOrWhiteSpace(cfg.DefaultLanguage))
                _detectedLang = cfg.DefaultLanguage.ToLowerInvariant();
        }
        if (!SupportedLanguages.Contains(_detectedLang))
            _detectedLang = "japanese";
    }

    private void DetectDnniMetadata(string stageAbs, string fallbackName)
    {
        _voiceFileRel = ".";
        _voiceFormat = "sv2";
        if (string.IsNullOrWhiteSpace(_detectedName))
            _detectedName = fallbackName;

        var cfg = DnniVoicePackage.TryReadConfiguration(stageAbs);
        if (cfg is not null)
        {
            if (!string.IsNullOrWhiteSpace(cfg.Name))
                _detectedName = cfg.Name;
            if (!string.IsNullOrWhiteSpace(cfg.Vendor))
                _detectedAuthor = cfg.Vendor;
            if (!string.IsNullOrWhiteSpace(cfg.DefaultLanguage))
                _detectedLang = cfg.DefaultLanguage.ToLowerInvariant();
            _detectedVersion = !string.IsNullOrWhiteSpace(cfg.Version)
                ? $"{cfg.Version} (MV{cfg.ModelVersion})"
                : $"MV{cfg.ModelVersion}";
            _voiceFormat = cfg.Family == VoiceFamily.Sv2 ? "sv2" : "sv2-compat";
        }

        // Extract embedded SV2 avatar (profile.png) & portrait (background.png) from .dnni archives
        DnniArtworkExtractor.ExtractAndSave(stageAbs);
        UpdatePreviewImageRelPath(stageAbs);

        if (!SupportedLanguages.Contains(_detectedLang))
            _detectedLang = "mandarin";
    }

    public ValueTask<InstallView> NextAsync(
        InstallSubmission submission,
        IProgress<InstallProgress> progress,
        CancellationToken cancellationToken)
    {
        EnsureRevision(submission.ExpectedRevision);
        ApplySubmission(submission);
        _revision++;
        return ValueTask.FromResult(BuildView());
    }

    public ValueTask<InstallView> BackAsync(long expectedRevision, CancellationToken cancellationToken)
    {
        EnsureRevision(expectedRevision);
        return ValueTask.FromResult(BuildView());
    }

    public async ValueTask<PreparedInstall> PrepareAsync(
        InstallTargetSelection target,
        InstallSubmission submission,
        IProgress<InstallProgress> progress,
        CancellationToken cancellationToken)
    {
        EnsureRevision(submission.ExpectedRevision);
        ApplySubmission(submission);

        if (string.IsNullOrWhiteSpace(_detectedName))
        {
            throw new SingerInstallException("svpk.empty_name", "歌手名称不能为空。", fieldId: FieldSingerName);
        }

        progress.Report(new InstallProgress(InstallPhase.Preparing, "正在生成 OpenUtau 歌手元数据..."));

        string stageAbs = _ctx.Workspace.GetPath(_stagedRelDir);
        string safeFolder = SanitizeFolderName(_detectedName);
        string singerId = $"rynthv_{safeFolder}";

        await WriteMetadataAsync(stageAbs, singerId, cancellationToken);

        var targetObj = _ctx.InstallTargets.FirstOrDefault(t => t.Id == target.TargetId)
            ?? throw new SingerInstallException("svpk.invalid_target", "无效的安装目标目录。");

        string destFull = Path.Combine(targetObj.Path, safeFolder);
        if (Directory.Exists(destFull))
        {
            throw new SingerInstallException(
                "svpk.target_exists",
                $"目标目录已存在同名歌手文件夹：{safeFolder}，请更改歌手名称或先删除旧声库。",
                fieldId: FieldSingerName);
        }

        _preparedPlanId = Guid.NewGuid();
        _preparedPublish = new PublishRequest(_stagedRelDir, target.TargetId, safeFolder, InstallArtifactKind.Directory);
        _preparedSingerRef = new SingerReference(PluginIds.ProviderId, singerId);

        var diagnostics = ImmutableArray.CreateBuilder<PluginDiagnostic>();
        string dictDir = Path.Combine(_ctx.Storage.DataDirectory, "sv-dicts", "clf-data");
        if (!Directory.Exists(dictDir))
        {
            diagnostics.Add(new PluginDiagnostic(
                "svpk.dict_not_imported",
                "尚未导入官方 SV 词典（clf-data）。安装后请前往插件设置导入词典，否则将使用内置开源兜底映射。",
                PluginDiagnosticSeverity.Warning));
        }

        string formatTag = _voiceFormat switch
        {
            "sv2" => "SV2",
            "sv2-compat" => "SV2 兼容",
            "sv-flat" => "SV Flat",
            _ => "SV1"
        };

        return new PreparedInstall(
            PlanId: _preparedPlanId.Value,
            Revision: _revision,
            InstallerId: PluginIds.SvpkInstallerId,
            TargetId: target.TargetId,
            Summary: $"将安装 SynthV {formatTag} 声库「{_detectedName}」（语言：{_detectedLang}）到 {targetObj.DisplayName}/{safeFolder}",
            DestinationPaths: [destFull],
            Singers: [_preparedSingerRef],
            Diagnostics: diagnostics.ToImmutable());
    }

    public async ValueTask<InstallResult> InstallAsync(
        Guid planId,
        IProgress<InstallProgress> progress,
        CancellationToken cancellationToken)
    {
        if (_committed || _preparedPlanId != planId || _preparedPublish is null || _preparedSingerRef is null)
        {
            throw new SingerInstallException("svpk.invalid_plan", "安装计划已过期或已提交，请重新准备。");
        }

        progress.Report(new InstallProgress(InstallPhase.Publishing, "正在发布声库文件..."));
        var published = await _ctx.Files.PublishAsync(_preparedPublish, progress, cancellationToken);
        _committed = true;

        return new InstallResult(
            Status: InstallResultStatus.Committed,
            Locations: [published],
            Singers: [_preparedSingerRef]);
    }

    public ValueTask DisposeAsync() => ValueTask.CompletedTask;

    private InstallView BuildView()
    {
        var contents = ImmutableArray.CreateBuilder<InstallContent>();
        string formatDesc = _voiceFormat switch
        {
            "sv2" => "SV2 / SV2 2.3.1 (.dnni v3 / model-version 2)",
            "sv2-compat" => "SV2 兼容 (.dnni v3 / model-version 1)",
            "sv-flat" => "SV Flat (R2 AI Flat)",
            _ => "SV1 (.svpk / voice.nofs)"
        };

        string extraHint = _voiceFormat switch
        {
            "sv2" or "sv2-compat" => "\n提示：支持默认 identity = 0（可选在插件设置导入 context.json 与外置共享时长模型）",
            "sv-flat" => "\n提示：若声库未内嵌 models/，请在插件设置中导入 SV Flat 共享模型目录",
            _ => ""
        };

        contents.Add(new InstallContent(
            InstallContentKind.Information,
            "声库信息",
            $"名称：{_detectedName}\n作者：{_detectedAuthor}\n版本：{_detectedVersion}\n格式：{formatDesc}{extraHint}"));

        if (!string.IsNullOrEmpty(_portraitRelPath))
        {
            contents.Add(new InstallContent(InstallContentKind.Image, "声库立绘", _portraitRelPath));
        }
        if (!string.IsNullOrWhiteSpace(_licenseText))
        {
            contents.Add(new InstallContent(InstallContentKind.License, "声库许可协议", _licenseText));
        }

        var fields = ImmutableArray.Create(
            new PluginFieldDescriptor(
                Id: FieldSingerName,
                Label: "歌手显示名称",
                Kind: PluginFieldKind.Text,
                DefaultValue: new PluginValue.Text(_detectedName),
                IsRequired: true),
            new PluginFieldDescriptor(
                Id: FieldLanguage,
                Label: "默认语言",
                Kind: PluginFieldKind.Selection,
                DefaultValue: new PluginValue.Selection(_detectedLang),
                IsRequired: true,
                Options:
                [
                    new PluginFieldOption("mandarin", "中文普通话 (Mandarin)"),
                    new PluginFieldOption("japanese", "日语 (Japanese)"),
                    new PluginFieldOption("english", "英语 (English)"),
                    new PluginFieldOption("cantonese", "粤语 (Cantonese)"),
                    new PluginFieldOption("spanish", "西班牙语 (Spanish)"),
                    new PluginFieldOption("korean", "韩语 (Korean)")
                ]));

        var step = new InstallStep(StepConfirm, "确认 SynthV 声库信息", contents.ToImmutable(), fields, IsComplete: true);
        return new InstallView(
            Revision: _revision,
            Steps: [step],
            CurrentStepId: StepConfirm,
            CanGoBack: false,
            CanGoNext: false,
            CanPrepare: true);
    }

    private void ApplySubmission(InstallSubmission submission)
    {
        if (submission.Values.TryGetValue(FieldSingerName, out var nameVal) && nameVal is PluginValue.Text nameText && !string.IsNullOrWhiteSpace(nameText.Value))
        {
            _detectedName = nameText.Value.Trim();
        }
        if (submission.Values.TryGetValue(FieldLanguage, out var langVal) && langVal is PluginValue.Selection langSel && !string.IsNullOrWhiteSpace(langSel.Value))
        {
            _detectedLang = langSel.Value.Trim().ToLowerInvariant();
        }
        _preparedPlanId = null;
    }

    private void EnsureRevision(long expected)
    {
        if (expected != _revision)
        {
            throw new SingerInstallException("svpk.stale_revision", "安装表单状态已变化，请重试。");
        }
    }

    private async Task WriteMetadataAsync(string stageAbs, string singerId, CancellationToken ct)
    {
        string avatarFile = File.Exists(Path.Combine(stageAbs, "profile.png")) ? "profile.png"
            : File.Exists(Path.Combine(stageAbs, "avatar.png")) ? "avatar.png"
            : "";

        string portraitFile = File.Exists(Path.Combine(stageAbs, "background.png")) ? "background.png"
            : File.Exists(Path.Combine(stageAbs, "portrait.png")) ? "portrait.png"
            : avatarFile;

        var manifest = new Dictionary<string, string>
        {
            ["id"] = singerId,
            ["name"] = _detectedName,
            ["author"] = _detectedAuthor,
            ["language"] = _detectedLang,
            ["version"] = _detectedVersion,
            ["voice_format"] = _voiceFormat,
            ["voice_file"] = _voiceFileRel,
            ["avatar"] = avatarFile,
            ["portrait"] = portraitFile
        };
        string json = JsonSerializer.Serialize(manifest, new JsonSerializerOptions { WriteIndented = true });
        await File.WriteAllTextAsync(
            Path.Combine(stageAbs, "rynthv-singer.json"),
            json,
            new UTF8Encoding(false),
            ct);
    }

    internal static long FindZipHeaderOffset(string filePath)
    {
        using var fs = File.OpenRead(filePath);
        int probeLen = (int)Math.Min(fs.Length, 4096);
        byte[] buf = new byte[probeLen];
        int read = fs.Read(buf, 0, probeLen);
        for (int i = 0; i <= read - 4; i++)
        {
            if (buf[i] == 0x50 && buf[i + 1] == 0x4B && buf[i + 2] == 0x03 && buf[i + 3] == 0x04)
                return i;
        }
        return -1;
    }

    private void ParsePackageConfig(IReadOnlyCollection<ZipArchiveEntry> entries, string fallbackName)
    {
        _detectedName = fallbackName;
        var cfg = entries.FirstOrDefault(e =>
            e.Name.Equals("package-config", StringComparison.OrdinalIgnoreCase) ||
            e.Name.Equals("package-config.json", StringComparison.OrdinalIgnoreCase));
        if (cfg is null) return;

        using var sr = new StreamReader(cfg.Open(), Encoding.UTF8);
        string raw = sr.ReadToEnd().Trim();
        if (raw.StartsWith('{'))
        {
            try
            {
                using var doc = JsonDocument.Parse(raw);
                foreach (var prop in doc.RootElement.EnumerateObject())
                {
                    if (prop.Value.ValueKind != JsonValueKind.String) continue;
                    string val = prop.Value.GetString() ?? "";
                    if ((prop.Name.Equals("productName", StringComparison.OrdinalIgnoreCase) || prop.Name.Equals("name", StringComparison.OrdinalIgnoreCase)) && val.Length > 0) _detectedName = val;
                    else if ((prop.Name.Equals("vendorName", StringComparison.OrdinalIgnoreCase) || prop.Name.Equals("vendor", StringComparison.OrdinalIgnoreCase)) && val.Length > 0) _detectedAuthor = val;
                    else if (prop.Name.Equals("language", StringComparison.OrdinalIgnoreCase) && val.Length > 0) _detectedLang = val.ToLowerInvariant();
                    else if ((prop.Name.Equals("versionString", StringComparison.OrdinalIgnoreCase) || prop.Name.Equals("version", StringComparison.OrdinalIgnoreCase)) && val.Length > 0) _detectedVersion = val;
                }
                return;
            }
            catch { }
        }

        foreach (var line in raw.Split('\n'))
        {
            int sep = line.IndexOfAny(['=', ':']);
            if (sep <= 0) continue;
            string k = line[..sep].Trim().ToLowerInvariant();
            string v = line[(sep + 1)..].Trim().Trim('"');
            if (k is "name" or "displayname" && v.Length > 0) _detectedName = v;
            else if (k is "vendor" or "author" && v.Length > 0) _detectedAuthor = v;
            else if (k == "language" && v.Length > 0) _detectedLang = v.ToLowerInvariant();
            else if (k == "version" && v.Length > 0) _detectedVersion = v;
        }
    }

    private static string SanitizeFolderName(string name)
    {
        var cleaned = SafeDirRegex.Replace(name.Trim(), "_").Trim('_');
        return string.IsNullOrWhiteSpace(cleaned) ? $"SynthV_{DateTime.UtcNow:yyyyMMddHHmmss}" : cleaned;
    }
}

internal sealed class OffsetReadOnlyStream : Stream
{
    private readonly Stream _inner;
    private readonly long _offset;
    private readonly long _length;

    public OffsetReadOnlyStream(Stream inner, long offset)
    {
        _inner = inner;
        _offset = offset;
        _length = inner.Length - offset;
        _inner.Position = offset;
    }

    public override bool CanRead => true;
    public override bool CanSeek => true;
    public override bool CanWrite => false;
    public override long Length => _length;
    public override long Position
    {
        get => _inner.Position - _offset;
        set => _inner.Position = _offset + value;
    }

    public override void Flush() { }
    public override int Read(byte[] buffer, int offset, int count) => _inner.Read(buffer, offset, count);
    public override int Read(Span<byte> buffer) => _inner.Read(buffer);
    public override long Seek(long offset, SeekOrigin origin)
    {
        long target = origin switch
        {
            SeekOrigin.Begin => _offset + offset,
            SeekOrigin.Current => _inner.Position + offset,
            SeekOrigin.End => _inner.Length + offset,
            _ => throw new ArgumentOutOfRangeException(nameof(origin))
        };
        if (target < _offset) target = _offset;
        return _inner.Seek(target, SeekOrigin.Begin) - _offset;
    }
    public override void SetLength(long value) => throw new NotSupportedException();
    public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
}

using System.IO.Compression;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using OpenUtauMobile.Plugin.Abstractions;
using RynthVPlugin.Core.Engine;
using RynthVPlugin.Core.Voice;

namespace RynthVPlugin.Settings;

/// <summary>
/// Built-in localhost WebView settings page exposed via OpenUtau Mobile's IPluginWebSettingsSession.
/// Supports:
/// 1) Importing official SV dictionaries (clf-data / clf-data2) via local scan, path import, or browser upload.
/// 2) Optional SV2 model context (`context.json`) import, JSON paste, manual entry, and deletion
///    (unconfigured SV2 voicebanks automatically default to identity = 0).
/// </summary>
public sealed class RynthvWebSettingsSession : IPluginWebSettingsSession
{
    private readonly HttpListener _listener;
    private readonly CancellationTokenSource _cts = new();
    private readonly PluginWebSettingsContext _ctx;
    private readonly Task _loopTask;

    public Uri Address { get; }
    public bool ReloadResourcesOnClose => true;

    private RynthvWebSettingsSession(PluginWebSettingsContext ctx, HttpListener listener, int port)
    {
        _ctx = ctx;
        _listener = listener;
        Address = new Uri($"http://127.0.0.1:{port}/");
        _loopTask = Task.Run(() => ServeLoopAsync(_cts.Token));
    }

    public static RynthvWebSettingsSession Start(PluginWebSettingsContext ctx)
    {
        int port = FindFreeTcpPort();
        var listener = new HttpListener();
        listener.Prefixes.Add($"http://127.0.0.1:{port}/");
        listener.Start();
        return new RynthvWebSettingsSession(ctx, listener, port);
    }

    private async Task ServeLoopAsync(CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            HttpListenerContext httpCtx;
            try
            {
                httpCtx = await _listener.GetContextAsync().WaitAsync(ct);
            }
            catch
            {
                break;
            }

            try
            {
                await HandleRequestAsync(httpCtx, ct);
            }
            catch (Exception ex)
            {
                _ctx.Log.Write(new PluginDiagnostic("rynthv.settings_http_error", $"Settings HTTP error: {ex.Message}", PluginDiagnosticSeverity.Warning), ex);
                httpCtx.Response.StatusCode = 500;
                await WriteTextAsync(httpCtx.Response, JsonSerializer.Serialize(new { ok = false, message = ex.Message }), "application/json; charset=utf-8");
            }
        }
    }

    private async Task HandleRequestAsync(HttpListenerContext httpCtx, CancellationToken ct)
    {
        string path = httpCtx.Request.Url?.AbsolutePath ?? "/";
        if (httpCtx.Request.HttpMethod == "GET" && path == "/")
        {
            await WriteTextAsync(httpCtx.Response, RenderHtml(), "text/html; charset=utf-8");
            return;
        }

        if (httpCtx.Request.HttpMethod == "GET" && path == "/api/scan")
        {
            var candidates = ScanLocalCandidates();
            await WriteTextAsync(httpCtx.Response, JsonSerializer.Serialize(new { ok = true, items = candidates }), "application/json; charset=utf-8");
            return;
        }

        if (httpCtx.Request.HttpMethod == "POST" && path == "/api/import-path")
        {
            using var sr = new StreamReader(httpCtx.Request.InputStream, Encoding.UTF8);
            var payload = JsonSerializer.Deserialize<ImportPathRequest>(await sr.ReadToEndAsync(ct));
            string localPath = payload?.Path?.Trim().Trim('"') ?? "";
            if (string.IsNullOrWhiteSpace(localPath))
                throw new InvalidDataException("请输入有效的本地 .zip 文件或 clf-data 文件夹路径。");

            string summary = await ImportFromLocalPathAsync(localPath, ct);
            Sv1EngineCache.InvalidateDictionaries();
            await WriteTextAsync(httpCtx.Response, JsonSerializer.Serialize(new { ok = true, message = summary }), "application/json; charset=utf-8");
            return;
        }

        if (httpCtx.Request.HttpMethod == "POST" && path == "/api/import-dict")
        {
            string summary = await ImportDictionaryZipStreamAsync(httpCtx.Request.InputStream, ct);
            Sv1EngineCache.InvalidateDictionaries();
            await WriteTextAsync(httpCtx.Response, JsonSerializer.Serialize(new { ok = true, message = summary }), "application/json; charset=utf-8");
            return;
        }

        // --- SV2 context.json API ---
        if (httpCtx.Request.HttpMethod == "GET" && path == "/api/contexts")
        {
            var file = ContextStore.Load(_ctx.Storage.DataDirectory);
            await WriteTextAsync(httpCtx.Response, JsonSerializer.Serialize(new
            {
                ok = true,
                path = ContextStore.GetContextPath(_ctx.Storage.DataDirectory),
                voices = file.Voices
            }), "application/json; charset=utf-8");
            return;
        }

        if (httpCtx.Request.HttpMethod == "POST" && path == "/api/import-context-path")
        {
            using var sr = new StreamReader(httpCtx.Request.InputStream, Encoding.UTF8);
            var payload = JsonSerializer.Deserialize<ImportPathRequest>(await sr.ReadToEndAsync(ct));
            string localPath = payload?.Path?.Trim().Trim('"') ?? "";
            if (string.IsNullOrWhiteSpace(localPath) || !File.Exists(localPath))
                throw new FileNotFoundException($"找不到 context.json 文件：{localPath}");

            int count = ContextStore.ImportJsonFile(_ctx.Storage.DataDirectory, localPath);
            Sv1EngineCache.InvalidateVoices();
            await WriteTextAsync(httpCtx.Response, JsonSerializer.Serialize(new { ok = true, message = $"成功导入 {count} 条 SV2 声库上下文记录。" }), "application/json; charset=utf-8");
            return;
        }

        if (httpCtx.Request.HttpMethod == "POST" && path == "/api/import-context-json")
        {
            using var sr = new StreamReader(httpCtx.Request.InputStream, Encoding.UTF8);
            string body = await sr.ReadToEndAsync(ct);
            int count = ContextStore.ImportJsonText(_ctx.Storage.DataDirectory, body);
            Sv1EngineCache.InvalidateVoices();
            await WriteTextAsync(httpCtx.Response, JsonSerializer.Serialize(new { ok = true, message = $"成功导入 {count} 条 SV2 声库上下文记录。" }), "application/json; charset=utf-8");
            return;
        }

        if (httpCtx.Request.HttpMethod == "POST" && path == "/api/context-upsert")
        {
            using var sr = new StreamReader(httpCtx.Request.InputStream, Encoding.UTF8);
            var req = JsonSerializer.Deserialize<ContextUpsertRequest>(await sr.ReadToEndAsync(ct))
                ?? throw new InvalidDataException("无效的上下文提交数据。");
            ContextStore.UpsertManual(_ctx.Storage.DataDirectory, req.VoiceName ?? "", req.ModelVersion, req.Identity ?? "0");
            Sv1EngineCache.InvalidateVoices();
            await WriteTextAsync(httpCtx.Response, JsonSerializer.Serialize(new { ok = true, message = $"已保存 {req.VoiceName} (MV{req.ModelVersion}) 的上下文配置。" }), "application/json; charset=utf-8");
            return;
        }

        if (httpCtx.Request.HttpMethod == "POST" && path == "/api/context-delete")
        {
            using var sr = new StreamReader(httpCtx.Request.InputStream, Encoding.UTF8);
            var req = JsonSerializer.Deserialize<ContextDeleteRequest>(await sr.ReadToEndAsync(ct))
                ?? throw new InvalidDataException("无效的删除请求。");
            bool removed = ContextStore.Remove(_ctx.Storage.DataDirectory, req.VoiceName ?? "", req.ModelVersion);
            Sv1EngineCache.InvalidateVoices();
            await WriteTextAsync(httpCtx.Response, JsonSerializer.Serialize(new { ok = true, message = removed ? "已删除记录（该声库将回退为默认 identity = 0）。" : "未找到对应记录。" }), "application/json; charset=utf-8");
            return;
        }

        // --- SV2 Shared Duration Models API ---
        if (httpCtx.Request.HttpMethod == "GET" && path == "/api/duration-models")
        {
            var items = DurationModelStore.ListModels(_ctx.Storage.DataDirectory);
            await WriteTextAsync(httpCtx.Response, JsonSerializer.Serialize(new
            {
                ok = true,
                dir = DurationModelStore.GetDirectory(_ctx.Storage.DataDirectory),
                items
            }), "application/json; charset=utf-8");
            return;
        }

        if (httpCtx.Request.HttpMethod == "POST" && path == "/api/duration-models/import-path")
        {
            using var sr = new StreamReader(httpCtx.Request.InputStream, Encoding.UTF8);
            var payload = JsonSerializer.Deserialize<ImportPathRequest>(await sr.ReadToEndAsync(ct));
            string localPath = payload?.Path?.Trim().Trim('"') ?? "";
            if (string.IsNullOrWhiteSpace(localPath))
                throw new InvalidDataException("请输入有效的 .dnni 文件或目录路径。");

            int added = DurationModelStore.ImportFromPath(_ctx.Storage.DataDirectory, localPath);
            Sv1EngineCache.InvalidateVoices();
            await WriteTextAsync(httpCtx.Response, JsonSerializer.Serialize(new { ok = true, message = $"成功导入 {added} 个外置共享时长模型。" }), "application/json; charset=utf-8");
            return;
        }

        if (httpCtx.Request.HttpMethod == "POST" && path == "/api/duration-models/upload")
        {
            using var ms = new MemoryStream();
            await httpCtx.Request.InputStream.CopyToAsync(ms, ct);
            string origName = httpCtx.Request.Headers["X-File-Name"] ?? "duration.dnni";
            var (_, added) = DurationModelStore.ImportBytes(_ctx.Storage.DataDirectory, ms.ToArray(), origName);
            Sv1EngineCache.InvalidateVoices();
            await WriteTextAsync(httpCtx.Response, JsonSerializer.Serialize(new { ok = true, message = added ? "外置时长模型上传并校验成功。" : "该时长模型已存在（自动去重）。" }), "application/json; charset=utf-8");
            return;
        }

        if (httpCtx.Request.HttpMethod == "POST" && path == "/api/duration-models/delete")
        {
            using var sr = new StreamReader(httpCtx.Request.InputStream, Encoding.UTF8);
            var req = JsonSerializer.Deserialize<DeleteFileRequest>(await sr.ReadToEndAsync(ct));
            bool removed = DurationModelStore.DeleteModel(_ctx.Storage.DataDirectory, req?.FileName ?? "");
            Sv1EngineCache.InvalidateVoices();
            await WriteTextAsync(httpCtx.Response, JsonSerializer.Serialize(new { ok = true, message = removed ? "已删除该外置时长模型。" : "未找到对应模型。" }), "application/json; charset=utf-8");
            return;
        }

        // --- SV Flat Shared Models API ---
        if (httpCtx.Request.HttpMethod == "POST" && path == "/api/flat-models/import-path")
        {
            using var sr = new StreamReader(httpCtx.Request.InputStream, Encoding.UTF8);
            var payload = JsonSerializer.Deserialize<ImportPathRequest>(await sr.ReadToEndAsync(ct));
            string localPath = payload?.Path?.Trim().Trim('"') ?? "";
            if (string.IsNullOrWhiteSpace(localPath))
                throw new InvalidDataException("请输入有效的 SV Flat models 目录、.dnni/.data 文件或 .zip 路径。");

            int count = await ImportFlatModelsFromPathAsync(localPath, ct);
            Sv1EngineCache.InvalidateVoices();
            await WriteTextAsync(httpCtx.Response, JsonSerializer.Serialize(new { ok = true, message = $"成功导入 {count} 个 SV Flat 共享模型/音素文件。" }), "application/json; charset=utf-8");
            return;
        }

        if (httpCtx.Request.HttpMethod == "POST" && path == "/api/flat-models/upload")
        {
            string origName = Path.GetFileName(httpCtx.Request.Headers["X-File-Name"] ?? "flat-model.dnni");
            int count = await ImportFlatModelStreamAsync(httpCtx.Request.InputStream, origName, ct);
            Sv1EngineCache.InvalidateVoices();
            await WriteTextAsync(httpCtx.Response, JsonSerializer.Serialize(new { ok = true, message = $"成功上传导入 {count} 个 SV Flat 共享模型/音素文件。" }), "application/json; charset=utf-8");
            return;
        }

        if (httpCtx.Request.HttpMethod == "POST" && path == "/api/flat-models/delete")
        {
            using var sr = new StreamReader(httpCtx.Request.InputStream, Encoding.UTF8);
            var req = JsonSerializer.Deserialize<DeleteFileRequest>(await sr.ReadToEndAsync(ct));
            bool removed = DeleteFlatModel(req?.FileName ?? "");
            Sv1EngineCache.InvalidateVoices();
            await WriteTextAsync(httpCtx.Response, JsonSerializer.Serialize(new { ok = true, message = removed ? "已删除该 SV Flat 共享文件。" : "未找到对应文件。" }), "application/json; charset=utf-8");
            return;
        }

        httpCtx.Response.StatusCode = 404;
        httpCtx.Response.Close();
    }

    private sealed record ImportPathRequest(string? Path);
    private sealed record ContextUpsertRequest(string? VoiceName, byte ModelVersion, string? Identity);
    private sealed record ContextDeleteRequest(string? VoiceName, byte ModelVersion);
    private sealed record DeleteFileRequest(string? FileName);
    private sealed record CandidateItem(string Path, string Label, string Kind);

    private List<(string RelPath, long Bytes)> ListFlatSharedModels()
    {
        string dir = SvFlatVoicePackage.GetSharedModelsDirectory(_ctx.Storage.DataDirectory);
        var list = new List<(string, long)>();
        if (!Directory.Exists(dir)) return list;
        foreach (string f in Directory.EnumerateFiles(dir, "*", SearchOption.AllDirectories)
                     .OrderBy(x => x, StringComparer.Ordinal))
        {
            if (f.EndsWith(".dnni", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".data", StringComparison.OrdinalIgnoreCase))
            {
                list.Add((Path.GetRelativePath(dir, f).Replace('\\', '/'), new FileInfo(f).Length));
            }
        }
        return list;
    }

    private async Task<int> ImportFlatModelsFromPathAsync(string localPath, CancellationToken ct)
    {
        string destRoot = SvFlatVoicePackage.GetSharedModelsDirectory(_ctx.Storage.DataDirectory);
        Directory.CreateDirectory(destRoot);

        if (File.Exists(localPath))
        {
            if (localPath.EndsWith(".zip", StringComparison.OrdinalIgnoreCase))
            {
                using var fs = File.OpenRead(localPath);
                return await ImportFlatModelStreamAsync(fs, Path.GetFileName(localPath), ct);
            }
            if (!localPath.EndsWith(".dnni", StringComparison.OrdinalIgnoreCase) && !localPath.EndsWith(".data", StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("仅支持导入 .dnni、.data 或 .zip 文件。");
            string sub = localPath.EndsWith(".data", StringComparison.OrdinalIgnoreCase) ? "phonesets" : "";
            string target = string.IsNullOrEmpty(sub) ? Path.Combine(destRoot, Path.GetFileName(localPath)) : Path.Combine(destRoot, sub, Path.GetFileName(localPath));
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            File.Copy(localPath, target, overwrite: true);
            return 1;
        }

        if (!Directory.Exists(localPath))
            throw new FileNotFoundException($"找不到路径：{localPath}");

        int count = 0;
        foreach (string file in Directory.EnumerateFiles(localPath, "*", SearchOption.AllDirectories))
        {
            ct.ThrowIfCancellationRequested();
            if (!file.EndsWith(".dnni", StringComparison.OrdinalIgnoreCase) && !file.EndsWith(".data", StringComparison.OrdinalIgnoreCase))
                continue;
            string rel = Path.GetRelativePath(localPath, file);
            string target = Path.Combine(destRoot, rel);
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            File.Copy(file, target, overwrite: true);
            count++;
        }
        if (count == 0)
            throw new InvalidDataException("指定目录中未找到任何 .dnni 或 .data 文件。");
        return count;
    }

    private async Task<int> ImportFlatModelStreamAsync(Stream stream, string origName, CancellationToken ct)
    {
        string destRoot = SvFlatVoicePackage.GetSharedModelsDirectory(_ctx.Storage.DataDirectory);
        Directory.CreateDirectory(destRoot);

        using var ms = new MemoryStream();
        await stream.CopyToAsync(ms, ct);
        ms.Position = 0;

        if (origName.EndsWith(".zip", StringComparison.OrdinalIgnoreCase))
        {
            int count = 0;
            using var zip = new ZipArchive(ms, ZipArchiveMode.Read, leaveOpen: false);
            foreach (var entry in zip.Entries)
            {
                ct.ThrowIfCancellationRequested();
                if (string.IsNullOrEmpty(entry.Name)) continue;
                if (!entry.Name.EndsWith(".dnni", StringComparison.OrdinalIgnoreCase) && !entry.Name.EndsWith(".data", StringComparison.OrdinalIgnoreCase))
                    continue;
                string rel = entry.FullName.Replace('\\', '/').TrimStart('/');
                if (rel.Contains("..")) continue;
                string target = Path.Combine(destRoot, rel);
                Directory.CreateDirectory(Path.GetDirectoryName(target)!);
                entry.ExtractToFile(target, overwrite: true);
                count++;
            }
            if (count == 0)
                throw new InvalidDataException("压缩包中未找到任何 .dnni 或 .data 文件。");
            return count;
        }

        string safeName = Path.GetFileName(origName);
        if (!safeName.EndsWith(".dnni", StringComparison.OrdinalIgnoreCase) && !safeName.EndsWith(".data", StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("仅支持上传 .dnni、.data 或 .zip 文件。");
        string sub = safeName.EndsWith(".data", StringComparison.OrdinalIgnoreCase) ? "phonesets" : "";
        string dest = string.IsNullOrEmpty(sub) ? Path.Combine(destRoot, safeName) : Path.Combine(destRoot, sub, safeName);
        Directory.CreateDirectory(Path.GetDirectoryName(dest)!);
        await File.WriteAllBytesAsync(dest, ms.ToArray(), ct);
        return 1;
    }

    private bool DeleteFlatModel(string relPath)
    {
        string dir = Path.GetFullPath(SvFlatVoicePackage.GetSharedModelsDirectory(_ctx.Storage.DataDirectory));
        string target = Path.GetFullPath(Path.Combine(dir, relPath));
        if (!target.StartsWith(dir + Path.DirectorySeparatorChar, StringComparison.Ordinal))
            throw new VoiceException("Invalid flat model path.");
        if (!File.Exists(target)) return false;
        File.Delete(target);
        return true;
    }

    private static List<CandidateItem> ScanLocalCandidates()
    {
        var results = new List<CandidateItem>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        string? home = null;
        try { home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile); } catch { }

        string[] roots =
        [
            "/storage/emulated/0/Download",
            "/sdcard/Download",
            "/storage/emulated/0/Documents",
            "/storage/emulated/0",
            string.IsNullOrEmpty(home) ? "" : Path.Combine(home, "Downloads"),
            string.IsNullOrEmpty(home) ? "" : Path.Combine(home, "Desktop"),
        ];

        foreach (string root in roots)
        {
            if (string.IsNullOrEmpty(root) || !Directory.Exists(root)) continue;
            try
            {
                foreach (string dir in Directory.EnumerateDirectories(root))
                {
                    string name = Path.GetFileName(dir);
                    if (name.Equals("clf-data", StringComparison.OrdinalIgnoreCase) ||
                        name.Equals("clf-data2", StringComparison.OrdinalIgnoreCase) ||
                        Directory.Exists(Path.Combine(dir, "clf-data")) ||
                        Directory.Exists(Path.Combine(dir, "clf-data2")))
                    {
                        if (seen.Add(dir))
                            results.Add(new CandidateItem(dir, $"{name}/ ({root})", "dir"));
                    }
                }
                foreach (string file in Directory.EnumerateFiles(root, "*.zip"))
                {
                    string name = Path.GetFileName(file);
                    if (seen.Add(file))
                        results.Add(new CandidateItem(file, $"{name} ({root})", "zip"));
                }
            }
            catch
            {
                // Ignore directories blocked by Android scoped storage
            }
            if (results.Count >= 30) break;
        }
        return results;
    }

    private async Task<string> ImportFromLocalPathAsync(string localPath, CancellationToken ct)
    {
        if (File.Exists(localPath))
        {
            await using var fs = File.OpenRead(localPath);
            return await ImportDictionaryZipStreamAsync(fs, ct);
        }

        if (Directory.Exists(localPath))
        {
            string managedRoot = Path.Combine(_ctx.Storage.DataDirectory, "sv-dicts");
            Directory.CreateDirectory(managedRoot);
            int count = 0;

            string dirName = Path.GetFileName(localPath.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
            if (dirName.Equals("clf-data", StringComparison.OrdinalIgnoreCase) ||
                dirName.Equals("clf-data2", StringComparison.OrdinalIgnoreCase) ||
                dirName.Equals("dicts", StringComparison.OrdinalIgnoreCase))
            {
                count += await CopyDirectoryNormalizedAsync(localPath, Path.Combine(managedRoot, dirName), ct);
            }
            else
            {
                foreach (string sub in new[] { "clf-data", "clf-data2", "dicts" })
                {
                    string srcSub = Path.Combine(localPath, sub);
                    if (Directory.Exists(srcSub))
                        count += await CopyDirectoryNormalizedAsync(srcSub, Path.Combine(managedRoot, sub), ct);
                }
            }

            if (count == 0)
                throw new InvalidDataException("该目录中未找到 clf-data、clf-data2 或 dicts 词典文件。");

            _ctx.Notifications.ClearWarning("rynthv.missing_dict");
            return $"成功从目录导入 {count} 个词典文件。";
        }

        throw new FileNotFoundException($"找不到路径：{localPath}（请确认路径拼写及应用存储权限）。");
    }

    private static async Task<int> CopyDirectoryNormalizedAsync(string srcDir, string dstDir, CancellationToken ct)
    {
        int count = 0;
        foreach (string srcFile in Directory.EnumerateFiles(srcDir, "*", SearchOption.AllDirectories))
        {
            string rel = Path.GetRelativePath(srcDir, srcFile);
            string dest = Path.Combine(dstDir, rel);
            Directory.CreateDirectory(Path.GetDirectoryName(dest)!);
            if (dest.EndsWith(".txt", StringComparison.OrdinalIgnoreCase) ||
                dest.EndsWith(".tsv", StringComparison.OrdinalIgnoreCase))
            {
                string content = await File.ReadAllTextAsync(srcFile, Encoding.UTF8, ct);
                await File.WriteAllTextAsync(dest, content, new UTF8Encoding(false), ct);
            }
            else
            {
                File.Copy(srcFile, dest, overwrite: true);
            }
            count++;
        }
        return count;
    }

    private async Task<string> ImportDictionaryZipStreamAsync(Stream body, CancellationToken ct)
    {
        string managedRoot = Path.Combine(_ctx.Storage.DataDirectory, "sv-dicts");
        Directory.CreateDirectory(managedRoot);

        string tempZip = Path.Combine(Path.GetTempPath(), $"svdict_{Guid.NewGuid():N}.zip");
        try
        {
            await using (var fs = File.Create(tempZip))
                await body.CopyToAsync(fs, ct);

            using var archive = ZipFile.OpenRead(tempZip);
            string fullRoot = Path.GetFullPath(managedRoot);
            int count = 0;

            foreach (var entry in archive.Entries)
            {
                if (string.IsNullOrEmpty(entry.Name)) continue;
                string normalized = entry.FullName.Replace('\\', '/').TrimStart('/');
                string? rel = null;
                foreach (var root in new[] { "clf-data2/", "clf-data/", "dicts/" })
                {
                    int idx = normalized.IndexOf(root, StringComparison.OrdinalIgnoreCase);
                    if (idx >= 0) { rel = root + normalized[(idx + root.Length)..]; break; }
                }
                if (rel is null) continue;

                string dest = Path.GetFullPath(Path.Combine(fullRoot, rel));
                if (!dest.StartsWith(fullRoot + Path.DirectorySeparatorChar, StringComparison.Ordinal))
                    throw new InvalidDataException($"非法路径：{entry.FullName}");

                Directory.CreateDirectory(Path.GetDirectoryName(dest)!);
                if (dest.EndsWith(".txt", StringComparison.OrdinalIgnoreCase) ||
                    dest.EndsWith(".tsv", StringComparison.OrdinalIgnoreCase))
                {
                    using var sr = new StreamReader(entry.Open(), Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
                    await File.WriteAllTextAsync(dest, await sr.ReadToEndAsync(ct), new UTF8Encoding(false), ct);
                }
                else
                {
                    entry.ExtractToFile(dest, overwrite: true);
                }
                count++;
            }

            if (count == 0)
                throw new InvalidDataException("压缩包中未检测到 clf-data 或 clf-data2 目录。");

            _ctx.Notifications.ClearWarning("rynthv.missing_dict");
            return $"成功导入 {count} 个词典文件。";
        }
        finally
        {
            if (File.Exists(tempZip)) try { File.Delete(tempZip); } catch { }
        }
    }

    private string RenderHtml()
    {
        string dictRoot = Path.Combine(_ctx.Storage.DataDirectory, "sv-dicts");
        string clf1 = Path.Combine(dictRoot, "clf-data");
        string clf2 = Path.Combine(dictRoot, "clf-data2", "phoneme-table.tsv");
        string status = Directory.Exists(clf1)
            ? (File.Exists(clf2) ? "已就绪（SV1 clf-data + SV2 clf-data2）" : "已就绪（SV1 clf-data）")
            : "未导入官方词典（当前使用内置中/日/英基础词典）";

        var ctxFile = ContextStore.Load(_ctx.Storage.DataDirectory);
        string ctxPath = ContextStore.GetContextPath(_ctx.Storage.DataDirectory);
        var ctxRows = new StringBuilder();
        if (ctxFile.Voices.Count == 0)
        {
            ctxRows.Append("<p style=\"font-size:13px;color:#666\">当前暂无自定义记录，所有 SV2 声库将自动使用默认 <code>identity = 0</code> 进行推理。</p>");
        }
        else
        {
            foreach (var v in ctxFile.Voices)
            {
                string escName = WebUtility.HtmlEncode(v.VoiceName);
                string jsName = JsonSerializer.Serialize(v.VoiceName);
                ctxRows.Append($"<div class=\"ctx-row\"><div><strong>{escName}</strong> <span class=\"badge\">MV{v.ModelVersion}</span><br><span class=\"mono\">identity = {v.Identity} (0x{v.Identity:x16})</span></div><button class=\"danger\" onclick='delCtx({jsName},{v.ModelVersion})'>删除</button></div>");
            }
        }

        var durModels = DurationModelStore.ListModels(_ctx.Storage.DataDirectory);
        string durDir = DurationModelStore.GetDirectory(_ctx.Storage.DataDirectory);
        var durRows = new StringBuilder();
        if (durModels.Count == 0)
        {
            durRows.Append("<p style=\"font-size:13px;color:#666\">当前暂无外置共享时长模型。若安装的 SV2 声库缺少内置 duration 模型，可在此导入共享 <code>.dnni</code>。</p>");
        }
        else
        {
            foreach (var dm in durModels)
            {
                string esc = WebUtility.HtmlEncode(dm.FileName);
                string js = JsonSerializer.Serialize(dm.FileName);
                string sizeKb = $"{dm.Bytes / 1024.0:F0} KB";
                durRows.Append($"<div class=\"ctx-row\"><div><strong>{esc}</strong> <span class=\"badge\">{WebUtility.HtmlEncode(dm.Kind)}</span> <span class=\"mono\">{sizeKb}</span></div><button class=\"danger\" onclick='delDur({js})'>删除</button></div>");
            }
        }

        var flatModels = ListFlatSharedModels();
        string flatDir = SvFlatVoicePackage.GetSharedModelsDirectory(_ctx.Storage.DataDirectory);
        var flatRows = new StringBuilder();
        if (flatModels.Count == 0)
        {
            flatRows.Append("<p style=\"font-size:13px;color:#666\">当前暂无 SV Flat 共享模型。若使用的 SV Flat 声库未自带 <code>models/</code>，请在此导入共享 <code>models</code> 目录或 <code>.dnni</code> / <code>.data</code>。</p>");
        }
        else
        {
            foreach (var (rel, sz) in flatModels)
            {
                string esc = WebUtility.HtmlEncode(rel);
                string js = JsonSerializer.Serialize(rel);
                string sizeKb = $"{sz / 1024.0:F0} KB";
                flatRows.Append($"<div class=\"ctx-row\"><div><span class=\"mono\">{esc}</span> ({sizeKb})</div><button class=\"danger\" onclick='delFlat({js})'>删除</button></div>");
            }
        }

        return $$"""
        <!doctype html>
        <html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
        <title>RynthV 插件设置</title>
        <style>
          body{font-family:sans-serif;padding:16px;line-height:1.6;color:#222;background:#f7f7f9}
          input,select,textarea,button{padding:10px;margin:6px 0;width:100%;box-sizing:border-box;border-radius:6px;font-size:14px}
          input,select,textarea{border:1px solid #bbb;background:#fff}
          textarea{min-height:86px;font-family:monospace;font-size:12px}
          button{border:none;background:#2e7d32;color:#fff;font-weight:600;cursor:pointer}
          button.secondary{background:#455a64}
          button.danger{background:#c62828;width:auto;padding:6px 12px;font-size:12px}
          button.item{background:#eef3ee;color:#1b5e20;text-align:left;font-weight:500;border:1px solid #c8e6c9}
          .card{background:#fff;border:1px solid #ddd;border-radius:10px;padding:14px;margin-bottom:14px}
          .tip{background:#fff8e1;border-left:4px solid #f9a825;padding:10px;border-radius:4px;font-size:13px;margin:8px 0}
          .mono{font-family:monospace;font-size:12px;word-break:break-all;background:#f1f3f4;padding:4px 6px;border-radius:4px}
          .badge{display:inline-block;background:#e3f2fd;color:#1565c0;padding:1px 6px;border-radius:4px;font-size:12px}
          .ctx-row{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:8px 0;border-bottom:1px solid #eee}
          #msg,#ctxMsg,#durMsg,#flatMsg{font-size:13px;margin-top:6px;color:#1b5e20}
        </style>
        </head><body>
        <h2>RynthV v0.3.0 (SV1 / SV2 / SV2 2.3.1 / SV Flat) 设置</h2>
        <div class="card">
          <h3>词典状态</h3>
          <p id="dictStatus"><strong>{{WebUtility.HtmlEncode(status)}}</strong></p>
          <p style="font-size:13px;color:#555">纯 C# 本地推理已启用（支持 SV1 <code>.svpk</code>、SV Flat <code>.sfpk</code>/<code>.nofs</code> 及 SV2 / SV2 2.3.1 <code>.dnni</code>/<code>.zip</code> 声库）。导入 <code>clf-data</code>（可选含 <code>clf-data2</code>）可获得完整多语言词典。</p>
          <div id="msg"></div>
        </div>

        <div class="card">
          <h3>SV2 模型上下文 (context.json，可选)</h3>
          <div class="tip">未配置上下文的 SV2 声库会自动使用默认 <strong>identity = 0</strong> 正常推理；若你拥有来自桌面端 RynthV 的 <code>context.json</code>，可在此导入或手动填写以匹配官方 Duration 上下文特征。</div>
          {{ctxRows}}
          <div id="ctxMsg"></div>
          <h4 style="margin:12px 0 4px">导入 context.json（路径 / 粘贴 / 上传）</h4>
          <input type="text" id="ctxPath" placeholder="/storage/emulated/0/Download/context.json">
          <button class="secondary" onclick="importCtxPath()">按路径导入 context.json</button>
          <textarea id="ctxJson" placeholder='直接粘贴 context.json 内容，例如：{"voices":[{"voiceName":"Kasane Teto AI 2","modelVersion":2,"identity":0}]}'></textarea>
          <button onclick="importCtxJson()">粘贴 JSON 导入</button>
          <input type="file" id="ctxFile" accept=".json">
          <button class="secondary" onclick="uploadCtxFile()">上传 context.json 文件</button>

          <h4 style="margin:14px 0 4px">手动添加 / 修改单条声库 identity</h4>
          <input type="text" id="mVoiceName" placeholder="声库内部名称（例如 Kasane Teto AI 2）">
          <select id="mVersion">
            <option value="2">modelVersion = 2（原生 SV2 .dnni）</option>
            <option value="1">modelVersion = 1（SV2 兼容版 .dnni）</option>
          </select>
          <input type="text" id="mIdentity" placeholder="identity（十进制或 0x 十六进制，留空默认为 0）">
          <button onclick="saveManualCtx()">保存单条配置</button>
          <div class="mono" style="margin-top:8px">保存位置：{{WebUtility.HtmlEncode(ctxPath)}}</div>
        </div>

        <div class="card">
          <h3>SV2 外置共享时长模型 (Duration .dnni，可选)</h3>
          <div class="tip">针对不自带 duration 模型的 SV2 / SV2 2.3.1 声库，插件会自动从此目录匹配兼容的外置共享时长模型（支持自动去重与音素表兼容性校验）。</div>
          {{durRows}}
          <div id="durMsg"></div>
          <input type="text" id="durPath" placeholder="/storage/emulated/0/Download/duration-models 或单个 .dnni 路径">
          <button class="secondary" onclick="importDurPath()">按路径导入时长模型 / 目录</button>
          <input type="file" id="durFile" accept=".dnni">
          <button onclick="uploadDurFile()">上传外置时长模型 (.dnni)</button>
          <div class="mono" style="margin-top:8px">保存位置：{{WebUtility.HtmlEncode(durDir)}}</div>
        </div>

        <div class="card">
          <h3>SV Flat (R2 AI Flat) 共享模型与音素集 (可选)</h3>
          <div class="tip">安装 <code>.sfpk</code> / SV Flat 声库时，若声库内未捆绑基础模型，可在此导入共享 <code>models/</code> 文件夹、<code>.dnni</code> 模型、<code>phonesets/*.data</code> 或打包的 <code>.zip</code>。</div>
          {{flatRows}}
          <div id="flatMsg"></div>
          <input type="text" id="flatPath" placeholder="/storage/emulated/0/Download/svflat-models">
          <button class="secondary" onclick="importFlatPath()">按路径导入 SV Flat 模型 / 目录</button>
          <input type="file" id="flatFile" accept=".dnni,.data,.zip">
          <button onclick="uploadFlatFile()">上传 SV Flat 模型 (.dnni / .data / .zip)</button>
          <div class="mono" style="margin-top:8px">保存位置：{{WebUtility.HtmlEncode(flatDir)}}</div>
        </div>

        <div class="card">
          <h3>词典导入方式一：扫描本地目录 / 路径导入（推荐）</h3>
          <button class="secondary" onclick="scanLocal()">扫描下载目录中的 ZIP / clf-data</button>
          <div id="scanList"></div>
          <input type="text" id="localPath" placeholder="/storage/emulated/0/Download/clf-data.zip">
          <button onclick="importPath()">按路径导入词典</button>
        </div>

        <div class="card">
          <h3>词典导入方式二：浏览器文件上传</h3>
          <div class="tip">Android 应用内 WebView 默认不支持文件选择弹窗。若点击无反应，请点页面<strong>右上角「在浏览器中打开」（↗）</strong>再上传，或直接使用本地路径导入。</div>
          <input type="file" id="zipFile" accept=".zip">
          <button onclick="uploadDict()">上传 SV 词典包 (.zip)</button>
        </div>

        <div class="card">
          <h3>词典保存位置</h3>
          <div class="mono">{{WebUtility.HtmlEncode(dictRoot)}}</div>
        </div>

        <script>
        function showMsg(text, isErr){
          const el = document.getElementById('msg');
          el.style.color = isErr ? '#c62828' : '#1b5e20';
          el.textContent = text;
        }
        function showCtxMsg(text, isErr){
          const el = document.getElementById('ctxMsg');
          el.style.color = isErr ? '#c62828' : '#1b5e20';
          el.textContent = text;
        }
        async function scanLocal(){
          const box = document.getElementById('scanList');
          box.innerHTML = '<p style="font-size:13px">正在扫描…</p>';
          try {
            const r = await fetch('/api/scan');
            const j = await r.json();
            if(!j.items || j.items.length === 0){
              box.innerHTML = '<p style="font-size:13px;color:#666">未扫描到候选文件，请手动输入路径或点右上角在系统浏览器中上传。</p>';
              return;
            }
            box.innerHTML = '';
            j.items.forEach(item => {
              const btn = document.createElement('button');
              btn.className = 'item';
              btn.textContent = (item.Kind === 'dir' ? '📁 ' : '📦 ') + item.Label;
              btn.onclick = () => { document.getElementById('localPath').value = item.Path; importPath(); };
              box.appendChild(btn);
            });
          } catch(e) {
            box.innerHTML = '<p style="font-size:13px;color:#c62828">扫描失败：' + e + '</p>';
          }
        }
        async function importPath(){
          const p = document.getElementById('localPath').value.trim();
          if(!p){ showMsg('请先输入路径或点击扫描结果', true); return; }
          showMsg('正在导入词典，请稍候…', false);
          try {
            const r = await fetch('/api/import-path', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({Path:p})});
            const j = await r.json();
            showMsg(j.message || (r.ok ? '导入成功' : '导入失败'), !r.ok);
            if(r.ok) setTimeout(() => location.reload(), 800);
          } catch(e) { showMsg('导入失败：' + e, true); }
        }
        async function uploadDict(){
          const f = document.getElementById('zipFile').files[0];
          if(!f){ showMsg('请先选择 .zip 文件', true); return; }
          showMsg('正在上传并解压词典…', false);
          try {
            const r = await fetch('/api/import-dict',{method:'POST',body:f});
            const j = await r.json();
            showMsg(j.message || (r.ok ? '导入成功' : '导入失败'), !r.ok);
            if(r.ok) setTimeout(() => location.reload(), 800);
          } catch(e) { showMsg('上传失败：' + e, true); }
        }
        async function importCtxPath(){
          const p = document.getElementById('ctxPath').value.trim();
          if(!p){ showCtxMsg('请先输入 context.json 本地路径', true); return; }
          try {
            const r = await fetch('/api/import-context-path', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({Path:p})});
            const j = await r.json();
            showCtxMsg(j.message || (r.ok ? '导入成功' : '导入失败'), !r.ok);
            if(r.ok) setTimeout(() => location.reload(), 700);
          } catch(e) { showCtxMsg('导入失败：' + e, true); }
        }
        async function importCtxJson(){
          const txt = document.getElementById('ctxJson').value.trim();
          if(!txt){ showCtxMsg('请先粘贴 context.json 内容', true); return; }
          try {
            const r = await fetch('/api/import-context-json', {method:'POST', headers:{'Content-Type':'application/json'}, body:txt});
            const j = await r.json();
            showCtxMsg(j.message || (r.ok ? '导入成功' : '导入失败'), !r.ok);
            if(r.ok) setTimeout(() => location.reload(), 700);
          } catch(e) { showCtxMsg('导入失败：' + e, true); }
        }
        async function uploadCtxFile(){
          const f = document.getElementById('ctxFile').files[0];
          if(!f){ showCtxMsg('请先选择 context.json 文件', true); return; }
          try {
            const txt = await f.text();
            const r = await fetch('/api/import-context-json', {method:'POST', headers:{'Content-Type':'application/json'}, body:txt});
            const j = await r.json();
            showCtxMsg(j.message || (r.ok ? '导入成功' : '导入失败'), !r.ok);
            if(r.ok) setTimeout(() => location.reload(), 700);
          } catch(e) { showCtxMsg('上传失败：' + e, true); }
        }
        async function saveManualCtx(){
          const voiceName = document.getElementById('mVoiceName').value.trim();
          const modelVersion = parseInt(document.getElementById('mVersion').value, 10);
          const identity = document.getElementById('mIdentity').value.trim() || '0';
          if(!voiceName){ showCtxMsg('请输入声库名称', true); return; }
          try {
            const r = await fetch('/api/context-upsert', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({VoiceName:voiceName, ModelVersion:modelVersion, Identity:identity})});
            const j = await r.json();
            showCtxMsg(j.message || (r.ok ? '已保存' : '保存失败'), !r.ok);
            if(r.ok) setTimeout(() => location.reload(), 700);
          } catch(e) { showCtxMsg('保存失败：' + e, true); }
        }
        async function delCtx(voiceName, modelVersion){
          try {
            const r = await fetch('/api/context-delete', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({VoiceName:voiceName, ModelVersion:modelVersion})});
            const j = await r.json();
            showCtxMsg(j.message || '已删除', !r.ok);
            if(r.ok) setTimeout(() => location.reload(), 500);
          } catch(e) { showCtxMsg('删除失败：' + e, true); }
        }
        function showDurMsg(text, isErr){
          const el = document.getElementById('durMsg');
          el.style.color = isErr ? '#c62828' : '#1b5e20';
          el.textContent = text;
        }
        function showFlatMsg(text, isErr){
          const el = document.getElementById('flatMsg');
          el.style.color = isErr ? '#c62828' : '#1b5e20';
          el.textContent = text;
        }
        async function importDurPath(){
          const p = document.getElementById('durPath').value.trim();
          if(!p){ showDurMsg('请先输入路径', true); return; }
          showDurMsg('正在校验并导入时长模型…', false);
          try {
            const r = await fetch('/api/duration-models/import-path', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({Path:p})});
            const j = await r.json();
            showDurMsg(j.message || (r.ok ? '导入成功' : '导入失败'), !r.ok);
            if(r.ok) setTimeout(() => location.reload(), 700);
          } catch(e) { showDurMsg('导入失败：' + e, true); }
        }
        async function uploadDurFile(){
          const f = document.getElementById('durFile').files[0];
          if(!f){ showDurMsg('请先选择 .dnni 文件', true); return; }
          showDurMsg('正在上传并校验…', false);
          try {
            const r = await fetch('/api/duration-models/upload', {method:'POST', headers:{'X-File-Name': encodeURIComponent(f.name)}, body:f});
            const j = await r.json();
            showDurMsg(j.message || (r.ok ? '上传成功' : '上传失败'), !r.ok);
            if(r.ok) setTimeout(() => location.reload(), 700);
          } catch(e) { showDurMsg('上传失败：' + e, true); }
        }
        async function delDur(fileName){
          try {
            const r = await fetch('/api/duration-models/delete', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({FileName:fileName})});
            const j = await r.json();
            showDurMsg(j.message || '已删除', !r.ok);
            if(r.ok) setTimeout(() => location.reload(), 500);
          } catch(e) { showDurMsg('删除失败：' + e, true); }
        }
        async function importFlatPath(){
          const p = document.getElementById('flatPath').value.trim();
          if(!p){ showFlatMsg('请先输入路径', true); return; }
          showFlatMsg('正在导入 SV Flat 模型…', false);
          try {
            const r = await fetch('/api/flat-models/import-path', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({Path:p})});
            const j = await r.json();
            showFlatMsg(j.message || (r.ok ? '导入成功' : '导入失败'), !r.ok);
            if(r.ok) setTimeout(() => location.reload(), 700);
          } catch(e) { showFlatMsg('导入失败：' + e, true); }
        }
        async function uploadFlatFile(){
          const f = document.getElementById('flatFile').files[0];
          if(!f){ showFlatMsg('请先选择文件', true); return; }
          showFlatMsg('正在上传…', false);
          try {
            const r = await fetch('/api/flat-models/upload', {method:'POST', headers:{'X-File-Name': f.name}, body:f});
            const j = await r.json();
            showFlatMsg(j.message || (r.ok ? '上传成功' : '上传失败'), !r.ok);
            if(r.ok) setTimeout(() => location.reload(), 700);
          } catch(e) { showFlatMsg('上传失败：' + e, true); }
        }
        async function delFlat(fileName){
          try {
            const r = await fetch('/api/flat-models/delete', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({FileName:fileName})});
            const j = await r.json();
            showFlatMsg(j.message || '已删除', !r.ok);
            if(r.ok) setTimeout(() => location.reload(), 500);
          } catch(e) { showFlatMsg('删除失败：' + e, true); }
        }
        </script></body></html>
        """;
    }

    private static async Task WriteTextAsync(HttpListenerResponse resp, string text, string contentType)
    {
        byte[] buf = Encoding.UTF8.GetBytes(text);
        resp.ContentType = contentType;
        resp.ContentLength64 = buf.Length;
        await resp.OutputStream.WriteAsync(buf);
        resp.Close();
    }

    private static int FindFreeTcpPort()
    {
        var l = new TcpListener(IPAddress.Loopback, 0);
        l.Start();
        int port = ((IPEndPoint)l.LocalEndpoint).Port;
        l.Stop();
        return port;
    }

    public async ValueTask DisposeAsync()
    {
        _cts.Cancel();
        try { _listener.Stop(); _listener.Close(); } catch { }
        try { await _loopTask; } catch { }
        _cts.Dispose();
    }
}

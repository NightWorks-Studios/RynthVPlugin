# RynthVPlugin

100% 纯 C# 编写的 **OpenUtau Mobile V2（Contract v7 / `net10.0`）** SynthV 声库插件（移植自 [cubeww/rynthv](https://github.com/cubeww/rynthv)），单 DLL、零外部 NuGet 与原生 `.so` 依赖。

## 功能特性

- **SV1 声库支持（`.svpk` / `voice.nofs`）**：纯 C# 完整实现 Duration、F0、Timbre、Harmonic/Noise Vocoder 与 48 kHz → 44.1 kHz 重采样。
- **SV2 & SV2 兼容声库支持（`.dnni` v3 / `.zip`）**：完整实现 XXH3-128 校验、DNNI v3 RSA 签名校验、SV2 Context Encoder / Windowed Attention、Duration、双阶段 F0、Timbre 与 Vocoder `PositionalGru`。
- **可选 `context.json` 上下文管理**：支持在插件设置页通过本地路径、粘贴 JSON、上传文件或手动表单导入/管理 SV2 声库 `identity`；未配置时自动以默认 `identity = 0` 进行推理。
- **词典管理**：内置基础中/日/英兜底音素映射，并支持在插件设置页导入官方 `clf-data` / `clf-data2` 词典。

## 安装使用

1. 前往 GitHub Actions 构建产物（Artifacts）或 Releases 下载 `RynthVPlugin-DLL.zip`（或直接下载 `RynthVPlugin.dll`）。
2. 在 OpenUtau Mobile「插件管理」中导入 `RynthVPlugin.dll`。
3. 在「歌手管理 → +」选择 **SynthV 声库 (.svpk / .dnni / .zip)** 安装声库。

## 本地构建

```bash
# 1. 拉取 OpenUtauMobile dev 分支作为契约引用
git clone --depth 1 --branch dev https://github.com/vocoder712/OpenUtauMobile.git upstream/OpenUtauMobile

# 2. 编译插件 DLL（.NET 10 SDK）
dotnet build RynthVPlugin/RynthVPlugin.csproj -c Release

# 3. 运行单元测试
dotnet build RynthVPlugin.Tests/RynthVPlugin.Tests.csproj -c Release
dotnet --roll-forward Major RynthVPlugin.Tests/bin/Release/net10.0/RynthVPlugin.Tests.dll
```

产物位于 `RynthVPlugin/bin/Release/net10.0/RynthVPlugin.dll`。

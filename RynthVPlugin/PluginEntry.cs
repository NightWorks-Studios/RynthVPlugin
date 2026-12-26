using System.Collections.Immutable;
using OpenUtau.Core.Ustx;
using OpenUtauMobile.Plugin.Abstractions;
using RynthVPlugin.Installation;
using RynthVPlugin.Provider;
using RynthVPlugin.Settings;

[assembly: SingerPlugin(typeof(RynthVPlugin.PluginEntry))]

namespace RynthVPlugin;

public static class PluginIds
{
    public const string PluginId = "org.rynthv.mobile";
    public const string SingerTypeId = "org.rynthv.mobile:synthv";
    public const string RendererId = "org.rynthv.mobile:render";
    public const string ProviderId = "org.rynthv.mobile:provider";
    public const string SvpkInstallerId = "org.rynthv.mobile:svpk-installer";

    // Independent bridge value in [0x10000000, int.MaxValue] per SingerPluginContract.
    public const USingerType BridgeType = (USingerType)0x10015601;
}

/// <summary>
/// Pure DLL Singer Plugin entry for OpenUtau Mobile (dev branch, SingerPluginContract v7).
/// Zero host fork required: registers SynthV singer type, .svpk installer, discovery provider,
/// renderer, and WebView settings page for SV dictionary management.
/// </summary>
public sealed class PluginEntry : ISingerPlugin
{
    public SingerPluginDescriptor Descriptor => new(PluginIds.PluginId, "RynthV (SynthV Engine)");

    public void Register(ISingerPluginRegistrar registrar)
    {
        registrar.RegisterSingerType(new SingerTypeDescriptor(
            Id: PluginIds.SingerTypeId,
            BridgeValue: PluginIds.BridgeType,
            DisplayName: "SynthV (RynthV)",
            RendererIds: [PluginIds.RendererId],
            DefaultRendererId: PluginIds.RendererId,
            Color: new SingerTypeColor(LightArgb: 0xFF2E7D32, DarkArgb: 0xFF66BB6A),
            LocalizedNames: ImmutableDictionary<string, string>.Empty
                .Add("zh-CN", "SynthV (RynthV)")
                .Add("en-US", "SynthV (RynthV)")));

        registrar.RegisterProvider(new SvSingerProvider());
        registrar.RegisterInstaller(new SvpkPackageInstaller());
    }

    public ValueTask<PluginWebSettingsDescriptor?> GetWebSettingsAsync(
        PluginWebSettingsContext context,
        CancellationToken cancellationToken)
    {
        return ValueTask.FromResult<PluginWebSettingsDescriptor?>(
            new PluginWebSettingsDescriptor("RynthV 设置（词典 / SV2 上下文）"));
    }

    public ValueTask<IPluginWebSettingsSession> OpenWebSettingsAsync(
        PluginWebSettingsContext context,
        CancellationToken cancellationToken)
    {
        IPluginWebSettingsSession session = RynthvWebSettingsSession.Start(context);
        return ValueTask.FromResult(session);
    }
}

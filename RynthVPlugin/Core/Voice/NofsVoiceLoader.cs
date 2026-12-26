using System.Text;

namespace RynthVPlugin.Core.Voice;

/// <summary>
/// Loads a complete SV1 voice.nofs into its configuration and 4 embedded stage models
/// (duration, f0, timbre, vocoder) — exact port of voice/nofs.rs.
/// </summary>
public sealed class NofsVoicePackage
{
    private const int MaxMetadataBytes = 64 * 1024;
    private const int MaxModelBytes = 512 * 1024 * 1024;
    private static readonly byte[] ModelKeyPrefix = [0xB3, 0xD8, 0x12, 0x6B, 0x21, 0x18, 0x3F, 0x76];
    private static readonly byte[] ModelKeySuffix = [0x06, 0x25, 0x88, 0x49, 0xBD];

    public required VoiceConfiguration Configuration { get; init; }
    public required IReadOnlyDictionary<string, string> Metadata { get; init; }
    public required EmbeddedModel DurationModel { get; init; }
    public required EmbeddedModel F0Model { get; init; }
    public required EmbeddedModel TimbreModel { get; init; }
    public required EmbeddedModel VocoderModel { get; init; }

    public static NofsVoicePackage Load(string nofsPath)
    {
        using var archive = NofsArchive.Open(nofsPath);
        var metadata = new Dictionary<string, string>(StringComparer.Ordinal);
        int totalMetaValueBytes = 0;

        EmbeddedModel? duration = null;
        EmbeddedModel? f0 = null;
        EmbeddedModel? timbre = null;
        EmbeddedModel? vocoder = null;

        for (int i = 0; i < archive.Records.Count; i++)
        {
            var rec = archive.Records[i];
            ReadOnlySpan<byte> key = rec.Key;
            if ((key.Length > 0 && key[0] == (byte)'.') || key.SequenceEqual("f0model-configs"u8))
            {
                totalMetaValueBytes += checked((int)rec.Length);
                if (totalMetaValueBytes > MaxMetadataBytes)
                    throw new VoiceException("NOFS metadata values exceed 64 KiB limit.");
                string k = Encoding.UTF8.GetString(key);
                string v = Encoding.UTF8.GetString(archive.Read(i, MaxMetadataBytes));
                metadata[k] = v;
                continue;
            }

            bool isF0Key = key.SequenceEqual("f0model-dds"u8);
            bool isModelKey = isF0Key || IsModelKey(key);
            if (!isModelKey)
                continue;

            byte[] rootType = EmbeddedModel.ReadRootType(archive.Prefix(i, 28));
            if (rootType.AsSpan().SequenceEqual(Sv1StageTypes.Duration))
            {
                if (isF0Key || duration is not null)
                    throw new VoiceException("Duplicate or miskeyed SV1 duration model.");
                duration = EmbeddedModel.Parse(archive.Read(i, MaxModelBytes));
            }
            else if (rootType.AsSpan().SequenceEqual(Sv1StageTypes.F0Wrapper))
            {
                if (!isF0Key || f0 is not null)
                    throw new VoiceException("Duplicate or miskeyed SV1 f0 model.");
                f0 = EmbeddedModel.Parse(archive.Read(i, MaxModelBytes));
            }
            else if (rootType.AsSpan().SequenceEqual(Sv1StageTypes.Timbre))
            {
                if (isF0Key || timbre is not null)
                    throw new VoiceException("Duplicate or miskeyed SV1 timbre model.");
                timbre = EmbeddedModel.Parse(archive.Read(i, MaxModelBytes));
            }
            else if (rootType.AsSpan().SequenceEqual(Sv1StageTypes.Vocoder))
            {
                if (isF0Key || vocoder is not null)
                    throw new VoiceException("Duplicate or miskeyed SV1 vocoder model.");
                vocoder = EmbeddedModel.Parse(archive.Read(i, MaxModelBytes));
            }
            else
            {
                throw new VoiceException("Unsupported SV1 model root type in voice.nofs.");
            }
        }

        if (duration is null || f0 is null || timbre is null || vocoder is null)
            throw new VoiceException("SV1 voice.nofs is missing one or more required stage models (duration/f0/timbre/vocoder).");

        var config = VoiceConfiguration.FromNofsMetadata(metadata);
        return new NofsVoicePackage
        {
            Configuration = config,
            Metadata = metadata,
            DurationModel = duration,
            F0Model = f0,
            TimbreModel = timbre,
            VocoderModel = vocoder
        };
    }

    public static bool IsModelKey(ReadOnlySpan<byte> key)
    {
        return key.Length == 29
               && key[..8].SequenceEqual(ModelKeyPrefix)
               && key.Slice(24, 5).SequenceEqual(ModelKeySuffix);
    }
}

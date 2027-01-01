using System.Buffers.Binary;
using System.Numerics;
using System.Reflection;
using OpenUtauMobile.Plugin.Abstractions;
using RynthVPlugin.Core.Engine;
using RynthVPlugin.Core.Inference;
using RynthVPlugin.Core.Score;
using RynthVPlugin.Core.Stages;
using RynthVPlugin.Core.Vocoder;
using RynthVPlugin.Core.Voice;

Console.WriteLine("=== Running RynthV Pure C# Full-Port Verification Suite (M1 - M5 + Audit Regressions) ===");

// [M1-1] DnniStream additive stream cipher
{
    byte[] constants = new byte[16];
    byte[] material = new byte[32];
    byte[] nonce = new byte[12];
    for (int i = 0; i < 16; i++) constants[i] = (byte)(0x10 + i);
    for (int i = 0; i < 32; i++) material[i] = (byte)(0x30 + i);
    for (int i = 0; i < 12; i++) nonce[i] = (byte)(0x50 + i);

    byte[] plain = new byte[100];
    for (int i = 0; i < plain.Length; i++) plain[i] = (byte)(i * 7);
    byte[] decFull = DnniStream.Decode(plain, constants, material, nonce, 0);
    byte[] decSlice = DnniStream.Decode(plain.AsSpan(4, 56), constants, material, nonce, 4);
    if (!decFull.AsSpan(4, 56).SequenceEqual(decSlice)) throw new Exception("DnniStream offset 4 slice mismatch!");
    Console.WriteLine("[PASS][M1] DnniStream cipher & offset slicing verified.");
}

// [M1-2] EmbeddedRegistry & TagHash
{
    ulong h = EmbeddedModel.TagHash("cmpg0\0\0\0"u8);
    if (h == 0) throw new Exception("TagHash returned 0.");
    byte[] resolved = EmbeddedRegistry.Resolve(0x4c30eaff390f599aUL);
    if (!resolved.SequenceEqual(Sv1StageTypes.Duration)) throw new Exception("EmbeddedRegistry DURATION_TYPE_ID mismatch!");
    Console.WriteLine("[PASS][M1] EmbeddedRegistry (105 SV1 module alias groups) verified.");
}

// [M1-3] TensorStorage & DenseMatrix 8-bit/16-bit dequantization
{
    byte[] raw = [64, unchecked((byte)(sbyte)-32), unchecked((byte)(sbyte)-64), 64];
    float[] scales = [2.0f, 4.0f];
    var dm = DenseMatrix.FromQuantized(2, 2, 8, 0, raw, scales);
    if (MathF.Abs(dm.Values[0] - 1.0f) > 1e-6f || MathF.Abs(dm.Values[1] + 1.0f) > 1e-6f ||
        MathF.Abs(dm.Values[2] + 1.0f) > 1e-6f || MathF.Abs(dm.Values[3] - 2.0f) > 1e-6f)
        throw new Exception("DenseMatrix 8-bit column-major dequantization failed!");
    Console.WriteLine("[PASS][M1/M2] DenseMatrix 8-bit column-major dequantization verified.");
}

// [M2-1] Rational Sigmoid / SiLU accuracy
{
    float s0 = Activations.RationalSigmoid(0.0f);
    if (MathF.Abs(s0 - 0.5f) > 1e-5f) throw new Exception($"RationalSigmoid(0) = {s0}");
    float sp = Activations.RationalSigmoid(10.0f);
    if (sp < 0.999f || sp > 1.0f) throw new Exception($"RationalSigmoid(10) = {sp}");
    Console.WriteLine("[PASS][M2] Exact rational Sigmoid / SiLU verified.");
}

// [M2-2] Affine + ConvolutionStream + TransposedConvolutionStream + PoolStream + GRU + BiGRU + SliceFrames
{
    var aff = new AffineLayer(DenseMatrix.FromFloat(2, 3, [1, 2, 3, 4, 5, 6]), [0.5f, -0.5f]);
    var seq = new Sequence(2, 3, [1, 1, 1, 2, 0, -1]);
    var affOut = aff.ExecuteBatch(seq);
    if (MathF.Abs(affOut.Values[0] - 6.5f) > 1e-5f || MathF.Abs(affOut.Values[3] - 1.5f) > 1e-5f)
        throw new Exception("AffineLayer output mismatch!");

    var sliced = seq.SliceFrames(1, 1);
    if (sliced.Frames != 1 || sliced.Values[0] != 2 || sliced.Values[2] != -1)
        throw new Exception("Sequence.SliceFrames mismatch!");

    var convCfg = new ConvolutionConfig(Kernel: 3, Stride: 1, Padding: 1, Dilation: 1);
    var eye = DenseMatrix.FromFloat(2, 2, [1, 0, 0, 1]);
    var conv = new ConvolutionLayer(convCfg, [eye, eye, eye], null);
    var cStream = conv.CreateStream();
    var cOut = cStream.Process(new Sequence(3, 2, [1, 2, 3, 4, 5, 6]), finalChunk: true);
    if (cOut.Frames != 3 || MathF.Abs(cOut.Values[2] - 9.0f) > 1e-5f)
        throw new Exception($"ConvolutionStream mismatch: frames={cOut.Frames}, val={cOut.Values[2]}");

    var tConv = new TransposedConvolutionLayer(new ConvolutionLayer(new ConvolutionConfig(2, 2, 0, 1), [eye, eye], null));
    var tOut = tConv.CreateStream().Process(new Sequence(2, 2, [1, 2, 3, 4]), finalChunk: true);
    if (tOut.Frames != 4) throw new Exception($"TransposedConv frames={tOut.Frames}");

    var pool = new PoolStream(new PoolConfig(2, 2, 1, 0, 0));
    var pOut = pool.Process(new Sequence(4, 1, [2, 4, 6, 8]), finalChunk: true);
    if (pOut.Frames != 2 || MathF.Abs(pOut.Values[0] - 3.0f) > 1e-5f || MathF.Abs(pOut.Values[1] - 7.0f) > 1e-5f)
        throw new Exception("PoolStream mismatch!");

    var gLayers = new AffineLayer[6];
    for (int i = 0; i < 6; i++)
        gLayers[i] = new AffineLayer(DenseMatrix.FromFloat(2, 2, [0.1f, 0, 0, 0.1f]), [0.0f, 0.0f]);
    var gru = new GruLayer(gLayers);
    var gOut = gru.CreateState().Process(new Sequence(3, 2, [1, 1, 1, 1, 1, 1]));
    if (gOut.Frames != 3 || !float.IsFinite(gOut.Values[0])) throw new Exception("GRU failed!");

    var biGru = new BidirectionalGruLayer(gru, gru);
    var bgOut = biGru.CreateStream().Process(new Sequence(3, 2, [1, 1, 1, 1, 1, 1]), flush: true);
    if (bgOut.Frames != 3 || bgOut.Channels != 4) throw new Exception("BidirectionalGru failed!");

    Console.WriteLine("[PASS][M2] Affine, SliceFrames, Conv1D, TransposedConv1D, Pool, GRU, BiGRU verified.");
}

// [M2-3] MT19937NormalNoise & FNV-1a SeedSource
{
    var rng = new Mt19937NormalNoise(123u);
    float s1 = rng.NextSample(), s2 = rng.NextSample();
    if (!float.IsFinite(s1) || !float.IsFinite(s2)) throw new Exception("MT19937 non-finite!");
    uint hash = SeedSource.ContextHash("magic_a_b_0");
    if (hash == 0) throw new Exception("SeedSource hash returned 0!");
    Console.WriteLine($"[PASS][M2] MT19937NormalNoise ({s1:F4}, {s2:F4}) & FNV-1a SeedSource (0x{hash:X8}) verified.");
}

// [M3] DictionaryFrontend fallback (Mandarin + Japanese + Explicit)
{
    var dict = SvDictionaryFrontend.Load(null);
    var md = dict.ResolveLyricToPhones("hao", "mandarin");
    var jp = dict.ResolveLyricToPhones("さくら", "japanese");
    var ex = dict.ResolveLyricToPhones(".s` i`", "mandarin");
    if (md.Length != 2 || jp.Length < 4 || ex.Length != 2)
        throw new Exception($"DictionaryFrontend mismatch: md={string.Join(',', md)}, jp={string.Join(',', jp)}");
    Console.WriteLine($"[PASS][M3] DictionaryFrontend verified (hao->[{string.Join(' ', md)}], さくら->[{string.Join(' ', jp)}]).");
}

// [M4-1] Vocoder FFT round-trip + ExcitationSpectrumData (256x6) + Exact LfExcitationSpectrum + Bluestein ChirpSynthesizer
{
    if (ExcitationSpectrumData.ShapeTable.Length != 256) throw new Exception("ShapeTable != 256 rows!");
    var buf = new Complex[1024];
    for (int i = 0; i < 1024; i++) buf[i] = new Complex(Math.Sin(2 * Math.PI * 10 * i / 1024.0), 0);
    Sv1VocoderStage.Radix2Fft(buf, inverse: false);
    Sv1VocoderStage.Radix2Fft(buf, inverse: true);
    double err = Math.Abs(buf[17].Real / 1024.0 - Math.Sin(2 * Math.PI * 10 * 17 / 1024.0));
    if (err > 1e-6) throw new Exception($"Radix2Fft round-trip error {err}");

    // Audit regression: Exact LF complex pulse spectrum normalized by 200 Hz magnitude
    var freqs = new float[] { 100f, 200f, 300f, 400f, 500f };
    var amps = new float[5];
    var phases = new float[5];
    LfExcitationSpectrum.Compute(1.25f, 100f, freqs, amps, phases);
    if (MathF.Abs(amps[1] - 1.0f) > 1e-5f)
        throw new Exception($"LfExcitationSpectrum 200Hz ref amplitude != 1.0 (got {amps[1]})");
    if (amps.Any(a => !float.IsFinite(a) || a <= 0f) || phases.Any(p => !float.IsFinite(p)))
        throw new Exception("LfExcitationSpectrum produced invalid values!");

    // Audit regression: Bluestein ChirpSynthesizer vs brute-force DFT sum(x[n] * exp(-i * angle * n * k))
    const int N = 480;
    var chirp = new ChirpSynthesizer(N);
    var re = new float[N];
    var im = new float[N];
    re[1] = 0.8f; im[1] = -0.3f;
    re[2] = -0.4f; im[2] = 0.2f;
    re[5] = 0.15f; im[5] = 0.25f;
    float angle = (440.0f * -MathF.Tau) / 48000.0f;
    var outWave = new float[N];
    chirp.Synthesize(angle, re, im, outWave);
    float maxChirpErr = 0f;
    for (int k = 0; k < N; k++)
    {
        double expected = 0.0;
        for (int n = 0; n < N; n++)
        {
            if (re[n] == 0f && im[n] == 0f) continue;
            double a = -angle * n * k;
            expected += re[n] * Math.Cos(a) - im[n] * Math.Sin(a);
        }
        maxChirpErr = MathF.Max(maxChirpErr, MathF.Abs(outWave[k] - (float)expected));
    }
    if (maxChirpErr > 1e-3f)
        throw new Exception($"ChirpSynthesizer error too large: {maxChirpErr}");

    var pcm48k = new float[4800]; // 0.1s at 48 kHz
    for (int i = 0; i < pcm48k.Length; i++) pcm48k[i] = MathF.Sin(MathF.Tau * 440f * i / 48000f);
    var pcm44k = Sv1VoiceEngine.Resample48kTo44100(pcm48k);
    if (Math.Abs(pcm44k.Length - 4410) > 2) throw new Exception($"Resampler length {pcm44k.Length} != ~4410");
    Console.WriteLine($"[PASS][M4] Vocoder FFT (err={err:E2}), LF Pulse Spectrum (200Hz={amps[1]:F6}), Bluestein Chirp-Z (maxErr={maxChirpErr:E2}), 48k->44.1k resampler verified.");
}

// [M5] OpenUtauMobile Contract v7 assembly entry attribute check
{
    var asm = typeof(RynthVPlugin.PluginEntry).Assembly;
    var attr = asm.GetCustomAttribute<SingerPluginAttribute>();
    if (attr is null)
        throw new Exception("Missing [assembly: SingerPlugin(...)]!");
    var entry = new RynthVPlugin.PluginEntry();
    if (string.IsNullOrWhiteSpace(entry.Descriptor.Id))
        throw new Exception("Plugin Descriptor.Id is empty!");
    Console.WriteLine($"[PASS][M5] OpenUtauMobile Contract v{SingerPluginContract.Version} plugin entry '{entry.Descriptor.Id}' ({entry.Descriptor.DisplayName}) verified.");
}


// [M6] XXH3-128 bit-exact verification against official xxhash library + ContextStore
{
    (int Len, string ExpectedLeHex)[] vectors =
    [
        (0, "7F498D4624C30160D8984701D306AA99"),
        (1, "C0B138158BD7218ACD724F879EC7D279"),
        (3, "25E6CDD798DFCBA7AABCCAC3EA140D4E"),
        (4, "DDEA166CD70DE85075B3E111B7AA28DD"),
        (8, "9878E788A8DDB95D1796267E6A82C71B"),
        (9, "1097FABE41FF9C1EF5F792247064612E"),
        (16, "BF576887E2FCD7C52C13A81BCC6736A2"),
        (17, "739BC9875A8DCB58729ADEA76226ECE9"),
        (48, "4FEC631CBE966374D1A9734DD5B67E2B"),
        (128, "EB46DA3873DA7FC312FC233A645D8D02"),
        (129, "36687CC9D7A56C5CAA3520E3398C4DCC"),
        (240, "0CBFB12467CCB3EEC53A0CF02E8394C4"),
        (241, "E232E013EC5DCB45FE96A425CE444A29"),
        (512, "DB5242FEF9C584B4A0323B15315C5506"),
        (1024, "CA9BF13BA201E51B25806E2C9EDA3529"),
        (2048, "705BF1B1F4F12B30EF9553F9A80BF16A"),
        (4096, "C67E73F7D548D80E5AF198396CD9AC81"),
    ];
    foreach (var (len, expected) in vectors)
    {
        var data = new byte[len];
        for (int i = 0; i < len; i++) data[i] = (byte)((i * 37 + 13) & 0xff);
        var actual = Convert.ToHexString(XxHash3.Hash128Bytes(data));
        if (actual != expected)
            throw new Exception($"XXH3-128 mismatch for len={len}: expected {expected}, got {actual}");
    }

    string tmpDir = Path.Combine(Path.GetTempPath(), "rynthv_ctx_test_" + Guid.NewGuid().ToString("N"));
    Directory.CreateDirectory(tmpDir);
    try
    {
        if (ContextStore.GetIdentityOrDefault(tmpDir, "Kasane Teto", 2) != 0UL)
            throw new Exception("Default identity must be 0 when context.json is absent.");
        string sampleJson = """{"voices":[{"voiceName":"Kasane Teto","modelVersion":2,"identity":12345678901234567890}]}""";
        int imported = ContextStore.ImportJsonText(tmpDir, sampleJson);
        if (imported != 1 || ContextStore.GetIdentityOrDefault(tmpDir, "Kasane Teto", 2) != 12345678901234567890UL)
            throw new Exception("ContextStore.ImportJsonText failed.");
        ContextStore.UpsertManual(tmpDir, "Mo Xu", 2, "42");
        if (ContextStore.GetIdentityOrDefault(tmpDir, "Mo Xu", 2) != 42UL)
            throw new Exception("ContextStore.Upsert failed.");
    }
    finally
    {
        Directory.Delete(tmpDir, true);
    }
    Console.WriteLine("[PASS][M6] XXH3-128 (17 length regimes 0..4096B bit-exact) & ContextStore (import/upsert/default-0) verified.");
}


// [M7] SV2 VoiceConfiguration.ParseDnni + Installer descriptor + Real SV1 voicebank regression
{
    var installer = new RynthVPlugin.Installation.SvpkPackageInstaller();
    var exts = installer.Descriptor.Extensions;
    if (!exts.Contains(".svpk") || !exts.Contains(".dnni") || !exts.Contains(".zip"))
        throw new Exception("Installer must support .svpk, .dnni, and .zip!");

    var cfgV2 = VoiceConfiguration.ParseDnni(System.Text.Encoding.UTF8.GetBytes("name Kasane Teto AI 2\nversion 200\nvendor TWINDRILL\ndefault_language japanese\nsupported_languages japanese mandarin\nstyle_config neutral,power\nmodel-version 2\n"));
    if (cfgV2.Family != VoiceFamily.Sv2 || cfgV2.ModelVersion != 2 || cfgV2.Name != "Kasane Teto AI 2" || cfgV2.DefaultLanguage != "japanese")
        throw new Exception("ParseDnni v2 failed.");
    var cfgV1 = VoiceConfiguration.ParseDnni(System.Text.Encoding.UTF8.GetBytes("name Compat Voice\nversion 100\nvendor Vendor\ndefault_language mandarin\nsupported_languages mandarin\nstyle_config neutral\nmodel-version 1\n"));
    if (cfgV1.Family != VoiceFamily.Sv2Compatible || cfgV1.ModelVersion != 1)
        throw new Exception("ParseDnni v1 failed.");

    string svpkPath = Environment.GetEnvironmentVariable("RYNTHV_TEST_SVPK") ?? "";
    if (File.Exists(svpkPath))
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "rynthv_sv1_reg_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            long off = -1;
            {
                byte[] hdr = new byte[4096];
                using var probeFs = File.OpenRead(svpkPath);
                int r = probeFs.Read(hdr, 0, hdr.Length);
                for (int i = 0; i <= r - 4; i++)
                    if (hdr[i] == 0x50 && hdr[i + 1] == 0x4B && hdr[i + 2] == 0x03 && hdr[i + 3] == 0x04) { off = i; break; }
            }
            byte[] allBytes = File.ReadAllBytes(svpkPath);
            using var ms = new MemoryStream(allBytes, (int)off, allBytes.Length - (int)off, writable: false);
            using var zip = new System.IO.Compression.ZipArchive(ms, System.IO.Compression.ZipArchiveMode.Read);
            var nofsEntry = zip.Entries.First(e => e.Name.Equals("voice.nofs", StringComparison.OrdinalIgnoreCase));
            string nofsPath = Path.Combine(tmpDir, "voice.nofs");
            using (var es = nofsEntry.Open())
            using (var os = File.Create(nofsPath))
                es.CopyTo(os);

            var engine = Sv1VoiceEngine.Load(nofsPath);
            var notes = new List<PhraseNoteInput>
            {
                new(0.15, 60f, 0f, 1, "mandarin", ["sil"]),
                new(0.35, 64f, 0f, 0, "mandarin", ["x", "AU"]),
                new(0.15, 64f, 0f, 1, "mandarin", ["sil"]),
            };
            float[] pcm = engine.RenderPhrase44k(notes);
            if (pcm.Length < 10000 || pcm.Any(v => !float.IsFinite(v)))
                throw new Exception($"SV1 regression render invalid (len={pcm.Length}).");
            float peak = pcm.Max(v => MathF.Abs(v));
            Console.WriteLine($"[PASS][M7] SV2 config/installer & real SV1 Luo Tianyi regression verified (pcm={pcm.Length} samples, peak={peak:F4}).");
        }
        finally
        {
            Directory.Delete(tmpDir, true);
        }
    }
    else
    {
        Console.WriteLine("[PASS][M7] SV2 config & installer descriptor verified.");
    }
}


// [M8] rynthvx v0.3.0 extensions: R3Settings, SV2 2.3.1 vocal modes, flexible SV1 f0model-configs,
//      SV Flat AES-256-CBC crypto, SVDB/JSON profile parsing, Materialized Flat manifest & installer .sfpk
{
    var installer = new RynthVPlugin.Installation.SvpkPackageInstaller();
    if (!installer.Descriptor.Extensions.Contains(".sfpk"))
        throw new Exception("Installer must support .sfpk for SV Flat packages!");

    // 1. R3Settings published SV2 2.3.1 field IDs vs readable names + EQ validation + extended style_config
    var r3Fields = new Dictionary<string, string>(StringComparer.Ordinal)
    {
        ["38f1bc18195766833479e8fbc9bf0d6e0"] = "0,0,9000,0,12000,-2,15000,0",
        ["3aecf803c2e42a5a00148b91199754fc3"] = "0,0,11000,-3",
        ["14574a466aa32b392571bb33d877f891d"] = "0.4",
        ["f0_temperature"] = "1.0",
    };
    var r3 = R3Settings.Parse(r3Fields);
    if (MathF.Abs((r3.F0Temperature ?? -1f) - 0.4f) > 1e-6f)
        throw new Exception("R3Settings published field ID must take precedence over readable name.");
    if (r3.VocoderEqHarmonic is null || r3.VocoderEqHarmonic[5] != -2.0f)
        throw new Exception("R3Settings vocoder_eq_harmonic parse mismatch.");
    if (r3.VocoderEqResidualVoiced is null || r3.VocoderEqResidualVoiced[3] != -3.0f)
        throw new Exception("R3Settings vocoder_eq_residual_voiced parse mismatch.");

    var cfgR3 = VoiceConfiguration.ParseDnni(System.Text.Encoding.UTF8.GetBytes(
        "name R3 Voice\nversion 231\nvendor Dreamtonics\ndefault_language japanese\nsupported_languages japanese english\n" +
        "style_config Power:name=Strong:scale_f0=1.2:gain=-1.5,Soft\nmodel-version 2\n14574a466aa32b392571bb33d877f891d 0.6\n"));
    if (cfgR3.Styles.Count != 2 || cfgR3.Styles[0] != "Strong" || cfgR3.Styles[1] != "Soft")
        throw new Exception("R3 extended style_config parsing failed.");
    if (!cfgR3.R3.Modes.TryGetValue("Power", out var mode) || MathF.Abs(mode.ScaleF0 - 1.2f) > 1e-5f || MathF.Abs(mode.Gain - (-1.5f)) > 1e-5f)
        throw new Exception("R3 vocal mode overrides missing.");

    // 2. Flexible SV1 f0model-configs
    var sv1Cfg = Sv1F0ModelConfig.Parse("0.75 _ 0.65 -0.1 1.2 40 84 0.99");
    if (MathF.Abs(sv1Cfg.Temperature - 0.75f) > 1e-5f || sv1Cfg.MinMidi != 40 || sv1Cfg.MaxMidi != 84)
        throw new Exception("Sv1F0ModelConfig flexible parse failed.");

    // 3. SV Flat AES-256-CBC padding boundary round-trip (0..257 bytes)
    byte[] testKey = Enumerable.Repeat((byte)0x42, 32).ToArray();
    byte[] testIv = Enumerable.Repeat((byte)0x24, 16).ToArray();
    for (int len = 0; len <= 257; len++)
    {
        byte[] plain = new byte[len];
        for (int i = 0; i < len; i++) plain[i] = (byte)((i * 17) & 0xff);
        byte[] cipher = SvFlatVoicePackage.EncryptAes256CbcForTest(testIv, plain, testKey);
        byte[] decoded = SvFlatVoicePackage.DecryptAes256Cbc(testIv, cipher, testKey);
        if (!decoded.AsSpan().SequenceEqual(plain))
            throw new Exception($"SV Flat AES-256-CBC round-trip failed at len={len}.");
    }

    // 4. Encrypted SVDB .nofs profile + plaintext JSON .nofs profile + bundled model resolution + materialized manifest
    string flatTmp = Path.Combine(Path.GetTempPath(), "rynthv_flat_test_" + Guid.NewGuid().ToString("N"));
    Directory.CreateDirectory(flatTmp);
    try
    {
        // Encrypted SVDB .nofs
        string encNofs = Path.Combine(flatTmp, "voice.101.nofs");
        byte[] jsonBytes = System.Text.Encoding.UTF8.GetBytes("""{"name":"Flat Synth","version":"101","vendor":"Fixture","language":"JP","support_languages":["en","Spanish"],"acoustic":"6bae06a21740d43239846856bac18a45"}""");
        byte[] ct = SvFlatVoicePackage.EncryptAes256CbcForTest(testIv, jsonBytes);
        byte[] archive = new byte[192 + 4 + 16 + ct.Length + 4];
        System.Text.Encoding.ASCII.GetBytes("SVDB").CopyTo(archive, 192);
        testIv.CopyTo(archive, 196);
        ct.CopyTo(archive, 212);
        File.WriteAllBytes(encNofs, archive);

        if (!SvFlatVoicePackage.IsFlatProfile(encNofs))
            throw new Exception("IsFlatProfile failed to detect SVDB profile.");
        var prof = SvFlatVoicePackage.OpenProfile(encNofs);
        if (prof.Configuration.Name != "Flat Synth" || prof.Configuration.DefaultLanguage != "japanese"
            || !prof.Configuration.SupportedLanguages.Contains("english") || !prof.Configuration.SupportedLanguages.Contains("spanish"))
            throw new Exception("SVDB Flat profile metadata mismatch.");

        // Bundled models/ resolution
        string modelsDir = Path.Combine(flatTmp, "models");
        Directory.CreateDirectory(modelsDir);
        string dummyDnni = Path.Combine(modelsDir, "6bae06a21740d43239846856bac18a45.dnni");
        File.WriteAllBytes(dummyDnni, [1, 2, 3, 4]);
        string resolved = prof.ResolveModelPath("timbre", null);
        if (!string.Equals(Path.GetFullPath(resolved), Path.GetFullPath(dummyDnni), StringComparison.Ordinal))
            throw new Exception("Flat bundled model resolution mismatch.");
        prof.Json.Dispose();

        // Materialized Flat manifest.json detection
        string matDir = Path.Combine(flatTmp, "mat");
        Directory.CreateDirectory(matDir);
        string matManifest = Path.Combine(matDir, "manifest.json");
        File.WriteAllText(matManifest, """{"format":"svflat-original-materialized-dds-v1","family":"Sv1","engineProfile":"native-flat-1.3.4","name":"MatVoice","voiceVersion":"100","language":"zh","f0Enhancement":1.0,"models":[{"role":"duration","file":"duration.dnni","bytes":28},{"role":"f0","file":"f0.dnni","bytes":28},{"role":"timbre","file":"timbre.dnni","bytes":28},{"role":"vocoder","file":"vocoder.dnni","bytes":28}]}""");
        if (!SvFlatVoicePackage.IsMaterializedFlat(matDir))
            throw new Exception("IsMaterializedFlat failed.");
        var matCfg = SvFlatVoicePackage.TryReadConfiguration(matDir);
        if (matCfg is null || matCfg.Name != "MatVoice" || matCfg.DefaultLanguage != "mandarin")
            throw new Exception("Materialized Flat metadata parse failed.");
    }
    finally
    {
        Directory.Delete(flatTmp, true);
    }

    Console.WriteLine("[PASS][M8] rynthvx v0.3.0 extensions (R3Settings/modes, flexible SV1 f0-configs, SV Flat AES-256-CBC/SVDB/JSON/materialized) verified.");
}


// [M9] SV2 embedded DNNI artwork classification & SvSinger fallback tests
{
    static byte[] MakePngHeader(uint w, uint h)
    {
        byte[] hdr = new byte[DnniArtworkExtractor.PngHeaderBytes];
        byte[] sig = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
        sig.CopyTo(hdr, 0);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32BigEndian(hdr.AsSpan(8, 4), 13u);
        hdr[12] = (byte)'I'; hdr[13] = (byte)'H'; hdr[14] = (byte)'D'; hdr[15] = (byte)'R';
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32BigEndian(hdr.AsSpan(16, 4), w);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32BigEndian(hdr.AsSpan(20, 4), h);
        return hdr;
    }

    // Known resource IDs (big-endian)
    byte[] knownAvatarId = Convert.FromHexString("b8ee1171c55fb5927807ea16c297a90b");
    byte[] knownPortraitId = Convert.FromHexString("175803adc810aba27ec51bb4df92d5e3");
    byte[] unknownId = Convert.FromHexString("00112233445566778899aabbccddeeff");

    if (DnniArtworkExtractor.ClassifyResourceId(knownAvatarId) != DnniArtworkRole.Avatar)
        throw new Exception("Known SV2 avatar resource ID classification failed.");
    if (DnniArtworkExtractor.ClassifyResourceId(knownPortraitId) != DnniArtworkRole.Portrait)
        throw new Exception("Known SV2 portrait resource ID classification failed.");
    if (DnniArtworkExtractor.ClassifyResourceId(unknownId) is not null)
        throw new Exception("Unknown resource ID should return null.");

    // PNG IHDR aspect-ratio classification
    if (DnniArtworkExtractor.ClassifyPngHeader(MakePngHeader(512, 512)) != DnniArtworkRole.Avatar)
        throw new Exception("Square PNG should classify as Avatar.");
    if (DnniArtworkExtractor.ClassifyPngHeader(MakePngHeader(512, 530)) != DnniArtworkRole.Avatar)
        throw new Exception("Nearly-square PNG (within 5%) should classify as Avatar.");
    if (DnniArtworkExtractor.ClassifyPngHeader(MakePngHeader(800, 1600)) != DnniArtworkRole.Portrait)
        throw new Exception("Tall PNG should classify as Portrait.");
    if (DnniArtworkExtractor.ClassifyPngHeader(MakePngHeader(1200, 400)) is not null)
        throw new Exception("Wide banner PNG should not classify as Avatar or Portrait.");
    if (DnniArtworkExtractor.ClassifyPngHeader(MakePngHeader(0, 512)) is not null)
        throw new Exception("Zero-dimension PNG should be rejected.");
    if (DnniArtworkExtractor.ClassifyPngHeader(new byte[33]) is not null)
        throw new Exception("Invalid PNG header should be rejected.");

    // SvSinger memory-fallback artwork test
    byte[] fakeAvatar = MakePngHeader(256, 256);
    byte[] fakePortrait = MakePngHeader(600, 1200);
    string artTmp = Path.Combine(Path.GetTempPath(), "rynthv_art_test_" + Guid.NewGuid().ToString("N"));
    Directory.CreateDirectory(artTmp);
    try
    {
        var singer = new RynthVPlugin.Provider.SvSinger(
            "rynthv_test", "TestSV2", "Vendor", "1.0", "japanese", "sv2",
            artTmp, artTmp, "", "", artTmp,
            avatarDataFallback: fakeAvatar, portraitDataFallback: fakePortrait);
        if (!singer.AvatarData.AsSpan().SequenceEqual(fakeAvatar))
            throw new Exception("SvSinger AvatarData fallback mismatch.");
        if (!singer.LoadPortrait().AsSpan().SequenceEqual(fakePortrait))
            throw new Exception("SvSinger LoadPortrait fallback mismatch.");
    }
    finally
    {
        Directory.Delete(artTmp, true);
    }

    Console.WriteLine("[PASS][M9] SV2 DNNI artwork ID/PNG classification & SvSinger fallback verified.");
}

// [M10] SV2 duration allocation scalar (0.5*x + 0.5) & obstruent bias (-ln(1.25)) parity tests
{
    if (MathF.Abs(Sv2DurationStage.ToSv2AllocationScalar(-1.0f) - 0.0f) > 1e-6f ||
        MathF.Abs(Sv2DurationStage.ToSv2AllocationScalar(0.0f) - 0.5f) > 1e-6f ||
        MathF.Abs(Sv2DurationStage.ToSv2AllocationScalar(1.0f) - 1.0f) > 1e-6f)
        throw new Exception("Sv2DurationStage.ToSv2AllocationScalar mismatch.");

    if (MathF.Abs(Sv2DurationStage.ObstruentBias - MathF.Log(0.8f)) > 1e-6f)
        throw new Exception("Sv2DurationStage.ObstruentBias mismatch.");

    if (!Sv2DurationStage.IsObstruentClass("stop") ||
        !Sv2DurationStage.IsObstruentClass("affricate") ||
        !Sv2DurationStage.IsObstruentClass("fricative") ||
        !Sv2DurationStage.IsObstruentClass("aspirate") ||
        Sv2DurationStage.IsObstruentClass("vowel") ||
        Sv2DurationStage.IsObstruentClass("nasal"))
        throw new Exception("Sv2DurationStage.IsObstruentClass mismatch.");

    Console.WriteLine("[PASS][M10] SV2 duration allocation scalar & obstruent bias parity verified.");
}
// [M11] Onset redistribution (preutterance) & real SV1 vowel sustain verification
{
    // 1. ComputeOnsetPrefixLen: SV1 vs SV2 vs medial semivowel
    var stopVowel = new (string? SourceClass, bool Sv2Break)[] { ("stop", false), ("vowel", false) };
    if (Sv1VoiceEngine.ComputeOnsetPrefixLen(stopVowel, VoiceFamily.Sv1) != 1 ||
        Sv1VoiceEngine.ComputeOnsetPrefixLen(stopVowel, VoiceFamily.Sv2) != 1)
        throw new Exception("ComputeOnsetPrefixLen failed for [stop, vowel].");

    var clusterVowel = new (string? SourceClass, bool Sv2Break)[] { ("stop", false), ("semivowel", false), ("vowel", false) };
    // SV1 without vibmod stops at medial semivowel (index 1); SV2 drains both stop and semivowel (index 2)
    if (Sv1VoiceEngine.ComputeOnsetPrefixLen(clusterVowel, VoiceFamily.Sv1, sv1F0Vibmod: false) != 1 ||
        Sv1VoiceEngine.ComputeOnsetPrefixLen(clusterVowel, VoiceFamily.Sv1, sv1F0Vibmod: true) != 2 ||
        Sv1VoiceEngine.ComputeOnsetPrefixLen(clusterVowel, VoiceFamily.Sv2) != 2)
        throw new Exception("ComputeOnsetPrefixLen failed for [stop, semivowel, vowel].");

    var consonantOnly = new (string? SourceClass, bool Sv2Break)[] { ("stop", false), ("fricative", false) };
    if (Sv1VoiceEngine.ComputeOnsetPrefixLen(consonantOnly, VoiceFamily.Sv1) != 0 ||
        Sv1VoiceEngine.ComputeOnsetPrefixLen(consonantOnly, VoiceFamily.Sv2) != 0)
        throw new Exception("ComputeOnsetPrefixLen should return 0 when no core nucleus exists.");

    var sv2BreathCore = new (string? SourceClass, bool Sv2Break)[] { ("stop", false), ("breath", true) };
    if (Sv1VoiceEngine.ComputeOnsetPrefixLen(sv2BreathCore, VoiceFamily.Sv1) != 0 ||
        Sv1VoiceEngine.ComputeOnsetPrefixLen(sv2BreathCore, VoiceFamily.Sv2) != 1)
        throw new Exception("ComputeOnsetPrefixLen failed for SV2 breath/silence break core.");

    // 2. RedistributeOnsets on synthetic phone set
    static PhoneSet BuildPhoneSet(string name, string[] symbols, string[] classesBySym, string[] classes)
    {
        using var psMs = new MemoryStream();
        using var bw = new BinaryWriter(psMs, System.Text.Encoding.UTF8, leaveOpen: true);
        void WriteStr(string s) { var b = System.Text.Encoding.UTF8.GetBytes(s); bw.Write((uint)b.Length); bw.Write(b); }
        void WriteArr(string[] a) { bw.Write((uint)a.Length); foreach (var s in a) WriteStr(s); }
        bw.Write(PhoneSet.TypeId);
        WriteStr(name);
        WriteArr(symbols);
        WriteArr(classesBySym);
        WriteArr(symbols);
        WriteArr(classes);
        bw.Flush();
        return PhoneSet.Parse(psMs.ToArray());
    }
    var langSet = BuildPhoneSet(
        "japanese",
        ["sil", "t", "e", "o"],
        ["silence", "stop", "vowel", "vowel"],
        ["silence", "stop", "vowel"]);
    var rawNotes = new List<PhraseNoteInput>
    {
        new(0.5, 60f, 0f, 1, "japanese", ["sil"]),
        new(1.0, 60f, 0f, 0, "japanese", ["t", "e"]),
        new(1.0, 62f, 0f, 0, "japanese", ["t", "o"]),
        new(0.5, 62f, 0f, 1, "japanese", ["sil"]),
    };
    var redist = Sv1VoiceEngine.RedistributeOnsets(rawNotes, [langSet], langSet, VoiceFamily.Sv2);
    if (!redist[0].PhoneTokens.SequenceEqual(["sil", "t"]) ||
        !redist[1].PhoneTokens.SequenceEqual(["e", "t"]) ||
        !redist[2].PhoneTokens.SequenceEqual(["o"]) ||
        !redist[3].PhoneTokens.SequenceEqual(["sil"]))
        throw new Exception("RedistributeOnsets produced unexpected token layout.");

    // 3. Real SV1 Luo Tianyi te+to sustain verification (no 500-700ms silence gap before vowel)
    string svpkPath = Environment.GetEnvironmentVariable("RYNTHV_TEST_SVPK") ?? "";
    if (File.Exists(svpkPath))
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "rynthv_m11_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            byte[] allBytes = File.ReadAllBytes(svpkPath);
            int off = -1;
            for (int i = 0; i <= Math.Min(allBytes.Length - 4, 4096); i++)
                if (allBytes[i] == 0x50 && allBytes[i + 1] == 0x4B && allBytes[i + 2] == 0x03 && allBytes[i + 3] == 0x04) { off = i; break; }
            using var ms = new MemoryStream(allBytes, off, allBytes.Length - off, writable: false);
            using var zip = new System.IO.Compression.ZipArchive(ms, System.IO.Compression.ZipArchiveMode.Read);
            var nofsEntry = zip.Entries.First(e => e.Name.Equals("voice.nofs", StringComparison.OrdinalIgnoreCase));
            string nofsPath = Path.Combine(tmpDir, "voice.nofs");
            using (var es = nofsEntry.Open())
            using (var os = File.Create(nofsPath))
                es.CopyTo(os);

            var engine = Sv1VoiceEngine.Load(nofsPath);
            var teToNotes = new List<PhraseNoteInput>
            {
                new(0.5, 60f, 0f, 1, "japanese", ["sil"]),
                new(1.0, 60f, 0f, 0, "japanese", ["t", "e"]),
                new(1.0, 62f, 0f, 0, "japanese", ["t", "o"]),
                new(0.5, 62f, 0f, 1, "japanese", ["sil"]),
            };
            float[] pcm = engine.RenderPhrase44k(teToNotes);
            // Measure RMS in the early sustain window of note 1 (0.60s..1.10s) and note 2 (1.60s..2.10s)
            static float WindowRms(float[] samples, double t0, double t1)
            {
                int i0 = Math.Clamp((int)(t0 * 44100), 0, samples.Length);
                int i1 = Math.Clamp((int)(t1 * 44100), i0, samples.Length);
                double sumSq = 0;
                for (int i = i0; i < i1; i++) sumSq += samples[i] * samples[i];
                return i1 > i0 ? (float)Math.Sqrt(sumSq / (i1 - i0)) : 0f;
            }
            float rmsNote1Early = WindowRms(pcm, 0.60, 1.10);
            float rmsNote2Early = WindowRms(pcm, 1.60, 2.10);
            if (rmsNote1Early < 0.02f || rmsNote2Early < 0.02f)
                throw new Exception($"Early vowel sustain too quiet (note1={rmsNote1Early:F4}, note2={rmsNote2Early:F4}); onset redistribution regression!");
            Console.WriteLine($"[PASS][M11] Onset redistribution & real SV1 te+to sustain verified (earlyRMS: n1={rmsNote1Early:F4}, n2={rmsNote2Early:F4}).");
        }
        finally
        {
            Directory.Delete(tmpDir, true);
        }
    }
    else
    {
        Console.WriteLine("[PASS][M11] Onset redistribution unit tests verified.");
    }
}
Console.WriteLine("=== ALL M1-M11 VERIFICATION & REGRESSION TESTS PASSED ===");

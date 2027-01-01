using System.Buffers.Binary;
using System.Numerics;
using RynthVPlugin.Core.Inference;
using RynthVPlugin.Core.Voice;

namespace RynthVPlugin.Core.Vocoder;

/// <summary>
/// SV1 Neural Vocoder (exact port of stages/vocoder/*):
/// - 48 kHz, 240-sample hop (0.005s / frame)
/// - Exact LF glottal pulse complex spectrum + Bluestein Chirp-Z (N=480, FFT=1024)
/// - Harmonic gain filter + SpectralHeads (band-blended 3x512) + 3 dynamic cepstral filters
/// - 8-band 65-tap QMF postfilter with minstd_rand noise &amp; 30x condition upsampler
/// - Unity-gain downmix: mono = harmonic + modulated + noise
/// </summary>
public sealed class Sv1VocoderStage
{
    public const int SampleRate = 48_000;
    public const int HopSamples = 240;
    public const int WindowSamples = 480;
    public const int FftSize = 1024;
    public const int Subbands = 8;
    public const int HalfTaps = 32;
    public const int Taps = 65;

    private static readonly byte[] VocoderV2RootType =
    [
        0xc6, 0xbc, 0xba, 0x5d, 0x8c, 0xa1, 0xf6, 0xce, 0xd6, 0x49, 0x89, 0x7b, 0x4b, 0xfc, 0x23, 0x81
    ];

    private static readonly byte[] SpectralHeadsTypeId =
    [
        0x2d, 0xae, 0xaa, 0xac, 0x38, 0xce, 0x69, 0x8d, 0xc6, 0x0c, 0xa1, 0xde, 0x32, 0x53, 0xcb, 0xd5
    ];

    private static readonly byte[] AnalysisBankTypeId =
    [
        0x41, 0x13, 0x61, 0x8e, 0x11, 0x99, 0x35, 0xdc, 0x90, 0xf5, 0x39, 0xfc, 0x8e, 0x9e, 0x46, 0xde
    ];

    private static readonly byte[] SynthesisBankTypeId =
    [
        0x0d, 0x49, 0x6d, 0x65, 0x5f, 0xfe, 0x23, 0xe8, 0x1b, 0x1e, 0x4d, 0xf0, 0x0f, 0xba, 0x72, 0x29
    ];

    private readonly PreparedTree _tree;
    private readonly float _excitationLogGain;
    private readonly float _noiseLogGain;
    private readonly bool _useInputProjection;
    private readonly bool _gatePostfilterNoise;
    private readonly float _trailingScalar;

    private readonly RangeNormalizerLayer _condNorm;
    private readonly int _inputProjNode;
    private readonly int _condNetworkNode;
    private readonly SpectralHeads _spectralHeads;
    private readonly float[] _gainFactors;
    private readonly int _gainNetworkNode;
    private readonly int _postfilterNetNode;
    private readonly int _postfilterProjNode;
    private readonly float[,] _analysisBank;  // [65, 8]
    private readonly float[,] _synthesisBank; // [65, 8]
    private readonly PositionalGru? _positional;

    public Sv1VocoderStage(EmbeddedModel model) : this(PreparedTree.Prepare(model)) { }

    public Sv1VocoderStage(PreparedTree tree)
    {
        _tree = tree;
        var root = _tree.RawNodes[_tree.Root];
        bool isSv1 = root.TypeId.SequenceEqual(Sv1StageTypes.Vocoder);
        bool isSv2 = root.TypeId.SequenceEqual(VocoderV2RootType);
        if ((!isSv1 && !isSv2) || (root.Payload.Length != 18 && root.Payload.Length != 19))
            throw new VoiceException("Invalid Vocoder root (expected 18-byte or 19-byte payload).");

        uint bands = BinaryPrimitives.ReadUInt32LittleEndian(root.Payload[..4]);
        _excitationLogGain = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(root.Payload.Slice(4, 4)));
        _noiseLogGain = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(root.Payload.Slice(8, 4)));
        _useInputProjection = (root.Payload[12] & 1) != 0;
        _gatePostfilterNoise = (root.Payload[13] & 1) != 0;
        _trailingScalar = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(root.Payload.Slice(14, 4)));
        bool hasFastPostfilter = root.Payload.Length == 19 && (root.Payload[18] & 1) != 0;

        // Compact SV2 2.3.1 / R3 Vocoder layout (11 children, 18-byte payload, exact port of vocoder/compact.rs)
        bool isCompact = isSv2 && root.Children.Length == 11 && root.Payload.Length == 18;
        if (isCompact)
        {
            if (bands != 72 || root.Payload[12] != 0 || root.Payload[13] > 1)
                throw new VoiceException("Unsupported compact vocoder configuration.");

            var condNode = _tree.RawNodes[root.Children[0]];
            if (condNode.Payload.Length != 52 || condNode.Children.Length != 1)
                throw new VoiceException("Invalid compact vocoder signal geometry.");

            uint ch = BinaryPrimitives.ReadUInt32LittleEndian(condNode.Payload.Slice(0, 4));
            uint rate = BinaryPrimitives.ReadUInt32LittleEndian(condNode.Payload.Slice(4, 4));
            uint hop = BinaryPrimitives.ReadUInt32LittleEndian(condNode.Payload.Slice(8, 4));
            uint cepstrum = BinaryPrimitives.ReadUInt32LittleEndian(condNode.Payload.Slice(12, 4));
            uint fft = BinaryPrimitives.ReadUInt32LittleEndian(condNode.Payload.Slice(16, 4));
            uint win = BinaryPrimitives.ReadUInt32LittleEndian(condNode.Payload.Slice(20, 4));
            uint pad = BinaryPrimitives.ReadUInt32LittleEndian(condNode.Payload.Slice(24, 4));
            uint center = BinaryPrimitives.ReadUInt32LittleEndian(condNode.Payload.Slice(28, 4));
            uint ramp = BinaryPrimitives.ReadUInt32LittleEndian(condNode.Payload.Slice(32, 4));
            uint cBands = BinaryPrimitives.ReadUInt32LittleEndian(condNode.Payload.Slice(36, 4));
            uint taps = BinaryPrimitives.ReadUInt32LittleEndian(condNode.Payload.Slice(40, 4));
            uint subhop = BinaryPrimitives.ReadUInt32LittleEndian(condNode.Payload.Slice(44, 4));
            uint flags = BinaryPrimitives.ReadUInt32LittleEndian(condNode.Payload.Slice(48, 4));

            if (ch != 72 || rate != SampleRate || hop != HopSamples || cepstrum != 512 || fft != FftSize
                || win != WindowSamples || pad != (FftSize - WindowSamples) / 2 || center != FftSize / 2
                || ramp != 16 || cBands != Subbands || taps != Taps || subhop != HopSamples / Subbands || flags != 0)
                throw new VoiceException("Unsupported compact vocoder signal geometry.");

            if (_tree.Modules[condNode.Children[0]] is not RangeNormalizerModule cNormMod)
                throw new VoiceException("Compact vocoder conditions node missing 72-channel RangeNormalizer.");

            _useInputProjection = true;
            _gatePostfilterNoise = true;
            _condNorm = cNormMod.Layer;
            _inputProjNode = root.Children[1];
            _positional = PositionalGru.Prepare(_tree, root.Children[2], compact: true);
            _condNetworkNode = root.Children[3];
            _spectralHeads = SpectralHeads.Prepare(_tree, root.Children[4]);
            _gainNetworkNode = root.Children[5];
            if (_tree.Modules[root.Children[6]] is not TensorModule { Tensor: TensorStorage.FloatVector cCoeffVec } || cCoeffVec.Values.Length == 0)
                throw new VoiceException("Compact vocoder coefficients child is not a valid FloatVector.");
            _gainFactors = cCoeffVec.Values;
            _postfilterNetNode = root.Children[7];
            _postfilterProjNode = root.Children[8];
            _analysisBank = PrepareFilterbank(_tree, root.Children[9], AnalysisBankTypeId);
            _synthesisBank = PrepareFilterbank(_tree, root.Children[10], SynthesisBankTypeId);
            return;
        }

        if (bands != Subbands)
            throw new VoiceException($"Unsupported vocoder bands {bands} (expected 8).");
        if (hasFastPostfilter && !isSv2)
            throw new VoiceException("Fast postfilter requires the SV2 vocoder root.");

        // Exact child layout from vocoder/configuration.rs:
        // [0] conditions, [1?] input_projection, [base] conditioned_network, [base+1] spectral_heads,
        // [base+2] coefficients, [base+3] gain_network, [base+4..6] harmonic/noise/third filters,
        // [base+7] synthesis_filterbank, [base+8] analysis_filterbank,
        // [base+9] postfilter_network, [base+10] postfilter_projection, [base+11?] fast_postfilter, [required?] positional_gru
        int baseIdx = 1 + (_useInputProjection ? 1 : 0);
        int required = baseIdx + 11 + (hasFastPostfilter ? 1 : 0);
        if (root.Children.Length < required)
            throw new VoiceException($"Vocoder root has {root.Children.Length} children (expected at least {required}).");

        var stdCondNode = _tree.RawNodes[root.Children[0]];
        if (stdCondNode.Children.Length < 1 || _tree.Modules[stdCondNode.Children[0]] is not RangeNormalizerModule normMod)
            throw new VoiceException("Vocoder conditions node missing 72-channel RangeNormalizer.");
        _condNorm = normMod.Layer;

        _inputProjNode = _useInputProjection ? root.Children[1] : -1;
        _condNetworkNode = root.Children[baseIdx];
        _spectralHeads = SpectralHeads.Prepare(_tree, root.Children[baseIdx + 1]);

        if (_tree.Modules[root.Children[baseIdx + 2]] is not TensorModule { Tensor: TensorStorage.FloatVector coeffVec } || coeffVec.Values.Length == 0)
            throw new VoiceException("Vocoder coefficients child is not a valid FloatVector.");
        _gainFactors = coeffVec.Values;

        _gainNetworkNode = root.Children[baseIdx + 3];
        _synthesisBank = PrepareFilterbank(_tree, root.Children[baseIdx + 7], SynthesisBankTypeId);
        _analysisBank = PrepareFilterbank(_tree, root.Children[baseIdx + 8], AnalysisBankTypeId);
        _postfilterNetNode = root.Children[baseIdx + 9];
        _postfilterProjNode = root.Children[baseIdx + 10];
        if (isSv2 && root.Children.Length > required)
        {
            _positional = PositionalGru.Prepare(_tree, root.Children[required], compact: false);
        }
    }

    private static float[,] PrepareFilterbank(PreparedTree tree, int nodeIdx, byte[] expectedTypeId)
    {
        var node = tree.RawNodes[nodeIdx];
        if (!node.TypeId.SequenceEqual(expectedTypeId) || node.Children.Length != Subbands)
            throw new VoiceException("Vocoder filterbank node must have 8 band FloatVector children.");
        var bank = new float[Taps, Subbands];
        for (int b = 0; b < Subbands; b++)
        {
            if (tree.Modules[node.Children[b]] is not TensorModule { Tensor: TensorStorage.FloatVector fv } || fv.Values.Length != Taps)
                throw new VoiceException($"Vocoder filterbank band {b} must be a 65-tap FloatVector.");
            for (int tap = 0; tap < Taps; tap++)
                bank[tap, b] = fv.Values[tap];
        }
        return bank;
    }

    public float[] RenderMono48k(Sequence physical72)
    {
        int frames = physical72.Frames;
        if (frames == 0) return [];
        int totalSamples = frames * HopSamples;

        // 1. Normalize 72-ch condition (ln on ch 1 only, clip: true)
        var normInput = physical72.Clone();
        for (int f = 0; f < frames; f++)
        {
            Span<float> r = normInput.Frame(f);
            r[1] = MathF.Log(MathF.Max(r[1], 1e-3f));
        }
        var condNorm = _condNorm.Normalize(normInput, clip: true);

        // 2. Run neural vocoder parameter branches
        var rt = _tree.CreateRuntime();
        Sequence features;
        if (_positional is not null)
        {
            var posCond = _positional.Execute(condNorm);
            features = rt.ExecuteConditioned(_condNetworkNode, condNorm, posCond, flush: true);
        }
        else
        {
            features = rt.Execute(_condNetworkNode, condNorm, flush: true);
        }
        var spectra = _spectralHeads.Execute(rt, features, flush: true);
        var gainParams = rt.Execute(_gainNetworkNode, features, flush: true);
        // input_projection consumes condNorm (72-ch), NOT features!
        Sequence? shapeLogits = _inputProjNode >= 0 ? rt.Execute(_inputProjNode, condNorm, flush: true) : null;

        // 3. Synthesize exact LF glottal excitation via Bluestein Chirp-Z (480-sample Hann OLA)
        var excitation = SynthesizeExcitation(physical72, shapeLogits, totalSamples, out var phaseCycles);

        // 4. Harmonic gain modulation
        var modulated = ApplyHarmonicGain(excitation, physical72, phaseCycles, gainParams, totalSamples);

        // 5. Postfilter noise generation (8-band 65-tap QMF + minstd_rand + 30x upsampler)
        var postNoise = RunPostfilterNoise(excitation, condNorm, rt, totalSamples);

        // 6. Three dynamic cepstral spectral filters
        var f0 = ApplyCepstralFilter(excitation, spectra[0], totalSamples);
        var f1 = ApplyCepstralFilter(postNoise, spectra[1], totalSamples);
        var f2 = ApplyCepstralFilter(modulated, spectra[2], totalSamples);

        var mono = new float[totalSamples];
        for (int i = 0; i < totalSamples; i++)
            mono[i] = f0[i] + f2[i] + f1[i];
        return mono;
    }

    private float[] SynthesizeExcitation(
        Sequence physical72,
        Sequence? shapeLogits,
        int totalSamples,
        out double[] phaseCycles)
    {
        int frames = physical72.Frames;
        var output = new float[totalSamples];
        phaseCycles = new double[frames];
        float gainScale = MathF.Exp(_excitationLogGain);
        var hann = new float[WindowSamples];
        for (int i = 0; i < WindowSamples; i++)
            hann[i] = (1.0f - MathF.Cos(MathF.Tau * i / WindowSamples)) * 0.5f * gainScale;

        var frequencies = new float[WindowSamples];
        for (int h = 0; h < WindowSamples; h++)
            frequencies[h] = (h + 1) * 100.0f;

        var real = new float[WindowSamples + 1];
        var imag = new float[WindowSamples + 1];
        var waveform = new float[WindowSamples];
        var overlap = new float[WindowSamples];
        var chirp = new ChirpSynthesizer(WindowSamples);

        double phase = 0.0;
        const float framePeriod = 0.005f;
        int outCursor = 0;
        bool priming = true;

        for (int f = 0; f < frames; f++)
        {
            ReadOnlySpan<float> phys = physical72.FrameReadOnly(f);
            bool voiced = phys[0] >= 0.5f;
            float f0Hz = Math.Clamp(phys[1], 1e-3f, 20000.0f);
            float shape = shapeLogits is not null && f < shapeLogits.Frames
                ? Math.Clamp(0.1f + 2.9f / (1.0f + MathF.Exp(-shapeLogits.Values[f])), 0.1f, 3.0f)
                : Math.Clamp(phys[2], 0.1f, 3.0f);

            // Multiply in float32 before promoting to running float64 phase
            phase += (double)(framePeriod * f0Hz);
            phaseCycles[f] = phase;

            Array.Copy(overlap, HopSamples, overlap, 0, HopSamples);
            Array.Clear(overlap, HopSamples, HopSamples);

            if (voiced)
            {
                float limit = (SampleRate * 0.5f) / f0Hz;
                int count = limit < int.MaxValue ? Math.Min((int)limit, WindowSamples) : 0;
                if (count > 0)
                {
                    Array.Clear(real);
                    Array.Clear(imag);
                    LfExcitationSpectrum.Compute(
                        shape,
                        100.0f,
                        frequencies.AsSpan(0, count),
                        real.AsSpan(1, count),
                        imag.AsSpan(1, count));

                    float phaseRef = -imag[1];
                    float frac = (float)(phase - Math.Truncate(phase));
                    for (int h = 1; h <= count; h++)
                    {
                        float amp = (((real[h] / count) / f0Hz) * SampleRate) * 0.1f;
                        float angle = (frac - framePeriod * f0Hz) * h * MathF.Tau
                            + phaseRef * h
                            + imag[h];
                        (float s, float c) = MathF.SinCos(angle);
                        real[h] = c * amp;
                        imag[h] = s * amp;
                    }
                    chirp.Synthesize((f0Hz * -MathF.Tau) / SampleRate, real, imag, waveform);
                    for (int n = 0; n < WindowSamples; n++)
                        overlap[n] += waveform[n] * hann[n];
                }
            }

            if (!priming)
            {
                int copyLen = Math.Min(HopSamples, totalSamples - outCursor);
                if (copyLen > 0)
                {
                    Array.Copy(overlap, 0, output, outCursor, copyLen);
                    outCursor += copyLen;
                }
            }
            priming = false;
        }

        // Flush remaining right half of overlap
        if (outCursor < totalSamples)
        {
            int copyLen = Math.Min(HopSamples, totalSamples - outCursor);
            Array.Copy(overlap, HopSamples, output, outCursor, copyLen);
        }

        return output;
    }

    private float[] ApplyHarmonicGain(
        float[] excitation,
        Sequence physical72,
        double[] phaseCycles,
        Sequence gainParams,
        int totalSamples)
    {
        if (gainParams.Channels < 2 * _gainFactors.Length)
        {
            var copy = new float[totalSamples];
            for (int i = 0; i < totalSamples; i++) copy[i] = excitation[i] * _trailingScalar;
            return copy;
        }

        int frames = physical72.Frames;
        var gainSignal = new float[totalSamples];
        var hann = new float[WindowSamples];
        for (int i = 0; i < WindowSamples; i++)
            hann[i] = (1.0f - MathF.Cos(MathF.Tau * i / WindowSamples)) * 0.5f;

        for (int f = 0; f < frames; f++)
        {
            float f0Hz = Math.Clamp(physical72.FrameReadOnly(f)[1], 1e-3f, 20000.0f);
            float phase = (float)phaseCycles[f];
            ReadOnlySpan<float> ctrl = gainParams.FrameReadOnly(Math.Min(f, gainParams.Frames - 1));
            int baseSample = f * HopSamples - HopSamples;

            for (int b = 0; b < _gainFactors.Length; b++)
            {
                float factor = _gainFactors[b];
                float amp = MathF.Exp(ctrl[b]);
                double phi = phase * factor * Math.Tau + ctrl[_gainFactors.Length + b];
                double step = (f0Hz * factor / SampleRate) * Math.Tau;
                for (int n = 0; n < WindowSamples; n++)
                {
                    int idx = baseSample + n;
                    if (idx >= 0 && idx < totalSamples)
                        gainSignal[idx] += amp * (float)Math.Cos((n - HopSamples) * step + phi) * hann[n];
                }
            }
        }

        var modulated = new float[totalSamples];
        for (int i = 0; i < totalSamples; i++)
            modulated[i] = excitation[i] * (_trailingScalar + gainSignal[i]);
        return modulated;
    }

    private float[] ApplyCepstralFilter(float[] signal, Sequence spectra, int totalSamples)
    {
        var output = new float[totalSamples];
        var resp = new Complex[FftSize];
        var sigBuf = new Complex[FftSize];

        // Exact Hann window normalization from vocoder/filter_kernel.rs
        float normSum = 0.0f;
        for (int s = 0; s < WindowSamples; s += HopSamples)
            normSum += (1.0f - MathF.Cos(s / (float)WindowSamples * MathF.Tau)) * 0.5f;
        var hann = new float[WindowSamples];
        for (int i = 0; i < WindowSamples; i++)
            hann[i] = ((1.0f - MathF.Cos(i / (float)WindowSamples * MathF.Tau)) * 0.5f) / normSum;

        const int padding = (FftSize - WindowSamples) / 2; // 272
        int frames = spectra.Frames;
        int ch = spectra.Channels;
        int half = ch / 2;

        for (int f = 0; f < frames; f++)
        {
            ReadOnlySpan<float> p = spectra.FrameReadOnly(f);
            Array.Clear(resp);
            for (int k = 0; k <= half && k < ch; k++)
                resp[k] = new Complex(p[k] * 10.0 / (k + 1), 0.0);
            for (int j = 0; half + 1 + j < ch; j++)
            {
                int idx = FftSize - half + 1 + j;
                if (idx >= 0 && idx < FftSize)
                    resp[idx] = new Complex(p[half + 1 + j] * 10.0 / Math.Max(1, half - j), 0.0);
            }

            Radix2Fft(resp, inverse: false);
            for (int k = 0; k <= FftSize / 2; k++)
                resp[k] = Complex.Exp(resp[k]);
            for (int k = 1; k < FftSize / 2; k++)
                resp[FftSize - k] = Complex.Conjugate(resp[k]);

            // Center the 480-sample windowed signal at padding = 272 inside the 1024-point FFT buffer
            Array.Clear(sigBuf);
            int center = f * HopSamples;
            int start = center - WindowSamples / 2;
            for (int n = 0; n < WindowSamples; n++)
            {
                int sIdx = start + n;
                if (sIdx >= 0 && sIdx < totalSamples)
                    sigBuf[padding + n] = new Complex(signal[sIdx] * hann[n], 0.0);
            }

            Radix2Fft(sigBuf, inverse: false);
            for (int k = 0; k < FftSize; k++) sigBuf[k] *= resp[k];
            Radix2Fft(sigBuf, inverse: true);

            double invN = 1.0 / FftSize;
            int outOrigin = center - FftSize / 2;
            for (int n = 0; n < FftSize; n++)
            {
                int oIdx = outOrigin + n;
                if (oIdx < 0 || oIdx >= totalSamples) continue;
                float taper = n < 16
                    ? (n + 1) / 16.0f
                    : (n >= FftSize - 16 ? (FftSize - n - 1) / 16.0f : 1.0f);
                output[oIdx] += (float)(sigBuf[n].Real * invN) * taper;
            }
        }
        return output;
    }

    private float[] RunPostfilterNoise(float[] excitation, Sequence condNorm, ModelRuntime rt, int totalSamples)
    {
        int subFrames = totalSamples / Subbands;
        // 1. 8-band 65-tap AnalysisBank
        var subbands = Sequence.Zeros(subFrames, Subbands);
        for (int n = 0; n < subFrames; n++)
        {
            Span<float> dst = subbands.Frame(n);
            int baseIdx = n * Subbands - HalfTaps;
            for (int k = 0; k < Taps; k++)
            {
                int sIdx = baseIdx + k;
                if (sIdx < 0 || sIdx >= totalSamples) continue;
                float x = excitation[sIdx];
                for (int b = 0; b < Subbands; b++)
                    dst[b] += _analysisBank[k, b] * x;
            }
        }

        // 2. minstd_rand LCG normal noise
        var noise = Sequence.Zeros(subFrames, Subbands);
        FillMinstdNormal(noise.Values);

        // 3. Upsample 72-ch condition by 30x (centered linear interpolation)
        var condUp = UpsampleCondition30x(condNorm, subFrames);
        var combined = Sequence.ConcatChannels(subbands, noise);
        var pfOut = rt.ExecuteConditioned(_postfilterNetNode, combined, condUp, flush: true);
        var proj = rt.Execute(_postfilterProjNode, pfOut, flush: true);
        int outF = Math.Min(proj.Frames, subFrames);
        var gated = Sequence.Zeros(outF, Subbands);
        for (int i = 0; i < outF * Subbands; i++)
        {
            float v = proj.Values[i];
            gated.Values[i] = _gatePostfilterNoise ? noise.Values[i] * (1.0f / (1.0f + MathF.Exp(-v))) : v;
        }
        return RunSynthesisBank(gated, totalSamples);
    }

    private float[] RunSynthesisBank(Sequence subbands, int totalSamples)
    {
        var padded = new float[totalSamples + 2 * HalfTaps];
        for (int n = 0; n < subbands.Frames; n++)
        {
            ReadOnlySpan<float> src = subbands.FrameReadOnly(n);
            int baseIdx = n * Subbands;
            for (int k = 0; k < Taps; k++)
            {
                int dstIdx = baseIdx + k;
                if (dstIdx >= padded.Length) break;
                float acc = 0.0f;
                for (int b = 0; b < Subbands; b++)
                    acc += _synthesisBank[k, b] * src[b];
                padded[dstIdx] += acc;
            }
        }
        var output = new float[totalSamples];
        Array.Copy(padded, HalfTaps, output, 0, totalSamples);
        return output;
    }

    private static Sequence UpsampleCondition30x(Sequence cond, int targetFrames)
    {
        const int factor = HopSamples / Subbands; // 30
        int ch = cond.Channels;
        var outSeq = Sequence.Zeros(targetFrames, ch);
        for (int i = 0; i < targetFrames; i++)
        {
            float pos = (i + 0.5f) / factor - 0.5f;
            int left = Math.Clamp((int)MathF.Floor(pos), 0, cond.Frames - 1);
            int right = Math.Clamp(left + 1, 0, cond.Frames - 1);
            float alpha = Math.Clamp(pos - left, 0.0f, 1.0f);
            ReadOnlySpan<float> l = cond.FrameReadOnly(left);
            ReadOnlySpan<float> r = cond.FrameReadOnly(right);
            Span<float> dst = outSeq.Frame(i);
            for (int c = 0; c < ch; c++)
                dst[c] = l[c] + (r[c] - l[c]) * alpha;
        }
        return outSeq;
    }

    private static void FillMinstdNormal(Span<float> dst)
    {
        long state = 1;
        float inv2Pow31 = MathF.Pow(2.0f, -31);
        int i = 0;
        while (i < dst.Length)
        {
            state = (state * 48271L) % 2147483647L;
            float u1 = ((state - 1) * inv2Pow31) * 2.0f - 1.0f;
            state = (state * 48271L) % 2147483647L;
            float u2 = ((state - 1) * inv2Pow31) * 2.0f - 1.0f;
            float r2 = u1 * u1 + u2 * u2;
            if (r2 == 0.0f || r2 > 1.0f) continue;
            float f = MathF.Sqrt(-2.0f * MathF.Log(r2) / r2);
            dst[i++] = u1 * f;
            if (i < dst.Length) dst[i++] = u2 * f;
        }
    }

    public static void Radix2Fft(Complex[] buffer, bool inverse)
    {
        int n = buffer.Length;
        for (int i = 1, j = 0; i < n; i++)
        {
            int bit = n >> 1;
            for (; (j & bit) != 0; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) (buffer[i], buffer[j]) = (buffer[j], buffer[i]);
        }

        double sign = inverse ? 1.0 : -1.0;
        for (int len = 2; len <= n; len <<= 1)
        {
            double ang = sign * Math.Tau / len;
            var wlen = new Complex(Math.Cos(ang), Math.Sin(ang));
            int half = len >> 1;
            for (int i = 0; i < n; i += len)
            {
                var w = Complex.One;
                for (int j = 0; j < half; j++)
                {
                    var u = buffer[i + j];
                    var v = buffer[i + j + half] * w;
                    buffer[i + j] = u + v;
                    buffer[i + j + half] = u - v;
                    w *= wlen;
                }
            }
        }
    }

    /// <summary>
    /// Exact port of vocoder/spectral_heads.rs: parallel band branches with linear fade-in/fade-out overlap.
    /// </summary>
    public sealed class SpectralHeads
    {
        private readonly int _headCount;
        private readonly int _channels;
        private readonly Band[] _bands;

        private sealed record Band(int Node, int Start, int End, float[] Weights);

        private SpectralHeads(int headCount, int channels, Band[] bands)
        {
            _headCount = headCount;
            _channels = channels;
            _bands = bands;
        }

        public int HeadCount => _headCount;
        public int Channels => _channels;

        public static SpectralHeads Prepare(PreparedTree tree, int nodeIdx)
        {
            var node = tree.RawNodes[nodeIdx];
            if (!node.TypeId.SequenceEqual(SpectralHeadsTypeId) || node.Children.Length != 1)
                throw new VoiceException("Invalid vocoder spectral_heads node.");
            if (node.Payload.Length < 8 || node.Payload.Length % 4 != 0)
                throw new VoiceException("Invalid spectral_heads payload size.");

            int countInts = node.Payload.Length / 4;
            var ints = new int[countInts];
            for (int i = 0; i < countInts; i++)
                ints[i] = BinaryPrimitives.ReadInt32LittleEndian(node.Payload.Slice(i * 4, 4));

            int headCount = ints[0];
            int bandCount = ints[1];
            if (headCount < 1 || headCount > 4 || bandCount < 1 || 2 + bandCount * 4 != countInts)
                throw new VoiceException("Invalid spectral_heads head or band count.");

            var branches = tree.RawNodes[node.Children[0]];
            if (branches.Children.Length != bandCount)
                throw new VoiceException("Spectral_heads branch count mismatch.");

            int channels = 0;
            var bands = new Band[bandCount];
            for (int b = 0; b < bandCount; b++)
            {
                int start = ints[2 + b * 4];
                int end = ints[2 + b * 4 + 1];
                int fadeIn = ints[2 + b * 4 + 2];
                int fadeOut = ints[2 + b * 4 + 3];
                if (start < 0 || end <= start || fadeIn < 0 || fadeOut < 0 ||
                    fadeIn == 1 || fadeOut == 1 || fadeIn + fadeOut > end - start)
                    throw new VoiceException("Invalid spectral band configuration.");

                int width = end - start;
                var weights = new float[width];
                for (int bin = 0; bin < width; bin++)
                {
                    if (bin < fadeIn)
                        weights[bin] = bin / (float)(fadeIn - 1);
                    else if (bin >= width - fadeOut)
                        weights[bin] = (width - 1 - bin) / (float)(fadeOut - 1);
                    else
                        weights[bin] = 1.0f;
                }
                channels = Math.Max(channels, end);
                bands[b] = new Band(branches.Children[b], start, end, weights);
            }

            return new SpectralHeads(headCount, channels, bands);
        }

        public Sequence[] Execute(ModelRuntime rt, Sequence input, bool flush)
        {
            var results = new Sequence[_bands.Length];
            int frames = int.MaxValue;
            for (int b = 0; b < _bands.Length; b++)
            {
                var band = _bands[b];
                var res = rt.Execute(band.Node, input, flush);
                int expected = (band.End - band.Start) * _headCount;
                if (res.Channels != expected)
                    throw new VoiceException($"Spectral band {b} produced {res.Channels} ch (expected {expected}).");
                results[b] = res;
                frames = Math.Min(frames, res.Frames);
            }
            if (frames == int.MaxValue) frames = 0;

            var output = new Sequence[_headCount];
            for (int h = 0; h < _headCount; h++)
                output[h] = Sequence.Zeros(frames, _channels);

            for (int f = 0; f < frames; f++)
            {
                for (int b = 0; b < _bands.Length; b++)
                {
                    var band = _bands[b];
                    int width = band.End - band.Start;
                    ReadOnlySpan<float> src = results[b].FrameReadOnly(f);
                    for (int h = 0; h < _headCount; h++)
                    {
                        Span<float> dst = output[h].Frame(f);
                        int srcOff = h * width;
                        for (int bin = 0; bin < width; bin++)
                            dst[band.Start + bin] += src[srcOff + bin] * band.Weights[bin];
                    }
                }
            }
            return output;
        }
    }

    /// <summary>
    /// Exact port of vocoder/sampling.rs: SV2 spectral-position GRU conditioning (192 channels).
    /// </summary>
    public sealed class PositionalGru
    {
        private static readonly byte[] PositionalGruTypeId =
        [
            0x4e, 0xac, 0x7e, 0x2f, 0xe6, 0x91, 0x45, 0x1e, 0xfc, 0xa6, 0x70, 0xcb, 0x9e, 0xd2, 0x1e, 0x40
        ];
        private static readonly byte[] ProjectionTypeId =
        [
            0xde, 0x2c, 0xa5, 0xe2, 0xde, 0x53, 0xd6, 0xc8, 0x6f, 0x83, 0xcb, 0x27, 0x36, 0xb5, 0x39, 0x59
        ];
        private const int InputChannels = 72;
        private const int SpectralStart = 3;
        private const int SpectralChannels = 64;

        private readonly AffineLayer _projection;
        private readonly int _retainedChannels;
        private readonly uint _phaseDivisor;
        private readonly float[] _frequencies;
        private readonly GruLayer _gru;

        public int OutputChannels => _gru.HiddenChannels;

        private PositionalGru(AffineLayer projection, int retainedChannels, uint phaseDivisor, float[] frequencies, GruLayer gru)
        {
            _projection = projection;
            _retainedChannels = retainedChannels;
            _phaseDivisor = phaseDivisor;
            _frequencies = frequencies;
            _gru = gru;
        }

        public static PositionalGru Prepare(PreparedTree tree, int index, bool compact = false)
        {
            var node = tree.RawNodes[index];
            if (!node.TypeId.SequenceEqual(PositionalGruTypeId) || node.Children.Length != 3)
                throw new VoiceException("Vocoder positional GRU requires 3-child PositionalGru node.");
            if (node.Payload.Length != 12
                || (!compact && (BinaryPrimitives.ReadUInt32LittleEndian(node.Payload.Slice(4, 4)) != 0
                                 || BinaryPrimitives.ReadUInt32LittleEndian(node.Payload.Slice(8, 4)) != InputChannels)))
                throw new VoiceException("Unsupported vocoder positional condition configuration.");

            int declaredChannels = BinaryPrimitives.ReadUInt16LittleEndian(node.Payload[..2]);
            ushort packedWidth = BinaryPrimitives.ReadUInt16LittleEndian(node.Payload.Slice(2, 2));
            uint phaseDiv = compact
                ? BinaryPrimitives.ReadUInt32LittleEndian(node.Payload.Slice(4, 4))
                : packedWidth;
            if (declaredChannels == 0 || phaseDiv == 0)
                throw new VoiceException("Vocoder positional dimensions and phase divisor must be positive.");

            if (tree.Modules[node.Children[0]] is not TensorModule { Tensor: TensorStorage.FloatVector freqVec } || freqVec.Values.Length == 0)
                throw new VoiceException("Vocoder positional frequencies must be a non-empty FloatVector.");

            int retained = compact
                ? declaredChannels - freqVec.Values.Length * 2
                : declaredChannels;
            if (retained <= 0)
                throw new VoiceException("Invalid compact vocoder feature dimensions.");

            var projNode = tree.RawNodes[node.Children[1]];
            if (!projNode.TypeId.SequenceEqual(ProjectionTypeId) || projNode.Children.Length != 2 || projNode.Payload.Length != 0)
                throw new VoiceException("Vocoder spectral projection requires 2-matrix module.");
            if (tree.Modules[projNode.Children[0]] is not TensorModule tm0)
                throw new VoiceException("Vocoder spectral projection matrix 0 missing.");
            var mat = DenseMatrix.FromTensor(tm0.Tensor);
            if (mat.Columns != SpectralChannels || mat.Rows < retained)
                throw new VoiceException("Vocoder spectral projection matrix dimensions invalid.");
            var projection = new AffineLayer(mat, null);

            if (tree.Modules[node.Children[2]] is not GruModule gruMod)
                throw new VoiceException("Vocoder positional child 2 must be a GruModule.");
            int expectedFeatures = retained + freqVec.Values.Length * 2;
            if (gruMod.Layer.InputChannels != expectedFeatures
                || (compact && (gruMod.Layer.HiddenChannels != packedWidth
                                || freqVec.Values.Length != BinaryPrimitives.ReadUInt32LittleEndian(node.Payload.Slice(8, 4)))))
                throw new VoiceException($"Vocoder positional GRU expects {gruMod.Layer.InputChannels} features (got {expectedFeatures}).");

            return new PositionalGru(projection, retained, phaseDiv, freqVec.Values, gruMod.Layer);
        }

        public Sequence Execute(Sequence condNorm)
        {
            if (condNorm.Channels != InputChannels)
                throw new VoiceException("Vocoder positional input requires 72 channels.");
            int outCh = _gru.HiddenChannels;
            var outSeq = Sequence.Zeros(condNorm.Frames, outCh);
            var state = _gru.CreateState();
            var projected = new float[_projection.OutputChannels];
            var features = new float[_gru.InputChannels];

            for (int f = 0; f < condNorm.Frames; f++)
            {
                ReadOnlySpan<float> frame = condNorm.FrameReadOnly(f);
                _projection.Execute(frame.Slice(SpectralStart, SpectralChannels), projected);
                projected.AsSpan(0, _retainedChannels).CopyTo(features);

                double phase = (f * Math.Tau) / _phaseDivisor;
                for (int i = 0; i < _frequencies.Length; i++)
                {
                    double angle = phase * _frequencies[i];
                    features[_retainedChannels + i] = (float)Math.Sin(angle);
                    features[_retainedChannels + _frequencies.Length + i] = (float)Math.Cos(angle);
                }

                state.Step(features, outSeq.Frame(f));
            }
            return outSeq;
        }
    }
}


/// <summary>
/// Exact port of vocoder/excitation_spectrum.rs (LF glottal pulse complex frequency response).
/// </summary>
public static class LfExcitationSpectrum
{
    private const float Period = 0.005f;

    public static void Compute(
        float shape,
        float referenceHz,
        ReadOnlySpan<float> frequencies,
        Span<float> amplitudes,
        Span<float> phases)
    {
        var pulse = new Pulse(shape, referenceHz);
        float refMag = pulse.At(200.0f).Magnitude();
        for (int i = 0; i < frequencies.Length; i++)
        {
            var v = pulse.At(frequencies[i]);
            amplitudes[i] = v.Magnitude() / refMag;
            phases[i] = MathF.Atan2(v.Im, v.Re);
        }
    }

    private readonly struct Pulse
    {
        private readonly float _te, _ta, _alpha, _epsilon, _frequencyScale;
        private readonly float _wp, _sinTeWp, _wpCosTeWp, _e0, _taEpsilon, _returnCoeff;

        public Pulse(float shape, float referenceHz)
        {
            var c = Interpolate(shape);
            _te = c[0] * Period;
            float tp = c[1] * Period;
            _ta = c[2] * Period;
            _epsilon = MathF.Exp(c[3]);
            _alpha = MathF.Exp(c[4]);
            _wp = MathF.PI / tp;
            _sinTeWp = MathF.Sin(_te * _wp);
            _taEpsilon = _ta * _epsilon;
            _frequencyScale = referenceHz * Period;
            _wpCosTeWp = MathF.Cos(_te * _wp) * _wp;
            _e0 = -1.0f / (MathF.Exp(_te * _alpha) * _sinTeWp);
            _returnCoeff = (float)((1.0 - _taEpsilon) * _epsilon);
        }

        public C32 At(float frequency)
        {
            float omega = (MathF.Max(frequency, 0.1f) * MathF.Tau) / _frequencyScale;
            var z = new C32(_alpha, -omega);
            var sq = z.Mul(z);
            var openScale = new C32(_e0, 0.0f).Div(new C32(sq.Re - _wp * _wp, sq.Im));
            var openShape = new C32(z.Re * _sinTeWp - _wpCosTeWp, z.Im * _sinTeWp);
            var openExp = C32.Polar(MathF.Exp(_te * _alpha), _te * -omega);
            var openProd = openExp.Mul(openShape);
            var open = openScale.Mul(new C32(_wp + openProd.Re, openProd.Im));

            var retExp = C32.Polar(1.0f, _te * -omega);
            var retDen = new C32(0.0f, _taEpsilon * omega).Mul(new C32(_epsilon, omega));
            var retScale = retExp.Div(retDen);
            C32 retShape;
            if (_returnCoeff < 1.0f)
            {
                retShape = new C32(0.0f, omega * (-_epsilon * _ta));
            }
            else
            {
                float ang = -omega * (Period - _te);
                (float s, float c) = MathF.SinCos(ang);
                retShape = new C32(
                    _returnCoeff - c * _returnCoeff,
                    s * -_returnCoeff - _taEpsilon * omega);
            }
            var returning = retScale.Mul(retShape);
            return new C32(open.Re + returning.Re, open.Im + returning.Im);
        }

        private static float[] Interpolate(float shape)
        {
            var table = ExcitationSpectrumData.ShapeTable;
            int upper = 0;
            while (upper < table.Length && table[upper][0] <= shape) upper++;
            int idx = Math.Max(0, upper - 1);
            var lower = table[idx];
            if (upper == 0 || upper == table.Length)
                return [lower[1], lower[2], lower[3], lower[4], lower[5]];
            var next = table[upper];
            float w = (shape - lower[0]) / (next[0] - lower[0]);
            return
            [
                w * (next[1] - lower[1]) + lower[1],
                w * (next[2] - lower[2]) + lower[2],
                w * (next[3] - lower[3]) + lower[3],
                w * (next[4] - lower[4]) + lower[4],
                w * (next[5] - lower[5]) + lower[5]
            ];
        }
    }

    private readonly struct C32(float re, float im)
    {
        public readonly float Re = re;
        public readonly float Im = im;

        public static C32 Polar(float mag, float phase)
        {
            (float s, float c) = MathF.SinCos(phase);
            return new C32(mag * c, mag * s);
        }

        public C32 Mul(C32 o) => new(Re * o.Re - Im * o.Im, Im * o.Re + Re * o.Im);

        public C32 Div(C32 o)
        {
            float maxAbs = MathF.Max(MathF.Abs(o.Re), MathF.Abs(o.Im));
            int exp = BinaryExponent(maxAbs);
            double scale = Math.Pow(2.0, -exp);
            float r = (float)(o.Re * scale);
            float i = (float)(o.Im * scale);
            float norm = r * r + i * i;
            return new C32(
                (float)(((Re * r + Im * i) / norm) * scale),
                (float)(((Im * r - Re * i) / norm) * scale));
        }

        public float Magnitude() => MathF.Sqrt(Re * Re + Im * Im);

        private static int BinaryExponent(float value)
        {
            uint bits = BitConverter.SingleToUInt32Bits(value) & 0x7fff_ffffu;
            int exp = (int)(bits >> 23);
            if (exp == 0)
                return bits == 0 ? 0 : 31 - BitOperations.LeadingZeroCount(bits) - 149;
            if (exp == 255) return 0;
            return exp - 127;
        }
    }
}

/// <summary>
/// Exact port of vocoder/excitation_fourier.rs: Bluestein Chirp-Z synthesizer.
/// Computes sum(x[n] * exp(-i * angle * n * k)).
/// </summary>
public sealed class ChirpSynthesizer
{
    private readonly int _sampleCount;
    private readonly int _fftCount;
    private readonly Complex[] _chirp;
    private readonly Complex[] _input;
    private readonly Complex[] _kernel;

    public ChirpSynthesizer(int sampleCount)
    {
        _sampleCount = sampleCount;
        int pow2 = 1;
        while (pow2 < sampleCount) pow2 <<= 1;
        _fftCount = pow2 * 2;
        _chirp = new Complex[sampleCount];
        _input = new Complex[_fftCount];
        _kernel = new Complex[_fftCount];
    }

    public void Synthesize(float angle, ReadOnlySpan<float> real, ReadOnlySpan<float> imag, Span<float> output)
    {
        Array.Clear(_input);
        Array.Clear(_kernel);

        for (int n = 0; n < _sampleCount; n++)
        {
            float phase = (float)(n * (double)n * (angle * -0.5));
            double s = Math.Sin(phase);
            double c = Math.Cos(phase);
            var ch = new Complex((float)c, -(float)s);
            _chirp[n] = ch;
            var conjCh = Complex.Conjugate(ch);
            _input[n] = new Complex(real[n], imag[n]) * conjCh;
            _kernel[n] = ch;
            if (n != 0)
                _kernel[_fftCount - n] = ch;
        }

        Sv1VocoderStage.Radix2Fft(_input, inverse: false);
        Sv1VocoderStage.Radix2Fft(_kernel, inverse: false);
        for (int i = 0; i < _fftCount; i++)
            _input[i] *= _kernel[i];
        Sv1VocoderStage.Radix2Fft(_input, inverse: true);

        float scale = 1.0f / _fftCount;
        for (int n = 0; n < _sampleCount; n++)
        {
            output[n] = (float)(_input[n].Real * _chirp[n].Real + _input[n].Imaginary * _chirp[n].Imaginary) * scale;
        }
    }
}

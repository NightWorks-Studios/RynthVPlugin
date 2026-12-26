using System.Buffers.Binary;
using RynthVPlugin.Core.Voice;

namespace RynthVPlugin.Core.Inference;

public readonly record struct ConvolutionConfig(int Kernel, int Stride, int Padding, int Dilation)
{
    public int ReceptiveFrames => (Kernel - 1) * Dilation + 1;

    public int AvailableOutputs(int frames)
        => frames < ReceptiveFrames ? 0 : (frames - ReceptiveFrames) / Stride + 1;

    public int OutputFrames(int inputFrames)
        => AvailableOutputs(inputFrames + 2 * Padding);

    public int TransposedUncroppedFrames(int inputFrames)
        => inputFrames == 0 ? 0 : (inputFrames - 1) * Stride + ReceptiveFrames;

    public int TransposedOutputFrames(int inputFrames)
        => Math.Max(0, TransposedUncroppedFrames(inputFrames) - 2 * Padding);

    public static ConvolutionConfig Parse(ReadOnlySpan<byte> payload)
    {
        if (payload.Length != 20)
            throw new VoiceException($"ConvolutionConfig payload must be 20 bytes, got {payload.Length}.");
        int kernel = (int)BinaryPrimitives.ReadUInt32LittleEndian(payload[..4]);
        int stride = (int)BinaryPrimitives.ReadUInt32LittleEndian(payload.Slice(4, 4));
        int padding = (int)BinaryPrimitives.ReadUInt32LittleEndian(payload.Slice(8, 4));
        int dilation = (int)BinaryPrimitives.ReadUInt32LittleEndian(payload.Slice(12, 4));
        uint groups = BinaryPrimitives.ReadUInt32LittleEndian(payload.Slice(16, 4));
        if (groups != 1 || kernel <= 0 || stride <= 0 || dilation <= 0)
            throw new VoiceException($"Invalid ConvolutionConfig K={kernel} S={stride} P={padding} D={dilation} G={groups}.");
        var cfg = new ConvolutionConfig(kernel, stride, padding, dilation);
        if (stride > cfg.ReceptiveFrames)
            throw new VoiceException($"Convolution stride {stride} > receptive {cfg.ReceptiveFrames}.");
        return cfg;
    }
}

public sealed class ConvolutionLayer
{
    public ConvolutionConfig Config { get; }
    public DenseMatrix[] Taps { get; }
    public float[]? Bias { get; }
    public int InputChannels { get; }
    public int OutputChannels { get; }

    public ConvolutionLayer(ConvolutionConfig config, DenseMatrix[] taps, float[]? bias)
    {
        if (taps.Length != config.Kernel)
            throw new VoiceException($"Convolution tap count {taps.Length} != kernel {config.Kernel}.");
        InputChannels = taps[0].Columns;
        OutputChannels = taps[0].Rows;
        for (int i = 1; i < taps.Length; i++)
        {
            if (taps[i].Rows != OutputChannels || taps[i].Columns != InputChannels)
                throw new VoiceException("Convolution taps have mismatched shapes.");
        }
        if (bias is not null && bias.Length != OutputChannels)
            throw new VoiceException("Convolution bias length mismatch.");
        Config = config;
        Taps = taps;
        Bias = bias;
    }

    public ConvolutionStream CreateStream() => new(this);

    public void ExecutePending(ReadOnlySpan<float> pending, int pendingFrames, Span<float> output, int outputFrames)
    {
        int inCh = InputChannels;
        int outCh = OutputChannels;
        int kernel = Config.Kernel;
        int stride = Config.Stride;
        int dilation = Config.Dilation;
        float[]? bias = Bias;

        for (int f = 0; f < outputFrames; f++)
        {
            Span<float> dst = output.Slice(f * outCh, outCh);
            dst.Clear();
            int baseIn = f * stride;
            for (int tap = 0; tap < kernel; tap++)
            {
                int srcFrame = baseIn + tap * dilation;
                if (srcFrame >= pendingFrames) continue; // right padding omitted
                ReadOnlySpan<float> x = pending.Slice(srcFrame * inCh, inCh);
                float[] w = Taps[tap].Values;
                for (int oc = 0; oc < outCh; oc++)
                {
                    float acc = dst[oc];
                    int rowOff = oc * inCh;
                    for (int ic = 0; ic < inCh; ic++)
                    {
                        acc += w[rowOff + ic] * x[ic];
                    }
                    dst[oc] = acc;
                }
            }
            if (bias is not null)
            {
                for (int oc = 0; oc < outCh; oc++) dst[oc] += bias[oc];
            }
        }
    }
}

public sealed class ConvolutionStream
{
    private readonly ConvolutionLayer _layer;
    private readonly List<float> _pending;
    private bool _finished;

    public ConvolutionStream(ConvolutionLayer layer)
    {
        _layer = layer;
        _pending = new List<float>(layer.Config.Padding * layer.InputChannels);
        int initZeros = layer.Config.Padding * layer.InputChannels;
        for (int i = 0; i < initZeros; i++) _pending.Add(0.0f);
    }

    public Sequence Process(Sequence input, bool finalChunk)
    {
        if (_finished)
            throw new VoiceException("ConvolutionStream already finished.");
        if (input.Channels != _layer.InputChannels)
            throw new VoiceException("ConvolutionStream input channels mismatch.");

        int inCh = _layer.InputChannels;
        int outCh = _layer.OutputChannels;
        int pendingFrames = _pending.Count / inCh;
        int available = pendingFrames + input.Frames + (finalChunk ? _layer.Config.Padding : 0);
        int outFrames = _layer.Config.AvailableOutputs(available);

        _pending.AddRange(input.Values);
        if (outFrames == 0)
            return Sequence.Empty(outCh);

        var outVals = new float[checked(outFrames * outCh)];
        var pendingArr = _pending.ToArray();
        _layer.ExecutePending(pendingArr, pendingArr.Length / inCh, outVals, outFrames);

        if (finalChunk)
        {
            _pending.Clear();
            _finished = true;
        }
        else
        {
            int drain = outFrames * _layer.Config.Stride * inCh;
            if (drain > 0) _pending.RemoveRange(0, Math.Min(drain, _pending.Count));
        }
        return new Sequence(outFrames, outCh, outVals);
    }
}

public sealed class TransposedConvolutionLayer
{
    public ConvolutionLayer Inner { get; }
    public ConvolutionConfig Config => Inner.Config;
    public int InputChannels => Inner.InputChannels;
    public int OutputChannels => Inner.OutputChannels;

    public TransposedConvolutionLayer(ConvolutionLayer inner) => Inner = inner;

    public TransposedConvolutionStream CreateStream() => new(this);
}

public sealed class TransposedConvolutionStream
{
    private readonly TransposedConvolutionLayer _layer;
    private readonly List<float> _pending = [];
    private int _origin;
    private int _inputFrames;
    private bool _finished;

    public TransposedConvolutionStream(TransposedConvolutionLayer layer) => _layer = layer;

    public Sequence Process(Sequence input, bool finalChunk)
    {
        if (_finished)
            throw new VoiceException("TransposedConvolutionStream already finished.");
        if (input.Channels != _layer.InputChannels)
            throw new VoiceException("TransposedConvolutionStream input channels mismatch.");

        int inCh = _layer.InputChannels;
        int outCh = _layer.OutputChannels;
        var cfg = _layer.Config;
        int count = _inputFrames + input.Frames;
        int extent = cfg.TransposedUncroppedFrames(count);
        int stable = finalChunk ? extent : count * cfg.Stride;

        int neededFrames = Math.Max(0, extent - _origin);
        int currentFrames = _pending.Count / outCh;
        if (neededFrames > currentFrames)
        {
            float[]? bias = _layer.Inner.Bias;
            for (int f = currentFrames; f < neededFrames; f++)
            {
                if (bias is not null)
                {
                    for (int oc = 0; oc < outCh; oc++) _pending.Add(bias[oc]);
                }
                else
                {
                    for (int oc = 0; oc < outCh; oc++) _pending.Add(0.0f);
                }
            }
        }

        for (int f = 0; f < input.Frames; f++)
        {
            ReadOnlySpan<float> x = input.FrameReadOnly(f);
            for (int tap = 0; tap < cfg.Kernel; tap++)
            {
                int targetFrame = (_inputFrames + f) * cfg.Stride + tap * cfg.Dilation;
                int localFrame = targetFrame - _origin;
                int dstBase = localFrame * outCh;
                float[] w = _layer.Inner.Taps[tap].Values;
                for (int oc = 0; oc < outCh; oc++)
                {
                    float acc = _pending[dstBase + oc];
                    int rowOff = oc * inCh;
                    for (int ic = 0; ic < inCh; ic++)
                    {
                        acc += w[rowOff + ic] * x[ic];
                    }
                    _pending[dstBase + oc] = acc;
                }
            }
        }

        _inputFrames = count;
        int start = Math.Max(_origin, cfg.Padding);
        int end = Math.Max(0, stable - cfg.Padding);
        int publishFrames = Math.Max(0, end - start);

        float[] outVals = publishFrames == 0 ? [] : new float[checked(publishFrames * outCh)];
        if (publishFrames > 0)
        {
            int srcOffset = (start - _origin) * outCh;
            _pending.CopyTo(srcOffset, outVals, 0, publishFrames * outCh);
        }

        if (finalChunk)
        {
            _pending.Clear();
            _finished = true;
        }
        else
        {
            int consumed = Math.Max(Math.Max(end, Math.Min(cfg.Padding, stable)), _origin);
            int drain = (consumed - _origin) * outCh;
            if (drain > 0) _pending.RemoveRange(0, Math.Min(drain, _pending.Count));
            _origin = consumed;
        }

        return new Sequence(publishFrames, outCh, outVals);
    }
}

public readonly record struct PoolConfig(int Kernel, int Stride, int Dilation, int LeftPadding, int RightPadding)
{
    public int ReceptiveFrames => (Kernel - 1) * Dilation + 1;

    public int AvailableOutputs(int frames)
        => frames < ReceptiveFrames ? 0 : (frames - ReceptiveFrames) / Stride + 1;

    public static PoolConfig Parse(ReadOnlySpan<byte> payload)
    {
        if (payload.Length != 22 || payload[20] != 0 || payload[21] == 0)
            throw new VoiceException("Invalid PoolConfig payload.");
        int k = (int)BinaryPrimitives.ReadUInt32LittleEndian(payload[..4]);
        int s = (int)BinaryPrimitives.ReadUInt32LittleEndian(payload.Slice(4, 4));
        int d = (int)BinaryPrimitives.ReadUInt32LittleEndian(payload.Slice(8, 4));
        int lp = (int)BinaryPrimitives.ReadUInt32LittleEndian(payload.Slice(12, 4));
        int rp = (int)BinaryPrimitives.ReadUInt32LittleEndian(payload.Slice(16, 4));
        if (k <= 0 || s <= 0 || d <= 0 || s > k)
            throw new VoiceException("Invalid PoolConfig parameters.");
        return new PoolConfig(k, s, d, lp, rp);
    }
}

public sealed class PoolStream
{
    private readonly PoolConfig _cfg;
    private readonly List<float> _pending = [];
    private int _channels;
    private bool _initialized;
    private bool _finished;

    public PoolStream(PoolConfig cfg) => _cfg = cfg;

    public Sequence Process(Sequence input, bool finalChunk)
    {
        if (_finished)
            throw new VoiceException("PoolStream already finished.");
        if (!_initialized)
        {
            _channels = input.Channels;
            int initZeros = _cfg.LeftPadding * _channels;
            for (int i = 0; i < initZeros; i++) _pending.Add(0.0f);
            _initialized = true;
        }
        else if (input.Channels != _channels)
        {
            throw new VoiceException("PoolStream channel mismatch.");
        }

        _pending.AddRange(input.Values);
        if (finalChunk)
        {
            int rightZeros = _cfg.RightPadding * _channels;
            for (int i = 0; i < rightZeros; i++) _pending.Add(0.0f);
        }

        int totalFrames = _pending.Count / _channels;
        int outFrames = _cfg.AvailableOutputs(totalFrames);
        float invK = 1.0f / _cfg.Kernel;
        var outVals = new float[checked(outFrames * _channels)];

        for (int f = 0; f < outFrames; f++)
        {
            for (int c = 0; c < _channels; c++)
            {
                float sum = 0.0f;
                for (int tap = 0; tap < _cfg.Kernel; tap++)
                {
                    sum += _pending[(f * _cfg.Stride + tap * _cfg.Dilation) * _channels + c];
                }
                outVals[f * _channels + c] = sum * invK;
            }
        }

        int drain = outFrames * _cfg.Stride * _channels;
        if (drain > 0) _pending.RemoveRange(0, Math.Min(drain, _pending.Count));
        if (finalChunk) _finished = true;

        return new Sequence(outFrames, _channels, outVals);
    }
}

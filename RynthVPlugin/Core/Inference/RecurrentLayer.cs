using RynthVPlugin.Core.Voice;

namespace RynthVPlugin.Core.Inference;

/// <summary>
/// Reset-after GRU cell matching rynthv/src/synthesis/inference/recurrent.rs.
/// </summary>
public sealed class GruLayer
{
    public AffineLayer InputReset { get; }
    public AffineLayer InputUpdate { get; }
    public AffineLayer InputCandidate { get; }
    public AffineLayer HiddenReset { get; }
    public AffineLayer HiddenUpdate { get; }
    public AffineLayer HiddenCandidate { get; }

    public int InputChannels => InputReset.InputChannels;
    public int HiddenChannels => InputReset.OutputChannels;

    public GruLayer(AffineLayer[] layers)
    {
        if (layers.Length != 6)
            throw new VoiceException($"GRU requires 6 affine layers, got {layers.Length}.");
        int h = layers[0].OutputChannels;
        int inp = layers[0].InputChannels;
        for (int i = 0; i < 6; i++)
        {
            if (layers[i].Bias is null)
                throw new VoiceException($"GRU affine layer {i} is missing bias.");
            if (layers[i].OutputChannels != h)
                throw new VoiceException($"GRU affine layer {i} output channel mismatch.");
            int expectedIn = i < 3 ? inp : h;
            if (layers[i].InputChannels != expectedIn)
                throw new VoiceException($"GRU affine layer {i} input channel mismatch.");
        }

        // Merge gate biases once at load time: layers[0].bias += layers[3].bias, layers[1].bias += layers[4].bias
        float[] mergedResetBias = new float[h];
        float[] mergedUpdateBias = new float[h];
        for (int i = 0; i < h; i++)
        {
            mergedResetBias[i] = layers[0].Bias![i] + layers[3].Bias![i];
            mergedUpdateBias[i] = layers[1].Bias![i] + layers[4].Bias![i];
        }

        InputReset = new AffineLayer(layers[0].Matrix, mergedResetBias);
        InputUpdate = new AffineLayer(layers[1].Matrix, mergedUpdateBias);
        InputCandidate = layers[2];
        HiddenReset = new AffineLayer(layers[3].Matrix, null);
        HiddenUpdate = new AffineLayer(layers[4].Matrix, null);
        HiddenCandidate = layers[5];
    }

    public GruState CreateState() => new(this);
}

public sealed class GruState
{
    private readonly GruLayer _layer;
    private readonly float[] _hidden;
    private readonly float[] _reset;
    private readonly float[] _update;
    private readonly float[] _candidate;

    public GruState(GruLayer layer)
    {
        _layer = layer;
        int h = layer.HiddenChannels;
        _hidden = new float[h];
        _reset = new float[h];
        _update = new float[h];
        _candidate = new float[h];
    }

    public void Step(ReadOnlySpan<float> input, Span<float> output)
    {
        int h = _layer.HiddenChannels;

        // 1. r = sigmoid(W_ir * x + (b_ir + b_hr) + W_hr * h)
        _layer.InputReset.Execute(input, _reset);
        _layer.HiddenReset.ExecuteAccumulate(_hidden, _reset);
        for (int i = 0; i < h; i++) _reset[i] = Activations.RationalSigmoid(_reset[i]);

        // 2. z = sigmoid(W_iz * x + (b_iz + b_hz) + W_hz * h)
        _layer.InputUpdate.Execute(input, _update);
        _layer.HiddenUpdate.ExecuteAccumulate(_hidden, _update);
        for (int i = 0; i < h; i++) _update[i] = Activations.RationalSigmoid(_update[i]);

        // 3. cand = (W_hn * h + b_hn) * r + (W_in * x + b_in)
        _layer.HiddenCandidate.Execute(_hidden, _candidate);
        for (int i = 0; i < h; i++) _candidate[i] *= _reset[i];
        _layer.InputCandidate.ExecuteAccumulate(input, _candidate);

        // 4. n = tanh(cand); h = h * z + n * (1 - z)
        for (int i = 0; i < h; i++)
        {
            float n = MathF.Tanh(_candidate[i]);
            float z = _update[i];
            float hv = _hidden[i] * z;
            float remaining = 1.0f - z;
            float contrib = n * remaining;
            hv += contrib;
            _hidden[i] = hv;
            output[i] = hv;
        }
    }

    public Sequence Process(Sequence input)
    {
        if (input.Channels != _layer.InputChannels)
            throw new VoiceException("GRU input channel mismatch.");
        int h = _layer.HiddenChannels;
        var outVals = new float[checked(input.Frames * h)];
        for (int f = 0; f < input.Frames; f++)
        {
            Step(input.FrameReadOnly(f), outVals.AsSpan(f * h, h));
        }
        return new Sequence(input.Frames, h, outVals);
    }
}

public sealed class BidirectionalGruLayer
{
    public GruLayer Forward { get; }
    public GruLayer Backward { get; }
    public int InputChannels => Forward.InputChannels;
    public int OutputChannels => Forward.HiddenChannels + Backward.HiddenChannels;

    public BidirectionalGruLayer(GruLayer forward, GruLayer backward)
    {
        if (forward.InputChannels != backward.InputChannels)
            throw new VoiceException("BidirectionalGru input channels mismatch.");
        Forward = forward;
        Backward = backward;
    }

    public BidirectionalGruStream CreateStream() => new(this);
}

public sealed class BidirectionalGruStream
{
    private readonly BidirectionalGruLayer _layer;
    private readonly List<float> _buffered = [];
    private bool _finished;

    public BidirectionalGruStream(BidirectionalGruLayer layer) => _layer = layer;

    public Sequence Process(Sequence input, bool flush)
    {
        if (_finished)
            throw new VoiceException("BidirectionalGruStream already finished.");
        if (input.Channels != _layer.InputChannels)
            throw new VoiceException("BidirectionalGruStream input channels mismatch.");

        _buffered.AddRange(input.Values);
        if (!flush)
            return Sequence.Empty(_layer.OutputChannels);

        _finished = true;
        int inCh = _layer.InputChannels;
        int frames = _buffered.Count / inCh;
        int fwdOut = _layer.Forward.HiddenChannels;
        int bwdOut = _layer.Backward.HiddenChannels;
        int totalOut = fwdOut + bwdOut;
        var bufArr = _buffered.ToArray();
        _buffered.Clear();

        var outVals = new float[checked(frames * totalOut)];
        var fwdState = _layer.Forward.CreateState();
        var bwdState = _layer.Backward.CreateState();

        for (int f = 0; f < frames; f++)
        {
            fwdState.Step(bufArr.AsSpan(f * inCh, inCh), outVals.AsSpan(f * totalOut, fwdOut));
            int rev = frames - f - 1;
            bwdState.Step(bufArr.AsSpan(rev * inCh, inCh), outVals.AsSpan(rev * totalOut + fwdOut, bwdOut));
        }
        return new Sequence(frames, totalOut, outVals);
    }
}

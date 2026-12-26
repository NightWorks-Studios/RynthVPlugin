using System.Buffers.Binary;
using RynthVPlugin.Core.Voice;

namespace RynthVPlugin.Core.Inference;

public abstract record PreparedModule;
public sealed record TensorModule(TensorStorage Tensor) : PreparedModule;
public sealed record PhoneSetModule(PhoneSet PhoneSet) : PreparedModule;
public sealed record UnaryModule(UnaryOpKind Kind) : PreparedModule;
public sealed record LeakyReluModule(float NegativeSlope) : PreparedModule;
public sealed record AffineModule(AffineLayer Layer) : PreparedModule;
public sealed record ConvolutionModule(ConvolutionLayer Layer) : PreparedModule;
public sealed record TransposedConvolutionModule(TransposedConvolutionLayer Layer) : PreparedModule;
public sealed record PoolModule(PoolConfig Config) : PreparedModule;
public sealed record GruModule(GruLayer Layer) : PreparedModule;
public sealed record BidirectionalGruModule(BidirectionalGruLayer Layer) : PreparedModule;
public sealed record EmbeddingModule(EmbeddingLayer Layer) : PreparedModule;
public sealed record LayerNormModule(LayerNormLayer Layer) : PreparedModule;
public sealed record ChannelAffineModule(ChannelAffineLayer Layer) : PreparedModule;
public sealed record StandardNormalizerModule(StandardNormalizerLayer Layer) : PreparedModule;
public sealed record RangeNormalizerModule(RangeNormalizerLayer Layer) : PreparedModule;
public sealed record RelativeAttentionModule(RelativeAttentionLayer Layer) : PreparedModule;
public sealed record MultiHeadAttentionModule(MultiHeadAttentionLayer Layer) : PreparedModule;
public sealed record SequentialModule(int[] Children) : PreparedModule;
public sealed record ModuleListModule(int[] Children) : PreparedModule;
public sealed record GatedModule(GatedConfig Config, int MainChild, int? ConditionChild) : PreparedModule;
public sealed record ConditionalModule(ConditionalConfig Config, int[] Gates, int[] Skips, int[] Residuals, int? ConditionProj) : PreparedModule;
public sealed record SamplerNetworkModule(int MainDown, int CondDown, int Up, int LowCond, int HighCond) : PreparedModule;
public sealed record UnsupportedModule(byte[] TypeId, byte[] Payload, int[] Children) : PreparedModule;

/// <summary>
/// Postorder prepared neural module tree (audited exact port of voice/prepared.rs &amp; prepared/factory.rs).
/// </summary>
public sealed class PreparedTree
{
    private static readonly byte[] SamplerNetworkExpectedPayload = [4, 0, 0, 1, 0, 1, 0, 1, 0, 1];

    public EmbeddedNode[] RawNodes { get; }
    public PreparedModule[] Modules { get; }
    public int Root => Modules.Length - 1;
    public PhoneSet? UnifiedPhoneSet { get; }
    public IReadOnlyList<PhoneSet> LanguagePhoneSets { get; }

    private PreparedTree(EmbeddedNode[] rawNodes, PreparedModule[] modules, PhoneSet? unified, List<PhoneSet> languages)
    {
        RawNodes = rawNodes;
        Modules = modules;
        UnifiedPhoneSet = unified;
        LanguagePhoneSets = languages;
    }

    public static PreparedTree Prepare(EmbeddedModel model)
    {
        int n = model.Nodes.Length;
        var modules = new PreparedModule[n];
        PhoneSet? unified = null;
        var languages = new List<PhoneSet>();

        for (int i = 0; i < n; i++)
        {
            var node = model.Nodes[i];
            modules[i] = PrepareNode(node, modules);
            if (modules[i] is PhoneSetModule pm)
            {
                if (pm.PhoneSet.Name == "multiphone")
                    unified = pm.PhoneSet;
                else
                    languages.Add(pm.PhoneSet);
            }
        }
        return new PreparedTree(model.Nodes, modules, unified, languages);
    }

    public static PreparedTree PrepareIndexed(DnniArchive archive, ModuleTree tree)
    {
        int n = tree.Nodes.Count;
        var rawNodes = new EmbeddedNode[n];
        var modules = new PreparedModule[n];
        PhoneSet? unified = null;
        var languages = new List<PhoneSet>();

        for (int i = 0; i < n; i++)
        {
            var mn = tree.Nodes[i];
            int resIdx = archive.FindIndex(mn.Resource.Bytes)
                ?? throw new VoiceException($"Missing DNNI resource {mn.Resource.Hex} in module tree.");
            byte[] fullData = archive.Read(resIdx);
            if (fullData.Length < 16)
                throw new VoiceException("DNNI resource payload shorter than 16-byte type ID.");
            byte[] typeId = fullData[..16];
            var node = new EmbeddedNode(typeId, fullData, mn.Children.ToArray());
            rawNodes[i] = node;
            modules[i] = PrepareNode(node, modules);
            if (modules[i] is PhoneSetModule pm)
            {
                if (pm.PhoneSet.Name == "multiphone")
                    unified = pm.PhoneSet;
                else
                    languages.Add(pm.PhoneSet);
            }
        }
        return new PreparedTree(rawNodes, modules, unified, languages);
    }

    public ModelRuntime CreateRuntime() => new(this);

    private static PreparedModule PrepareNode(EmbeddedNode node, PreparedModule[] prepared)
    {
        ReadOnlySpan<byte> typeId = node.TypeId;
        ReadOnlySpan<byte> payload = node.Payload;
        int[] children = node.Children;

        if (TensorStorage.IsKnown(typeId))
            return new TensorModule(TensorStorage.Load(node.FullData));

        if (typeId.SequenceEqual(PhoneSet.TypeId))
            return new PhoneSetModule(PhoneSet.Parse(node.FullData));

        if (Activations.TryFromTypeId(typeId) is { } unary)
            return new UnaryModule(unary);

        if (typeId.SequenceEqual(OpTypeIds.LeakyRelu))
        {
            if (payload.Length != 4) throw new VoiceException("LeakyRelu payload != 4 bytes.");
            float slope = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(payload));
            return new LeakyReluModule(slope);
        }

        if (typeId.SequenceEqual(OpTypeIds.Affine))
        {
            var mat = RequireMatrix(prepared[children[0]]);
            float[]? bias = children.Length >= 2 ? RequireVector(prepared[children[1]]) : null;
            return new AffineModule(new AffineLayer(mat, bias));
        }

        if (typeId.SequenceEqual(OpTypeIds.Convolution) || typeId.SequenceEqual(OpTypeIds.TransposedConvolution))
        {
            var cfg = ConvolutionConfig.Parse(payload);
            if (children.Length != cfg.Kernel && children.Length != cfg.Kernel + 1)
                throw new VoiceException($"Convolution child count {children.Length} invalid for kernel {cfg.Kernel}.");
            var taps = new List<DenseMatrix>(cfg.Kernel);
            float[]? bias = null;
            foreach (int c in children)
            {
                if (prepared[c] is TensorModule tm)
                {
                    if (tm.Tensor is TensorStorage.FloatVector fv)
                    {
                        if (bias is not null) throw new VoiceException("Duplicate bias vector in Convolution.");
                        bias = fv.Values;
                    }
                    else
                    {
                        taps.Add(DenseMatrix.FromTensor(tm.Tensor));
                    }
                }
            }
            var conv = new ConvolutionLayer(cfg, taps.ToArray(), bias);
            return typeId.SequenceEqual(OpTypeIds.TransposedConvolution)
                ? new TransposedConvolutionModule(new TransposedConvolutionLayer(conv))
                : new ConvolutionModule(conv);
        }

        if (typeId.SequenceEqual(OpTypeIds.Pool))
            return new PoolModule(PoolConfig.Parse(payload));

        if (typeId.SequenceEqual(OpTypeIds.LayerNorm))
        {
            var (eps, affine, ch) = LayerNormLayer.ParseConfig(payload);
            float[]? gain = affine && children.Length >= 1 ? RequireVector(prepared[children[0]]) : null;
            float[]? bias = affine && children.Length >= 2 ? RequireVector(prepared[children[1]]) : null;
            return new LayerNormModule(new LayerNormLayer(eps, ch, affine, gain, bias));
        }

        if (typeId.SequenceEqual(OpTypeIds.ChannelAffine))
            return new ChannelAffineModule(new ChannelAffineLayer(RequireVector(prepared[children[0]]), RequireVector(prepared[children[1]])));

        if (typeId.SequenceEqual(OpTypeIds.StandardNormalizer))
            return new StandardNormalizerModule(new StandardNormalizerLayer(RequireVector(prepared[children[0]]), RequireVector(prepared[children[1]])));

        if (typeId.SequenceEqual(OpTypeIds.RangeNormalizer))
            return new RangeNormalizerModule(new RangeNormalizerLayer(
                RequireVector(prepared[children[0]]),
                RequireVector(prepared[children[1]]),
                RequireVector(prepared[children[2]])));

        if (typeId.SequenceEqual(OpTypeIds.Embedding))
            return new EmbeddingModule(new EmbeddingLayer(RequireMatrix(prepared[children[0]])));

        if (typeId.SequenceEqual(OpTypeIds.RelativeAttention))
        {
            if (payload.Length == 4 && payload[0] == 1 && children.Length == 2)
            {
                var rkMat = RequireMatrix(prepared[children[0]]);
                var rvMat = RequireMatrix(prepared[children[1]]);
                return new RelativeAttentionModule(new RelativeAttentionLayer(rkMat, rvMat));
            }
            return new RelativeAttentionModule(new RelativeAttentionLayer());
        }

        if (typeId.SequenceEqual(OpTypeIds.MultiHeadAttention))
        {
            var (heads, kh, vh) = MultiHeadAttentionLayer.ParseConfig(payload);
            return new MultiHeadAttentionModule(new MultiHeadAttentionLayer(
                heads, kh, vh,
                ((AffineModule)prepared[children[0]]).Layer,
                ((AffineModule)prepared[children[1]]).Layer,
                ((AffineModule)prepared[children[2]]).Layer,
                ((AffineModule)prepared[children[3]]).Layer,
                ((RelativeAttentionModule)prepared[children[4]]).Layer));
        }

        if (typeId.SequenceEqual(OpTypeIds.Gru))
        {
            var affines = new AffineLayer[6];
            for (int k = 0; k < 6; k++)
            {
                affines[k] = new AffineLayer(
                    RequireMatrix(prepared[children[k * 2]]),
                    RequireVector(prepared[children[k * 2 + 1]]));
            }
            return new GruModule(new GruLayer(affines));
        }

        if (typeId.SequenceEqual(OpTypeIds.BidirectionalGru))
            return new BidirectionalGruModule(new BidirectionalGruLayer(
                ((GruModule)prepared[children[0]]).Layer,
                ((GruModule)prepared[children[1]]).Layer));

        if (typeId.SequenceEqual(OpTypeIds.Sequential))
            return new SequentialModule(children);
        if (typeId.SequenceEqual(OpTypeIds.ModuleList))
            return new ModuleListModule(children);

        if (typeId.SequenceEqual(OpTypeIds.Gated))
        {
            var cfg = GatedConfig.Parse(payload);
            return new GatedModule(cfg, children[0], children.Length >= 2 ? children[1] : null);
        }

        if (typeId.SequenceEqual(OpTypeIds.Conditional))
        {
            var cfg = ConditionalConfig.Parse(payload);
            var gates = ((ModuleListModule)prepared[children[0]]).Children;
            var skips = ((ModuleListModule)prepared[children[1]]).Children;
            var residuals = ((ModuleListModule)prepared[children[2]]).Children;
            int? condProj = children.Length >= 4 ? children[3] : null;
            return new ConditionalModule(cfg, gates, skips, residuals, condProj);
        }

        if (typeId.SequenceEqual(OpTypeIds.SamplerNetwork))
        {
            if (children.Length != 5 || !payload.SequenceEqual(SamplerNetworkExpectedPayload))
                throw new VoiceException("Invalid SamplerNetwork payload or child count.");
            return new SamplerNetworkModule(children[0], children[1], children[2], children[3], children[4]);
        }

        return new UnsupportedModule(node.TypeId, payload.ToArray(), children);
    }

    private static DenseMatrix RequireMatrix(PreparedModule m) => m switch
    {
        TensorModule tm => DenseMatrix.FromTensor(tm.Tensor),
        EmbeddingModule em => new DenseMatrix(em.Layer.Features, em.Layer.Entries, TransposeBack(em.Layer)),
        _ => throw new VoiceException($"Expected matrix tensor module, got {m.GetType().Name}.")
    };

    private static float[] TransposeBack(EmbeddingLayer em)
    {
        var arr = new float[em.Features * em.Entries];
        for (int e = 0; e < em.Entries; e++)
            for (int f = 0; f < em.Features; f++)
                arr[f * em.Entries + e] = em.TransposedValues[e * em.Features + f];
        return arr;
    }

    private static float[] RequireVector(PreparedModule m) => m switch
    {
        TensorModule { Tensor: TensorStorage.FloatVector fv } => fv.Values,
        _ => throw new VoiceException($"Expected FloatVector tensor module, got {m.GetType().Name}.")
    };
}

/// <summary>
/// Stateful streaming &amp; one-shot neural module executor (audited exact port of inference/runtime.rs &amp; composites).
/// </summary>
public sealed class ModelRuntime
{
    private const int SamplerRate = 4;

    private readonly PreparedTree _tree;
    private readonly Dictionary<int, ConvolutionStream> _convs = [];
    private readonly Dictionary<int, TransposedConvolutionStream> _transposed = [];
    private readonly Dictionary<int, GruState> _grus = [];
    private readonly Dictionary<int, BidirectionalGruStream> _bigrus = [];
    private readonly Dictionary<int, PoolStream> _pools = [];
    private readonly Dictionary<(int NodeIndex, int Layer, int Slot), FrameQueue> _queues = [];
    private readonly Dictionary<int, SamplerState> _samplers = [];
    private readonly HashSet<int> _closed = [];

    public PreparedTree Tree => _tree;

    public ModelRuntime(PreparedTree tree) => _tree = tree;

    public void Reset()
    {
        _convs.Clear();
        _transposed.Clear();
        _grus.Clear();
        _bigrus.Clear();
        _pools.Clear();
        _queues.Clear();
        _samplers.Clear();
        _closed.Clear();
    }

    public Sequence ExecuteMultiHeadAttention(
        int nodeIndex,
        Sequence query,
        Sequence key,
        Sequence value,
        int? window = null,
        int positionOffset = 0,
        float[]? keyPaddingMask = null)
    {
        if (_tree.Modules[nodeIndex] is not MultiHeadAttentionModule mha)
            throw new VoiceException($"Node {nodeIndex} is not a MultiHeadAttentionModule.");
        return mha.Layer.Execute(query, key, value, window, positionOffset, keyPaddingMask);
    }

    public Sequence Execute(int nodeIndex, Sequence input, bool flush)
    {
        if (_closed.Contains(nodeIndex))
            throw new VoiceException($"Node {nodeIndex} is closed; call Reset() before reuse.");

        var mod = _tree.Modules[nodeIndex];
        switch (mod)
        {
            case UnaryModule u:
            {
                var outVals = new float[input.Values.Length];
                Activations.ExecuteUnary(u.Kind, input.Values, outVals);
                return new Sequence(input.Frames, input.Channels, outVals);
            }
            case LeakyReluModule lr:
            {
                var outVals = new float[input.Values.Length];
                Activations.ExecuteLeakyRelu(lr.NegativeSlope, input.Values, outVals);
                return new Sequence(input.Frames, input.Channels, outVals);
            }
            case AffineModule a:
                return a.Layer.ExecuteBatch(input);
            case EmbeddingModule e:
                return e.Layer.Execute(input);
            case LayerNormModule ln:
                return ln.Layer.Execute(input);
            case ChannelAffineModule ca:
                return ca.Layer.Execute(input);
            case ConvolutionModule c:
            {
                if (!_convs.TryGetValue(nodeIndex, out var st))
                    _convs[nodeIndex] = st = c.Layer.CreateStream();
                return st.Process(input, flush);
            }
            case TransposedConvolutionModule tc:
            {
                if (!_transposed.TryGetValue(nodeIndex, out var st))
                    _transposed[nodeIndex] = st = tc.Layer.CreateStream();
                return st.Process(input, flush);
            }
            case PoolModule p:
            {
                if (!_pools.TryGetValue(nodeIndex, out var st))
                    _pools[nodeIndex] = st = new PoolStream(p.Config);
                return st.Process(input, flush);
            }
            case GruModule g:
            {
                if (!_grus.TryGetValue(nodeIndex, out var st))
                    _grus[nodeIndex] = st = g.Layer.CreateState();
                var res = st.Process(input);
                if (flush) _closed.Add(nodeIndex);
                return res;
            }
            case BidirectionalGruModule bg:
            {
                if (!_bigrus.TryGetValue(nodeIndex, out var st))
                    _bigrus[nodeIndex] = st = bg.Layer.CreateStream();
                var res = st.Process(input, flush);
                if (flush) _closed.Add(nodeIndex);
                return res;
            }
            case MultiHeadAttentionModule mha:
            {
                if (!flush) throw new VoiceException("MultiHeadAttention requires flush == true.");
                return mha.Layer.Execute(input, input, input);
            }
            case SequentialModule seq:
            {
                var current = input;
                foreach (int child in seq.Children)
                    current = Execute(child, current, flush);
                return current;
            }
            case GatedModule:
            case ConditionalModule:
                return ExecuteConditioned(nodeIndex, input, null, flush);
            default:
                throw new VoiceException($"Module {mod.GetType().Name} at node {nodeIndex} is not directly executable.");
        }
    }

    public Sequence ExecuteConditioned(int nodeIndex, Sequence input, Sequence? condition, bool flush)
    {
        if (_closed.Contains(nodeIndex))
            throw new VoiceException($"Conditioned node {nodeIndex} is closed.");

        var mod = _tree.Modules[nodeIndex];
        switch (mod)
        {
            case GatedModule g:
            {
                if (g.ConditionChild.HasValue && condition is null)
                    throw new VoiceException($"Conditioned GatedModule at node {nodeIndex} requires condition.");

                var projected = Execute(g.MainChild, input, flush);
                Sequence? condProj = g.ConditionChild.HasValue
                    ? Execute(g.ConditionChild.Value, condition!, flush)
                    : null;

                int outCh = g.Config.OutputChannels;
                if (projected.Channels != 2 * outCh)
                    throw new VoiceException($"GatedModule {nodeIndex} main projection channels {projected.Channels} != {2 * outCh}.");
                if (condProj is not null && condProj.Channels != 2 * outCh)
                    throw new VoiceException($"GatedModule {nodeIndex} condition projection channels {condProj.Channels} != {2 * outCh}.");

                var qMain = GetQueue((nodeIndex, -1, 0), projected.Channels);
                qMain.Push(projected);

                Sequence mainAligned;
                Sequence? condAligned = null;
                if (condProj is not null)
                {
                    var qCond = GetQueue((nodeIndex, -1, 1), condProj.Channels);
                    qCond.Push(condProj);
                    int avail = Math.Min(qMain.Frames, qCond.Frames);
                    mainAligned = qMain.Pop(avail);
                    condAligned = qCond.Pop(avail);
                    if (flush && (qMain.Frames != 0 || qCond.Frames != 0))
                        throw new VoiceException($"GatedModule {nodeIndex} flushed with unaligned queues ({qMain.Frames} vs {qCond.Frames}).");
                }
                else
                {
                    mainAligned = qMain.Pop(qMain.Frames);
                }
                var outVals = new float[checked(mainAligned.Frames * outCh)];
                for (int f = 0; f < mainAligned.Frames; f++)
                {
                    ReadOnlySpan<float> mp = mainAligned.FrameReadOnly(f);
                    ReadOnlySpan<float> cp = condAligned is not null ? condAligned.FrameReadOnly(f) : default;
                    Span<float> dst = outVals.AsSpan(f * outCh, outCh);
                    for (int c = 0; c < outCh; c++)
                    {
                        float sig = mp[c] + (condAligned is not null ? cp[c] : 0.0f);
                        float gateIn = mp[outCh + c] + (condAligned is not null ? cp[outCh + c] : 0.0f);
                        dst[c] = MathF.Tanh(sig) * Activations.RationalSigmoid(gateIn);
                    }
                }
                if (flush) _closed.Add(nodeIndex);
                return new Sequence(mainAligned.Frames, outCh, outVals);
            }

            case ConditionalModule c:
            {
                // Exact port of inference/runtime/composites/conditional.rs:70-98:
                // 1. output starts at condProj(condition) (or zeros if unconditioned)
                // 2. each layer: res = residuals[l](state), gated = gates[l](state, raw condition), skip = skips[l](gated)
                // 3. state = align(gated + res), output = align(output + skip)
                Sequence output = (c.ConditionProj.HasValue && condition is not null)
                    ? Execute(c.ConditionProj.Value, condition, flush)
                    : Sequence.Zeros(input.Frames, c.Config.OutputChannels);

                var state = input;
                for (int layer = 0; layer < c.Gates.Length; layer++)
                {
                    var res = Execute(c.Residuals[layer], state, flush);
                    var gated = ExecuteConditioned(c.Gates[layer], state, condition, flush);
                    var skip = Execute(c.Skips[layer], gated, flush);

                    var qGate = GetQueue((nodeIndex, layer, 0), gated.Channels);
                    var qRes = GetQueue((nodeIndex, layer, 1), res.Channels);
                    qGate.Push(gated);
                    qRes.Push(res);
                    int rAvail = Math.Min(qGate.Frames, qRes.Frames);
                    var gAlign = qGate.Pop(rAvail);
                    var rAlign = qRes.Pop(rAvail);
                    var nextState = new float[gAlign.Values.Length];
                    for (int i = 0; i < nextState.Length; i++) nextState[i] = gAlign.Values[i] + rAlign.Values[i];
                    state = new Sequence(rAvail, gAlign.Channels, nextState);

                    var qOut = GetQueue((nodeIndex, layer, 2), output.Channels);
                    var qSkip = GetQueue((nodeIndex, layer, 3), skip.Channels);
                    qOut.Push(output);
                    qSkip.Push(skip);
                    int sAvail = Math.Min(qOut.Frames, qSkip.Frames);
                    var oAlign = qOut.Pop(sAvail);
                    var kAlign = qSkip.Pop(sAvail);
                    var nextOut = new float[oAlign.Values.Length];
                    for (int i = 0; i < nextOut.Length; i++) nextOut[i] = oAlign.Values[i] + kAlign.Values[i];
                    output = new Sequence(sAvail, oAlign.Channels, nextOut);
                }

                if (flush) _closed.Add(nodeIndex);
                return output;
            }

            case SamplerNetworkModule sn:
            {
                // Exact port of inference/runtime/composites/sampler.rs:64-149:
                // Concatenates [upsampled, main] (NOT elementwise add!), aligns main/cond/up queues,
                // and pads remainder = totalMain % 4 copies of lastUpsampled on flush.
                if (condition is null) throw new VoiceException("SamplerNetwork requires condition.");
                if (!_samplers.TryGetValue(nodeIndex, out var st))
                    _samplers[nodeIndex] = st = new SamplerState(input.Channels, condition.Channels);

                st.TotalMain += input.Frames;
                st.MainQueue.Push(input);
                st.CondQueue.Push(condition);

                var lowMain = Execute(sn.MainDown, input, flush);
                var lowCond = Execute(sn.CondDown, condition, flush);
                var lowOut = ExecuteConditioned(sn.LowCond, lowMain, lowCond, flush);
                var up = Execute(sn.Up, lowOut, flush);

                if (st.UpQueue is null && up.Channels > 0)
                    st.UpQueue = new FrameQueue(up.Channels);
                if (up.Frames > 0)
                {
                    st.UpQueue!.Push(up);
                    st.LastUpsampled = up.FrameReadOnly(up.Frames - 1).ToArray();
                }

                if (flush)
                {
                    if (st.TotalMain > 0 && st.TotalMain < SamplerRate)
                        throw new VoiceException($"Sampler network requires at least {SamplerRate} conditioning frames (got {st.TotalMain}).");
                    int rem = st.TotalMain % SamplerRate;
                    if (rem != 0 && st.LastUpsampled is not null && st.UpQueue is not null)
                    {
                        var padVals = new float[rem * st.LastUpsampled.Length];
                        for (int r = 0; r < rem; r++)
                            st.LastUpsampled.CopyTo(padVals, r * st.LastUpsampled.Length);
                        st.UpQueue.Push(new Sequence(rem, st.LastUpsampled.Length, padVals));
                    }
                }

                int upFrames = st.UpQueue?.Frames ?? 0;
                int avail = Math.Min(st.MainQueue.Frames, Math.Min(st.CondQueue.Frames, upFrames));
                Sequence result;
                if (avail > 0)
                {
                    var mAlign = st.MainQueue.Pop(avail);
                    var cAlign = st.CondQueue.Pop(avail);
                    var uAlign = st.UpQueue!.Pop(avail);
                    var joined = Sequence.ConcatChannels(uAlign, mAlign);
                    result = ExecuteConditioned(sn.HighCond, joined, cAlign, flush);
                }
                else
                {
                    var highMod = (ConditionalModule)_tree.Modules[sn.HighCond];
                    result = Sequence.Empty(highMod.Config.OutputChannels);
                }

                if (flush) _closed.Add(nodeIndex);
                return result;
            }

            default:
                throw new VoiceException($"Node {nodeIndex} ({mod.GetType().Name}) does not accept conditioning.");
        }
    }

    private FrameQueue GetQueue((int NodeIndex, int Layer, int Slot) key, int channels)
    {
        if (!_queues.TryGetValue(key, out var q))
            _queues[key] = q = new FrameQueue(channels);
        return q;
    }

    private sealed class SamplerState(int mainCh, int condCh)
    {
        public FrameQueue MainQueue { get; } = new(mainCh);
        public FrameQueue CondQueue { get; } = new(condCh);
        public FrameQueue? UpQueue { get; set; }
        public float[]? LastUpsampled { get; set; }
        public int TotalMain { get; set; }
    }
}

public sealed class FrameQueue(int channels)
{
    private readonly List<float> _values = [];
    private int _consumed;

    public int Channels { get; } = channels;
    public int Frames => (_values.Count - _consumed) / Channels;

    public void Push(Sequence seq)
    {
        if (seq.Frames == 0) return;
        _values.AddRange(seq.Values);
    }

    public Sequence Pop(int frames)
    {
        if (frames <= 0) return Sequence.Empty(Channels);
        int count = frames * Channels;
        var outVals = new float[count];
        _values.CopyTo(_consumed, outVals, 0, count);
        _consumed += count;
        if (_consumed >= _values.Count / 2)
        {
            _values.RemoveRange(0, _consumed);
            _consumed = 0;
        }
        return new Sequence(frames, Channels, outVals);
    }
}

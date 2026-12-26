using System.Buffers.Binary;
using RynthVPlugin.Core.Inference;
using RynthVPlugin.Core.Voice;

namespace RynthVPlugin.Core.Stages;

/// <summary>
/// SV1 F0 pitch prediction stage (exact port of stages/sv1_f0/*).
/// </summary>
public sealed class Sv1F0Stage
{
    public const float FrameSeconds = 0.005f;
    private static readonly float PosAInit = BitConverter.UInt32BitsToSingle(0x3F7EB852u);

    private readonly PreparedTree _tree;
    private readonly float _temperature;
    private readonly float _positionScale;
    private readonly float _flaggedTempScale;
    private readonly float[] _style;
    private readonly StandardNormalizerLayer _noteNorm;
    private readonly bool _useCategories;

    // 7-child feature encoder nodes
    private readonly int _featPhoneEmb;
    private readonly int _featLangEmb;
    private readonly int _featNoteProj;
    private readonly int _featPhoneProj;
    private readonly int _featShared;
    private readonly int _featSource;
    private readonly int _featContext;

    // 9-child grouped two-pass sampler nodes
    private readonly int _posWidth;
    private readonly float _samplerPosScale;
    private readonly int _groupFrames;
    private readonly int _sampSourceProj;
    private readonly int _sampExprProj;
    private readonly int _sampBaseAdj;
    private readonly int _sampPass1;
    private readonly int _sampPass2;
    private readonly int _sampPass1Head;
    private readonly int _sampPass2Head;

    public Sv1F0Stage(EmbeddedModel model) : this(PreparedTree.Prepare(model)) { }

    public Sv1F0Stage(PreparedTree tree)
    {
        _tree = tree;
        var wrapper = _tree.RawNodes[_tree.Root];
        if (!wrapper.TypeId.SequenceEqual(Sv1StageTypes.F0Wrapper) || wrapper.Payload.Length < 12 || wrapper.Children.Length < 1)
            throw new VoiceException("Invalid SV1 F0 wrapper root.");

        _temperature = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(wrapper.Payload[..4]));
        _positionScale = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(wrapper.Payload.Slice(4, 4)));
        _flaggedTempScale = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(wrapper.Payload.Slice(8, 4)));

        var root = _tree.RawNodes[wrapper.Children[0]];
        if (root.Children.Length < 5)
            throw new VoiceException("Invalid SV1 F0 root children.");

        var feNode = _tree.RawNodes[root.Children[0]];
        _useCategories = feNode.Payload.Length == 8 && BinaryPrimitives.ReadUInt32LittleEndian(feNode.Payload[..4]) != 0;
        _noteNorm = ((StandardNormalizerModule)_tree.Modules[feNode.Children[2]]).Layer;

        float[] styleVec = ((TensorStorage.FloatVector)((TensorModule)_tree.Modules[root.Children[1]]).Tensor).Values;
        var projRt = _tree.CreateRuntime();
        var styleDeltaSeq = projRt.Execute(root.Children[2], new Sequence(1, 1, [1.0f]), flush: true);
        if (styleDeltaSeq.Frames != 1 || styleDeltaSeq.Channels != styleVec.Length)
            throw new VoiceException("F0 style projection width differs from stored style.");
        _style = new float[styleVec.Length];
        for (int i = 0; i < styleVec.Length; i++) _style[i] = styleVec[i] + styleDeltaSeq.Values[i];

        var featNode = _tree.RawNodes[root.Children[3]];
        _featPhoneEmb = featNode.Children[0];
        _featLangEmb = featNode.Children[1];
        _featNoteProj = featNode.Children[2];
        _featPhoneProj = featNode.Children[3];
        _featShared = featNode.Children[4];
        _featSource = featNode.Children[5];
        _featContext = featNode.Children[6];

        var sampNode = _tree.RawNodes[root.Children[4]];
        _posWidth = (int)BinaryPrimitives.ReadUInt32LittleEndian(sampNode.Payload[..4]);
        _samplerPosScale = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(sampNode.Payload.Slice(4, 4)));
        _groupFrames = (int)BinaryPrimitives.ReadUInt32LittleEndian(sampNode.Payload.Slice(8, 4));
        _sampSourceProj = sampNode.Children[0];
        _sampExprProj = sampNode.Children[1];
        _sampBaseAdj = sampNode.Children[4];
        _sampPass1 = sampNode.Children[5];
        _sampPass2 = sampNode.Children[6];
        _sampPass1Head = sampNode.Children[7];
        _sampPass2Head = sampNode.Children[8];
    }

    private StandardNormalizerLayer FindFirstStandardNormalizer(int[] children)
    {
        foreach (int c in children)
        {
            if (_tree.Modules[c] is StandardNormalizerModule sn) return sn.Layer;
        }
        throw new VoiceException("F0 frontend missing StandardNormalizer.");
    }

    public float[] Predict(
        IReadOnlyList<PhraseNoteInput> notes,
        DurationPrediction duration,
        float f0Enhancement = 0.0f)
    {
        // Whole-phrase transposition into [36, 79]
        float minP = float.PositiveInfinity, maxP = float.NegativeInfinity;
        foreach (var n in notes)
        {
            float p = n.PitchMidi + n.PitchOffset;
            minP = MathF.Min(minP, MathF.Floor(p));
            maxP = MathF.Max(maxP, MathF.Ceiling(p));
        }
        float transpose = minP < 36.0f ? 36.0f - minP : (maxP > 79.0f ? 79.0f - maxP : 0.0f);

        // Native note & phone frame clocks
        var noteFrames = new int[notes.Count];
        float elapsed = 0.0f;
        float invF32 = 1.0f / FrameSeconds;
        double invF64 = 1.0 / FrameSeconds;
        int totalNoteFrames = 0;
        for (int i = 0; i < notes.Count; i++)
        {
            int left = (int)MathF.Round(elapsed * invF32, MidpointRounding.AwayFromZero);
            double end = elapsed + duration.NoteRecordSeconds[i];
            int right = (int)Math.Round(end * invF64, MidpointRounding.AwayFromZero);
            elapsed = (float)end;
            noteFrames[i] = Math.Max(0, right - left);
            totalNoteFrames += noteFrames[i];
        }

        var phoneFrames = new int[duration.Phones.Length];
        float pElapsed = 0.0f;
        int totalPhoneFrames = 0;
        for (int i = 0; i < duration.Phones.Length; i++)
        {
            int left = (int)MathF.Round(pElapsed / FrameSeconds, MidpointRounding.AwayFromZero);
            pElapsed += (float)duration.Phones[i].DurationSeconds;
            int right = (int)MathF.Round(pElapsed / FrameSeconds, MidpointRounding.AwayFromZero);
            phoneFrames[i] = Math.Max(0, right - left);
            totalPhoneFrames += phoneFrames[i];
        }

        int totalFrames = Math.Max(totalNoteFrames, totalPhoneFrames);

        // 10-channel note frontend
        var noteRaw = Sequence.Zeros(notes.Count, 10);
        for (int i = 0; i < notes.Count; i++)
        {
            var n = notes[i];
            Span<float> r = noteRaw.Frame(i);
            bool breath = n.PhoneTokens.Length == 1 && n.PhoneTokens[0] == "br";
            r[0] = (n.Kind == 1 || breath) ? 1.0f : 0.0f;
            r[1] = 0.0f;
            r[2] = n.PitchMidi + n.PitchOffset + transpose;
            r[3] = (float)Math.Log(Math.Min(duration.NoteRecordSeconds[i] + 0.001, 5.0));
        }
        var noteNormed = _noteNorm.Normalize(noteRaw);

        var phoneIdSeq = Sequence.Zeros(duration.Phones.Length, 1);
        var langIdSeq = Sequence.Zeros(duration.Phones.Length, 1);
        for (int i = 0; i < duration.Phones.Length; i++)
        {
            var rp = duration.Phones[i].Resolved;
            phoneIdSeq.Values[i] = _useCategories ? rp.UnifiedClassIndex : rp.UnifiedIndex;
            langIdSeq.Values[i] = rp.LanguageIndex;
        }

        var rt = _tree.CreateRuntime();
        var noteFeats = rt.Execute(_featNoteProj, noteNormed, flush: true);
        var phoneFeats = rt.Execute(_featPhoneProj, rt.Execute(_featPhoneEmb, phoneIdSeq, flush: true), flush: true);
        var langFeats = rt.Execute(_featLangEmb, langIdSeq, flush: true);

        // Expand to frame rate: [note_feat, phone_feat, pos_cos[8], style, lang_feat]
        int expWidth = noteFeats.Channels + phoneFeats.Channels + 8 + _style.Length + langFeats.Channels;
        var expanded = Sequence.Zeros(totalFrames, expWidth);

        int posOff = noteFeats.Channels + phoneFeats.Channels;
        int nfCursor = 0;
        for (int n = 0; n < notes.Count; n++)
        {
            int cnt = noteFrames[n];
            ReadOnlySpan<float> nf = noteFeats.FrameReadOnly(n);
            for (int k = 0; k < cnt && nfCursor < totalFrames; k++, nfCursor++)
                nf.CopyTo(expanded.Frame(nfCursor)[..nf.Length]);
        }

        int pfCursor = 0;
        for (int p = 0; p < duration.Phones.Length; p++)
        {
            int cnt = phoneFrames[p];
            ReadOnlySpan<float> pf = phoneFeats.FrameReadOnly(p);
            ReadOnlySpan<float> lf = langFeats.FrameReadOnly(p);
            for (int k = 0; k < cnt && pfCursor < totalFrames; k++, pfCursor++)
            {
                Span<float> dst = expanded.Frame(pfCursor);
                pf.CopyTo(dst.Slice(noteFeats.Channels, pf.Length));
                float pos = cnt > 1 ? k / (float)(cnt - 1) : 0.5f;
                for (int c = 0; c < 8; c++)
                    dst[posOff + c] = 0.5f * MathF.Cos(MathF.Tau * (pos + (1.0f - c) / 8.0f)) + 0.5f;
                lf.CopyTo(dst.Slice(expWidth - lf.Length, lf.Length));
            }
        }

        for (int f = 0; f < totalFrames; f++)
            _style.AsSpan().CopyTo(expanded.Frame(f).Slice(posOff + 8, _style.Length));
        // Tail frames repeat last lang_feat
        if (duration.Phones.Length > 0)
        {
            ReadOnlySpan<float> lastLf = langFeats.FrameReadOnly(duration.Phones.Length - 1);
            for (int f = pfCursor; f < totalFrames; f++)
                lastLf.CopyTo(expanded.Frame(f).Slice(expWidth - lastLf.Length, lastLf.Length));
        }

        var shared = rt.Execute(_featShared, expanded, flush: true);
        var source = rt.Execute(_featSource, shared, flush: true);
        var context = rt.Execute(_featContext, shared, flush: true);

        // Controls & noise
        var tempArr = new float[totalFrames];
        var posA = new float[totalFrames];
        var posC = new float[totalFrames];
        var vibrato = new float[totalFrames];
        Array.Fill(posA, PosAInit);

        int cf = 0;
        for (int n = 0; n < notes.Count; n++)
        {
            float v = Math.Clamp(notes[n].Vibrato, 0.0f, 2.0f) - 1.0f;
            float pc = notes[n].Kind == 0 ? f0Enhancement : 0.0f;
            for (int k = 0; k < noteFrames[n] && cf < totalFrames; k++, cf++)
            {
                tempArr[cf] = _temperature;
                posC[cf] = pc;
                vibrato[cf] = v;
            }
        }
        SmoothOnePoleBidirectional(tempArr);
        SmoothOnePoleBidirectional(posA);
        SmoothOnePoleBidirectional(posC);

        var posB = new float[totalFrames];
        for (int t = 0; t < totalFrames; t++)
            posB[t] = tempArr[t] > 0.8f ? _positionScale * MathF.Max(tempArr[t] * -2.5f + 3.0f, 0.0f) : _positionScale;

        // Deterministic noise
        var phoneTokens = duration.Phones.Select(p => p.Token).ToArray();
        var phoneSeeds = SeedSource.FromContext(phoneTokens, phoneFrames, "magic", 0);
        var noteSeedVals = notes.Select(n => n.PitchSeed ?? 0u).ToArray();
        var noteSeeds = new SeedSource(noteSeedVals, noteFrames);
        var rng = new Mt19937NormalNoise(123u);
        uint lastPhoneSeed = 0, lastNoteSeed = 0;
        var noise = new float[totalFrames];
        for (int t = 0; t < totalFrames; t++)
        {
            uint? ps = phoneSeeds.NextEvent();
            uint? ns = noteSeeds.NextEvent();
            if (ps.HasValue) lastPhoneSeed = ps.Value;
            if (ns.HasValue) lastNoteSeed = ns.Value;
            if (ps.HasValue || ns.HasValue) rng.Reseed(lastPhoneSeed ^ lastNoteSeed);
            float amp = tempArr[t] < 0.5f ? tempArr[t] * 2.0f : 1.0f;
            noise[t] = rng.NextSample() * amp;
        }

        // Grouped two-pass sampler
        int g = _groupFrames;
        int groups = (totalFrames + g - 1) / g;
        var srcScalar = rt.Execute(_sampSourceProj, source, flush: true);
        var packed = PackScalar(srcScalar, g);
        var baseCtx = GroupMean(context, g);

        int condW = baseCtx.Channels + 3 * _posWidth + g;
        var cond = Sequence.Zeros(groups, condW);
        for (int gi = 0; gi < groups; gi++)
        {
            Span<float> row = cond.Frame(gi);
            baseCtx.FrameReadOnly(gi).CopyTo(row[..baseCtx.Channels]);
            int off = baseCtx.Channels;
            WriteGroupedSinCos(posA, gi, g, totalFrames, _posWidth, _samplerPosScale, row.Slice(off, _posWidth));
            off += _posWidth;
            WriteGroupedSinCos(posB, gi, g, totalFrames, _posWidth, _samplerPosScale, row.Slice(off, _posWidth));
            off += _posWidth;
            WriteGroupedSinCos(posC, gi, g, totalFrames, _posWidth, _samplerPosScale, row.Slice(off, _posWidth));
            off += _posWidth;
            for (int k = 0; k < g; k++)
                row[off + k] = noise[Math.Min(gi * g + k, totalFrames - 1)];
        }

        var first = rt.ExecuteConditioned(_sampPass1, packed, cond, flush: true);

        // Pass 2: expression adjustment
        var exprSeq = new Sequence(totalFrames, 1, vibrato);
        var exprGrp = GroupMean(exprSeq, g);
        for (int i = 0; i < exprGrp.Values.Length; i++)
            exprGrp.Values[i] = Math.Clamp(exprGrp.Values[i], -0.999f, 0.999f);
        var exprEmb = rt.Execute(_sampExprProj, exprGrp, flush: true);
        var adjInput = Sequence.ConcatChannels(baseCtx, exprEmb);
        var adjDelta = rt.Execute(_sampBaseAdj, adjInput, flush: true);

        for (int gi = 0; gi < groups; gi++)
        {
            Span<float> cRow = cond.Frame(gi);
            ReadOnlySpan<float> bRow = baseCtx.FrameReadOnly(gi);
            ReadOnlySpan<float> dRow = adjDelta.FrameReadOnly(gi);
            for (int c = 0; c < baseCtx.Channels; c++)
                cRow[c] = bRow[c] + dRow[c];
        }

        var finalHidden = rt.ExecuteConditioned(_sampPass2, first, cond, flush: true);
        var repeated = RepeatFrames(finalHidden, totalFrames, g);
        var sampled = rt.Execute(_sampPass2Head, repeated, flush: true);

        // Final asymmetric 3-tap smoothing & denormalization
        var pitch = new float[totalFrames];
        for (int t = 0; t < totalFrames; t++)
        {
            float left = t > 1 ? sampled.Values[t - 1] * 0.25f : 0.0f;
            float center = t > 0 ? sampled.Values[t] * 0.5f : 0.0f;
            float right = t + 1 < totalFrames ? sampled.Values[t + 1] * 0.25f : 0.0f;
            pitch[t] = _noteNorm.DenormalizeScalar(2, left + center + right) - transpose;
        }
        return pitch;
    }

    private static void SmoothOnePoleBidirectional(float[] v)
    {
        for (int i = 1; i < v.Length; i++) v[i] = 0.05f * v[i - 1] + 0.95f * v[i];
        for (int i = v.Length - 2; i >= 0; i--) v[i] = 0.05f * v[i + 1] + 0.95f * v[i];
    }

    private static Sequence PackScalar(Sequence scalar, int g)
    {
        int groups = (scalar.Frames + g - 1) / g;
        var outSeq = Sequence.Zeros(groups, g);
        for (int gi = 0; gi < groups; gi++)
            for (int k = 0; k < g; k++)
                outSeq.Values[gi * g + k] = scalar.Values[Math.Min(gi * g + k, scalar.Frames - 1)];
        return outSeq;
    }

    private static Sequence GroupMean(Sequence seq, int g)
    {
        int groups = (seq.Frames + g - 1) / g;
        int ch = seq.Channels;
        var outSeq = Sequence.Zeros(groups, ch);
        float invG = 1.0f / g;
        for (int gi = 0; gi < groups; gi++)
        {
            Span<float> dst = outSeq.Frame(gi);
            for (int k = 0; k < g; k++)
            {
                ReadOnlySpan<float> src = seq.FrameReadOnly(Math.Min(gi * g + k, seq.Frames - 1));
                for (int c = 0; c < ch; c++) dst[c] += src[c];
            }
            for (int c = 0; c < ch; c++) dst[c] *= invG;
        }
        return outSeq;
    }

    private static Sequence RepeatFrames(Sequence seq, int totalFrames, int g)
    {
        int ch = seq.Channels;
        var outSeq = Sequence.Zeros(totalFrames, ch);
        for (int t = 0; t < totalFrames; t++)
            seq.FrameReadOnly(Math.Min(t / g, seq.Frames - 1)).CopyTo(outSeq.Frame(t));
        return outSeq;
    }

    private static void WriteGroupedSinCos(float[] arr, int gi, int g, int total, int width, float posScale, Span<float> dst)
    {
        float sum = 0.0f;
        for (int k = 0; k < g; k++) sum += arr[Math.Min(gi * g + k, total - 1)];
        float val = sum * posScale / g;
        float freqScale = -26.575424f / width;
        int half = width / 2;
        for (int i = 0; i < half; i++)
        {
            float angle = val * MathF.Pow(2.0f, i * freqScale);
            dst[i] = MathF.Sin(angle);
            dst[half + i] = MathF.Cos(angle);
        }
    }
}

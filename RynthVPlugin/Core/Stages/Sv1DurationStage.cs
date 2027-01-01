using System.Buffers.Binary;
using RynthVPlugin.Core.Inference;
using RynthVPlugin.Core.Voice;

namespace RynthVPlugin.Core.Stages;

public sealed record PhraseNoteInput(
    double DurationSeconds,
    float PitchMidi,
    float PitchOffset,
    int Kind, // 0 = normal, 1 = silence/breath
    string Language,
    string[] PhoneTokens,
    uint? PitchSeed = null,
    uint? TimbreSeed = null,
    float Vibrato = 1.0f);

public sealed record TimedPhone(
    int NoteIndex,
    string Token,
    ResolvedPhone Resolved,
    double DurationSeconds,
    int Frames);

public sealed record DurationPrediction(
    TimedPhone[] Phones,
    double[] NoteRecordSeconds,
    int TotalFrames);

/// <summary>
/// SV1 Duration prediction stage (exact port of stages/sv1_duration/*).
/// </summary>
public sealed class Sv1DurationStage
{
    public const int SampleRate = 48_000;
    public const int HopSamples = 240;
    public const float FrameSeconds = 240.0f / 48_000.0f;

    private readonly PreparedTree _tree;
    private readonly int _scalarNetNode;
    private readonly EmbeddingLayer _langEmb;
    private readonly EmbeddingLayer _phoneEmb;
    private readonly EmbeddingLayer _posEmb;
    private readonly float[] _constVec;
    private readonly int _durationWidth;
    private readonly int _pitchWidth;
    private readonly int _lowPitch;
    private readonly int _highPitch;
    private readonly RangeNormalizerLayer _inNorm;
    private readonly RangeNormalizerLayer _outNorm;

    public PhoneSet UnifiedPhoneSet => _tree.UnifiedPhoneSet
        ?? throw new VoiceException("Duration model missing unified multiphone set.");
    public IReadOnlyList<PhoneSet> LanguagePhoneSets => _tree.LanguagePhoneSets;

    public Sv1DurationStage(EmbeddedModel model) : this(PreparedTree.Prepare(model)) { }

    public Sv1DurationStage(PreparedTree tree)
    {
        _tree = tree;
        var root = _tree.RawNodes[_tree.Root];
        if (!root.TypeId.SequenceEqual(Sv1StageTypes.Duration) || root.Children.Length < 6 || root.Payload.Length < 8)
            throw new VoiceException("Invalid SV1 Duration model root.");

        _durationWidth = (int)BinaryPrimitives.ReadUInt32LittleEndian(root.Payload[..4]);
        _pitchWidth = (int)BinaryPrimitives.ReadUInt32LittleEndian(root.Payload.Slice(4, 4));

        int frontendIdx = root.Children[0];
        var feNode = _tree.RawNodes[frontendIdx];
        if (feNode.Payload.Length < 8 || feNode.Children.Length < 4)
            throw new VoiceException("Invalid SV1 Duration frontend node.");
        _lowPitch = BinaryPrimitives.ReadInt32LittleEndian(feNode.Payload[..4]);
        _highPitch = BinaryPrimitives.ReadInt32LittleEndian(feNode.Payload.Slice(4, 4));
        _inNorm = ((RangeNormalizerModule)_tree.Modules[feNode.Children[2]]).Layer;
        _outNorm = ((RangeNormalizerModule)_tree.Modules[feNode.Children[3]]).Layer;

        _scalarNetNode = root.Children[1];
        _langEmb = ((EmbeddingModule)_tree.Modules[root.Children[2]]).Layer;
        _phoneEmb = ((EmbeddingModule)_tree.Modules[root.Children[3]]).Layer;
        _posEmb = ((EmbeddingModule)_tree.Modules[root.Children[4]]).Layer;
        _constVec = ((TensorStorage.FloatVector)((TensorModule)_tree.Modules[root.Children[5]]).Tensor).Values;
    }

    public DurationPrediction Predict(IReadOnlyList<PhraseNoteInput> notes)
    {
        var resolvedPerNote = new List<(int NoteIdx, string Token, ResolvedPhone Phone)[]>(notes.Count);
        int totalPhones = 0;
        for (int n = 0; n < notes.Count; n++)
        {
            var note = notes[n];
            var arr = new (int, string, ResolvedPhone)[note.PhoneTokens.Length];
            for (int p = 0; p < note.PhoneTokens.Length; p++)
            {
                var r = PhoneSet.ResolveExplicit(LanguagePhoneSets, UnifiedPhoneSet, note.Language, note.PhoneTokens[p]);
                arr[p] = (n, note.PhoneTokens[p], r);
            }
            resolvedPerNote.Add(arr);
            totalPhones += arr.Length;
        }

        int featWidth = _phoneEmb.Features + _langEmb.Features + 2 * _posEmb.Features + _durationWidth + _pitchWidth + _constVec.Length;
        var features = Sequence.Zeros(totalPhones, featWidth);

        int rowIdx = 0;
        for (int n = 0; n < notes.Count; n++)
        {
            var note = notes[n];
            var phones = resolvedPerNote[n];
            double seconds = Math.Max(note.DurationSeconds, 0.005);
            float normPitch = ((note.PitchMidi + note.PitchOffset) - _lowPitch) / (float)(_highPitch - _lowPitch);
            float normDur = _inNorm.NormalizeScalar(0, (float)Math.Log(seconds + 0.01f), clip: true);

            for (int i = 0; i < phones.Length; i++)
            {
                Span<float> dst = features.Frame(rowIdx++);
                int off = 0;
                var rp = phones[i].Phone;

                _phoneEmb.Lookup(rp.UnifiedIndex).CopyTo(dst.Slice(off, _phoneEmb.Features));
                off += _phoneEmb.Features;
                _langEmb.Lookup(rp.LanguageIndex).CopyTo(dst.Slice(off, _langEmb.Features));
                off += _langEmb.Features;
                _posEmb.Lookup(Math.Min(i, 7)).CopyTo(dst.Slice(off, _posEmb.Features));
                off += _posEmb.Features;
                _posEmb.Lookup(Math.Min(phones.Length - i - 1, 7)).CopyTo(dst.Slice(off, _posEmb.Features));
                off += _posEmb.Features;

                WriteSinusoidal(normDur, _durationWidth, dst.Slice(off, _durationWidth));
                off += _durationWidth;
                WriteSinusoidal(normPitch, _pitchWidth, dst.Slice(off, _pitchWidth));
                off += _pitchWidth;
                _constVec.AsSpan().CopyTo(dst.Slice(off, _constVec.Length));
            }
        }

        var runtime = _tree.CreateRuntime();
        var rawScalars = runtime.Execute(_scalarNetNode, features, flush: true);
        var denorm = _outNorm.Denormalize(rawScalars);

        // Postprocess per record (borrow_onset + redistribute + frame quantization)
        var timedPhones = new List<TimedPhone>(totalPhones);
        var recordSeconds = new double[notes.Count];
        double carry = 0.0;
        double accumulated = 0.0;
        int prevFrame = 0;
        double invStep = 1.0 / (double)FrameSeconds;
        int cursor = 0;

        for (int n = 0; n < notes.Count; n++)
        {
            var phones = resolvedPerNote[n];
            double seconds = Math.Max(notes[n].DurationSeconds, 0.005);
            int count = phones.Length;

            float expSum = 0.0f;
            var expVals = new float[count];
            for (int k = 0; k < count; k++)
            {
                expVals[k] = MathF.Exp(denorm.Values[cursor + k]);
                expSum += expVals[k];
            }
            cursor += count;

            float invExpSum = 1.0f / MathF.Max(expSum, 1e-12f);
            var sec = new double[count];
            var classes = new string[count];
            for (int k = 0; k < count; k++)
            {
                sec[k] = (double)(float)((double)(expVals[k] * invExpSum) * seconds);
                classes[k] = phones[k].Phone.SourceClass;
            }

            // borrow_onset
            double target = seconds;
            if (carry > 0.0)
            {
                if (seconds <= carry * 4.0)
                {
                    carry += seconds * -0.25;
                    target = seconds * 0.75;
                }
                else
                {
                    target -= carry;
                    carry = 0.0;
                }
            }
            if (count >= 2 && classes[^2] == "stop" && classes[^1] == "semivowel")
            {
                double borrowed = sec[^1] * 0.5;
                target += borrowed;
                carry += borrowed;
            }

            recordSeconds[n] = target;

            // redistribute
            Redistribute(sec, classes, target);

            // quantize to frame counts
            for (int k = 0; k < count; k++)
            {
                accumulated += sec[k];
                int endFrame = Math.Max((int)Math.Truncate(accumulated * invStep), prevFrame + 1);
                int frames = endFrame - prevFrame;
                prevFrame = endFrame;
                timedPhones.Add(new TimedPhone(n, phones[k].Token, phones[k].Phone, sec[k], frames));
            }
        }

        return new DurationPrediction(timedPhones.ToArray(), recordSeconds, prevFrame);
    }

    private static void Redistribute(double[] sec, string[] classes, double target)
    {
        double sustainedSum = 0.0, otherSum = 0.0;
        for (int i = 0; i < sec.Length; i++)
        {
            if (IsSustained(classes[i])) sustainedSum += sec[i];
            else otherSum += sec[i];
        }

        double reserved = Math.Max(target * 0.3, target - otherSum);
        double sustainedTarget = sustainedSum > 0.0 ? reserved : 0.0;
        double otherTarget = target - sustainedTarget;

        double total = 0.0;
        for (int i = 0; i < sec.Length; i++)
        {
            if (IsSustained(classes[i]) && sustainedSum > 0.0)
                sec[i] = sustainedTarget * sec[i] / sustainedSum;
            else if (!IsSustained(classes[i]) && otherSum > 0.0)
                sec[i] = otherTarget * sec[i] / otherSum;
            total += sec[i];
        }

        if (total > 0.0)
        {
            int pairs = sec.Length & ~1;
            double ratio = target / total;
            for (int i = 0; i < pairs; i++) sec[i] *= ratio;
            if (pairs < sec.Length) sec[pairs] = (sec[pairs] * target) * (1.0 / total);
        }
    }

    private static bool IsSustained(string cls)
        => cls is "vowel" or "diphthong" or "coda" or "silence";

    public static void WriteSinusoidal(float value, int width, Span<float> dst)
    {
        float scale = -26.575424f / width;
        int half = width / 2;
        for (int i = 0; i < half; i++)
        {
            float angle = value * MathF.Pow(2.0f, i * scale);
            dst[i] = MathF.Sin(angle);
            dst[half + i] = MathF.Cos(angle);
        }
    }
}

namespace RynthVPlugin.Core.Voice;

public readonly record struct ResourceId(byte[] Bytes)
{
    public string Hex => Convert.ToHexString(Bytes);
}

public sealed record ModuleNode(ResourceId Resource, IReadOnlyList<int> Children);

/// <summary>
/// Bit-exact C# port of `cubeww/rynthv/src/synthesis/voice/tree.rs`:
/// Flat postorder containment arena for DNNI module trees.
/// </summary>
public sealed class ModuleTree
{
    public IReadOnlyList<ModuleNode> Nodes { get; }
    public int RootIndex { get; }
    public int MaximumDepth { get; }

    private ModuleTree(List<ModuleNode> nodes, int rootIndex, int maximumDepth)
    {
        Nodes = nodes;
        RootIndex = rootIndex;
        MaximumDepth = maximumDepth;
    }

    private sealed class Frame(int remaining)
    {
        public int Remaining = remaining;
        public readonly List<int> Children = new();
    }

    public static ModuleTree Parse(ReadOnlySpan<byte> payload, Func<byte[], bool> hasResource)
    {
        if (payload.IsEmpty || payload.Length % 20 != 0)
            throw new VoiceException("Module tree length must be a positive multiple of 20");

        int offset = 0;
        int opened = 0;
        var frames = new Stack<Frame>();
        var nodes = new List<ModuleNode>();
        int maxDepth = 0;

        OpenFrame(payload, ref offset, ref opened, frames);

        while (frames.Count > 0)
        {
            var top = frames.Peek();
            if (top.Remaining != 0)
            {
                top.Remaining--;
                OpenFrame(payload, ref offset, ref opened, frames);
                maxDepth = Math.Max(maxDepth, frames.Count - 1);
                continue;
            }

            BinaryGuards.CheckedRange(offset, 16, payload.Length);
            byte[] resBytes = payload.Slice(offset, 16).ToArray();
            offset += 16;

            if (!hasResource(resBytes))
                throw new VoiceException("Module tree refers to an absent resource");

            int nodeIndex = nodes.Count;
            var finished = frames.Pop();
            nodes.Add(new ModuleNode(new ResourceId(resBytes), finished.Children));

            if (frames.Count > 0)
            {
                frames.Peek().Children.Add(nodeIndex);
            }
        }

        if (offset != payload.Length || nodes.Count != payload.Length / 20)
            throw new VoiceException("Module tree does not exactly consume its payload");

        return new ModuleTree(nodes, nodes.Count - 1, maxDepth);
    }

    private static void OpenFrame(ReadOnlySpan<byte> payload, ref int offset, ref int opened, Stack<Frame> frames)
    {
        int children = checked((int)BinaryGuards.ReadU32(payload, offset));
        offset += 4;
        opened++;
        if (opened > payload.Length / 20 || children > (payload.Length - offset) / 20)
            throw new VoiceException("Module child count exceeds remaining tree bytes");
        frames.Push(new Frame(children));
    }
}

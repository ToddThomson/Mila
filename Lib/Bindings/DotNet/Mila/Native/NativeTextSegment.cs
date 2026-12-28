using System.Runtime.InteropServices;

namespace Mila;

/// <summary>mila_text_segment, field for field.</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct NativeTextSegment
{
    public long Length;
    public int SpecialTokens;
    public int Joined;
}

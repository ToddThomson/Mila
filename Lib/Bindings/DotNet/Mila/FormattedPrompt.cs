namespace Mila;

/// <summary>A conversation rendered in a model's chat template. Pass it to <see cref="Tokenizer.Encode(FormattedPrompt)"/>.</summary>
public sealed class FormattedPrompt
{
    internal FormattedPrompt(string prompt, NativeTextSegment[] segments, bool beginsInReasoning)
    {
        Prompt = prompt;
        Segments = segments;
        BeginsInReasoning = beginsInReasoning;
    }

    /// <summary>The prompt's text, to read or show.</summary>
    public string Prompt { get; }

    /// <summary>The reply begins inside the reasoning channel; pass it to <see cref="ChatProtocol.ParseReply"/>.</summary>
    public bool BeginsInReasoning { get; }

    internal NativeTextSegment[] Segments { get; }
}

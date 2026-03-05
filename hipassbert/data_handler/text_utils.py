# Remove all control chars *except* \r and \n
REMOVE_CONTROL_EXCEPT_NEWLINES = {
    i: None for i in range(32)
    if i not in (10, 13)  # keep \n (10) and \r (13) temporarily
}
REMOVE_CONTROL_EXCEPT_NEWLINES[127] = None


def clean_text(s):
    # 1. Remove all control chars except \r and \n
    s = s.translate(REMOVE_CONTROL_EXCEPT_NEWLINES)
    # 2. Replace CRLF, CR, LF with a single space
    return " ".join(s.splitlines())


def detect_summary(text, nosummary_fct):
    """Switch to wikipedia or to abstract depending on the parameter."""
    if nosummary_fct == "wikipedia":
        return detect_wikipedia(text)
    elif nosummary_fct == "abstract":
        return detect_abstract(text)
    else:
        raise ValueError(f"Unknown nosummary_fct: {nosummary_fct}. Must be 'wikipedia' or 'abstract'.")


def detect_wikipedia(text):
    paragraphs = text.split("\n")

    summary = []
    for idx, par in enumerate(paragraphs):

        length = par.count(" ") + 1

        if length > 1:
            capitalized = par[0].isupper()
            dotted = par[-1] == "."

            if (length < 10) & capitalized & dotted:
                break

            summary.append(par)

    if len(summary) >= 6:  # Safeguard in case the pattern is unable to identify the summary
        summary = summary[:6]
        idx = 6

    final_summary = " ".join(summary)
    final_text = " ".join(paragraphs[idx:])

    return final_text, final_summary


def detect_abstract(text):
    text = clean_text(text)
    intro_terms = ["Introduction", "INTRODUCTION", "Background", "BACKGROUND", "Summary", "SUMMARY", "Overview", "OVERVIEW", "Motivation", "MOTIVATION"]
    words = text.split(" ")

    if len(words) <= 512:
        abstract = ""
        final_text = text
    else:
        abstract = " ".join(words[:512])
        final_text = " ".join(words[512:])
        for intro_term in intro_terms:
            if intro_term in text:
                abstract_pos = text.find(intro_term)
                abstract = text[:abstract_pos]
                final_text = text[abstract_pos:]
                break

    return final_text, abstract

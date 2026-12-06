"""Read one intact JSON object without repairing model-written contents."""

import json
import re

PARSER_VERSION = "single-json-object-v1"


class WrapperError(ValueError):
    pass


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise WrapperError('Duplicate JSON property')
        result[key] = value
    return result


def _constant(value):
    raise WrapperError('Nonstandard JSON constant: ' + value)


def single_json_object(text, finish_reason):
    if finish_reason != 'stop':
        raise WrapperError('Response did not finish normally')
    if not isinstance(text, str) or not text.strip():
        raise WrapperError('Empty response')
    containers = []
    i = 0
    while i < len(text):
        if text[i] in '}]':
            raise WrapperError('Unmatched closing delimiter')
        if text[i] not in '{[':
            i += 1
            continue
        start = i
        stack = []
        quoted = escaped = False
        while i < len(text):
            char = text[i]
            if quoted:
                if escaped:
                    escaped = False
                elif char == '\\':
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char in '{[':
                stack.append(char)
            elif char in '}]':
                if not stack or (stack[-1], char) not in (('{', '}'), ('[', ']')):
                    raise WrapperError('Mismatched JSON delimiters')
                stack.pop()
                if not stack:
                    i += 1
                    break
            i += 1
        if stack or quoted:
            raise WrapperError('Incomplete container; nested fragments are not recoverable')
        fragment = text[start:i]
        try:
            value = json.loads(fragment, object_pairs_hook=_unique_keys, parse_constant=_constant)
        except json.JSONDecodeError as exc:
            raise WrapperError('Container is malformed JSON') from exc
        containers.append((start, i, value))
    if len(containers) != 1 or not isinstance(containers[0][2], dict):
        raise WrapperError('Expected exactly one outer JSON object')
    start, end, value = containers[0]
    wrapper = text[:start] + re.sub(r"[^\n]", " ", text[start:end]) + text[end:]
    fences = list(re.finditer(r"^[ \t]*```([^\n]*)$", wrapper, re.MULTILINE))
    if "```" in wrapper:
        if (len(fences) != 2 or fences[0].group(1).strip().lower() not in ("", "json")
                or fences[1].group(1).strip()):
            raise WrapperError("Missing, multiple, or unsupported code fences")
    if fences:
        # A fence must enclose only the object, with optional whitespace.
        inside = text[fences[0].end():fences[1].start()]
        if not (fences[0].end() <= start < end <= fences[1].start()) or inside.strip() != text[start:end]:
            raise WrapperError('Code block does not contain exactly the object')
    return {'json_text': text[start:end], 'value': value, 'start': start, 'end': end,
            'prefix': text[:start], 'suffix': text[end:]}

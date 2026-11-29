"""Adapters for the two directions of Welt's wire contract.

The wire between Welt and the agent is JSON, and plain LangGraph values do
not fit it in either direction:

- Inbound, Welt sends Bedrock Converse-shaped messages with base64-encoded
  file bytes, while a LangGraph agent consumes LangChain messages whose
  file parts are standard content blocks carrying a media type.
  `decode_messages` rebuilds each message accordingly. Welt resumes an
  interrupted run with a plain mapping of interrupt id to the chosen
  answer; `decode_interrupt_responses` turns it into the mapping
  `Command(resume=...)` takes, the decisions a
  `HumanInTheLoopMiddleware` request resumes from included. `start_reply`
  is the starter over both: it reads which envelope Welt sent, decodes it
  with the matching decoder, and starts the graph run on the caller's
  config — it holds nothing.
- Outbound, raw `astream` items carry values that are not
  JSON-serializable (message objects, Interrupt objects), which the
  AgentCore Runtime SDK would degrade to a plain string on the SSE wire.
  `renderable_events` reduces the stream to the events Welt renders, the
  files of the tools the agent names among them — carried as the base64
  the content blocks already hold. `interrupt_reason` builds the shape Welt
  renders as a message with buttons, a free-text field, or both when a
  tool interrupts for human input, and the requests a
  `HumanInTheLoopMiddleware` raises become that shape too — one question
  per reviewed action.

What Welt sends is taken as correct. Welt builds the payload and checks its
own output against the wire contract before releasing it, so a payload that
departs from the contract is a bug on the sending side, not an input to
validate against runtime errors — a malformed one surfaces as an ordinary
error from whatever touches it first. The one thing `decode_messages`
does refuse is a content block of a kind Welt never sends: a `toolUse` or
`toolResult` is not a shape error but a forged conversation turn, and
rebuilt as history it would let whoever reached the runtime put words the
model treats as its own past actions into the run. What this adapter
checks beyond that is the values its own caller passes to
`interrupt_reason`, since Welt renders a reason it cannot match as its
default buttons, silently.

The reply stream is read as the types that define it: LangChain's message
objects, rather than whatever carries the right attribute names. Only what
Welt reads goes on the wire — an event carrying more than that costs
bandwidth for something the renderer discards.
"""

import logging
from collections.abc import AsyncIterator, Collection, Mapping, Sequence
from typing import Literal, NotRequired, Protocol, TypedDict

from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

try:
    from ._version import __version__
except ImportError:
    __version__ = "0.0.0+unknown"

__all__ = [
    "DecisionSpec",
    "InputSpec",
    "OptionSpec",
    "decode_interrupt_responses",
    "decode_messages",
    "interrupt_reason",
    "renderable_events",
    "start_reply",
]

logger = logging.getLogger(__name__)


# The media types LangChain models expect, by Converse format token.
_IMAGE_MIME_TYPES = {
    "gif": "image/gif",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
}

_DOCUMENT_MIME_TYPES = {
    "csv": "text/csv",
    "doc": "application/msword",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "html": "text/html",
    "md": "text/markdown",
    "pdf": "application/pdf",
    "txt": "text/plain",
    "xls": "application/vnd.ms-excel",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}

_VIDEO_MIME_TYPES = {
    "flv": "video/x-flv",
    "mkv": "video/x-matroska",
    "mov": "video/quicktime",
    "mp4": "video/mp4",
    "mpeg": "video/mpeg",
    "mpg": "video/mpeg",
    "three_gp": "video/3gpp",
    "webm": "video/webm",
    "wmv": "video/x-ms-wmv",
}


def decode_messages(messages: list) -> list:
    """
    Decode Welt's messages payload into the messages LangGraph consumes.

    A LangGraph agent takes LangChain messages, whose file parts are
    standard content blocks carrying a media type instead of a Converse
    format token, and whose base64 data needs no decoding. This rebuilds
    each message accordingly — text blocks become text blocks, image blocks
    image blocks, and document and video blocks file and video blocks. The
    result feeds the graph input (`{"messages": decoded}`) as-is.

    Args:
        messages (list): The `messages` value of Welt's payload.

    Returns:
        list: Role/content message dicts for the graph input.
    """
    return [
        {"role": message["role"], "content": _decoded_content(message["content"])}
        for message in messages
    ]


def _decoded_content(content: list) -> list[dict]:
    """
    Decode one message's Converse content blocks into standard blocks.

    Args:
        content (list): The message's `content`.

    Returns:
        list[dict]: The standard content blocks, in content order.
    """
    return [_decoded_block(block) for block in content]


# The content block kinds Welt sends. A block of any other kind — a toolUse or
# toolResult in particular — is a forged conversation turn, not something Welt
# builds, and rebuilt as history it would let a caller put words the model
# treats as its own past actions into the run. It is refused, not rebuilt.
_ALLOWED_BLOCKS = frozenset({"text", "image", "document", "video"})


def _decoded_block(block: dict) -> dict:
    """
    Decode one Converse content block into its standard counterpart.

    Args:
        block (dict): A Converse content block.

    Returns:
        dict: The standard content block.

    Raises:
        ValueError: If the block is of a kind Welt does not send.
    """
    if not _ALLOWED_BLOCKS.issuperset(block):
        raise ValueError(f"unexpected content block: {sorted(block)}")
    if "text" in block:
        return {"type": "text", "text": block["text"]}
    if "image" in block:
        media = block["image"]
        return {
            "type": "image",
            "base64": media["source"]["bytes"],
            "mime_type": _IMAGE_MIME_TYPES[media["format"]],
        }
    if "document" in block:
        media = block["document"]
        return {
            "type": "file",
            "base64": media["source"]["bytes"],
            "mime_type": _DOCUMENT_MIME_TYPES[media["format"]],
            # Two names for two consumers: Converse models read `name`,
            # where a dot is invalid, so it stays the wire's dot-free
            # name; OpenAI-compatible endpoints type the file by its
            # `filename` extension, so that carries the format.
            "name": media["name"],
            "filename": f"{media['name']}.{media['format']}",
        }
    media = block["video"]
    return {
        "type": "video",
        "base64": media["source"]["bytes"],
        "mime_type": _VIDEO_MIME_TYPES[media["format"]],
    }


# How one `HumanInTheLoopMiddleware` request is split into a question per
# reviewed action, and the button values of the questions it splits into.
# The id prefix is namespaced because the split has to be recognized on
# the way back with nothing but the id to go on: an id LangGraph minted
# never starts with this, and neither does one a graph author would write
# by hand.
_HITL_ID_PREFIX = "welt-io:hitl:"

# How a question for one `interrupt_mode="per_call"` approval is told from a
# plain interrupt on the way back, for the same reason.
_HITL_CALL_ID_PREFIX = "welt-io:hitl-call:"

# The widget names Welt's resume payload uses.
_OPTION_SOURCE = "option"


def decode_interrupt_responses(responses: dict) -> dict:
    """
    Decode Welt's interrupt answers into LangGraph's resume input.

    Welt resumes an interrupted run with a payload mapping each interrupt
    id to the answer a human chose in the thread and the widget it came
    from. LangGraph resumes from the answers alone — the returned dict
    feeds `Command(resume=...)` directly, answering every pending
    interrupt at once.

    The answers to a `HumanInTheLoopMiddleware` request arrive under the
    per-action ids `renderable_events` split it into, and are rejoined
    into the single `{"decisions": [...]}` the middleware resumes from, in
    action order. There the widget decides: a pressed button is one of the
    two decisions the question offered, and a submitted text field is the
    `respond` decision, carrying what was typed untouched — since what a
    typed answer means is for the agent to decide. In the middleware's
    `per_call` mode each call has an interrupt of its own, which resumes
    from one such decision under its own id.

    Args:
        responses (dict): The `interrupt_responses` value of Welt's
            payload.

    Returns:
        dict: The interrupt id to answer mapping for `Command(resume=...)`.
    """
    decoded: dict = {}
    answers_by_request: dict[str, dict[int, dict]] = {}
    for interrupt_id, answer in responses.items():
        if interrupt_id.startswith(_HITL_CALL_ID_PREFIX):
            call_id = interrupt_id.removeprefix(_HITL_CALL_ID_PREFIX)
            decoded[call_id] = _hitl_decision(answer)
            continue
        split = _split_hitl_id(interrupt_id)
        if split is None:
            decoded[interrupt_id] = answer["value"]
            continue
        request_id, index = split
        if request_id not in answers_by_request:
            answers_by_request[request_id] = {}
            # Claims the slot, so a rejoined request keeps the place its
            # first answer held in the payload's order.
            decoded[request_id] = {}
        answers_by_request[request_id][index] = answer
    for request_id, answers in answers_by_request.items():
        decoded[request_id] = {"decisions": _hitl_decisions(answers)}
    return decoded


def _split_hitl_id(interrupt_id: str) -> tuple[str, int] | None:
    """
    Split a per-action interrupt id into its request id and action index.

    The ids `renderable_events` mints for the actions of one
    `HumanInTheLoopMiddleware` request carry the adapter's prefix and the
    action's index ahead of the LangGraph interrupt id
    (`welt-io:hitl:0:<id>`), which is what tells them from the id of a
    plain interrupt on the way back.

    Args:
        interrupt_id (str): An interrupt id from Welt's resume payload.

    Returns:
        tuple[str, int] | None: The request id and the action index, or
            None when the id belongs to a plain interrupt.
    """
    if not interrupt_id.startswith(_HITL_ID_PREFIX):
        return None
    index, separator, request_id = interrupt_id[len(_HITL_ID_PREFIX) :].partition(":")
    if not separator or not request_id:
        return None
    if not index.isascii() or not index.isdecimal():
        return None
    return request_id, int(index)


def _hitl_decisions(answers: dict[int, dict]) -> list[dict]:
    """
    Rejoin one request's per-action answers into its decisions.

    The middleware matches decisions to reviewed actions by position, so
    the answers travel on in index order. Answers that leave a gap make a
    list the middleware refuses — which is where a resume that skipped a
    question belongs, rather than here.

    Args:
        answers (dict[int, dict]): One request's answers, by action index.

    Returns:
        list[dict]: The decisions, in action index order.
    """
    return [_hitl_decision(answers[index]) for index in sorted(answers)]


def _hitl_decision(answer: dict) -> dict:
    """
    Map one answer to the decision it stands for.

    A question the adapter built asks Welt for its own approve and reject
    buttons and offers the human's own words as its text field, so the
    widget Welt names settles which decision was made. Welt's buttons
    answer with `True` and `False`; a pressed button carrying anything
    else came from no question this adapter built, and rejecting is the
    direction that does not act on an answer nobody can read.

    Args:
        answer (dict): One action's answer, as Welt sent it: the `value`
            chosen and the `source` it came from.

    Returns:
        dict: The `approve` or `reject` decision the pressed button stands
            for, or the `respond` decision carrying the typed text as its
            message.
    """
    if answer["source"] != _OPTION_SOURCE:
        return {"type": "respond", "message": answer["value"]}
    if answer["value"] is True:
        return {"type": "approve"}
    return {"type": "reject"}


class OptionSpec(TypedDict):
    """One button of a structured interrupt reason."""

    value: object
    label: NotRequired[str]
    style: NotRequired[Literal["primary", "danger"]]


class DecisionSpec(TypedDict):
    """The look of the approve or reject button, which Welt words itself."""

    label: NotRequired[str]
    style: NotRequired[Literal["primary", "danger"]]


class InputSpec(TypedDict):
    """The free-text field of a structured interrupt reason."""

    label: NotRequired[str]
    multiline: NotRequired[bool]


_OPTION_KEYS = frozenset({"value", "label", "style"})
_DECISION_KEYS = frozenset({"label", "style"})
_INPUT_KEYS = frozenset({"label", "multiline"})
# A tuple rather than a set: membership compares with ==, so a list or a
# dict passed as a style is refused like any other value instead of failing
# to hash.
_STYLES = ("danger", "primary")


def interrupt_reason(
    message: str,
    options: Sequence[OptionSpec] | None = None,
    *,
    approve: DecisionSpec | None = None,
    reject: DecisionSpec | None = None,
    input: InputSpec | None = None,
) -> dict:
    """
    Build an interrupt reason that Welt renders as the specified widgets.

    Welt renders this shape as `message` followed by the widgets the
    remaining arguments ask for: the approve and reject buttons Welt words
    and values itself (`approve`, `reject`), one button per option
    (`options`), and a free-text field whose submitted text becomes the
    interrupt's response (`input`). They combine — whichever answer comes
    first, a pressed button or the submitted text, settles the question —
    and with none of them the message renders as itself and Welt's default
    buttons answer it.

    Building the reason through this helper is what makes a typo an error.
    `interrupt` takes its value as `Any`, so a dict literal handed to it
    directly is checked by nothing, and Welt's reaction to a reason it
    cannot match is its default buttons — no error, no log,
    just widgets the author did not ask for. The typed parameters here
    catch a misspelled key before the run, and the checks below catch it in
    runs where no type checker was involved.

    What is checked is the shape, not the size: Welt's own rendering caps
    (how many buttons one Slack block holds, how long a button value may
    be) are Welt's to enforce, and a copy of them here would be four copies
    to keep in step with a number only Welt knows.

    Args:
        message (str): The text Welt shows above the widgets.
        options (Sequence[OptionSpec] | None): One dict per button: a
            required `value` (any JSON value, which the interrupting tool
            receives as the response when the button is pressed), an
            optional `label` (the button text; omitted, Welt shows the
            value), and an optional `style` ("primary" or "danger").
            None omits the buttons.
        approve (DecisionSpec | None): The approve button, which the
            interrupting tool receives as `True`: an optional `label` and
            an optional `style` — `{}` takes Welt's own wording. None
            omits the button.
        reject (DecisionSpec | None): The reject button, received as
            `False`, in the same shape as `approve`.
        input (InputSpec | None): The free-text field: an optional `label`
            (the field's label) and an optional `multiline` (whether the
            field accepts multiple lines) — `{}` takes Welt's defaults for
            both. None omits the field.

    Returns:
        dict: The reason to pass to `interrupt`.

    Raises:
        TypeError: If a value is of the wrong type.
        ValueError: If a key is unknown or a required string is empty.
    """
    reason: dict = {"message": _checked_message(message)}
    if approve is not None:
        reason["approve"] = _checked_decision(approve, "approve")
    if reject is not None:
        reason["reject"] = _checked_decision(reject, "reject")
    if options is not None:
        reason["options"] = _checked_options(options)
    if input is not None:
        reason["input"] = _checked_input(input)
    return reason


def _checked_decision(spec: object, subject: str) -> dict:
    """
    Check the look of the approve or reject button.

    Args:
        spec (object): The spec the caller passed.
        subject (str): The argument's name, for the error messages.

    Returns:
        dict: The spec.

    Raises:
        TypeError: If it, or one of its values, is of the wrong type.
        ValueError: If it carries an unknown key, an empty `label`, or a
            style Welt does not render.
    """
    if not isinstance(spec, dict):
        raise TypeError(f"{subject} must be a dict, not {type(spec).__name__}")
    _refuse_unknown_keys(spec, _DECISION_KEYS, subject)
    if "label" in spec:
        label = spec.get("label")
        if not isinstance(label, str):
            raise TypeError(
                f"{subject}'s label must be a str, not {type(label).__name__}"
            )
        if not label:
            raise ValueError(f"{subject}'s label must not be empty")
    if "style" in spec and spec.get("style") not in _STYLES:
        raise ValueError(f"{subject}'s style must be one of {sorted(_STYLES)}")
    return spec


def _checked_message(message: object) -> str:
    """
    Check a reason's message.

    Args:
        message (object): The message the caller passed.

    Returns:
        str: The message.

    Raises:
        TypeError: If it is not a string.
        ValueError: If it is empty.
    """
    if not isinstance(message, str):
        raise TypeError(f"message must be a str, not {type(message).__name__}")
    if not message:
        raise ValueError("message must not be empty")
    return message


def _checked_options(options: object) -> list[dict]:
    """
    Check a reason's options.

    Args:
        options (object): The options the caller passed.

    Returns:
        list[dict]: The options, as a list.

    Raises:
        TypeError: If the options, or one of them, are of the wrong type.
        ValueError: If there are none, or one carries an unknown key or an
            empty value.
    """
    if isinstance(options, (str, bytes)) or not isinstance(options, Sequence):
        raise TypeError(f"options must be a sequence, not {type(options).__name__}")
    if not options:
        raise ValueError("options must not be empty; omit it to show no buttons")
    return [_checked_option(option) for option in options]


def _checked_option(option: object) -> dict:
    """
    Check one option of a reason.

    Args:
        option (object): The option the caller passed.

    Returns:
        dict: The option.

    Raises:
        TypeError: If it, or one of its values, is of the wrong type.
        ValueError: If it carries an unknown key, no `value`, an empty
            `label`, or a style Welt does not render.
    """
    if not isinstance(option, dict):
        raise TypeError(f"an option must be a dict, not {type(option).__name__}")
    _refuse_unknown_keys(option, _OPTION_KEYS, "an option")
    # Only presence is checked: an option's value is whatever JSON value
    # the interrupting node wants back, and nothing about it is a typo to
    # catch.
    if "value" not in option:
        raise ValueError("an option needs a value")
    # `label` and `style` are read by presence instead of by None, since a
    # key carrying None reaches Welt as a null, which Welt reads as a
    # malformed field rather than an omitted one and answers with its
    # default buttons instead.
    if "label" in option:
        label = option.get("label")
        if not isinstance(label, str):
            raise TypeError(
                f"an option's label must be a str, not {type(label).__name__}"
            )
        if not label:
            raise ValueError("an option's label must not be empty")
    if "style" in option and option.get("style") not in _STYLES:
        raise ValueError(f"an option's style must be one of {sorted(_STYLES)}")
    return option


def _checked_input(input_spec: object) -> dict:
    """
    Check a reason's free-text field.

    Args:
        input_spec (object): The field the caller passed.

    Returns:
        dict: The field.

    Raises:
        TypeError: If it, or one of its values, is of the wrong type.
        ValueError: If it carries an unknown key or an empty label.
    """
    if not isinstance(input_spec, dict):
        raise TypeError(f"input must be a dict, not {type(input_spec).__name__}")
    _refuse_unknown_keys(input_spec, _INPUT_KEYS, "input")
    if "label" in input_spec:
        label = input_spec.get("label")
        if not isinstance(label, str):
            raise TypeError(f"input's label must be a str, not {type(label).__name__}")
        if not label:
            raise ValueError("input's label must not be empty")
    if "multiline" in input_spec:
        multiline = input_spec.get("multiline")
        if not isinstance(multiline, bool):
            raise TypeError(
                f"input's multiline must be a bool, not {type(multiline).__name__}"
            )
    return input_spec


def _refuse_unknown_keys(value: dict, allowed: frozenset[str], subject: str) -> None:
    """
    Refuse keys the wire contract does not name.

    A misspelled key is the mistake worth catching: Welt drops the whole
    reason to its default rendering rather than ignoring the stray key.

    Args:
        value (dict): The dict the caller passed.
        allowed (frozenset[str]): The keys the contract names.
        subject (str): What the dict is, for the error message.

    Returns:
        None

    Raises:
        ValueError: If the dict carries a key outside `allowed`.
    """
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(
            f"{subject} carries unknown key(s): {', '.join(unknown)}"
            f" (known: {', '.join(sorted(allowed))})"
        )


async def renderable_events(
    stream: AsyncIterator, *, files_from: Collection[str] | None = None
) -> AsyncIterator[dict]:
    """
    Reduce a LangGraph stream to the events Welt renders.

    Iterates the `(mode, payload)` items of
    `astream(..., stream_mode=["messages", "updates"])` and yields the
    wire's renderable subset: text chunks (`data`), tool-use indicators
    (`current_tool_use` / `tool_result`, slimmed so tool output stays off
    the wire), files (`file` — the image, file, and video content blocks
    the model returns, or a tool named in `files_from` returned), and
    interrupts (`interrupt` — each pending interrupt's id and value, the
    value passed through unmodified as the reason since interpreting it is
    the renderer's job). Everything else is dropped, including the model
    calls LangChain's middleware makes for itself — a summary, a tool pick
    — which the stream marks as internal and which are not part of the
    reply.

    Which of the agent's files belong in the reply is the agent's call, so
    a tool's files become `file` events only when the tool is named in
    `files_from` — a tool that hands the model a file to read stays off
    the wire unless it is listed. Files the model itself returns are its
    reply, and always go. A tool message names its tool, so nothing else
    has to be passed in.

    Each event carries only what Welt reads, and an event with nothing to
    render — a text chunk the model left empty, a file with no bytes — is
    not sent at all.

    Args:
        stream (AsyncIterator): The `(mode, payload)` items of a LangGraph
            stream.
        files_from (Collection[str] | None): The names of the tools whose
            files become `file` events. None takes files from none of them.

    Yields:
        dict: The renderable wire events, in stream order.
    """
    async for item in stream:
        if not isinstance(item, tuple) or len(item) != 2:
            continue
        mode, payload = item
        if mode == "messages":
            for event in _message_events(payload, files_from):
                yield event
        elif mode == "updates":
            for event in _interrupt_events(payload):
                yield event


# LangChain marks the model calls its middleware makes for its own purposes
# — summarization, tool selection, tool emulation — with this metadata key,
# and names the key public for third-party middleware to reuse. It is
# written out rather than imported because `langchain` is not a dependency
# here: what this package reads is LangGraph's stream, and a graph can be
# built without LangChain's middleware.
_INTERNAL_CALL_METADATA_KEY = "lc_internal_call"


def _message_events(payload: object, files_from: Collection[str] | None) -> list[dict]:
    """
    Extract renderable events from a `messages` stream item.

    The payload is a `(message, metadata)` pair. Token deltas
    (AIMessageChunk) carry text — a `data` event — and the opening
    tool-call chunks — a `current_tool_use` event each. A complete
    assistant message (emitted for nodes that return one without
    streaming) carries the same as text and tool calls. Either carries a
    `file` event per file-carrying content block for models that generate
    files. A tool message becomes a `tool_result` event slimmed to the tool call
    id and status, followed by a `file` event per file-carrying content
    block the tool returned, when the tool is one the agent takes files
    from.

    A pair whose metadata marks the call as internal is a middleware's own
    model call — a summary, a tool pick — rather than part of the reply,
    and renders nothing.

    Args:
        payload (object): The `messages` payload of a stream item.
        files_from (Collection[str] | None): The names of the tools whose
            files become `file` events.

    Returns:
        list[dict]: The renderable events, in message order.
    """
    if not isinstance(payload, tuple) or len(payload) != 2:
        return []
    message, metadata = payload
    if _INTERNAL_CALL_METADATA_KEY in metadata:
        return []
    # The chunk check leads: a chunk is an AIMessage too.
    if isinstance(message, AIMessageChunk):
        return _chunk_events(message)
    if isinstance(message, AIMessage):
        return _assistant_events(message)
    if isinstance(message, ToolMessage):
        return _tool_events(message, files_from)
    return []


def _chunk_events(message: AIMessageChunk) -> list[dict]:
    """
    Extract renderable events from an assistant token delta.

    Args:
        message (AIMessageChunk): The token delta of a `messages` payload.

    Returns:
        list[dict]: A `data` event for the chunk's text and a
            `current_tool_use` event per opening tool-call chunk — the one
            carrying the call's id and name; the argument fragments that
            follow carry neither and stay off the wire — and a `file` event
            per file-carrying content block, for models that generate files.
    """
    events = _data_events(message)
    events.extend(
        event
        for chunk in message.tool_call_chunks
        if (event := _tool_use_event(chunk["name"], chunk["id"])) is not None
    )
    events.extend(_file_events(message, "the model"))
    return events


def _assistant_events(message: AIMessage) -> list[dict]:
    """
    Extract renderable events from a complete assistant message.

    Args:
        message (AIMessage): The assistant message of a `messages` payload.

    Returns:
        list[dict]: A `data` event for the message's text, a
            `current_tool_use` event per tool call, and a `file` event per
            file-carrying content block, for models that generate files.
    """
    events = _data_events(message)
    events.extend(
        event
        for call in message.tool_calls
        if (event := _tool_use_event(call["name"], call["id"])) is not None
    )
    events.extend(_file_events(message, "the model"))
    return events


def _tool_events(
    message: ToolMessage, files_from: Collection[str] | None
) -> list[dict]:
    """
    Extract renderable events from a tool message.

    The message carries the name of the tool that produced it, which is
    what `files_from` is matched against — a tool left out keeps its files
    to the model.

    Args:
        message (ToolMessage): The tool message of a `messages` payload.
        files_from (Collection[str] | None): The names of the tools whose
            files become `file` events.

    Returns:
        list[dict]: A `tool_result` event slimmed to the tool call id and
            status — so text tool output stays off the wire — followed by
            a `file` event per file-carrying content block a tool the
            agent takes files from returned.
    """
    events = [
        {
            "tool_result": {
                "toolUseId": message.tool_call_id,
                "status": message.status,
            }
        }
    ]
    name = message.name
    if files_from and name is not None and name in files_from:
        events.extend(_file_events(message, name))
    return events


def _data_events(message: BaseMessage) -> list[dict]:
    """
    Extract the `data` event of a message's text.

    Args:
        message (BaseMessage): An assistant message or token delta.

    Returns:
        list[dict]: The `data` event, or nothing for an empty text — a
            chunk the model left empty carries nothing to render.
    """
    if not message.text:
        return []
    return [{"data": message.text}]


def _tool_use_event(name: str | None, call_id: str | None) -> dict | None:
    """
    Build a `current_tool_use` event from a tool call or tool-call chunk.

    Args:
        name (str | None): The call's tool name.
        call_id (str | None): The call's id.

    Returns:
        dict | None: The `current_tool_use` event (name plus toolUseId),
            or None without both — the argument fragments of a streamed
            call carry neither.
    """
    if not name or not call_id:
        return None
    return {"current_tool_use": {"name": name, "toolUseId": call_id}}


def _file_events(message: BaseMessage, origin: str) -> list[dict]:
    """
    Build `file` events from a message's file-carrying content blocks.

    Args:
        message (BaseMessage): A message whose `content_blocks` may carry
            image, file, video, or audio blocks with base64 data.
        origin (str): What produced the message, for the log line an empty
            file leaves behind.

    Returns:
        list[dict]: One `file` event per file-carrying block, named after
            the block's kind and media type.
    """
    events: list[dict] = []
    for block in message.content_blocks:
        kind = block.get("type")
        if not isinstance(kind, str) or kind not in ("image", "file", "video", "audio"):
            continue
        # A block carries its file inline or points at it by url or id, and
        # there is nothing to upload from a pointer.
        data = block.get("base64")
        if not isinstance(data, str):
            continue
        if not data:
            # Slack refuses a zero-byte upload, and the whole reply fails
            # with it, so an empty file does not go on the wire.
            logger.warning(
                "Skipped an empty file from %s: %s", origin, _file_name(kind, block)
            )
            continue
        events.append({"file": {"name": _file_name(kind, block), "bytes": data}})
    return events


# Converse format tokens double as filename extensions, except this one.
_EXTENSION_BY_FORMAT = {"three_gp": "3gp"}

# The extension for every media type the wire's formats map to, built from
# the maps above so the two cannot drift. A media subtype is not an
# extension in general — `application/vnd.ms-excel` and `video/x-ms-wmv`
# have none in them — which is why this is keyed on the whole media type.
# Where two formats share one (mpeg and mpg), the last one named wins.
_EXTENSION_BY_MIME_TYPE = {
    mime_type: _EXTENSION_BY_FORMAT.get(format_token, format_token)
    for mapping in (_IMAGE_MIME_TYPES, _DOCUMENT_MIME_TYPES, _VIDEO_MIME_TYPES)
    for format_token, mime_type in mapping.items()
}


def _file_name(kind: str, block: Mapping) -> str:
    """
    Name a file-carrying content block for its upload.

    The block's own `name` leads when it has one — the same name the model
    sees on the document built from the block, so the reply and the thread
    call the file the same thing. Blocks without one fall back to their
    kind (`image.png`).

    Args:
        kind (str): The block's type (image, file, video, or audio).
        block (Mapping): The content block, whose `name` names the file
            and whose media type provides the extension.

    Returns:
        str: The block's name or kind, plus an extension for its media
            type — the media subtype for one the wire does not carry, or
            `bin` where that is not a usable extension either.
    """
    name = block.get("name")
    base = name if isinstance(name, str) and name else kind
    mime_type = block.get("mime_type")
    mime_type = mime_type if isinstance(mime_type, str) else ""
    extension = _EXTENSION_BY_MIME_TYPE.get(mime_type)
    if extension is None:
        _, _, subtype = mime_type.partition("/")
        extension = subtype if subtype.isalnum() and subtype.islower() else "bin"
    return f"{base}.{extension}"


def _interrupt_events(payload: object) -> list[dict]:
    """
    Serialize the pending interrupts of an `updates` stream item.

    A run that pauses for human input emits an update whose
    `__interrupt__` value carries one Interrupt per pending question. Each
    becomes an `interrupt` event — the Interrupt's id, with its value
    passed through unmodified as the reason (it is any JSON-serializable
    value by LangGraph's contract, and interpreting it is the renderer's
    job). LangGraph interrupts carry no name, and the wire's `name` slot
    goes to Welt's log only, so it stays empty. The usual node updates
    yield nothing.

    A `HumanInTheLoopMiddleware` request is the one value read rather than
    passed through, since Welt cannot render it and the middleware cannot
    resume from a plain answer; it becomes one question per reviewed
    action instead, and an approval from its `per_call` mode one question.

    Args:
        payload (object): The `updates` payload of a stream item.

    Returns:
        list[dict]: One `interrupt` event per pending interrupt, or per
            reviewed action for a `HumanInTheLoopMiddleware` request.
    """
    if not isinstance(payload, dict):
        return []
    interrupts = payload.get("__interrupt__")
    if not isinstance(interrupts, (tuple, list)):
        return []
    events = []
    for interrupt in interrupts:
        interrupt_id = getattr(interrupt, "id", None)
        if not isinstance(interrupt_id, str) or not interrupt_id:
            continue
        value = getattr(interrupt, "value", None)
        hitl_events = _hitl_events(interrupt_id, value)
        if hitl_events is not None:
            events.extend(hitl_events)
            continue
        response_schema = getattr(interrupt, "response_schema", None)
        call_event = _hitl_call_event(interrupt_id, value, response_schema)
        if call_event is not None:
            events.append(call_event)
            continue
        events.append({"interrupt": {"id": interrupt_id, "name": "", "reason": value}})
    return events


def _hitl_call_event(
    interrupt_id: str, value: object, response_schema: object
) -> dict | None:
    """
    Serialize a `per_call` `HumanInTheLoopMiddleware` approval as a question.

    In this mode each gated call raises an interrupt of its own, whose value
    is a `ToolApprovalRequest` and whose `response_schema` lists the
    decisions the tool allows. A value that is not such a request returns
    None, leaving the caller to pass it through, and so does a request
    allowing `edit` alone, as `_hitl_events` explains.

    Args:
        interrupt_id (str): The id of the interrupt carrying the request.
        value (object): The interrupt's value.
        response_schema (object): The JSON schema of the interrupt's answer.

    Returns:
        dict | None: The `interrupt` event, or None when the value is not
            a request this can translate.
    """
    if not isinstance(value, dict) or value.get("type") != "tool_approval":
        return None
    name = value.get("name")
    if not isinstance(name, str) or not name:
        return None
    reason = _hitl_reason(value, name, _allowed_decisions(response_schema))
    if reason is None:
        return None
    return {
        "interrupt": {
            "id": f"{_HITL_CALL_ID_PREFIX}{interrupt_id}",
            "name": name,
            "reason": reason,
        }
    }


def _allowed_decisions(response_schema: object) -> list:
    """
    Read the decisions a `per_call` approval allows from its answer's schema.

    Several decisions make a union discriminated on `type`, whose mapping
    names them; a single one is a plain object whose `type` is a constant.

    Args:
        response_schema (object): The JSON schema of the interrupt's answer.

    Returns:
        list: The decision types, empty when the schema names none.
    """
    if not isinstance(response_schema, dict):
        return []
    discriminator = response_schema.get("discriminator")
    if isinstance(discriminator, dict) and isinstance(
        discriminator.get("mapping"), dict
    ):
        return list(discriminator["mapping"])
    properties = response_schema.get("properties")
    decision = properties.get("type") if isinstance(properties, dict) else None
    return (
        [decision["const"]]
        if isinstance(decision, dict) and "const" in decision
        else []
    )


def _hitl_events(interrupt_id: str, value: object) -> list[dict] | None:
    """
    Serialize a `HumanInTheLoopMiddleware` request as one question each.

    The middleware bundles every gated tool call of a turn into a single
    interrupt — a `HITLRequest`, pairing the reviewed actions with the
    decisions each allows — and resumes from one decision per action, in
    the same order. One question per action is what Welt answers that
    with: a stop carries as many questions as it likes, and the ids the
    actions get here carry their index back to
    `decode_interrupt_responses`, which rejoins the answers.

    A value that is not a request of that shape returns None, leaving the
    caller to pass it through — as does a request the wire has no widgets
    for, which is one allowing `edit` alone: editing an action's arguments
    asks for a form Welt does not render.

    Args:
        interrupt_id (str): The id of the interrupt carrying the request.
        value (object): The interrupt's value.

    Returns:
        list[dict] | None: One `interrupt` event per reviewed action, or
            None when the value is not a request this can translate.
    """
    if not isinstance(value, dict):
        return None
    action_requests = value.get("action_requests")
    review_configs = value.get("review_configs")
    if not isinstance(action_requests, list) or not action_requests:
        return None
    if not isinstance(review_configs, list):
        return None
    allowed_by_action: dict[str, list] = {}
    for config in review_configs:
        if not isinstance(config, dict):
            continue
        action_name = config.get("action_name")
        allowed_decisions = config.get("allowed_decisions")
        if isinstance(action_name, str) and isinstance(allowed_decisions, list):
            allowed_by_action[action_name] = allowed_decisions
    events = []
    for index, action_request in enumerate(action_requests):
        if not isinstance(action_request, dict):
            return None
        name = action_request.get("name")
        if not isinstance(name, str) or not name:
            return None
        allowed = allowed_by_action.get(name)
        if allowed is None:
            return None
        reason = _hitl_reason(action_request, name, allowed)
        if reason is None:
            return None
        events.append(
            {
                "interrupt": {
                    "id": f"{_HITL_ID_PREFIX}{index}:{interrupt_id}",
                    "name": name,
                    "reason": reason,
                }
            }
        )
    return events


def _hitl_reason(action_request: dict, name: str, allowed: list) -> dict | None:
    """
    Build the reason that asks a human to decide on one reviewed action.

    The decisions the action allows decide the widgets, one for one:
    `approve` and `reject` ask Welt for the buttons it words and values
    itself, and `respond` — the human answering on the tool's behalf —
    becomes the free-text field, labelled here after the call it stands in
    for. `edit` is left out, having no widget in the wire. Nothing here
    words a button: what approval is called belongs to Welt, where a
    deployment can say it in its own language.

    The field is what this adapter has to word. Welt labels a field
    `Answer`, which reads the same whether the tool runs or not, and what
    typing there does — the tool never running, the text reaching the model
    as its result — is the middleware's rule, so only this side knows it.
    Naming the call in the label keeps the field distinct from one an
    author opened with `interrupt` inside a tool, where what is typed goes
    to the tool rather than around it.

    The middleware describes every action it asks about, so the
    description is the question's body; the action's name stands in for a
    request built without one.

    Args:
        action_request (dict): One reviewed action of the request.
        name (str): The action's name.
        allowed (list): The decisions the action allows.

    Returns:
        dict | None: The structured reason, or None when the allowed
            decisions leave no widget to render.
    """
    approve: DecisionSpec | None = {} if "approve" in allowed else None
    reject: DecisionSpec | None = {} if "reject" in allowed else None
    input_spec: InputSpec | None = (
        {"label": f"Answer instead of running {name}"} if "respond" in allowed else None
    )
    if approve is None and reject is None and input_spec is None:
        return None
    description = action_request.get("description")
    message = description if isinstance(description, str) and description else name
    return interrupt_reason(message, approve=approve, reject=reject, input=input_spec)


class _StreamingGraph(Protocol):
    """What `start_reply` streams: the compiled graph's streaming face.

    Importing the SDK to name the graph would say what the one member
    already says. This names it instead, and a compiled graph satisfies
    it.
    """

    def astream(
        self,
        input: dict | Command,
        config: RunnableConfig,
        *,
        stream_mode: list,
    ) -> AsyncIterator:
        """Stream the graph's reply to one input."""


def start_reply(
    agent: _StreamingGraph,
    payload: dict,
    config: RunnableConfig,
) -> AsyncIterator:
    """
    Start the stream that replies to the payload Welt sent.

    The inbound half of the wiring every deployable needs: it reads which
    envelope Welt sent — Converse-shaped `messages` for a conversation
    turn, `interrupt_responses` for the answers that resume an interrupted
    run — decodes it, and streams the graph on the result. Pass what comes
    back to `renderable_events` for the outbound half::

        stream = start_reply(agent, payload, config)
        async for event in renderable_events(stream, files_from={"create_chart"}):
            yield event

    Which thread `config` names is the caller's to decide. A conversation
    turn belongs on a fresh one, because the Slack thread is the source of
    truth for conversation history and the messages Welt sends carry it
    whole — letting the checkpointer stack turns into its own history
    would double the conversation. A resume belongs on the thread the
    interrupted run stopped in, which the caller kept — under the
    interrupt ids Welt sends back, or however else suits the agent.
    Nothing is held here.

    Args:
        agent (CompiledStateGraph): The compiled graph to stream.
            Interrupts need it compiled with a checkpointer — LangGraph's
            own requirement, since pausing and resuming run through
            checkpoints, even though the conversation history lives in
            Slack; nothing here checks it.
        payload (dict): The invocation payload, carrying one of the two
            envelopes. What Welt sends is taken as correct, so a payload
            carrying neither is Welt's bug, and the KeyError it raises is
            reported as an `error` event by the AgentCore Runtime SDK.
        config (RunnableConfig): The thread to stream on.

    Returns:
        AsyncIterator: The graph's raw stream, for `renderable_events` to
            reduce.
    """
    graph_input: dict | Command
    if "interrupt_responses" in payload:
        graph_input = Command(
            resume=decode_interrupt_responses(payload["interrupt_responses"])
        )
    else:
        graph_input = {"messages": decode_messages(payload["messages"])}
    return agent.astream(graph_input, config, stream_mode=["messages", "updates"])

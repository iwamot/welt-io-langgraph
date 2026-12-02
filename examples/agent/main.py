"""A small AgentCore agent that Welt can drive.

Receives Welt's payload, feeds it to a LangGraph agent, and streams back
the renderable subset of its `astream` items — the AgentCore Runtime SDK
emits each one as SSE, which Welt (https://github.com/iwamot/welt)
renders into Slack. `start_reply` reads which
envelope Welt sent (a conversation turn, or the answers that resume an
interrupted run) and streams the graph on it; keeping an interrupted
run's thread in S3 until its answers arrive is this file's, below.

This example is a standalone deployable; Welt drives it only through the
JSON wire contract, which welt-io-langgraph adapts in both directions.
"""

import asyncio
import json
import os
from base64 import b64decode, b64encode
from collections import defaultdict
from collections.abc import AsyncIterator, Mapping
from datetime import UTC, datetime
from uuid import uuid4

import boto3
from bedrock_agentcore.runtime import BedrockAgentCoreApp
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware, InterruptOnConfig
from langchain.agents.middleware.types import AgentState
from langchain.tools import tool
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import ToolCall
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.func import task
from langgraph.runtime import Runtime
from langgraph.types import interrupt

from welt_io_langgraph import interrupt_reason, renderable_events, start_reply

app = BedrockAgentCoreApp()


@tool
def current_time() -> str:
    """
    Get the current date and time.

    Returns:
        str: The current UTC time in ISO 8601 format.
    """
    return datetime.now(UTC).isoformat()


def _document_name(stem: str) -> str:
    """
    Name a document apart from every other document of the run.

    Converse rejects a request whose messages carry two documents under one
    name, and the tool that returns a document is the only one placed to
    keep it apart — it cannot know what the rest of the run named theirs,
    so it pays the going price of a random tail. The name is the model's
    handle on the document, and the filename Welt uploads it under.

    Args:
        stem (str): The readable part of the name.

    Returns:
        str: The stem, tailed apart from the run's other documents.
    """
    return f"{stem}-{uuid4().hex[:8]}"


@tool
def create_sample_file() -> list[dict]:
    """
    Create a small sample CSV file.

    Returns:
        list[dict]: The outcome, the file carried as a content block —
            which reaches the model, and the Slack thread because the
            entrypoint takes files from this tool.
    """
    name = _document_name("sample")
    csv = b"fruit,count\napple,3\nbanana,5\n"
    return [
        {"type": "text", "text": f"Created {name}.csv."},
        {
            "type": "file",
            # `name` is what Converse and the Slack upload use (dots are
            # invalid there); `filename` is what OpenAI-compatible
            # endpoints type the file by, so it carries the extension.
            "name": name,
            "filename": f"{name}.csv",
            "mime_type": "text/csv",
            "base64": b64encode(csv).decode("ascii"),
        },
    ]


@tool
def sample_dangerous_action(action: str) -> str:
    """
    Pretend to run a dangerous or irreversible action the user asked for.

    A sample of approval from outside the tool: the middleware below names
    this tool in `interrupt_on`, so the run pauses for an answer in the
    Slack thread before this body starts. Nothing here knows about the
    approval — which is what lets a tool the agent did not write, from a
    library or an MCP server, be gated the same way. Nothing is actually
    executed.

    Args:
        action (str): The action to pretend to run.

    Returns:
        str: The outcome of the action.
    """
    return f"Ran: {action}. Completed successfully (simulated by this demo tool)."


def _approval_description(
    tool_call: ToolCall, state: AgentState, runtime: Runtime
) -> str:
    """
    Write the body of the question the middleware asks about one call.

    Without this the middleware writes its own — the tool's name and its
    arguments as Python renders a dict — since it knows nothing about
    Slack. The question is the human's whole view of what they are
    approving, so it is worth writing: the arguments as JSON in a code
    block read the way the rest of the thread does.

    Args:
        tool_call (ToolCall): The call awaiting approval.
        state (AgentState): The agent state, unused here.
        runtime (Runtime): The runtime, unused here.

    Returns:
        str: The markdown Welt shows above the widgets.
    """
    arguments = json.dumps(tool_call["args"], indent=2, ensure_ascii=False)
    return f"May I run `{tool_call['name']}`?\n```\n{arguments}\n```"


@task
def _drafted_report(topic: str) -> str:
    """
    Draft the report body once per run.

    A task rather than a plain function: LangGraph re-executes an
    interrupted tool from its start on resume, but a completed task is
    not re-executed — its saved result is reused. Drafting is the kind
    of work that must not run twice: a redraft (timestamped here to make
    that visible) would silently publish something other than what the
    human approved.

    Args:
        topic (str): The report topic.

    Returns:
        str: The draft report body.
    """
    drafted_at = datetime.now(UTC).isoformat()
    return (
        f"# {topic}\n\nEverything about {topic} is going well.\n\n"
        f"_Drafted at {drafted_at}._\n"
    )


@tool
def sample_draft_report(topic: str) -> str | list[dict]:
    """
    Draft a small report on a topic and ask whether to publish it.

    A sample of work before an interrupt: the draft is written first,
    then the run pauses to show it for the publish decision. Approval
    returns the approved draft as a markdown file.

    Args:
        topic (str): The report topic.

    Returns:
        str | list[dict]: The outcome, the approved draft carried as a
            content block.
    """
    draft = _drafted_report(topic).result()
    answer = interrupt(
        interrupt_reason(
            f"May I publish this draft?\n\n```\n{draft}```",
            [
                {"value": "Publish", "style": "primary"},
                {"value": "Discard"},
            ],
            input={"label": "Or type your answer"},
        )
    )
    if answer == "Publish":
        name = _document_name("report")
        return [
            {
                "type": "text",
                "text": (
                    "The user answered the publish question in the thread by"
                    f" pressing Publish, so this draft is already published"
                    f" there as {name}.md. The publish flow is complete;"
                    " nothing is left to approve."
                ),
            },
            {
                "type": "file",
                # `name` for Converse and the Slack upload, `filename` with
                # the extension for OpenAI-compatible endpoints — as in
                # create_sample_file.
                "name": name,
                "filename": f"{name}.md",
                "mime_type": "text/markdown",
                "base64": b64encode(draft.encode()).decode("ascii"),
            },
        ]
    if answer == "Discard":
        return "The user discarded the draft; nothing was published."
    return f"The draft was not published. The user answered: {answer}"


# The tools whose files belong in the Slack thread. A tool left out keeps
# its files to the model — this agent has none, but an agent that reads
# documents for the model would.
_FILES_FROM = {"create_sample_file", "sample_draft_report"}

# The model is the one place that decides which Bedrock endpoint, API, and
# region the agent talks to; nothing else in this file depends on that choice.
# ChatBedrockConverse speaks Converse to bedrock-runtime, so MODEL_ID takes
# any Converse model there. BEDROCK_REGION sends the model calls to a region
# of their own; unset, they go where the AWS SDK resolves one. An empty value
# means unset, like Welt's own variables.
_model_id = os.environ.get("MODEL_ID") or "global.anthropic.claude-sonnet-4-6"
_region = os.environ.get("BEDROCK_REGION") or None
model = ChatBedrockConverse(model_id=_model_id, region_name=_region)
# For bedrock-mantle, Bedrock's OpenAI-compatible endpoint, swap in the
# Mantle model from `langchain-aws[openai]` instead — short-term keys are
# derived from your AWS credentials (or set AWS_BEARER_TOKEN_BEDROCK).
# `base_url` pins the `/openai/v1` base path that `xai.grok-4.*` sits on;
# models served on `/v1` (`openai.gpt-oss-*`, ...) drop it for the default.
# An explicit `base_url` carries the region, so it needs one resolved here:
# from langchain_aws import ChatOpenAIMantle
# _mantle_region = (
#     _region
#     or os.environ.get("AWS_REGION")
#     or os.environ.get("AWS_DEFAULT_REGION")
# )
# model = ChatOpenAIMantle(
#     model=_model_id,
#     use_responses_api=True,
#     base_url=f"https://bedrock-mantle.{_mantle_region}.api.aws/openai/v1",
# )

_checkpointer = InMemorySaver()

# What the model is told about the thread it replies in. Welt puts each
# person's name in front of their message, and a model told nothing about it
# may start its own reply with a name too. A request from outside Slack comes
# with no name and is not posted, so the model is told how to recognize one
# and whom its reply is for.
SYSTEM_PROMPT = (
    "You are a team assistant taking part in Slack conversations. Several people may write in a thread, and the whole thread is the conversation.\n\n"
    'Each message from a person in the thread starts with the writer\'s name, like "@name: ", so that you can tell who said what and whom you are answering. A mention inside a message names someone the same way, as "@name". Your own turns carry no name. Whatever you write is posted under your name, so your replies need no "@name: " prefix of their own.\n\n'
    "Some requests come from outside Slack instead: a scheduled job, an alert, or another system sends you one. Such a request arrives as the last message, shaped like a person's message but with no name, because it came from outside Slack. Just before it is its opening post: the sender's title in bold, or the request text itself when there is no title. That post appears as your own turn because it was posted under your name, but you did not write it. Usually that post starts a new thread, but it can also come partway through an existing one.\n\n"
    "The sender is a system and never sees what you write, so there is no way to ask it anything; carry the request out as far as you can with what you have. The request message itself is never posted to Slack: people in the channel see only the opening post, and when you are called again later in this thread, the request message will be gone, while the opening post stays as your own turn. Whatever the request asks for, what you write goes to the thread: write it for the people who read it, and include what they need to understand your reply without the request message. If people reply in the thread afterwards, answer them as you would anyone else.\n\n"
    "Your replies are shown in Slack as Markdown, so the headings, lists, tables, and code blocks you write render as formatting."
)


agent = create_agent(
    model=model,
    system_prompt=SYSTEM_PROMPT,
    tools=[
        current_time,
        create_sample_file,
        sample_dangerous_action,
        sample_draft_report,
    ],
    # Approval by declaration: a tool named here pauses before it runs,
    # and the decisions it allows become the widgets Welt renders —
    # `approve` and `reject` as buttons, `respond` as a free-text field
    # whose text is returned to the model in place of the tool's own
    # result. `edit` is left out: rewriting an action's arguments asks for
    # a form the wire has no shape for.
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "sample_dangerous_action": InterruptOnConfig(
                    allowed_decisions=["approve", "reject", "respond"],
                    description=_approval_description,
                )
            }
        )
    ],
    # Interrupts pause and resume through checkpoints, so a checkpointer
    # is required even though the conversation history lives in Slack. It
    # holds a thread only while a run is on it; a stopped run's thread is
    # kept in S3, below.
    checkpointer=_checkpointer,
)


# The threads whose runs stopped for human input are kept in this bucket,
# one object per interrupt they raised, under `interrupted/<interrupt
# id>.json` — Welt sends those ids back when the buttons are answered. The
# answers may arrive at another process than the one that stopped:
# AgentCore Runtime recycles a session's microVM, and Lambda keeps no
# request on the environment of the one before it. A lifecycle rule on the
# prefix clears the runs nobody answered. The calls are boto3's, which
# block, so they run on a thread: one process serves several requests on
# its event loop.
_bucket = os.environ["SESSION_BUCKET"]
_s3 = boto3.client("s3")


def _held_key(interrupt_id: str) -> str:
    return f"interrupted/{interrupt_id}.json"


async def _hold(thread_id: str, interrupt_ids: list[str]) -> None:
    """
    Keep a stopped run's thread until its interrupts are answered.

    The thread's checkpoints, with the writes still pending on them, are
    serialized by the checkpointer's own serializer, which also carries the
    results of the tasks that completed before the stop, such as the
    report draft. Every id of the stop gets the same object, since the
    answers name any of them.

    Args:
        thread_id (str): The thread the run stopped on.
        interrupt_ids (list[str]): The ids of the interrupts it raised.
    """
    checkpoints = [
        {
            "config": held.config,
            "parent_config": held.parent_config,
            "checkpoint": held.checkpoint,
            "metadata": held.metadata,
            "pending_writes": held.pending_writes or [],
        }
        async for held in _checkpointer.alist(
            RunnableConfig(configurable={"thread_id": thread_id})
        )
    ]
    kind, data = _checkpointer.serde.dumps_typed(checkpoints)
    body = json.dumps(
        {
            "interrupt_ids": interrupt_ids,
            "thread_id": thread_id,
            "kind": kind,
            "data": b64encode(data).decode(),
        }
    )

    def put() -> None:
        for interrupt_id in interrupt_ids:
            _s3.put_object(Bucket=_bucket, Key=_held_key(interrupt_id), Body=body)

    await asyncio.to_thread(put)


def _held(interrupt_id: str) -> dict | None:
    try:
        held = _s3.get_object(Bucket=_bucket, Key=_held_key(interrupt_id))
    except _s3.exceptions.NoSuchKey:
        return None
    return json.loads(held["Body"].read())


def _release(interrupt_ids: list[str]) -> None:
    for interrupt_id in interrupt_ids:
        _s3.delete_object(Bucket=_bucket, Key=_held_key(interrupt_id))


async def _restore(held: dict) -> None:
    """
    Put a held thread's checkpoints back into the checkpointer.

    The checkpoints are listed newest first, and each is stored after its
    parent, so they go back oldest first, each with its pending writes.

    Args:
        held (dict): The object `_hold` wrote.
    """
    checkpoints = _checkpointer.serde.loads_typed(
        (held["kind"], b64decode(held["data"]))
    )
    for checkpoint in reversed(checkpoints):
        configurable = checkpoint["config"]["configurable"]
        target = checkpoint["parent_config"] or RunnableConfig(
            configurable={k: v for k, v in configurable.items() if k != "checkpoint_id"}
        )
        stored = await _checkpointer.aput(
            target,
            checkpoint["checkpoint"],
            checkpoint["metadata"],
            checkpoint["checkpoint"]["channel_versions"],
        )
        by_task: dict[str, list[tuple[str, object]]] = defaultdict(list)
        for task_id, channel, value in checkpoint["pending_writes"]:
            by_task[task_id].append((channel, value))
        for task_id, writes in by_task.items():
            await _checkpointer.aput_writes(stored, writes, task_id)


async def _resumed(answers: Mapping[str, object]) -> RunnableConfig:
    """
    Take the held thread the answered interrupts belong to.

    A stop's questions are answered together, so every id in one payload
    names the same thread, and the whole stop is dropped here. An answered
    id no longer held means the run was answered already or cleared, and
    there is nothing to resume.

    Args:
        answers (Mapping[str, object]): Welt's `interrupt_responses`,
            keyed by interrupt id.

    Returns:
        RunnableConfig: The thread that resumes the answers.

    Raises:
        RuntimeError: If no answered id is held.
    """
    for answered in answers:
        held = await asyncio.to_thread(_held, answered)
        if held is None:
            continue
        await _restore(held)
        await asyncio.to_thread(_release, held["interrupt_ids"])
        return RunnableConfig(configurable={"thread_id": held["thread_id"]})
    raise RuntimeError("No interrupted run to resume in this session.")


@app.entrypoint
async def invoke(payload: dict) -> AsyncIterator[dict]:
    """
    Stream a reply to the conversation or approval answers Welt sent.

    Args:
        payload (dict): Welt's invocation payload.

    Yields:
        dict: The events Welt renders.
    """
    # Key presence tells the envelopes apart, as `start_reply` reads it.
    if "interrupt_responses" in payload:
        config = await _resumed(payload["interrupt_responses"])
    else:
        # A fresh thread per turn: Welt sends the whole Slack thread every
        # time, so letting the checkpointer stack turns into its own
        # history would double the conversation.
        config = RunnableConfig(configurable={"thread_id": uuid4().hex})

    thread_id = config["configurable"]["thread_id"]
    stream = start_reply(agent, payload, config)
    interrupt_ids: list[str] = []
    try:
        async for event in renderable_events(stream, files_from=_FILES_FROM):
            raised = event.get("interrupt")
            if raised is not None:
                interrupt_ids.append(raised["id"])
            yield event
        if interrupt_ids:
            # The run stopped here; this thread is what resumes it.
            await _hold(thread_id, interrupt_ids)
    finally:
        # The thread is held in S3 if anything resumes it, so this
        # process keeps none of it past the request.
        await _checkpointer.adelete_thread(thread_id)


if __name__ == "__main__":
    app.run()

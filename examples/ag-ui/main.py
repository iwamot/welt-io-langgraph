"""A small agent that speaks AG-UI, for Welt to drive without an adapter.

ag-ui-langgraph serves a LangGraph agent over AG-UI, which Welt
(https://github.com/iwamot/welt) speaks with `AGENT_PROTOCOL=ag-ui`. Nothing
here is from welt-io-langgraph; what is for Welt is the `welt.file` event that
puts a file in the Slack thread.
"""

import os
from base64 import b64encode
from collections.abc import AsyncGenerator
from datetime import UTC, datetime

import uvicorn
from ag_ui.core import RunAgentInput
from ag_ui_langgraph import LangGraphAgent, add_langgraph_fastapi_endpoint
from ag_ui_langgraph.agent import ProcessedEvents
from fastapi import FastAPI
from langchain.agents import create_agent
from langchain_aws import ChatBedrockConverse
from langchain_core.callbacks import adispatch_custom_event
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt
from langgraph_checkpoint_aws import DynamoDBSaver

_model_id = os.environ.get("MODEL_ID") or "global.anthropic.claude-sonnet-4-6"
_region = os.environ.get("BEDROCK_REGION") or None
# Where the checkpoints are kept; in memory when the table is unset.
_table = os.environ.get("CHECKPOINT_TABLE") or None
_bucket = os.environ.get("CHECKPOINT_BUCKET") or None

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


@tool
def current_time() -> str:
    """Get the current UTC date and time in ISO 8601 format."""
    return datetime.now(UTC).isoformat()


@tool
async def create_sample_file(config: RunnableConfig) -> str:
    """Create a small sample CSV file, which the user is given."""
    data = "fruit,count\napple,3\nbanana,5\n"
    # AG-UI has no event for a file an agent hands over, so Welt reads one
    # from a CUSTOM event of this name.
    await adispatch_custom_event(
        "welt.file",
        {"name": "sample.csv", "bytes": b64encode(data.encode()).decode()},
        config=config,
    )
    return data


@tool
def sample_dangerous_action(action: str) -> str:
    """Pretend to run a dangerous or irreversible action the user asked for."""
    # `message` and `responseSchema` become the interrupt's own in AG-UI, and
    # Welt shows this schema as Approve and Reject.
    answer = interrupt(
        {
            "message": f"May I run this dangerous action? {action}",
            "responseSchema": {
                "type": "object",
                "properties": {"approved": {"type": "boolean"}},
                "required": ["approved"],
            },
        }
    )
    # Compared rather than tested: a cancelled interrupt answers with a
    # mapping too, which is no approval.
    if answer == {"approved": True}:
        return f"Ran: {action}. Completed successfully (simulated by this demo tool)."
    return "The action was not approved, so it was not run."


def build_checkpointer() -> BaseCheckpointSaver[str]:
    """
    Choose where a run that waits for approval is kept to be resumed from.

    Returns:
        BaseCheckpointSaver[str]: The table if one is named, or else memory.
    """
    if _table is None:
        return InMemorySaver()
    return DynamoDBSaver(
        _table,
        ttl_seconds=7 * 24 * 60 * 60,
        # An item holds up to 400 KB, which an attached file can exceed.
        s3_offload_config={"bucket_name": _bucket} if _bucket else None,
        # The state is read back as soon as a run stops, to find its interrupt.
        consistent_read=True,
    )


checkpointer = build_checkpointer()
graph = create_agent(
    # Streamed whatever the model: langchain-aws does not stream the ones it
    # does not know to support tools while streaming.
    ChatBedrockConverse(model=_model_id, region_name=_region, disable_streaming=False),
    tools=[current_time, create_sample_file, sample_dangerous_action],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer,
)


class ExampleAgent(LangGraphAgent):
    """An agent that keeps a thread only while it waits for approval."""

    async def run(self, input: RunAgentInput) -> AsyncGenerator[ProcessedEvents, None]:
        """
        Run a turn, and drop its thread unless it stopped for approval.

        Welt sends the whole conversation on a new thread every turn, and comes
        back to a thread only with an answer.

        Args:
            input (RunAgentInput): The run.

        Yields:
            ProcessedEvents: The run's AG-UI events.
        """
        async for event in super().run(input):
            yield event
        state = await self.graph.aget_state(
            {"configurable": {"thread_id": input.thread_id}}
        )
        if not state.interrupts:
            await checkpointer.adelete_thread(input.thread_id)


app = FastAPI()
add_langgraph_fastapi_endpoint(
    app,
    # Without the outcome, an interrupt reaches Welt as a run that just ended.
    ExampleAgent(name="welt_example", graph=graph, emit_interrupt_outcome=True),
    "/invocations",
)


@app.get("/ping")
def ping() -> dict[str, str]:
    """
    Tell AgentCore Runtime that the agent is up.

    Returns:
        dict[str, str]: The status, in the wording Runtime reads.
    """
    return {"status": "Healthy"}


if __name__ == "__main__":
    # AgentCore Runtime reaches the container from outside it, on port 8080.
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=8080)

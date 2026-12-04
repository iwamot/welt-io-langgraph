# AG-UI Agent

A LangGraph agent that speaks [AG-UI](https://docs.ag-ui.com), served by [ag-ui-langgraph](https://pypi.org/project/ag-ui-langgraph/). Welt talks to it without an adapter, so this example does not use welt-io-langgraph. See Welt's [Agents That Speak AG-UI](https://github.com/iwamot/welt/blob/v0.12.0/docs/ag-ui.md).

It can tell the time, put a file in the thread, and ask for approval before an action runs.

## Run Locally

Download the single-file agent and start it with [uv](https://docs.astral.sh/uv/):

```sh
curl -O https://raw.githubusercontent.com/iwamot/welt-io-langgraph/main/examples/ag-ui/main.py
uv run --with ag-ui-langgraph --with fastapi --with langchain --with langchain-aws \
  --with langgraph-checkpoint-aws --with uvicorn --with "botocore[crt]" main.py
```

The server listens on port 8080. Connect Welt using its [local Quick Start](https://github.com/iwamot/welt/tree/v0.12.0#quick-start), with `AGENT_PROTOCOL=ag-ui` in Welt's environment. AWS credentials are resolved through the standard SDK chain; `botocore[crt]` supports credentials from `aws login`.

`MODEL_ID` defaults to `global.anthropic.claude-sonnet-4-6`. `BEDROCK_REGION` selects the model's region; unset, it follows the AWS SDK's normal region resolution. Enable access to the selected model in Amazon Bedrock.

Ask "Give me a sample file" for a file, and "Run a dangerous action: restart staging" for the approval buttons.

## Approvals

The agent drops a thread when its run ends, unless the run waits for approval. The checkpointer holds that one in memory, so an approval is lost when the process exits or AgentCore Runtime recycles the session. Name a DynamoDB table in `CHECKPOINT_TABLE` to keep it there instead, with the `DynamoDBSaver` of [langgraph-checkpoint-aws](https://pypi.org/project/langgraph-checkpoint-aws/). On-demand billing charges only for what is read, written, and stored, and what nobody answers expires after a week:

```sh
aws dynamodb create-table --table-name '<table>' --billing-mode PAY_PER_REQUEST \
  --attribute-definitions AttributeName=PK,AttributeType=S AttributeName=SK,AttributeType=S \
  --key-schema AttributeName=PK,KeyType=HASH AttributeName=SK,KeyType=RANGE
aws dynamodb wait table-exists --table-name '<table>'
aws dynamodb update-time-to-live --table-name '<table>' \
  --time-to-live-specification Enabled=true,AttributeName=ttl
```

A DynamoDB item holds up to 400 KB, so a turn with a larger file attached fails. Name an S3 bucket in `CHECKPOINT_BUCKET` as well to have the saver put what is large there.

The table and the bucket are looked up in the AWS SDK's default region. The permissions the agent needs are in the saver's [README](https://github.com/langchain-ai/langchain-aws/tree/main/libs/langgraph-checkpoint-aws/langgraph_checkpoint_aws/checkpoint/dynamodb#iam-permissions).

## Deploy

For AgentCore Runtime, set `HOST=0.0.0.0` and the runtime's protocol to `AGUI`, as in [Deploy AG-UI servers in AgentCore Runtime](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-agui.html).

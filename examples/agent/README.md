# Example Agent

The example agent for [Welt](https://github.com/iwamot/welt): the smallest complete agent that exercises the wire in both directions through welt-io-langgraph.

## Stack

| Package | Role |
|---------|------|
| [Bedrock AgentCore SDK](https://github.com/aws/bedrock-agentcore-sdk-python) | Serves the endpoint |
| [LangChain / LangGraph](https://docs.langchain.com/oss/python/langchain/agents) | Runs the model and the tools (`create_agent`) |
| [langchain-aws](https://github.com/langchain-ai/langchain-aws) | Provides the Bedrock Converse chat model |
| welt-io-langgraph | Adapts the wire to Welt |

## Run Locally

The agent runs on your machine as-is — the AgentCore SDK serves the same HTTP surface locally, on port 8080, that AgentCore Runtime serves in the cloud, and [Welt's local mode](https://github.com/iwamot/welt/tree/v0.12.0#quick-start) invokes it there.

The agent keeps a run that stops for approval in an S3 bucket until its buttons are answered, so that the answer can resume it in whichever process receives it. [Create the session bucket](#create-the-session-bucket) first, then fetch the agent and run it with [uv](https://docs.astral.sh/uv/), naming the bucket in `SESSION_BUCKET`:

```sh
curl -O https://raw.githubusercontent.com/iwamot/welt-io-langgraph/main/examples/agent/main.py
SESSION_BUCKET='<session-bucket>' uv run --with bedrock-agentcore \
  --with langchain --with langchain-aws --with langgraph \
  --with welt-io-langgraph --with "botocore[crt]" main.py
```

The process needs AWS credentials the standard SDK way — environment variables, `AWS_PROFILE`, an SSO session, `aws login` (which is why `botocore[crt]` is included) — because the model runs on Amazon Bedrock, and the bucket is in S3.

`MODEL_ID` takes any Converse model with access enabled in the Amazon Bedrock console; unset, the agent uses `global.anthropic.claude-sonnet-4-6`. The model is built in one place near the top of `main.py`: `ChatBedrockConverse`, which speaks Converse to bedrock-runtime. A commented-out block next to it swaps in `ChatOpenAIMantle` from `langchain-aws[openai]`, which speaks the Responses API to bedrock-mantle, Bedrock's OpenAI-compatible endpoint, instead.

`BEDROCK_REGION` sends the model calls to a region of their own — useful locally, when the model access you want is not where your credentials point. Unset, langchain-aws resolves one: `AWS_REGION`, then `AWS_DEFAULT_REGION`, then the profile's own `region`. Nothing names a fallback, so the client fails to build when none of them do.

## Create the Session Bucket

Create a bucket for the runs that wait for approval, and let S3 remove the ones nobody answers after a week:

```sh
aws s3 mb 's3://<session-bucket>' --region '<region>'
aws s3api put-bucket-lifecycle-configuration --bucket '<session-bucket>' \
  --lifecycle-configuration '{"Rules":[{"ID":"expire-interrupted","Filter":{"Prefix":"interrupted/"},"Status":"Enabled","Expiration":{"Days":7}}]}'
```

The agent reads and writes objects under `interrupted/` only. It may also look for a run that is no longer there, after a second press or a week's silence, and S3 reports that as missing rather than forbidden only to a role that may list the bucket. Save this policy as `session-policy.json`; the deploy steps below attach it to the agent's role:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
      "Resource": "arn:aws:s3:::<session-bucket>/interrupted/*"
    },
    {
      "Effect": "Allow",
      "Action": "s3:ListBucket",
      "Resource": "arn:aws:s3:::<session-bucket>"
    }
  ]
}
```

## Deploy to AgentCore Runtime

Deploy with the [AgentCore CLI](https://github.com/aws/agentcore-cli):

```sh
agentcore create --name WeltExample
cd WeltExample
agentcore add runtime --name WeltExample --language python \
  --environment-variables '{"SESSION_BUCKET":"<session-bucket>"}'

curl -o app/WeltExample/main.py https://raw.githubusercontent.com/iwamot/welt-io-langgraph/main/examples/agent/main.py

# welt-io-langgraph's floor; left out, uv takes the local Python's, which may be newer than AgentCore runs
uv init --bare --python 3.12 app/WeltExample
uv add --project app/WeltExample bedrock-agentcore aws-opentelemetry-distro "langchain>=1" langchain-aws welt-io-langgraph

agentcore deploy
```

Then let the runtime's role use the bucket. `agentcore status --json` reports the agent runtime ARN; use the ID after `runtime/` in it as `<runtime-id>`, and its region as `<runtime-region>`:

```sh
role=$(aws bedrock-agentcore-control get-agent-runtime --region '<runtime-region>' \
  --agent-runtime-id '<runtime-id>' --query roleArn --output text)
aws iam put-role-policy --role-name "${role##*/}" \
  --policy-name welt-session-bucket --policy-document file://session-policy.json
```

The agent defaults to `global.anthropic.claude-sonnet-4-6`, so enable access for it in the Amazon Bedrock console, in the region you deployed to, or point the `MODEL_ID` environment variable at another Converse model — and `BEDROCK_REGION` at another region, to leave the model access where it already is. Both go in the `--environment-variables` JSON object on `agentcore add runtime`, next to `SESSION_BUCKET`. `agentcore status` reports the agent runtime ARN: Welt's `AGENT_ARN` points at it.

### Verify the Deployment

Display the deployed Runtime ARN:

```sh
agentcore status --json
```

Use the ID after `runtime/` in that ARN as `<runtime-id>`, and its region as `<runtime-region>`. Invoke the agent directly with AgentCore CLI v1:

```sh
agentcore runtime invoke \
  --region '<runtime-region>' \
  --id '<runtime-id>' \
  --session-id manual-check-0000000000000000000000 \
  --content-type application/json \
  --accept text/event-stream \
  --payload '{"messages":[{"role":"user","content":[{"text":"Say hello in one sentence."}]}]}' \
  --json
```

This sends the same `messages` envelope Welt uses, exercising the deployed agent and adapter before connecting Slack. Look for the reply text in the response body's SSE `data:` lines, where each JSON event's `data` field carries a text chunk. The invoke command also works outside the AgentCore project directory.

### Remove the Deployment

Take the bucket policy off the runtime's role, then take the runtime out of the project and deploy the empty project, which deletes the CloudFormation stack, `AgentCore-WeltExample-default`:

```sh
aws iam delete-role-policy --role-name "${role##*/}" --policy-name welt-session-bucket
agentcore remove runtime --name WeltExample
agentcore deploy --yes
```

## AWS Lambda Web Functions

The agent does not run on [Lambda Web Functions](https://docs.aws.amazon.com/lambda/latest/dg/web-functions.html) yet. Python on Web Functions is `python3.15` on arm64, on Amazon Linux 2023 with glibc 2.34, and `orjson` publishes its Python 3.15 wheels for `manylinux_2_39` alone, which needs glibc 2.39. `langgraph` imports `orjson` as it loads, through `langgraph_sdk`, so `create_agent` cannot be imported without it. Left to resolve on its own, a build for that platform picks a pre-1.0 `langchain` that has no `create_agent`.

The agent deploys the way the [Strands example](https://github.com/iwamot/welt-io-strands/tree/main/examples/agent#deploy-to-aws-lambda-web-functions) does once one of these holds: `orjson` publishes a Python 3.15 arm64 wheel for glibc 2.34, Web Functions run Python on glibc 2.39 or later, or `langgraph` loads without `orjson`. `zstandard`, which `langsmith` also asks for and which has no Python 3.15 arm64 wheel either, is not in the way: `langsmith` runs without it, so a build can leave it out with `uv pip install --excludes`.

## Tools

- `current_time` — the minimal tool: plain text streaming, nothing else. Ask "what time is it?" to see tool use in the thread.
- `create_sample_file` — writes a small CSV and returns it as a content block, which the model reads and Welt uploads to the thread. Its name carries a random tail (`sample-3f2a1b9c.csv`) because a document's name has to be unique across the run. Ask it for a sample file.
- `sample_dangerous_action` — a pretend dangerous action (no side effects, no extra AWS permissions) gated by `HumanInTheLoopMiddleware`: the tool itself carries no interrupt code, and the run pauses before its body starts. Welt renders **Approve** / **Reject** buttons plus a free-text field labelled **Answer instead of running sample_dangerous_action** in the Slack thread, and whichever answer comes first resumes the run — a press decides whether the tool runs, while typed text answers on the tool's behalf without running it. Ask "deploy to prod", then press a button or type something like "not now". See [Welt's Interrupts doc](https://github.com/iwamot/welt/blob/v0.12.0/docs/interrupts.md) for the round trip.
- `sample_draft_report` — drafts a small report, pauses to show the draft for approval, and on approval returns it as a markdown file (`report-8f3a2c1d.md`, tailed for the same reason). The draft-then-ask order is the LangGraph interrupt pitfall: an interrupted tool re-executes from its start on resume, so the drafting runs inside a [LangGraph task](https://docs.langchain.com/oss/python/langgraph/functional-api#task) — its saved result is reused, keeping the published file identical to the approved draft (the draft is timestamped, so a silent redraft would show). Ask "draft a report about apples", then answer the buttons.

The two that produce files are named in the entrypoint's `files_from` — that is what puts their files in the thread, and a tool left out of it would hand its files to the model alone.

## Optional: file input

The agent can also read files uploaded to Slack — disabled by default. To try it, set in Welt's `.env`:

```sh
FILE_INPUT_MODALITIES=image,document
```

These two are what the default model (Anthropic Claude) accepts; `video` needs a model that takes video input — see [Welt's Files doc](https://github.com/iwamot/welt/blob/v0.12.0/docs/files.md).

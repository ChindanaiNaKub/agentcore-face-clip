# Use external model inference on AgentCore Runtime

The demo needs model-driven tool selection, but the AWS account has zero Bedrock model inference quota and AWS Support declined the increase. We will use a tool-capable model through OpenRouter, subject to team approval, and run the agent in AgentCore Runtime. This lets us demonstrate a multi-turn agent on the existing deployment without waiting for model access.

The external model receives user text and opaque candidate track labels. Images, video, and candidate previews stay with the AWS-hosted app and its client. The Runtime session keeps the active clip reference and its candidate track IDs. The app validates the user's selection against those IDs before invoking the swap. After session expiry, the user starts with a fresh analysis.

The demo uses CloudWatch to show the analysis and swap tool calls. The OpenRouter integration adds a provider credential and a dependency on external inference availability. Keeping the model integration at the conversation and tool-selection boundary allows us to switch providers without changing the video pipeline.

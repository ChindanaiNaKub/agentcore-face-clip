# Demo: insert Prab's face into the Lamine Yamal TikTok clip

A face-insertion agent on Amazon Bedrock AgentCore Runtime. This is the script for the team demo. Every step was run and verified on 2026-11-26. The local pipeline was re-verified with uv on 2026-12-02, and the cloud endpoint was re-invoked that day.

Inputs already prepared:

- Source face: `testdata/prab.jpeg`
- Full target clip: `testdata/downloads/lamine_yamal_reference.mp4` (8.3 s, 207 frames, 720x896, from TikTok)
- Cloud target clip: `testdata/downloads/lamine_yamal_75f.mp4` (3 s, 75 frames)

The frame cap is now 240, up from 20. The full clip runs locally. On AgentCore CPU the cloud clip is trimmed to 75 frames, which finished in 656.5 seconds on the CLI-deployed runtime.

## Step 1: local face detection (4 min)

```bash
INSIGHTFACE_ROOT=~/.cache/ncnx/insightface \
uv run python scripts/face_swap.py testdata/downloads/lamine_yamal_reference.mp4 --analyze
```

Detection returns 18 track IDs in 234 s. `face_0001` covers frames 0-147. Additional tracks appear from frame 86, and fast motion after frame 143 splits the main identity into many short tracks.

## Step 2: local swap on the full clip (10 min)

This is the money shot. `--compare` renders the original and the swap side by side, each face boxed with its ID and gender, swapped faces tagged green.

```bash
INSIGHTFACE_ROOT=~/.cache/ncnx/insightface \
uv run python scripts/face_swap.py testdata/prab.jpeg \
  testdata/downloads/lamine_yamal_reference.mp4 --all --compare \
  --out out/demo_prab_lamine_local.mp4
```

Verified result: 296 face swaps across 18 track IDs in 9m41s. The 2026-12-02 re-run is at `out/verify_full_uv.mp4`; the command above writes `out/demo_prab_lamine_local.mp4`.

To target only `face_0001`, use `--face-id face_0001` instead of `--all`. That covers frames 0-147 only. Later frames carry other IDs, so `--all` is the mode for the full clip.

## Step 2b: local two-variation comparison (12 min)

The TikTok clip starts with `face_0001`, then splits into many IDs, so the two modes diverge late in the clip. The *Tears of Steel* excerpt has two stable tracks and shows the difference cleanly. Both renders use Prab as the source face.

Variation 1, swap every detected face:

```bash
INSIGHTFACE_ROOT=~/.cache/ncnx/insightface \
uv run python scripts/face_swap.py testdata/prab.jpeg \
  testdata/downloads/tears_of_steel_demo.mp4 --all --compare \
  --out out/demo_prab_tos_all.mp4
```

Variation 2, swap only track `face_0001`:

```bash
INSIGHTFACE_ROOT=~/.cache/ncnx/insightface \
uv run python scripts/face_swap.py testdata/prab.jpeg \
  testdata/downloads/tears_of_steel_demo.mp4 --face-id face_0001 --compare \
  --out out/demo_prab_tos_one.mp4
```

Verified results: 288 swaps in the first clip and 144 in the second, both 6 s side-by-side H.264/AAC at `out/demo_prab_tos_all.mp4` and `out/demo_prab_tos_one.mp4`. In the second clip only `face_0001` carries the green swapped tag; `face_0002` keeps its original face. Play them back to back.

## Step 3: confirm the AgentCore deployment (2 min)

The `agentcore/` project deploys the runtime. The endpoint serves runtime version 1:

- Runtime ARN: `arn:aws:bedrock-agentcore:ap-southeast-2:637965527863:runtime/ncnx_default_face_insert_agent-U1FWcu8wwr`
- Endpoint: `production`, live version 1, status `READY` when last checked

```bash
agentcore runtime endpoint get \
  --id ncnx_default_face_insert_agent-U1FWcu8wwr --qualifier production \
  --region ap-southeast-2 --json
```

## Step 4: invoke the deployed runtime (11 min, billed)

```bash
uv run python scripts/invoke_deployed.py \
  arn:aws:bedrock-agentcore:ap-southeast-2:637965527863:runtime/ncnx_default_face_insert_agent-U1FWcu8wwr \
  testdata/prab.jpeg testdata/downloads/lamine_yamal_75f.mp4 \
  --all --compare --region ap-southeast-2 --endpoint production \
  --out out/agentcore-demo/demo_prab_lamine_awsagentcoreruntime.mp4
```

Verified on 2026-12-03 with the same request: PASS, 75 swapped frames, 656.5 s end to end, a 3.0 s 1440×896 H.264/AAC clip. The output of that check is at `out/agentcore-demo/verify_agentcore_cli.mp4`. Play it after the local full clip and let the team compare local and cloud quality.

For a live cloud call that fits the demo, use the 20-frame clip `testdata/downloads/lamine_yamal_trim.mp4` (292.9 s measured on 2026-12-03 on the CLI-deployed runtime). Run `aws login` first if the session has expired.

Do not send the 207-frame clip to the cloud during the demo. It failed once when the platform ended the session about 600 seconds in-flight and the client got a 502. The 75-frame run completed with a 651-second span.

## Step 5: talking points

- Detection and tracking use InsightFace `buffalo_l`. Insertion uses `inswapper_128.onnx`. No LLM is involved.
- The frame cap is not the cloud limit. The synchronous request duration is: a 207-frame run failed near 600 seconds, and a 75-frame run took 651 seconds.
- Track IDs are deterministic per video. `--face-id face_0001` swaps one person; `--all` swaps everyone.
- The API mode is the same pipeline: `POST /analyze` then `POST /invocations`, base64 in and out.
- A 207-frame clip takes about 581 s of processing on a fast local CPU. The ARM CPU runtime is slower, which is why the cloud clip is 75 frames.
- Limitations worth stating: models are non-commercial research only; identity tracking can split during fast motion; requests are serialized on CPU.

## Notes

- Face insertion can create misleading media. Use this demo only with consent and follow applicable law. The TikTok clip is copyrighted by its creator.
- AgentCore, ECR, KMS, and CloudWatch Logs incur charges while the endpoint stays up. Delete or pause the endpoint after the demo if it is not needed.
- The full clip would fit the cloud in one call only with a GPU runtime or an asynchronous interface. Neither exists in this deployment.

# AWS Bedrock quota support case

## Subject

New AWS project has zero Bedrock inference quotas in ap-southeast-2

## Case text

I created AWS project account 637965527863 on 2026-11-23. The account is on the Free plan and has 119.96 USD in remaining credits.

In ap-southeast-2, the applied Bedrock inference quotas are zero. A Converse call to amazon.nova-micro-v1:0 with maxTokens set to 1 fails with:

ThrottlingException: Too many tokens per day, please wait before trying again.

Applied quotas:

- L-D2912E70, Model invocation max tokens per day for Amazon Nova Micro. Applied value 0. AWS default 5760000000.
- L-CFA4FA0D, On-demand model inference tokens per minute for Amazon Nova Micro. Applied value 0. AWS default 200000.
- L-E118F160, On-demand model inference requests per minute for Amazon Nova Micro. Applied value 0. AWS default 200.
- L-D73B1244, Global cross-region model inference tokens per minute for Anthropic Claude Opus 5. Applied value 0. AWS default 30000000.

AgentCore Runtime invocation works. The blocker is Bedrock inference quota provisioning.

Please restore the default quotas or approve a small starter quota for learning and internship work. Please confirm when the quotas are active.

## Reply to denial

Reply to open case 179541163600285. Do not open a new case. Case 179541150000894 is closed. Case 179549355300706 contains the denial notice.

This is not a request to increase a quota above its default. The applied quota is zero, while the AWS default is nonzero. I cannot use any existing allocation because there is no allocation.

The applied values are still zero as of 2026-11-25:

- L-D2912E70, applied 0, AWS default 5760000000.
- L-CFA4FA0D, applied 0, AWS default 200000.
- L-E118F160, applied 0, AWS default 200.

A Converse call to amazon.nova-micro-v1:0 with maxTokens set to 1 fails with ThrottlingException: Too many tokens per day. No Bedrock model call has succeeded on this account.

Please treat this as a quota provisioning or account eligibility defect. Restore the default quotas or provide a small starter quota. If new-account policy intentionally blocks Bedrock, please state the exact eligibility requirement, the review date, and the team that can restore access.

I need Bedrock for internship work. Please escalate this case to the Amazon Bedrock quota provisioning team and confirm the next action.

## Where to submit

Open AWS Settings, choose Billing, then choose Support. Open case 179541163600285 and add a correspondence with the text above.

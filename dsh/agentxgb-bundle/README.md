# agent-xgb DeepSeek Harness bundle

This bundle configures a dedicated DeepSeek Harness profile for the agent-xgb
project. It adds:

- provider `Qoder` at `http://127.0.0.1:3425/v1`, authenticated through
  `apiKeyEnv: AGENTXGB_API_KEY` (set the variable to `magpie`);
- default model `qoder-cn/dfmodel` (DeepSeek-Flash) with `reasoningEffort: high`;
- presets `agentxgb-proposer`, `agentxgb-namer`, and `agentxgb-reviewer`;
- a small host plugin that binds the preset named by `AGENTXGB_PRESET` to each
  fresh headless Agent before its first turn.

All presets use `@deepseek-ai/dsh-persona` in `complete` mode, suppress runtime
context, and install an empty native tool registry, so the model receives only
the role contract and its JSON input.

Install through `scripts/dsh_setup.sh`. The full design and schemas are in
`docs/dsh.md`.

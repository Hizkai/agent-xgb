const DEFAULT_PRESET = 'agentxgb-proposer'
const DEFAULT_ALLOWED_PRESETS = [
  'agentxgb-proposer',
  'agentxgb-namer',
  'agentxgb-reviewer',
]

export const name = 'agentxgb-preset-binder'
export const inject = ['agentPresets']

export function apply(ctx, config = {}) {
  const fallback = config.defaultPreset ?? DEFAULT_PRESET
  const allowed = new Set(config.allowedPresets ?? DEFAULT_ALLOWED_PRESETS)
  if (!allowed.has(fallback)) {
    throw new Error(`agentxgb-preset-binder: default preset "${fallback}" is not allowed`)
  }

  ctx.on('agent/created', async ({ agent }) => {
    if (ctx.agentPresets.composedPreset(agent.ctx) !== undefined) return

    const requested = process.env.AGENTXGB_PRESET?.trim() || fallback
    if (!allowed.has(requested)) {
      throw new Error(
        `agentxgb-preset-binder: unknown AGENTXGB_PRESET "${requested}" `
        + `(allowed: ${[...allowed].join(', ')})`,
      )
    }
    await ctx.agentPresets.mount(agent.ctx, requested)
  })
}

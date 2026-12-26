import type { AgyEvent, RawUsage } from '../common/types.ts'
import type { SessionBinding } from '../common/session-binding.ts'

interface UsageInput {
  rec: { length: number; eventAt(index: number): AgyEvent | undefined; lastUsage: RawUsage | null }
  acpResultUsage?: boolean
}

/** Settlement can precede the mapper consuming the final step. Use recorded
 * per-call usage for the comparison; result envelopes can be cumulative. */
export function resolveInputTokens({ rec, acpResultUsage }: UsageInput, binding: SessionBinding | undefined): number | undefined {
  let envelope: number | undefined
  for (let i = rec.length - 1; i >= 0; i--) {
    const event = rec.eventAt(i)
    if (acpResultUsage && event?.kind === 'result') envelope ??= calcPromptTokens(event.usage)
    if (event?.kind !== 'step' || !event.usage) continue
    const measured = calcPromptTokens(event.usage)
    if (measured !== undefined) return measured
  }
  return calcPromptTokens(rec.lastUsage) ?? envelope ?? binding?.lastInputTokens
}

/** First measured prompt occupancy of a fresh conversation's turn: later steps
 * include tool outputs accumulated mid-turn and would overstate fixed overhead. */
export function resolveFirstInputTokens({ rec, acpResultUsage }: UsageInput): number | undefined {
  for (let i = 0; i < rec.length; i++) {
    const event = rec.eventAt(i)
    if (event?.kind !== 'step' || !event.usage) continue
    const measured = calcPromptTokens(event.usage)
    if (measured !== undefined) return measured
  }
  if (acpResultUsage) {
    for (let i = 0; i < rec.length; i++) {
      const event = rec.eventAt(i)
      if (event?.kind !== 'result') continue
      const measured = calcPromptTokens(event.usage)
      if (measured !== undefined) return measured
    }
  }
  return calcPromptTokens(rec.lastUsage)
}

export function calcPromptTokens(usage: RawUsage | null | undefined): number | undefined {
  if (!usage) return undefined
  const input = typeof usage.input_tokens === 'number' && usage.input_tokens > 0 ? usage.input_tokens : 0
  const cacheRead = typeof usage.cache_read_tokens === 'number' && usage.cache_read_tokens > 0 ? usage.cache_read_tokens : 0
  const cacheWrite = typeof usage.cache_write_tokens === 'number' && usage.cache_write_tokens > 0 ? usage.cache_write_tokens : 0
  const totalPrompt = input + cacheRead + cacheWrite
  return totalPrompt > 0 ? totalPrompt : undefined
}

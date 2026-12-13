// Sequential pre-turn seeding for persistent ACP sessions when
// `agyOverflowContextMode` is `'chunked'`. Feeds each history chunk into the
// open ACP session before the live turn without emitting chunk replies to the
// user transcript.
import { LlmError } from '@deepseek-ai/dsh-llm'
import { Err, extractAgyQuotaBanner, looksLikeRateLimit } from '../../common/types.ts'
import type { AttemptDeps, AttemptInput } from '../../provider/attempt.ts'
import type { AcpProcess } from './client.ts'

const ACP_SEED_TURN_TIMEOUT_MS = 120_000

export async function runAcpSeedChunks(opts: {
  deps: AttemptDeps
  input: AttemptInput
  proc: AcpProcess
  sid: string
  idleMs: number
  maxTurnMs: number
}): Promise<void> {
  const { deps, input, proc, sid, idleMs, maxTurnMs } = opts
  const chunks = input.seedPrompts ?? []
  if (chunks.length === 0) return

  deps.log?.(`chunked context seed (acp): feeding ${chunks.length} history chunk(s) into session ${sid}`)
  const chunkMaxTurnMs = maxTurnMs > 0 ? Math.min(maxTurnMs, ACP_SEED_TURN_TIMEOUT_MS) : ACP_SEED_TURN_TIMEOUT_MS

  for (let i = 0; i < chunks.length; i++) {
    if (input.signal?.aborted) {
      throw new LlmError('request aborted during chunked history seeding', Err.AGY_ERROR)
    }
    let chunkText = ''
    const result = await proc.prompt({
      sessionId: sid,
      text: chunks[i]!,
      timeoutMs: idleMs,
      idleTimeoutMs: idleMs,
      longToolIdleMs: idleMs,
      maxTurnMs: chunkMaxTurnMs,
      ...(input.signal ? { signal: input.signal } : {}),
      onUpdate: (update) => {
        if (update.sessionUpdate === 'agent_message_chunk') {
          const content = update.content as { type?: unknown; text?: unknown } | undefined
          if (content?.type === 'text' && typeof content.text === 'string') chunkText += content.text
        }
      },
    })
    if (input.signal?.aborted || result.stopReason === 'cancelled' || result.stopReason === 'canceled') {
      throw new LlmError('request aborted during chunked history seeding', Err.AGY_ERROR)
    }
    const rawErr = typeof result.error === 'string'
      ? result.error
      : (result.error !== undefined ? String(result.error) : '')
    const quotaBanner = extractAgyQuotaBanner(chunkText) ?? extractAgyQuotaBanner(rawErr)
    const errText = [rawErr, quotaBanner].filter(Boolean).join(' ')
    if (quotaBanner || looksLikeRateLimit(errText)) {
      throw new LlmError(`acp chunked seed ${i + 1}/${chunks.length} rate-limited: ${errText}`, Err.RATE_LIMIT)
    }
    if (result.stopReason === 'error' || result.error !== undefined) {
      throw new LlmError(`acp chunked seed ${i + 1}/${chunks.length} failed: ${rawErr || result.stopReason}`, Err.PROCESS_EXIT)
    }
  }
}

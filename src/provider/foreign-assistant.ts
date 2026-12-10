// Is this assistant turn OURS (the agy conversation this binding owns)?
//
// Split out of prompt-text.ts (module size budget) because the DSH Tavern
// exemptions made the predicate non-trivial. Returning the wrong answer in
// either direction loses history: a foreign turn marked as ours never reaches
// the digest, and one of our own marked foreign re-digests the story on every
// hop.
import type { Message } from '@deepseek-ai/dsh-llm'
import { PROVIDER_ID } from '../common/types.ts'

/** Provider id of DSH Tavern (dsht), which projects agy replies back into DSH. */
export const DSHT_PROVIDER_ID = 'dsh-tavern'
/** `source.model` DSHT stamps on the folded assistant projection of one story reply. */
const DSHT_REPLY_PROJECTION_MODEL = 'reply-projection'

interface ForeignSourceShape {
  source?: {
    provider?: string
    model?: string
    replayState?: unknown
    toolReplay?: { provider?: unknown }
  }
}

/**
 * DSHT folds its own `submit_story` tool rounds into a single assistant
 * projection: `source.provider` says `dsh-tavern` (not us) while the text is
 * our own model output. So:
 *
 * - a `source.toolReplay.provider` is authoritative — only a NON-agy provider
 *   means the turn was really produced by another model (a genuine model
 *   switch must still be recognised);
 * - without it, DSHT's `reply-projection` record is our own output by design.
 */
function isDshtFoldedForeign(src: NonNullable<ForeignSourceShape['source']>): boolean {
  const replayProvider = src.toolReplay?.provider
  if (typeof replayProvider === 'string' && replayProvider !== '') {
    return replayProvider !== PROVIDER_ID
  }
  return src.model !== DSHT_REPLY_PROJECTION_MODEL
}

export function isForeignAssistant(m: Message, currentConvId?: string): boolean {
  if (m.role !== 'assistant') return false
  const src = (m as unknown as ForeignSourceShape).source
  if (!src) return true
  if (src.provider === DSHT_PROVIDER_ID) return isDshtFoldedForeign(src)
  if (src.provider !== PROVIDER_ID) return true
  if (currentConvId) {
    const replayConvId = src.replayState && typeof src.replayState === 'object'
      ? (src.replayState as { response?: { conversationId?: unknown } }).response?.conversationId
      : undefined
    if (typeof replayConvId === 'string' && replayConvId !== '' && replayConvId !== currentConvId) {
      return true
    }
  }
  return false
}

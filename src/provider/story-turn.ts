import type { AgyGenerateOptions } from '../common/protocol.ts'
import { createHash } from 'node:crypto'
import type { Message } from '@deepseek-ai/dsh-llm'
import type { ManagedAccount } from '../common/pool-types.ts'
import type { SessionBinding, StoryTurn } from '../common/session-binding.ts'
import { storyBoundary } from '../runtime/agy/db/rewind.ts'
import { accountHome } from '../runtime/net/account-env.ts'
import { lastHistoryIndex } from './history-boundary.ts'
import { compactionSurface } from './prompt-binding.ts'

export const TURN_ID = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/
export const MAX_TURNS = 512

// Hash only the role and content. Message IDs and host timestamps can be
// regenerated when Tavern projects an edited chapter.
export function prefixHashes(messages: readonly Message[], lengths: Set<number>): Map<number, string> {
  const result = new Map<number, string>()
  const hash = createHash('sha256')
  for (let i = 0; i <= messages.length; i++) {
    if (lengths.has(i)) result.set(i, hash.copy().digest('hex'))
    if (i < messages.length) hash.update(JSON.stringify([messages[i]!.role, messages[i]!.content]))
  }
  return result
}

export function recordStoryTurn(input: {
  id: string; account?: ManagedAccount; sid: string; previous: SessionBinding | undefined
  messages: readonly Message[]; systemHash: string | undefined
}): SessionBinding['story'] {
  const { id, account, sid, previous, messages, systemHash } = input
  const turns = previous?.story?.turns ?? []
  const last = turns.at(-1)
  const history = lastHistoryIndex(messages) + 1
  if (!TURN_ID.test(id) || turns.length >= MAX_TURNS || (previous && !previous.story) ||
      (last && history <= last.history) || compactionSurface(messages).key) return
  const boundary = storyBoundary(accountHome(account), sid, last?.end ?? 0)
  if (!boundary) return
  const prefix = prefixHashes(messages.slice(0, history), new Set([history])).get(history)!
  const turn: StoryTurn = { id, history, prefix, ...boundary, ...(systemHash ? { systemHash } : {}) }
  return { tip: id, turns: [...turns, turn] }
}

// A fresh ACP rebuild or CLI fallback must still have the original full tail.
// Only replace the final text block on the exact binding migrated by this request.
export function storyTailForResume(options: AgyGenerateOptions, binding: SessionBinding | undefined, last: number) {
  const turn = options.agyStoryTurn
  const retained = binding?.story?.turns.at(-1)?.id
  const messages = options.messages
  const user = messages.at(-1)
  if (!binding?.replayStoryTail || !retained || !TURN_ID.test(retained) || !turn?.rewind ||
      turn.rewind.tip !== binding.story?.tip || typeof turn.tailAfter !== 'function' ||
      last !== messages.length - 2 || user?.role !== 'user' || !Array.isArray(user.content) ||
      user.content.length !== 1 || user.content[0]?.type !== 'text') return
  try {
    const tail = turn.tailAfter(retained, user.content[0].text)
    if (!tail || typeof tail.text !== 'string' || !tail.text.trim() || typeof tail.commit !== 'function') return
    const revised = messages.slice()
    revised[revised.length - 1] = { ...user, content: [{ type: 'text', text: tail.text }] }
    return { messages: revised, commit: tail.commit }
  } catch {
    return undefined
  }
}

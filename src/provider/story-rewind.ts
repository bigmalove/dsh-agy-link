// The adapter still sends a complete fallback request on a new lineage.
// Only the provider can establish that the old native SID is safe to reuse.
import type { AgyGenerateOptions } from '../common/protocol.ts'
import type { ManagedAccount } from '../common/pool-types.ts'
import { lineageBindingKey } from '../common/session-binding.ts'
import { resolveModelSlug } from '../domain/models/parse.ts'
import { truncateStory } from '../runtime/agy/db/rewind.ts'
import { accountHome } from '../runtime/net/account-env.ts'
import type { AgyAdapterDeps } from './adapter-contract.ts'
import { lastHistoryIndex } from './history-boundary.ts'
import { clearStaleLineageBindings, compactionSurface } from './prompt-binding.ts'
import { MAX_TURNS, TURN_ID, prefixHashes } from './story-turn.ts'

const LINEAGE = /^g\d+-\d+$/

export async function prepareStoryTurn(input: {
  options: AgyGenerateOptions; sessionKey: string; model: string; account: ManagedAccount | undefined
  deps: Pick<AgyAdapterDeps, 'store' | 'log' | 'rewindStory' | 'agyVersion' | 'resolveAgyVersion'>
  busy: () => boolean
}): Promise<string | undefined> {
  const { options, sessionKey, model, account, deps, busy } = input
  const turn = options.agyStoryTurn
  if (!turn || !TURN_ID.test(turn.id) || !sessionKey || !deps.rewindStory || options.signal?.aborted) return
  if (options.agyJsonSchema || options.agySettings || options.messages.some(m =>
    Array.isArray(m.content) && m.content.some(block => block.type !== 'text'))) return
  const version = deps.agyVersion?.() ?? await deps.resolveAgyVersion?.().catch(() => null)
  if (version !== '1.6.1') return
  const request = turn.rewind
  const lineage = options.agySessionLineage
  if (!request || !lineage || !LINEAGE.test(lineage) || typeof request.lineage !== 'string' ||
      (request.lineage && !LINEAGE.test(request.lineage)) || request.lineage === lineage ||
      !TURN_ID.test(request.tip) || request.tip === turn.id || busy()) return turn.id
  const suffix = account ? ':' + account.id : ''
  const from = lineageBindingKey(sessionKey, request.lineage) + suffix
  const base = lineageBindingKey(sessionKey, lineage)
  const to = base + suffix
  const { store } = deps
  const old = store.get(from)
  const story = old?.story
  if (!old || !story || story.tip !== request.tip || !Array.isArray(story.turns) ||
      !story.turns.length || story.turns.length > MAX_TURNS || old.interrupted || old.lastCompactionKey ||
      story.turns.some((t, i) => !t || !Number.isSafeInteger(t.history) || t.history < 0 ||
        (i > 0 && t.history <= story.turns[i - 1]!.history) || typeof t.prefix !== 'string') ||
      !old.model || resolveModelSlug(old.model) !== resolveModelSlug(model) || store.get(to) ||
      compactionSurface(options.messages).key) return turn.id

  // Before each prompt we knew exactly which assistant replies were
  // committed. Keep the longest of those prefixes still present today.
  const history = options.messages.slice(0, lastHistoryIndex(options.messages) + 1)
  const hashes = prefixHashes(history, new Set(story.turns.map(t => t.history)))
  const keep = story.turns.findLastIndex(t => hashes.get(t.history) === t.prefix)
  if (keep < 0) return turn.id
  const sid = old.conversationId
  const ok = await deps.rewindStory(sid, options.signal, () => {
    const current = store.get(from)
    if (busy() || current?.conversationId !== sid || current.story?.tip !== story.tip || store.get(to) ||
        options.signal?.aborted || !truncateStory(accountHome(account), sid, story.turns, keep)) return false
    const retained = story.turns.slice(0, keep)
    const systemHash = retained.at(-1)?.systemHash
    clearStaleLineageBindings(store, sessionKey, base)
    store.set(to, {
      conversationId: sid, updatedAt: Date.now(), model, lastMessageCount: story.turns[keep]!.history,
      story: { turns: retained, tip: story.tip }, replayStoryTail: true,
      ...(systemHash && !old.prefixFilesExpireAt ? { sentSystemHash: systemHash } : {}),
      ...(old.cwd ? { cwd: old.cwd } : {}),
    })
    return true
  }).catch(() => false)
  deps.log?.(ok ? '[story] rewound ACP conversation, retained turns=' + keep : '[story] rewind unavailable, rebuilding')
  return turn.id
}

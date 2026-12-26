// Session-binding resolution for one prompt plan: WHICH agy conversation this
// hop continues, and when that binding is dropped (model switch, compaction).
//
// Split out of prompt.ts: a binding's lifecycle is a responsibility of its own,
// separate from assembling prompt text, and prompt.ts sits at the 600-line
// budget. The dependency points one way only — prompt.ts imports this module —
// so the plan's dependency contract (`PromptPlanDeps`) lives here as well and
// is re-exported from prompt.ts for its existing importers.
import { createHash } from 'node:crypto'
import type { Message } from '@deepseek-ai/dsh-llm'
import type { CompactionNotice } from '../common/compaction.ts'
import type { ManagedAccount } from '../common/pool-types.ts'
import type { PluginConfig } from '../common/types.ts'
import { accountIdSuffixOf, baseSessionKey, purgeSessionBindingKeys, type SessionBinding } from '../common/session-binding.ts'
import type { SessionStore } from '../host/sessions.ts'
import type { ImageRefLike } from '../common/media-types.ts'
import { resolveModelSlug } from '../domain/models/parse.ts'
import type { CallContext } from './call-context.ts'
import type { DeliverContextOptions } from './context-delivery.ts'
import { isToolResultMessage, textOf, type ForeignSource } from './prompt-text.ts'
import { clearStaleFamilyModelBindings } from './stale-model-bindings.ts'

/** Projection of a live AgyAdapter run needed for binding adoption. */
export interface ActiveRunView {
  isSettled: boolean
  conversationId: string | null
  accountHome?: string
}

export interface PromptPlanDeps {
  store: SessionStore
  /** Reads image bytes from DSH attachment storage (multimodal staging). */
  readImage?: (ref: ImageRefLike) => Promise<Uint8Array | null>
  /** Look up the live run owning a session (for conversation adoption). */
  getActiveRun: (sessionKey: string) => ActiveRunView | undefined
  /** Per-session "recently compacted" timestamps (mutated in place). */
  recentlyCompactedSessions: Map<string, number>
  /** Delivers a history digest: inline when small, tail-inline + archive file when large. */
  deliverContext: (
    digest: string,
    sessionKey: string,
    extraAddDirs: string[],
    opts?: DeliverContextOptions,
  ) => Promise<string>
}

/** What `resolvePromptBinding` hands back to prompt assembly. */
export interface ResolvedPromptBinding {
  binding: SessionBinding | undefined
  compactionNotice: CompactionNotice | undefined
  /** Measured fixed context overhead from the pre-compaction binding (#373). */
  contextOverheadTokens?: number
  /**
   * The call borrowed the sessionId but cannot be a continuation of it (a
   * third-party one-shot). The caller must not persist a binding for it.
   */
  foreignOneShot?: boolean
}

/**
 * A plugin one-shot that borrowed the main `sessionId` (`@xia-sc/dsh-git`
 * asking for a commit message): ONE hand-built user message — no `id`, no
 * `source`, which every loop-produced message carries — against a binding that
 * recorded far more messages. It must not resume, compact or overwrite that
 * binding; it gets its own agy conversation and leaves `sessions.json` alone
 * (issue #275).
 *
 * Deliberately narrow: a real chat turn after a compaction is handled by the
 * artifact check above, and a genuine first turn has no binding to compare
 * with. `options.system` is NOT part of the test — legitimate chat turns carry
 * it too (see test/provider/system-budget.test.ts).
 */
function isForeignOneShot(messages: readonly Message[], binding: SessionBinding): boolean {
  if (messages.length !== 1) return false
  if (binding.lastMessageCount < messages.length * 4) return false
  const only = messages[0] as { role?: unknown; id?: unknown; source?: unknown } | undefined
  return only !== undefined && only.role === 'user' && only.id === undefined && only.source === undefined
}

export interface ResolveBindingInput {
  cfg: PluginConfig
  ctx: CallContext
  account: ManagedAccount | undefined
  activeModel: string
  currentModel: string
  persistBinding: boolean
  bindingKey: string
  sessionAccountKey: string
  messages: readonly Message[]
  lastAssistantIdx: number
  deps: PromptPlanDeps
  /** Declared conversation branch/generation label (see `agySessionLineage`). */
  lineage?: string
  /** Host asked for no heuristic compaction detection on this call. */
  disableCompactionDetection?: boolean
}

function blockText(b: unknown): string {
  if (!b || typeof b !== 'object') return ''
  const blk = b as { type?: unknown; text?: unknown; content?: unknown }
  if (typeof blk.text === 'string') return blk.text
  if (blk.type === 'tool-result' && Array.isArray(blk.content)) {
    return blk.content.map(blockText).join('')
  }
  return ''
}

/** Flatten one message's blocks to text (compaction-artifact sniffing only). */
function messageText(m: unknown): string {
  const content = (m as { content?: unknown }).content
  if (typeof content === 'string') return content
  if (!Array.isArray(content)) return ''
  return content.map(blockText).join('')
}

const COMPACTION_SUMMARY_BLOCK_RE = /^<compacted-summary>[\s\S]*?<\/compacted-summary>/im

/** Strip Markdown fenced code examples so quoted snippets never look like artifacts (#373). */
function stripFencedCode(text: string): string {
  if (!text.includes('```') && !text.includes('~~~')) return text
  return text.replace(/```[\s\S]*?```|~~~[\s\S]*?~~~/g, '')
}

function isCompactionArtifactMessage(m: Message, text: string): boolean {
  if (isToolResultMessage(m)) return false
  const kind = (m as unknown as ForeignSource).source?.kind
  if (kind === 'compact-checkpoint') return true
  return COMPACTION_SUMMARY_BLOCK_RE.test(stripFencedCode(text))
}

export interface CompactionSurface {
  /** Total characters of every message text DSH handed us this turn. */
  chars: number
  /** Identity of the newest compaction artifact, when the list carries one. */
  key?: string
}

/**
 * The two shape-independent compaction signals (issue #286).
 *
 * `chars` catches DSH pruning tool results in place — the message count does not
 * move, so a count-only watermark sees nothing. `key` catches a small
 * compaction that replaces one summary and drops a couple of nodes: the count
 * stays within 20% but the artifact identity rotates.
 *
 * Tool-result messages (`read_file` of `context-transfer/<session>/*.md`, source files,
 * etc.) still count toward `chars` so in-place pruning is detected, but they
 * NEVER supply `key` — otherwise reading a digest containing an old
 * `<compacted-summary>` would trigger a false compaction loop on the next turn.
 */
export function compactionSurface(messages: readonly Message[]): CompactionSurface {
  let chars = 0
  let key: string | undefined
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i]
    if (!m) continue
    const text = messageText(m)
    chars += text.length
    if (key === undefined && isCompactionArtifactMessage(m, text)) {
      const id = (m as { id?: unknown }).id
      key = `${typeof id === 'string' ? id : '#' + i}:${text.length}`
    }
  }
  return { chars, ...(key === undefined ? {} : { key }) }
}

interface CompactionDetection {
  compacted: boolean
  keyRotated: boolean
  countDropped: boolean
}

/**
 * A count drop is only one of three shapes a compaction takes (issue #286):
 *  - the artifact identity rotated (a small compaction replaced the summary),
 *  - the surface shrank materially (tool results pruned in place),
 *  - or the message list itself dropped.
 * A growing history never matches any of them, so ordinary turns keep the
 * conversation. Legacy bindings carry neither new watermark and are adopted.
 *
 * A host that runs its OWN compaction contract (DSH Tavern's branch
 * summaries) or an operator debugging a false positive can switch the
 * heuristic off entirely: `disableHeuristic` or `DSH_AGY_DISABLE_COMPACTION=1`.
 */
function classifyCompaction(binding: SessionBinding, messages: readonly Message[], disableHeuristic = false): CompactionDetection {
  if (disableHeuristic || process.env.DSH_AGY_DISABLE_COMPACTION === '1') {
    return { compacted: false, keyRotated: false, countDropped: false }
  }
  const surface = compactionSurface(messages)
  const keyRotated = binding.lastCompactionKey !== undefined && surface.key !== undefined &&
    binding.lastCompactionKey !== surface.key
  const before = binding.lastSurfaceChars
  // Below this floor a percentage is meaningless: a 12-message fixture losing
  // one 2-char message is a 9% "drop" but no compaction (issue #273 invariant).
  // Real histories that matter are 100K+ characters.
  const surfaceShrank = typeof before === 'number' && before >= 4_000 && before - surface.chars >= 400 &&
    surface.chars < before * 0.92
  const countDropped = (messages.length <= 4 && binding.lastMessageCount >= 5) ||
    (binding.lastMessageCount > 10 && messages.length < Math.floor(binding.lastMessageCount * 0.8)) ||
    (binding.lastMessageCount <= 10 && messages.length < binding.lastMessageCount - 2)
  return {
    compacted: keyRotated || surfaceShrank || countDropped,
    keyRotated,
    countDropped,
  }
}

function assistantTextsOf(messages: readonly Message[]): string[] {
  const out: string[] = []
  for (const m of messages) {
    if (!m || m.role !== 'assistant') continue
    const text = textOf(m).trim()
    if (text !== '') out.push(text)
  }
  return out
}

function hashAssistantPrefix(texts: readonly string[], count: number): string {
  return createHash('sha256').update(texts.slice(0, count).join('\u001e')).digest('hex').slice(0, 16)
}

/**
 * Detect in-place edits, swipes/regenerations, or rollbacks of earlier assistant
 * replies so a stateful agy conversation does not retain stale pre-edit branches.
 */
function extractCompactedSummary(messages: readonly Message[]): string | undefined {
  for (let i = messages.length - 1; i >= 0; i--) {
    const msg = messages[i]
    if (!msg) continue
    const m = /<compacted-summary>([\s\S]*?)<\/compacted-summary>/i.exec(textOf(msg))
    if (m && m[1]) return m[1].trim()
  }
  return undefined
}

function detectHistoryMutation(binding: SessionBinding, messages: readonly Message[]): boolean {
  const prevCount = binding.lastAssistantCount
  const prevHash = binding.lastAssistantPrefixHash
  if (typeof prevCount !== 'number' || prevCount <= 0 || typeof prevHash !== 'string' || prevHash === '') return false
  const current = assistantTextsOf(messages)
  if (current.length === 0) return false
  // Allow a single-message tail shrink so minor telemetry filtering never
  // breaks the issue #273 high-water mark; multi-turn rollbacks and any
  // in-place edit/swipe of an earlier assistant reply invalidate cleanly.
  if (current.length < prevCount) return prevCount - current.length >= 2
  return hashAssistantPrefix(current, prevCount) !== prevHash
}

/**
 * The watermarks a binding writer must persist for `detectCompaction` and
 * `detectHistoryMutation` to work on the next turn (issue #286).
 */
export function bindingWatermarks(
  messages: readonly Message[],
  binding: SessionBinding | undefined,
): Pick<SessionBinding, 'lastSurfaceChars' | 'lastCompactionKey' | 'lastAssistantCount' | 'lastAssistantPrefixHash'> {
  const surface = compactionSurface(messages)
  const assistants = assistantTextsOf(messages)
  return {
    lastSurfaceChars: surface.chars,
    lastCompactionKey: surface.key ?? binding?.lastCompactionKey,
    lastAssistantCount: assistants.length,
    ...(assistants.length > 0 ? { lastAssistantPrefixHash: hashAssistantPrefix(assistants, assistants.length) } : {}),
  }
}

/**
 * Whether the list carries evidence of a real compaction: a non-user message
 * (excluding tool results) or an explicit compaction checkpoint. A bare user
 * list never qualifies — it is a one-shot caller that borrowed the sessionId,
 * not a compacted history (issue #275).
 */
function hasCompactionArtifact(messages: readonly Message[]): boolean {
  return messages.some((m) => {
    if (isToolResultMessage(m)) return false
    const role = (m as { role?: string }).role
    return (role !== undefined && role !== 'user') || isCompactionArtifactMessage(m, messageText(m))
  })
}

function buildCompactionNotice(
  binding: SessionBinding,
  messages: readonly Message[],
  detection: CompactionDetection,
): CompactionNotice {
  const beforeTokens = typeof binding.lastInputTokens === 'number' && binding.lastInputTokens > 0
    ? binding.lastInputTokens
    : Math.round(binding.lastMessageCount * 750)
  const items = Math.max(0, binding.lastMessageCount - messages.length)
  let extractedSummary: string | undefined
  // Only scrape `<compacted-summary>` when a new/rotated checkpoint or message
  // drop occurred — an in-place tool prune (`!keyRotated && !countDropped`)
  // keeps the old checkpoint untouched and must not re-display a stale summary.
  if (detection.keyRotated || detection.countDropped) {
    for (let i = messages.length - 1; i >= 0; i--) {
      const msg = messages[i]
      if (!msg || isToolResultMessage(msg)) continue
      const txt = textOf(msg)
      if (!isCompactionArtifactMessage(msg, txt)) continue
      const m = /<compacted-summary>([\s\S]*?)<\/compacted-summary>/i.exec(stripFencedCode(txt))
      if (m && m[1]) {
        extractedSummary = m[1].trim()
        break
      }
    }
  }
  return {
    beforeTokens,
    afterTokens: 0,
    items,
    ...(extractedSummary ? { summary: extractedSummary } : {}),
  }
}

/**
 * Drop every binding of `sessionKey` that a NEW lineage must not inherit:
 * another lineage's keys (`<session>#lin:<other>…`) — except this lineage's own
 * account-scoped keys (`<bindingKey>:<accountId>`) — plus the bare and
 * bare-account keys. Translation bindings (`<session>#tsl…`) are a separate
 * conversation and stay.
 *
 * Deleting in process (before the new lineage claims a conversation) is what
 * keeps a late write-back or a fallback lookup from resurrecting the old branch.
 */
export function clearStaleLineageBindings(store: SessionStore, sessionKey: string, bindingKey: string): void {
  if (sessionKey === '' || bindingKey === '') return
  const ownPrefix = `${bindingKey}:`
  for (const key of Object.keys(store.all())) {
    if (key === bindingKey || key.startsWith(ownPrefix)) continue
    if (key.startsWith(`${sessionKey}#lin:`) || key === sessionKey || key.startsWith(`${sessionKey}:`)) {
      store.delete(key)
    }
  }
}


/**
 * Whether this turn's history shows a REAL compaction, and the notice to show
 * downstream. Every branch requires a compaction artifact, not just a short
 * list (issue #275); minor fluctuations (1-2 messages removed by telemetry
 * filtering) must not invalidate the binding.
 *
 * On a hit, every binding of the session is dropped — including the
 * branch/lineage keys — because the compacted history belongs to none of the
 * old conversations. No watermark update ever happens on a non-compaction
 * shrink (issue #273): lowering it pins an oversized conversation forever.
 */
/**
 * Look up (or adopt) the agy conversation binding for this session, then apply
 * model-switch and compaction invalidation. Returns the binding to use for
 * prompt assembly plus any compaction notice to surface downstream.
 */
export function resolvePromptBinding(input: ResolveBindingInput): ResolvedPromptBinding {
  const { cfg, ctx, account, activeModel, currentModel, persistBinding, bindingKey, sessionAccountKey, messages, lastAssistantIdx, deps } = input
  const lineage = typeof input.lineage === 'string' ? input.lineage : ''
  // Non-persisting calls (aux helpers, one-shot translation) never resume the
  // main agy conversation, so reading or shrinking the main session's binding
  // would slice their prompt to a delta or corrupt the main watermark.
  if (!persistBinding) return { binding: undefined, compactionNotice: undefined }
  const { sessionKey, isAux } = ctx

  let binding = sessionAccountKey !== '' ? deps.store.get(sessionAccountKey) : undefined
  if (binding === undefined && bindingKey !== '') {
    binding = deps.store.get(bindingKey)
    if (binding === undefined && account === undefined) {
      // Only a real account suffix counts: `session#lin:v2` or any other
      // colon-bearing sub-key must never be adopted as this session's binding.
      for (const [k, b] of Object.entries(deps.store.all())) {
        // Match only the exact base session (e.g. `sess`, `sess:primary`,
        // `sess:acc_1`, or pool/gemini-key suffixes), never a longer session id
        // that merely shares the prefix (`sess:branch:acc_1`).
        if (accountIdSuffixOf(k, bindingKey) !== null || baseSessionKey(k) === bindingKey) {
          binding = b
          break
        }
      }
    }
  }

  // Entering a NEW lineage: the previous generation's conversation is not this
  // branch's, and leaving its keys behind would let a late write-back or a
  // fallback lookup resurrect it. Purge every stale key of this session in
  // process before the new lineage claims a conversation:
  //  - another lineage's keys (`<session>#lin:<other>…`), except this lineage's
  //    own account-scoped keys (`<bindingKey>:<accountId>`),
  //  - the bare / bare-account keys of the session (`<session>`, `<session>:<acc>`).
  // Translation bindings (`<session>#tsl…`) are a separate conversation and stay.
  if (lineage !== '' && binding === undefined) {
    clearStaleLineageBindings(deps.store, sessionKey, bindingKey)
  }

  if (binding !== undefined && isForeignOneShot(messages, binding)) {
    // Ignore, never delete: the main conversation stays bound for its own turns.
    return { binding: undefined, compactionNotice: undefined, foreignOneShot: true }
  }

  // If a live run already owns this session and has named an agy conversation,
  // adopt it before prompt assembly. A tool-cut or caller abort used to drop
  // that id entirely, so the next hop started a brand new conversation with a
  // digest-only prompt (issue #35). The live run must belong to the SAME
  // account: a conversation id from account A's isolated HOME does not exist
  // under account B, and adopting it there produced "conversation not found".
  if (binding === undefined && !isAux && sessionKey !== '') {
    const live = deps.getActiveRun(sessionKey)
    const liveCid = live !== undefined && !live.isSettled && (live.accountHome ?? '') === (account?.dir ?? '')
      ? live.conversationId
      : null
    if (liveCid) {
      binding = {
        conversationId: liveCid,
        lastMessageCount: Math.max(0, lastAssistantIdx + 1),
        updatedAt: Date.now(),
        model: activeModel === '' ? cfg.defaultModel : activeModel,
      }
    }
  }

  // Model switch detection: drop stale agy conversation binding only when the
  // normalized underlying model slug actually changed (avoids busting Google
  // prompt cache on effort-only or alias-only variations).
  if (
    persistBinding &&
    binding !== undefined &&
    binding.model &&
    resolveModelSlug(binding.model) !== resolveModelSlug(currentModel)
  ) {
    if (sessionAccountKey !== '') deps.store.delete(sessionAccountKey)
    clearStaleFamilyModelBindings(deps.store, bindingKey, currentModel, account)
    binding = undefined
  }

  // Compaction detection (ADR-013): If DSH compacted history or cleared earlier
  // turns, invalidate the stale agy conversation binding so a clean agy session
  // is started and seeded with the compacted summary.
  const lastCompactedAt = sessionKey ? deps.recentlyCompactedSessions.get(sessionKey) : undefined
  const now = Date.now()
  // Every branch requires the artifact, not just a short list (issue #275).
  const contextOverheadTokens = binding?.lastContextOverheadTokens
  const detection = binding !== undefined && hasCompactionArtifact(messages) &&
    (!lastCompactedAt || now - lastCompactedAt > 60_000)
    ? classifyCompaction(binding, messages, input.disableCompactionDetection === true)
    : undefined
  let compactionNotice: CompactionNotice | undefined = undefined
  if (persistBinding && binding !== undefined && detection?.compacted) {
    compactionNotice = buildCompactionNotice(binding, messages, detection)
    if (sessionKey) {
      deps.recentlyCompactedSessions.set(sessionKey, now)
      if (deps.recentlyCompactedSessions.size > 200) {
        for (const [k, t] of deps.recentlyCompactedSessions) {
          if (now - t > 120_000) deps.recentlyCompactedSessions.delete(k)
        }
      }
      purgeSessionBindingKeys(deps.store, sessionKey)
    } else if (sessionAccountKey !== '') {
      deps.store.delete(sessionAccountKey)
    }
    binding = undefined
  }
  if (persistBinding && binding !== undefined && detectHistoryMutation(binding, messages)) {
    if (sessionAccountKey !== '') deps.store.delete(sessionAccountKey)
    if (bindingKey !== '' && bindingKey !== sessionAccountKey) deps.store.delete(bindingKey)
    binding = undefined
  }
  // No watermark update on a non-compaction shrink (issue #273): lowering it
  // raises the compaction threshold forever and pins an oversized conversation.

  return {
    binding,
    compactionNotice,
    ...(typeof contextOverheadTokens === 'number' && contextOverheadTokens >= 0 ? { contextOverheadTokens } : {}),
  }
}

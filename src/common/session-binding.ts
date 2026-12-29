import { isGeminiKeyAccountId } from './pool-types.ts'

// Durable DSH session -> agy conversation binding record (spec ADR-4).

export interface StoryTurn {
  /** Tavern's opaque watermark reference. Older bindings have no reference. */
  id?: string
  /** Length and digest of committed DSH history immediately before this prompt. */
  history: number
  prefix: string
  /** Exclusive DB step boundary and digest of all steps in this turn. */
  end: number
  digest: string
  systemHash?: string
}

/**
 * Strip a trailing account suffix (`:acc_<...>`, `:primary`, `:gemini_api_key`,
 * or `:gemini_key:<id>`) to identify the owning DSH session.
 */
export function baseSessionKey(key: string): string {
  const geminiKeyIdx = key.lastIndexOf(':gemini_key:')
  if (geminiKeyIdx >= 0) {
    const keyId = key.slice(geminiKeyIdx + ':gemini_key:'.length)
    if (/^[A-Za-z0-9_-]+$/.test(keyId)) return key.slice(0, geminiKeyIdx)
  }
  const colon = key.lastIndexOf(':')
  if (colon >= 0) {
    const suffix = key.slice(colon + 1)
    if (suffix === 'primary' || suffix === 'gemini_api_key' || /^acc_[A-Za-z0-9_]+$/.test(suffix)) {
      return key.slice(0, colon)
    }
  }
  return key
}

export interface SessionBinding {
  replayStoryTail?: boolean
  story?: { tip: string; turns: StoryTurn[] }
  conversationId: string
  /** DSH message count at bind/update time (digest watermark). */
  lastMessageCount: number
  /**
   * Total characters of the message texts DSH handed us on the last turn.
   * DSH can compact without changing `lastMessageCount` (it prunes tool results
   * in place), so this is the second watermark compaction detection uses
   * (issue #286).
   */
  lastSurfaceChars?: number
  /**
   * Identity of the newest `<compacted-summary>` / `compact-checkpoint` message.
   * A small compaction can replace one summary and drop a couple of nodes —
   * under the 20% count threshold — but the artifact id/length still rotates
   * (issue #286).
   */
  lastCompactionKey?: string
  updatedAt: number
  model?: string
  /**
   * Attachment ids already forwarded to this agy conversation. Images ride
   * as staged files referenced from the prompt; without this watermark every
   * tool-hop continuation re-attached the whole history's screenshots.
   * Capped (see `SENT_IMAGE_IDS_MAX`) — order is oldest-first.
   */
  sentImageIds?: string[]
  /** Hashes acknowledged by this agy conversation on a successful turn. */
  sentSystemHash?: string
  sentSnapshotHashes?: Record<string, string>
  /** Earliest expiry of a referenced system/snapshot archive. */
  prefixFilesExpireAt?: number
  prefixDirectoryHash?: string
  /**
   * The last turn on this conversation was cut mid-flight (Stop button, steer
   * preemption, idle watchdog). agy's server-side turn has no finalized reply,
   * so the next prompt carries an explicit "do not continue that unfinished
   * work" boundary — without it the model answers the interrupted question
   * instead of the newest user message.
   */
  interrupted?: boolean
  /** Last measured per-call context input tokens for this session. */
  lastInputTokens?: number
  /**
   * Estimated fixed context overhead (agy system prompt + built-in and DSH MCP
   * tool schemas) measured on the last confirmed turn as
   * `lastInputTokens - estimatePromptTokens(prompt)`. Used by the compaction
   * card to estimate afterTokens without dropping the fixed overhead (#373).
   */
  lastContextOverheadTokens?: number
  /** Count of non-empty assistant replies synced at last bind (edit/swipe/rollback detection). */
  lastAssistantCount?: number
  /** Prefix SHA-256 hash (16 hex chars) of the synced assistant replies. */
  lastAssistantPrefixHash?: string
  /** Original working directory where this agy conversation was opened (preserves prompt cache on resume). */
  cwd?: string
}

export const LINEAGE_KEY_MARKER = '#lin:'

export function isPoolAccountId(id: string): boolean {
  return id !== '' && (isGeminiKeyAccountId(id) || /^acc_[A-Za-z0-9_]+$/.test(id))
}

export function accountIdSuffixOf(key: string, base: string): string | null {
  if (base === '' || !key.startsWith(base + ':')) return null
  const suffix = key.slice(base.length + 1)
  return isPoolAccountId(suffix) ? suffix : null
}

export function accountIdForSessionKey(key: string, sessionKey: string): string | null {
  if (sessionKey === '') return null
  const direct = accountIdSuffixOf(key, sessionKey)
  if (direct !== null) return direct
  const translation = accountIdSuffixOf(key, `${sessionKey}#tsl`)
  if (translation !== null) return translation
  const marker = `${sessionKey}${LINEAGE_KEY_MARKER}`
  if (!key.startsWith(marker)) return null
  const rest = key.slice(marker.length)
  const sep = rest.indexOf(':')
  if (sep <= 0) return null
  const suffix = rest.slice(sep + 1)
  return isPoolAccountId(suffix) ? suffix : null
}

export function lineageBindingKey(sessionKey: string, lineage: string): string {
  return lineage !== '' && sessionKey !== '' ? `${sessionKey}${LINEAGE_KEY_MARKER}${lineage}` : sessionKey
}

export function isSessionBindingKey(key: string, sessionKey: string): boolean {
  if (sessionKey === '') return false
  return key === sessionKey || key.startsWith(sessionKey + ':') || key.startsWith(`${sessionKey}${LINEAGE_KEY_MARKER}`)
}

export function purgeSessionBindingKeys(
  store: { all(): Readonly<Record<string, unknown>>; delete(key: string): void },
  sessionKey: string,
  keep?: string,
): string[] {
  const removed: string[] = []
  if (sessionKey === '') return removed
  for (const key of Object.keys(store.all())) {
    if (key === keep) continue
    if (!isSessionBindingKey(key, sessionKey)) continue
    store.delete(key)
    removed.push(key)
  }
  return removed
}

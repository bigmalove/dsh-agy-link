// Typed plugin extensions to dsh-llm's GenerateOptions.
//
// `GenerateOptions.purpose` is the host's own union ('compaction' |
// 'session-title'); this plugin adds two private routes. Extending the
// interface is impossible (the unions would intersect to never), so the
// adapter accepts the host type at the boundary and narrows to this alias
// internally. Before this file every access was an `options as { agyX?: ... }`
// cast (six of them in the adapter alone).
import type { GenerateOptions } from '@deepseek-ai/dsh-llm'
import type { AgyEvent, AgyTransportMode, PermissionMode } from './types.ts'

export type KnownAgyPurpose = 'chat' | 'compaction' | 'session-title' | 'translation' | 'image'
/**
 * A declared purpose. `dsh-llm` lets producer packages declare their own
 * purposes (module augmentation of `LlmRequestPurposeMap`) and states that a
 * forwarding adapter may accept any string, so this alias stays open instead
 * of narrowing the host's value to a compile-time lie (issue #262).
 */
export type AgyPurpose = KnownAgyPurpose | (string & {})

export interface AgyTranslateSession {
  /** Persona + how to read the DSH session history; sent once per conversation. */
  setup: string
  /** The reply being translated; sent on every call. */
  text: string
}

export interface AgyAccountInfo {
  id: string
  /** HOME agy actually used for this run (isolated dir or the system HOME). */
  home: string
}

export interface BridgeLease {
  /** Opaque host-only receipt, never part of the MCP wire format. */
  sealTurn?(): object
  bridgeTools?: GenerateOptions['tools']
  serverName: string
  bind(owner: string): string
  resume(): void
  /**
   * Keep the bound route alive across a mid-turn continuation cut (e.g.
   * `agy_tool` mirroring replay) until `until` settles, the host turn aborts,
   * or the next step takes over.
   */
  hold?(until: Promise<void>): void
  /** Release the route. Returns true when it released synchronously. */
  close(): boolean
  /**
   * Wait (bounded) for an in-flight PTC dispatch owned by this step to finish
   * emitting its session events before the host closes the turn (issue #304).
   */
  drain?(): Promise<void>
}

export type AgyGenerateOptions = Omit<GenerateOptions, 'purpose'> & {
  purpose?: AgyPurpose
  agyTranslateSession?: AgyTranslateSession
  agyImagePrompt?: string
  agyPermissionMode?: PermissionMode
  agyAgent?: string
  agySettings?: string | Record<string, unknown>
  agyJsonSchema?: string | Record<string, unknown>
  agySandbox?: boolean
  agyTransport?: AgyTransportMode
  agyOnEvent?: (ev: AgyEvent) => void
  agyOnAccount?: (info: AgyAccountInfo) => void
  /** Extra model whose own quota bucket must be clear for this call (image generation). */
  agyQuotaModel?: string
  /** Accounts that must not serve this call (the caller is rotating a model-scoped bucket). */
  agyAvoidAccountIds?: readonly string[]
  /** Optional host-injected tool choice constraint (`'any'`, `'required'`, or named tool object). */
  toolChoice?: unknown
  /** Host tool names that must be handed back to the DSH agent loop instead of executed out-of-band. */
  hostHandoffTools?: readonly string[]
  /** Host tool names exposed on the step-scoped MCP bridge for normal execution without aborting the agy turn. */
  hostStepTools?: readonly string[]
  /** When set, route user-attached non-image files to this host MCP tool instead of staging them for AGY built-in `read_file`. */
  agyFileAttachmentTool?: string
  /**
   * Conversation branch/generation label (DSH Tavern story branches). The
   * binding is stored under `<sessionId>#lin:<label>` while `options.sessionId`
   * stays the REAL host session id, so `agents.get`, `sessions.get`, `BridgeSteps`
   * and `activeRuns` all keep resolving the live session.
   */
  agySessionLineage?: string
  /** Only Tavern foreground text turns opt into same-SID ACP rewind. */
  agyStoryTurn?: {
    id: string
    rewind?: { lineage: string; tip: string }
    /** In-process only. The serialized request always carries the full fallback tail. */
    tailAfter?: (retainedId: string, fullText: string) => { text: string; commit: () => void } | undefined
  }
  /** Turn off the heuristic compaction detector for this call (its own compaction contract). */
  agyDisableCompactionDetection?: boolean
  /**
   * Keep the host's own compaction prompt verbatim: no English summarizer
   * header/footer is wrapped around it, but the full 800k flatten budget and
   * tool-result elision still apply.
   */
  agyPreserveCompactionPrompt?: boolean
  /** Never spill context/system digests to `.md` pointer files; inline-trim to the budget. */
  agyInlineContextOnly?: boolean
  /**
   * Strategy when a history digest exceeds the single-message budget:
   * - 'chunked': feed older history chunks in earlier turns of the same agy session (no tools needed, lossless).
   * - 'archive': spill older history intact into a `.txt` archive file mounted via `--add-dir` for `read_file`.
   * - 'inline': legacy inline-only trim keeping the newest turns within one message.
   */
  agyOverflowContextMode?: 'chunked' | 'archive' | 'inline'
  /** Let an auxiliary call with tools mint a step-scoped standalone host-handoff bridge. */
  agyEnableAuxTools?: boolean
}

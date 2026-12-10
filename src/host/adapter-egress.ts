// Adapter-level route/egress/host-tool helpers.
//
// Extracted from `AgyAdapter` (module size budget): both answers depend only on
// the config plus the pool/key managers, never on adapter instance state.
import { routingPoolSharesSingleEgress, type PluginConfig } from '../common/types.ts'
import type { ManagedAccount } from '../common/pool-types.ts'
import type { EgressKeyEntry } from '../common/types/failures.ts'
import type { AgyGenerateOptions } from '../common/protocol.ts'
import { needsHostToolProtocol } from '../common/host-tool-handoff.ts'
import type { GeminiKeyPoolManager } from './gemini-key-pool.ts'
import type { AccountPoolManager } from './pool.ts'
import type { ModelResolutionDeps } from '../provider/model-resolution.ts'
import { detectSystemProxy } from './wincred.ts'

/**
 * Whether every enabled account leaves through the same proxy.
 *
 * A shared egress makes a transport failure a property of the machine's
 * network, not of the account: rotating the sticky pointer repoints the
 * session for nothing and spends the rotation budget a real quota or
 * eligibility hop needs (live 2026-10-21: one flapping proxy produced EOFs on
 * every account and the turn still rotated the pool).
 */
export function poolSharesSingleEgress(input: {
  cfg: PluginConfig
  accounts: readonly ManagedAccount[]
  keys?: readonly EgressKeyEntry[] | undefined
}): boolean {
  return routingPoolSharesSingleEgress({
    authMode: input.cfg.authMode,
    accounts: [...input.accounts],
    ...(input.keys === undefined ? {} : { keys: input.keys }),
    globalProxy: (input.cfg.proxyUrl ?? '').trim() || (detectSystemProxy() ?? ''),
    geminiBaseUrl: input.cfg.geminiBaseUrl,
  })
}

/** The model-resolution dependency view of one adapter. */
export function adapterModelDeps(input: {
  catalog: ModelResolutionDeps['catalog']
  pool?: AccountPoolManager | undefined
  geminiKeys?: GeminiKeyPoolManager | undefined
  getConfig: () => PluginConfig
  isEffortUnsupported: (model: string) => boolean
  warnOnce: (key: string, message: string) => void
}): ModelResolutionDeps {
  return {
    catalog: input.catalog,
    pool: input.pool,
    ...(input.geminiKeys === undefined ? {} : { geminiKeys: input.geminiKeys }),
    getConfig: input.getConfig,
    isEffortUnsupported: input.isEffortUnsupported,
    warnOnce: input.warnOnce,
  }
}

/**
 * Host-tool protocol demand for one call, aux included.
 *
 * `needsHostToolProtocol` is aux-aware only when the caller opted in with
 * `agyEnableAuxTools`; anything else keeps the historical chat-only reading.
 * A host-declared purpose (anything but `'chat'`) is "aux" here exactly like
 * `resolveCallContext` classifies it.
 */
export function wantsHostToolProtocol(options: AgyGenerateOptions): boolean {
  const aux = options.purpose !== undefined && options.purpose !== 'chat'
  return needsHostToolProtocol(options) || needsHostToolProtocol(options, aux)
}

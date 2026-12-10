// Adapter-private state -> `AttemptDeps` wiring.
//
// `AgyAdapter` owns the live-run tracker, the failover budget and the spawn
// throttle; the attempt machinery only sees callbacks. Building that callback
// table used to live inline in `adapter.ts`, which sat against the module size
// budget — one more line anywhere pushed it over. Keeping it here also makes
// "which private state does an attempt actually get" reviewable in one place.
import type { AttemptDeps } from '../provider/attempt.ts'
import type { AgyAdapterDeps } from '../provider/adapter-contract.ts'
import type { SpawnLimiter } from '../provider/spawn-limiter.ts'
import type { ActiveRunTracker } from './active-runs.ts'

export interface AttemptWiringInput {
  deps: AgyAdapterDeps
  activeRuns: ActiveRunTracker
  lastAccountSpawnTime: Map<string, number>
  minSpawnIntervalMs: number
  spawnLimiter: SpawnLimiter
  clearInFlightPrompt: (sessionKey: string, prompt: string) => void
  noteNetworkFailure: (sessionKey: string) => number
  clearNetworkStreak: (sessionKey: string) => void
  dropFailoverBudget: (sessionKey: string) => void
  clearRateLimitFailover: (sessionKey: string) => void
  sharesSingleEgress: () => boolean
}

export function buildAttemptDeps(input: AttemptWiringInput): AttemptDeps {
  const { deps, activeRuns } = input
  return {
    acquire: (signal?: AbortSignal) => deps.acquire(signal),
    pool: deps.pool, runs: deps.runs, store: deps.store, log: deps.log,
    onParser: deps.onParser, onRun: deps.onRun,
    ...(deps.geminiKeys === undefined ? {} : { geminiKeys: deps.geminiKeys }),
    ...(deps.onAccountUsed === undefined ? {} : { onAccountUsed: deps.onAccountUsed }),
    ...(deps.ensureFreshToken === undefined ? {} : { ensureFreshToken: deps.ensureFreshToken }),
    clearInFlightPrompt: (key: string, prompt: string) => input.clearInFlightPrompt(key, prompt),
    ...activeRuns.attemptHooks(),
    noteNetworkFailure: (key: string) => input.noteNetworkFailure(key),
    clearNetworkStreak: (key: string) => input.clearNetworkStreak(key),
    dropFailoverBudget: (key: string) => input.dropFailoverBudget(key),
    clearRateLimitFailover: (key: string) => input.clearRateLimitFailover(key),
    sharesSingleEgress: () => input.sharesSingleEgress(),
    lastAccountSpawnTime: input.lastAccountSpawnTime,
    minSpawnIntervalMs: input.minSpawnIntervalMs,
    spawnLimiter: input.spawnLimiter,
    ...(deps.runAcp === undefined ? {} : { runAcp: deps.runAcp }),
    ...(deps.bindBridgeRoute === undefined ? {} : { bindBridgeRoute: deps.bindBridgeRoute }),
    ...(deps.agyVersion === undefined ? {} : { agyVersion: deps.agyVersion }),
    ...(deps.resolveAgyVersion === undefined ? {} : { resolveAgyVersion: deps.resolveAgyVersion }),
    ...(deps.backgroundObserver === undefined ? {} : { backgroundObserver: deps.backgroundObserver }),
    ...(deps.appendAcpNotice === undefined ? {} : { appendAcpNotice: deps.appendAcpNotice }),
    ...(deps.noteAcpReport === undefined ? {} : { noteAcpReport: deps.noteAcpReport }),
    ...(deps.reinstallCredentialSlot === undefined ? {} : { reinstallCredentialSlot: deps.reinstallCredentialSlot }),
    ...(deps.hasPendingHumanSteer === undefined ? {} : { hasPendingHumanSteer: deps.hasPendingHumanSteer }),
    ...(deps.subscribeHumanSteer === undefined ? {} : { subscribeHumanSteer: deps.subscribeHumanSteer }),
  }
}

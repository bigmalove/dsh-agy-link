// Sequential pre-turn seeding for CLI transport when `agyOverflowContextMode`
// is `'chunked'` and the history digest exceeded one agy message's byte cap.
// Each chunk is delivered to the same agy conversation via stdin stream-json
// before the live prompt runs, preserving full history without requiring tools.
import { LlmError } from '@deepseek-ai/dsh-llm'
import { isGeminiKeyAccountId } from '../common/pool-types.ts'
import { Err, extractAgyQuotaBanner, looksLikeRateLimit } from '../common/types.ts'
import { readAccountCredential } from '../domain/credentials/backup.ts'
import { accountTokenFilePath } from '../domain/credentials/docs.ts'
import { resolveModelSlug } from '../domain/models/parse.ts'
import { ensureIsolatedKeychain } from '../runtime/agy/keychain.ts'
import { buildStreamInputLine, startAgyProcess, stripNulBytes } from '../runtime/agy/process.ts'
import { ensurePassthroughAgentFile, resolveEffectiveAgent } from '../runtime/agy/passthrough-agent.ts'
import { buildAgyEnv } from '../runtime/net/account-env.ts'
import { markRequestDone } from '../runtime/agy/reaper.ts'
import {
  buildAgyArgs,
  brief,
  conversationsDirFor,
  diffConversations,
  resolveEffectiveAgySettings,
  snapshotConversations,
  StreamJsonParser,
  type AttemptDeps,
  type AttemptInput,
} from './attempt.ts'

const SEED_CHUNK_TIMEOUT_MS = 120_000

/** Pick a fast reasoning effort for acknowledgement-only seed turns when effort is active. */
function seedChunkEffort(effort: string | undefined): string | undefined {
  if (effort === undefined || effort === '') return undefined
  return 'low'
}

interface SingleChunkCtx {
  input: AttemptInput
  env: NodeJS.ProcessEnv
  effectiveCwd: string
  conversationsDir: string
  mergedAddDirs: string[]
  effectiveAgySettings: string | undefined
  model: string
  effort: string | undefined
}

async function runOneCliSeedChunk(
  ctx: SingleChunkCtx,
  chunk: string,
  conversationId: string,
  index: number,
  total: number,
): Promise<string> {
  const { input, env, effectiveCwd, conversationsDir, mergedAddDirs, effectiveAgySettings, model, effort } = ctx
  const { cfg, signal } = input
  if (signal?.aborted) {
    throw new LlmError('request aborted during chunked history seeding', Err.AGY_ERROR)
  }
  const chunkPrompt = stripNulBytes(chunk)
  const before = conversationId === '' ? snapshotConversations(conversationsDir) : null
  const effectiveAgent = resolveEffectiveAgent(input.agent, cfg)
  if (effectiveAgent !== '') {
    const accountHome = input.account?.dir && !input.account.systemHome ? input.account.dir : undefined
    ensurePassthroughAgentFile(effectiveAgent, accountHome)
  }
  const args = buildAgyArgs({
    prompt: chunkPrompt,
    model,
    ...(effort === undefined ? {} : { effort }),
    ...(conversationId === '' ? {} : { conversationId }),
    permissionMode: input.permissionMode,
    timeoutMs: Math.min(cfg.timeoutMs, SEED_CHUNK_TIMEOUT_MS),
    printTimeoutMinutes: 3,
    extraArgs: cfg.extraArgs,
    addDirs: mergedAddDirs,
    sandbox: input.sandbox ?? cfg.sandbox,
    ...(effectiveAgent !== '' ? { agent: effectiveAgent } : {}),
    ...(effectiveAgySettings !== undefined ? { agySettings: effectiveAgySettings } : {}),
    promptViaStdin: true,
  })

  const parser = new StreamJsonParser()
  let observedCid = conversationId
  let resultOk = false
  let resultError = ''
  let resultResponse = ''
  const consume = (events: ReturnType<StreamJsonParser['feed']>) => {
    for (const ev of events) {
      if ('conversationId' in ev && ev.conversationId) observedCid = ev.conversationId
      if (ev.kind === 'result') {
        resultOk = ev.ok
        resultError = ev.error ?? ''
        resultResponse = ev.response
      }
    }
  }

  const proc = startAgyProcess({
    bin: input.bin,
    args,
    cwd: effectiveCwd,
    timeoutMs: Math.min(cfg.timeoutMs, SEED_CHUNK_TIMEOUT_MS),
    maxTurnMs: SEED_CHUNK_TIMEOUT_MS,
    idleGraceMs: 0,
    signal,
    env,
    stdinPayload: buildStreamInputLine(chunkPrompt),
    preemptAutoUpdate: cfg.suppressAgyAutoUpdate,
    reaper: cfg.agyReaper,
    idleKillMs: cfg.agyIdleKillMs,
    stderrKeepalive: true,
    onLine: (line) => consume(parser.feed(line + '\n')),
  })

  const outcome = await proc.outcome
  if (cfg.agyReaper && proc.child?.pid !== undefined) markRequestDone(proc.child.pid)
  consume(parser.flush())

  if (signal?.aborted) {
    throw new LlmError('request aborted during chunked history seeding', Err.AGY_ERROR)
  }
  if (observedCid === '' && before !== null) {
    const discovered = diffConversations(before, conversationsDir).conversationId
    if (discovered) observedCid = discovered
  }

  const quotaBanner = extractAgyQuotaBanner(resultResponse) ?? extractAgyQuotaBanner(resultError)
  const errText = [resultError, quotaBanner, outcome.stderrTail].filter(Boolean).join(' ')
  if (quotaBanner || (!resultOk && looksLikeRateLimit(errText))) {
    throw new LlmError(`chunked history seed ${index + 1}/${total} rate-limited: ${brief(errText)}`, Err.RATE_LIMIT)
  }
  if (!resultOk && (outcome.code !== 0 || resultError !== '')) {
    throw new LlmError(
      `chunked history seed ${index + 1}/${total} failed: ${brief(errText || 'agy exited without completing seed chunk')}`,
      Err.PROCESS_EXIT,
    )
  }
  if (observedCid === '') {
    throw new LlmError(`chunked history seed ${index + 1}/${total} did not return a conversationId`, Err.PROCESS_EXIT)
  }
  return observedCid
}

/**
 * Feed `input.seedPrompts` sequentially into one agy conversation (creating it
 * on chunk 1, resuming via `--conversation` on subsequent chunks) and return
 * the resulting `conversationId` for the live turn to continue.
 */
export async function seedCliConversationChunks(
  deps: AttemptDeps,
  input: AttemptInput,
): Promise<string> {
  const chunks = input.seedPrompts ?? []
  if (chunks.length === 0) return input.binding?.conversationId ?? ''

  const { cfg, account, sessionKey, workspaceRoot } = input
  if (account?.dir) {
    ensureIsolatedKeychain(account.dir)
    if (!account.systemHome && !isGeminiKeyAccountId(account.id)) {
      readAccountCredential(accountTokenFilePath(account, account.dir), deps.log)
    }
  }
  const env = buildAgyEnv({
    ...(account === undefined ? {} : { account }),
    cfg,
    ...(sessionKey === '' ? {} : { sessionId: sessionKey }),
    telemetryFlags: cfg.disableTelemetry,
  })
  const ctx: SingleChunkCtx = {
    input,
    env,
    effectiveCwd: input.persistBinding && input.binding?.cwd ? input.binding.cwd : workspaceRoot,
    conversationsDir: conversationsDirFor(account?.dir ? account.dir : undefined),
    mergedAddDirs: Array.from(new Set([...input.addDirs, ...(cfg.addDirs ?? [])].map((d) => d.trim()).filter(Boolean))),
    effectiveAgySettings: resolveEffectiveAgySettings(input),
    model: resolveModelSlug(input.activeModel || cfg.defaultModel),
    effort: seedChunkEffort(input.effort),
  }

  let conversationId = input.persistBinding ? (input.binding?.conversationId ?? '') : ''
  deps.log?.(`chunked context seed (cli): feeding ${chunks.length} history chunk(s) before live turn`)
  for (let i = 0; i < chunks.length; i++) {
    conversationId = await runOneCliSeedChunk(ctx, chunks[i]!, conversationId, i, chunks.length)
  }
  return conversationId
}

export async function maybeSeedCliChunks(
  deps: AttemptDeps,
  attemptInput: AttemptInput,
  slot: { releaseOnce(): void },
): Promise<void> {
  if (!attemptInput.seedPrompts?.length) return
  try {
    const seededCid = await seedCliConversationChunks(deps, attemptInput)
    attemptInput.binding = { ...(attemptInput.binding ?? { lastMessageCount: 0, updatedAt: Date.now(), model: attemptInput.activeModel }), conversationId: seededCid }
  } catch (err) {
    slot.releaseOnce()
    deps.clearInFlightPrompt(attemptInput.sessionKey, attemptInput.prompt)
    throw err
  }
}

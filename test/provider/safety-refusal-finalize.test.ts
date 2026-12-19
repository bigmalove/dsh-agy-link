import test from 'node:test'
import assert from 'node:assert/strict'
import { finalizeAttempt, isSafetyRefusalFailure } from '../../src/provider/finalize.ts'
import { acpPromptResultToAgyEvent } from '../../src/features/acp/protocol.ts'
import { extractAgyFailureBanner, isAgyFailureBanner } from '../../src/common/types/diagnostics.ts'
import { RunRecording } from '../../src/host/recording.ts'
import { Err } from '../../src/common/types.ts'
import type { SessionBinding, SessionStore } from '../../src/host/sessions.ts'
import type { AccountPoolManager } from '../../src/host/pool.ts'
import type { ManagedAccount } from '../../src/common/pool-types.ts'

function memoryStore(initial: Record<string, SessionBinding> = {}): SessionStore {
  const map = new Map<string, SessionBinding>(Object.entries(initial))
  return {
    get: (k: string) => map.get(k),
    set: (k: string, v: SessionBinding) => { map.set(k, v) },
    delete: (k: string) => map.delete(k),
    all: () => Object.fromEntries(map.entries()),
  } as unknown as SessionStore
}

function fakePool() {
  const advanced: Array<{ id: string; family: string; model?: string }> = []
  const failed: Array<{ id: string; family: string }> = []
  const pool = {
    advanceAccount(id: string, family: string, model?: string) {
      advanced.push({ id, family, model })
    },
    recordFailure(id: string, family: string) {
      failed.push({ id, family })
    },
    recordSuccess() {},
    noteAuthFailure() {},
    markAuthRequired() {},
  } as unknown as AccountPoolManager
  return { pool, advanced, failed }
}

const dummyAccount: ManagedAccount = {
  id: 'acc-1',
  alias: 'a1',
  email: 'a1@example.com',
  dir: '/tmp/acc-1',
  enabled: true,
} as ManagedAccount

test('acpPromptResultToAgyEvent attaches explicit refusal message when stopReason is refusal without error', () => {
  const ev = acpPromptResultToAgyEvent('sid-1', { stopReason: 'refusal' }, '')
  assert.equal(ev.kind, 'result')
  if (ev.kind === 'result') {
    assert.equal(ev.ok, false)
    assert.match(ev.error ?? '', /refused/i)
  }
})

test('finalizeAttempt drops stale binding and advances pool without cooldown on ACP refusal', async () => {
  const rec = new RunRecording()
  rec.append({
    kind: 'result',
    conversationId: 'conv-safe-1',
    ok: false,
    response: '',
    error: 'ACP prompt refused (content safety policy)',
    usage: {},
    raw: { stopReason: 'refusal' },
  })
  const store = memoryStore({
    'sess-1:acc-1': {
      conversationId: 'conv-safe-1',
      lastMessageCount: 6,
      updatedAt: Date.now() - 1000,
      model: 'gemini-3-pro',
    },
  })
  const { pool, advanced, failed } = fakePool()
  const failure = {
    kind: 'error' as const,
    code: Err.AGY_ERROR,
    message: 'ACP prompt refused (content safety policy)',
  }

  await finalizeAttempt({
    rec,
    outcome: { aborted: false, capped: false, timedOut: false, code: 1, signal: null, stdout: '', stderrTail: '', durationMs: 120 },
    failure,
    store,
    pool,
    account: dummyAccount,
    family: 'google',
    persistBinding: true,
    sessionAccountKey: 'sess-1:acc-1',
    binding: store.get('sess-1:acc-1'),
    conversationId: 'conv-safe-1',
    messages: [],
    model: 'gemini-3-pro',
    activeModel: 'gemini-3-pro',
    superseded: false,
    newlySentImageIds: [],
    rawErrText: 'ACP prompt refused (content safety policy)',
    runLogText: '',
    silentTimeout: false,
    sessionKey: 'sess-1',
    clearNetworkStreak: () => {},
    dropFailoverBudget: () => {},
    clearRateLimitFailover: () => {},
    sharesSingleEgress: () => false,
  })

  assert.equal(store.get('sess-1:acc-1'), undefined, 'refused conversation binding must be dropped')
  assert.equal(advanced.length, 1, 'pool pointer should advance to another account')
  assert.equal(advanced[0]?.id, 'acc-1')
  assert.equal(failed.length, 0, 'safety refusal must not apply a cooldown penalty')
})

test('finalizeAttempt drops binding and advances pool on PROHIBITED_CONTENT safety error, but keeps binding on ordinary process exit', async () => {
  const store = memoryStore({
    'sess-2:acc-1': {
      conversationId: 'conv-2',
      lastMessageCount: 4,
      updatedAt: Date.now() - 1000,
      model: 'gemini-3-pro',
    },
  })
  const { pool, advanced, failed } = fakePool()
  const rec = new RunRecording()
  const safetyInput = {
    rec,
    outcome: { aborted: false, capped: false, timedOut: false, code: 1, signal: null, stdout: '', stderrTail: '', durationMs: 80 },
    failure: { kind: 'error' as const, code: Err.PROCESS_EXIT, message: 'agy exited with code 1: PROHIBITED_CONTENT' },
    store,
    pool,
    account: dummyAccount,
    family: 'google' as const,
    persistBinding: true,
    sessionAccountKey: 'sess-2:acc-1',
    binding: store.get('sess-2:acc-1'),
    conversationId: 'conv-2',
    messages: [],
    model: 'gemini-3-pro',
    activeModel: 'gemini-3-pro',
    superseded: false,
    newlySentImageIds: [],
    rawErrText: 'PROHIBITED_CONTENT',
    runLogText: '',
    silentTimeout: false,
    sessionKey: 'sess-2',
    clearNetworkStreak: () => {},
    dropFailoverBudget: () => {},
    clearRateLimitFailover: () => {},
    sharesSingleEgress: () => false,
  }
  assert.equal(isSafetyRefusalFailure(safetyInput, safetyInput.failure), true)
  await finalizeAttempt(safetyInput)
  assert.equal(store.get('sess-2:acc-1'), undefined)
  assert.equal(advanced.length, 1)
  assert.equal(failed.length, 0)

  // Ordinary non-safety process exit keeps the resumable binding untouched and does not rotate.
  const store2 = memoryStore({
    'sess-3:acc-1': {
      conversationId: 'conv-3',
      lastMessageCount: 4,
      updatedAt: Date.now() - 1000,
      model: 'gemini-3-pro',
    },
  })
  const pool2 = fakePool()
  const normalInput = {
    ...safetyInput,
    store: store2,
    pool: pool2.pool,
    sessionAccountKey: 'sess-3:acc-1',
    binding: store2.get('sess-3:acc-1'),
    conversationId: 'conv-3',
    sessionKey: 'sess-3',
    failure: { kind: 'error' as const, code: Err.PROCESS_EXIT, message: 'agy exited with code 1: unexpected EOF' },
    rawErrText: 'unexpected EOF',
  }
  assert.equal(isSafetyRefusalFailure(normalInput, normalInput.failure), false)
  await finalizeAttempt(normalInput)
  assert.equal(store2.get('sess-3:acc-1')?.conversationId, 'conv-3')
  assert.equal(pool2.advanced.length, 0)
})

test('isAgyFailureBanner and extractAgyFailureBanner match agy two-line content safety executor banner', () => {
  const banner = [
    "⚠ agent executor error: generating and executing: A response attempt was blocked by content safety filters: The prompt could not be submitted. The prompt contains sensitive words that violate Google's [Generative AI Prohibited Use policy](https://policies.google.com/terms/generative-ai/use-policy). Try rephrasing the prompt. If you think this was an error, [send feedback](https://aistudio.google.com/docs/troubleshooting).",
    'Output retries exhausted after 4 attempts',
  ].join('\n')
  assert.equal(isAgyFailureBanner(banner), true)
  assert.equal(extractAgyFailureBanner('\n' + banner + '\n'), banner)
})

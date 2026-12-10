// Model-scoped quota refusals must never cool a whole family.
//
// Observed live 2026-11-23: account "ele" (Pro, Google family at 20%, Argon at
// 80%) was put into a 4h32m `google` cooldown by an IMAGE-model 429:
//   `ResourceExhausted, HTTP 429: You have exhausted your capacity on this
//    model. Your quota will reset after 4h32m32s.`
// Gemini text models still had 20% left, yet the family left rotation. These
// tests pin the taxonomy, the live-failover behaviour, and the startup cleanup.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import {
  isDirectToolQuotaExhausted,
  createLiveQuotaController,
} from '../../../src/provider/quota-failover.ts'
import {
  isImageModelId,
  isModelScopedQuotaFailure,
  looksLikeHardRateLimit,
} from '../../../src/common/types.ts'
import { AccountPoolManager } from '../../../src/host/pool.ts'
import { QuotaService } from '../../../src/host/quota.ts'
import type { AgyEvent } from '../../../src/common/types.ts'

const IMAGE_429 =
  'transport error (ResourceExhausted, HTTP 429): You have exhausted your capacity on this model. Your quota will reset after 4h32m32s.: RESOURCE_EXHAUSTED (code 429)'
const IMAGE_JSON_429 =
  '429 Too Many Requests {"error":{"code":429,"status":"RESOURCE_EXHAUSTED","details":[{"reason":"QUOTA_EXHAUSTED","metadata":{"model":"gemini-3.1-flash-image","quotaResetDelay":"4h58m46s"}}]}}'
const FAMILY_429 = 'Individual quota reached. Please upgrade your subscription to increase your limits. Resets in 42m9s.'

test('model-scoped taxonomy: image / "on this model" yes, family quota no', () => {
  assert.equal(looksLikeHardRateLimit(IMAGE_429), true, 'still a hard 429 for the retry decision')
  assert.equal(isModelScopedQuotaFailure(IMAGE_429), true)
  assert.equal(isModelScopedQuotaFailure(IMAGE_JSON_429), true)
  assert.equal(isModelScopedQuotaFailure(FAMILY_429), false)
  assert.equal(isModelScopedQuotaFailure('RESOURCE_EXHAUSTED: quota exceeded'), false)
  assert.equal(isImageModelId('gemini-3.1-flash-image'), true)
  assert.equal(isImageModelId('gemini-4-hydrogen-xhigh'), false)
})

test('direct tool 429: generate_image is flagged model-scoped, subagent family quota is not', () => {
  const img = isDirectToolQuotaExhausted({
    kind: 'step',
    stepKind: 'tool',
    state: 'ERROR',
    tool: { name: 'generate_image', args: {}, error: IMAGE_429 },
  } as unknown as AgyEvent)
  assert.equal(img?.modelScoped, true)

  const sub = isDirectToolQuotaExhausted({
    kind: 'step',
    stepKind: 'tool',
    state: 'ERROR',
    tool: { name: 'invoke_subagent', args: {}, error: FAMILY_429 },
  } as unknown as AgyEvent)
  assert.equal(sub?.modelScoped, false)
})

test('live failover: a model-scoped 429 pauses only that model, keeps the turn on the account', () => {
  const calls = { record: 0, advance: 0, model: 0, kills: 0 }
  const pool = {
    getAccounts: () => [],
    getAccount: () => undefined,
    isAccountEligibleForModel: () => false,
    isAccountEligible: () => false,
    recordFailure: () => { calls.record += 1 },
    recordModelFailure: () => { calls.model += 1 },
    advanceAccount: () => { calls.advance += 1 },
  }
  const ctrl = createLiveQuotaController({
    pool: pool as never,
    account: { id: 'acc-ele' } as never,
    inputFamily: 'google',
    activeModel: 'gemini-4-neon',
    emitNotice: () => undefined,
    onTriggerKill: () => { calls.kills += 1 },
  })
  ctrl.handleQuotaExhausted({ source: 'tool-step', errorText: IMAGE_429, modelScoped: true, model: 'gemini-3.1-flash-image' })
  assert.equal(calls.record, 0, 'no family cooldown for a model-scoped refusal')
  assert.equal(calls.advance, 0, 'the turn must NOT move to another account')
  assert.equal(calls.model, 0, '429 model cooldowns are gone: not even the image bucket is locked')
  assert.equal(calls.kills, 0)
  assert.equal(ctrl.failoverState(), null)
  assert.equal(ctrl.cooledFamilies().size, 0)

  // A genuine family refusal records no cooldown either, and with no alternative
  // account the running turn is kept instead of being killed.
  const ctrl2 = createLiveQuotaController({
    pool: pool as never,
    account: { id: 'acc-ele' } as never,
    inputFamily: 'google',
    activeModel: 'gemini-4-neon',
    emitNotice: () => undefined,
    onTriggerKill: () => { calls.kills += 1 },
  })
  ctrl2.handleQuotaExhausted({ source: 'tool-step', errorText: FAMILY_429 })
  assert.equal(calls.record, 0, 'a family 429 no longer writes a cooldown')
  assert.equal(calls.advance, 0)
  assert.equal(calls.kills, 0, 'no alternative account -> do not kill the running turn')
  assert.equal(ctrl2.failoverState(), null)

  // With an alternative account available the turn still switches accounts.
  const altPool = {
    ...pool,
    getAccounts: () => [{ id: 'acc-ele' }, { id: 'acc-backup', alias: 'backup' }],
    isAccountEligibleForModel: () => true,
    isAccountEligible: () => true,
  }
  const ctrl3 = createLiveQuotaController({
    pool: altPool as never,
    account: { id: 'acc-ele' } as never,
    inputFamily: 'google',
    activeModel: 'gemini-4-neon',
    emitNotice: () => undefined,
    onTriggerKill: () => { calls.kills += 1 },
  })
  ctrl3.handleQuotaExhausted({ source: 'tool-step', errorText: FAMILY_429 })
  assert.equal(calls.kills, 1, 'an eligible alternative account still triggers a cross-account switch')
  assert.notEqual(ctrl3.failoverState(), null)
  assert.equal(calls.record, 0)
})

test('live failover: repeated model-scoped 429s never leak into family cooldown or kill the session', () => {
  let kills = 0
  let modelFailures = 0
  let familyFailures = 0
  let notices = 0
  const pool = {
    getAccounts: () => [{ id: 'acc-1' }, { id: 'acc-2', alias: 'backup' }],
    isAccountEligibleForModel: () => true,
    isAccountEligible: () => true,
    recordModelFailure: () => { modelFailures += 1 },
    recordFailure: () => { familyFailures += 1 },
  }
  const ctrl = createLiveQuotaController({
    pool: pool as never,
    account: { id: 'acc-1' } as never,
    inputFamily: 'google',
    activeModel: 'gemini-4-neon',
    emitNotice: () => { notices += 1 },
    onTriggerKill: () => { kills += 1 },
  })

  for (let i = 0; i < 3; i++) {
    ctrl.handleQuotaExhausted({
      source: 'tool-step',
      errorText: IMAGE_429,
      modelScoped: true,
      model: 'gemini-3.1-flash-image',
    })
  }
  assert.equal(kills, 0, 'repeated model-scoped 429s must never cancel/rotate the session')
  assert.equal(modelFailures, 0, '429 model cooldowns are gone: no model bucket is locked')
  assert.equal(notices, 0)
  assert.equal(familyFailures, 0, 'family cooldown must stay untouched')
  assert.equal(ctrl.cooledFamilies().size, 0, 'family cooled set must not be polluted by a model-scoped refusal')
  assert.equal(ctrl.failoverState(), null)

  // A subsequent genuine family refusal still switches accounts (cooldown-free)
  // when an alternative is eligible.
  ctrl.handleQuotaExhausted({ source: 'tool-step', errorText: FAMILY_429 })
  assert.equal(familyFailures, 0)
  assert.equal(kills, 1)
  assert.notEqual(ctrl.failoverState(), null)
})

test('startup migration: every persisted 429 cooldown is purged on load, accounts stay usable', () => {
  const dir = mkdtempSync(join(tmpdir(), 'agy-model-scoped-'))
  try {
    const pool = new AccountPoolManager(dir)
    const acc = pool.getAccounts()[0]!
    // 429s no longer write cooldowns at all — not family, not model, not credits.
    pool.recordFailure(acc.id, 'google', IMAGE_429)
    assert.equal(pool.getAccount(acc.id)?.cooldowns?.google, undefined, 'recordFailure writes no cooldown')
    assert.equal(pool.getAccount(acc.id)?.modelCooldowns, undefined, 'recordModelFailure writes no cooldown')
    assert.equal(pool.getAccount(acc.id)?.creditsCooldown, undefined)
    assert.equal(pool.isAccountEligible(pool.getAccount(acc.id)!, 'google'), true, 'account stays usable after a 429')

    // Simulate a pool.json written by an older version that still persisted timers.
    const file = join(dir, 'pool.json')
    const doc = JSON.parse(readFileSync(file, 'utf8')) as { accounts: Record<string, unknown>[] }
    const raw = doc.accounts.find((a) => a.id === acc.id)!
    const future = Date.now() + 4 * 3_600_000
    raw.cooldowns = { google: { cooldownUntil: future, reason: IMAGE_429, consecutiveFailures: 1 } }
    raw.modelCooldowns = { 'gemini-3.1-flash-image': { cooldownUntil: future, reason: IMAGE_429, consecutiveFailures: 1 } }
    raw.creditsCooldown = { cooldownUntil: future, reason: '429', consecutiveFailures: 1 }
    writeFileSync(file, JSON.stringify(doc), 'utf8')

    const reopened = new AccountPoolManager(dir)
    const reloaded = reopened.getAccount(acc.id)!
    assert.deepEqual(reloaded.cooldowns, {}, 'legacy family cooldowns purged on load')
    assert.equal(reloaded.modelCooldowns, undefined, 'legacy model cooldowns purged on load')
    assert.equal(reloaded.creditsCooldown, undefined, 'legacy credits cooldown purged on load')
    assert.equal(reopened.isAccountEligible(reloaded, 'google'), true, 'reloaded account is immediately usable')
  } finally {
    rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 30 })
  }
})

test('CLI usage negative cache: a timed-out probe is skipped instead of costing another 20s', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'agy-cli-skip-'))
  try {
    const pool = new AccountPoolManager(dir)
    const acc = pool.getAccounts()[0]!
    const quota = new QuotaService(pool, () => '', () => '1.5.15', { bin: () => '/nonexistent/agy-test' })
    const skip = (quota as unknown as { cliUsageSkipUntil: Map<string, number> }).cliUsageSkipUntil
    skip.set(acc.id, Date.now() + 60_000)
    const started = Date.now()
    const groups = await (quota as unknown as {
      readCliUsageFamilies: (a: unknown) => Promise<Record<string, unknown> | null>
    }).readCliUsageFamilies(acc)
    assert.equal(groups, null)
    assert.ok(Date.now() - started < 1000, 'skipped without spawning agy')
  } finally {
    rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 30 })
  }
})

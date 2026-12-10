import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { isThirdPartyQuotaError } from '../../src/common/types.ts'
import type { ManagedAccount } from '../../src/common/pool-types.ts'
import { AccountPoolManager } from '../../src/host/pool.ts'
import { settleRunFailure, type RunFailureFacts } from '../../src/host/run-settlement.ts'
import { createLiveQuotaController, createPoolQuotaHooks } from '../../src/provider/quota-failover.ts'

const THIRD_PARTY_ERR =
  'RESOURCE_EXHAUSTED (code 429): You have reached your third-party quota limit. Please switch to Gemini models or wait for reset.'

test('isThirdPartyQuotaError matches explicit third-party / Gemini redirect messages only', () => {
  assert.equal(isThirdPartyQuotaError(THIRD_PARTY_ERR), true)
  assert.equal(isThirdPartyQuotaError('Third party quota exhausted'), true)
  assert.equal(isThirdPartyQuotaError('Please switch to Gemini models to continue.'), true)
  assert.equal(isThirdPartyQuotaError('RESOURCE_EXHAUSTED: individual quota reached'), false)
  assert.equal(isThirdPartyQuotaError(undefined), false)
})

test('AccountPoolManager.recordFailure redirects third-party quota on google/argon to anthropic+openai without writing any cooldown', () => {
  const dir = mkdtempSync(join(tmpdir(), 'agy-3p-quota-'))
  const pool = new AccountPoolManager(dir)
  const acc1 = pool.getAccounts()[0]!
  const acc2 = pool.commitStagingAccount('acc_second', join(dir, 'acc_second'), 'second')
  pool.setActiveAccount(acc1.id, 'google')
  pool.setActiveAccount(acc1.id, 'anthropic')
  pool.setActiveAccount(acc1.id, 'openai')

  pool.recordFailure(acc1.id, 'google', THIRD_PARTY_ERR)

  const updated = pool.getAccounts().find((a) => a.id === acc1.id)!
  assert.equal(updated.cooldowns?.google, undefined, 'google must never be cooled by a third-party quota error')
  assert.equal(updated.cooldowns?.argon, undefined, 'argon must never be cooled by a third-party quota error')
  assert.equal(updated.cooldowns?.anthropic, undefined, '429 cooldowns are disabled: anthropic stays unlocked')
  assert.equal(updated.cooldowns?.openai, undefined, '429 cooldowns are disabled: openai stays unlocked')
  assert.equal(pool.getPoolData().activeAccountIds?.google, acc1.id, 'google active account pointer stays untouched')
  assert.equal(pool.getPoolData().activeAccountIds?.anthropic, acc2.id, 'anthropic pointer advances to next account')
  assert.equal(pool.getPoolData().activeAccountIds?.openai, acc2.id, 'openai pointer advances to next account')
})

test('settleRunFailure routes model-less third-party quota errors on google to anthropic', () => {
  const calls: Array<[string, ...unknown[]]> = []
  const pool = {
    markAuthRequired: (...a: unknown[]) => { calls.push(['markAuthRequired', ...a]) },
    recordFailure: (...a: unknown[]) => { calls.push(['recordFailure', ...a]) },
    advanceAccount: (...a: unknown[]) => { calls.push(['advanceAccount', ...a]); return null },
    noteAuthFailure: (...a: unknown[]) => { calls.push(['noteAuthFailure', ...a]); return true },
  }
  const account = { id: 'acc_1', dir: '/tmp/a', enabled: true } as unknown as ManagedAccount
  const facts: RunFailureFacts = {
    rawErr: THIRD_PARTY_ERR,
    resultText: '',
    resultOk: false,
    resultError: THIRD_PARTY_ERR,
    text: '',
  }

  const out = settleRunFailure(pool, account, 'google', 'gemini-4-neon', facts)
  assert.equal(out?.kind, 'quota')
  assert.deepEqual(calls.map((c) => c[0]), ['advanceAccount', 'advanceAccount'], '429 only rotates accounts, never records a cooldown')
  assert.equal(calls[0]?.[2], 'anthropic')
  assert.equal(calls[1]?.[2], 'google')
})

test('createLiveQuotaController and createPoolQuotaHooks never cool google on third-party quota errors', () => {
  const dir = mkdtempSync(join(tmpdir(), 'agy-3p-live-'))
  const pool = new AccountPoolManager(dir)
  const acc1 = pool.getAccounts()[0]!
  pool.commitStagingAccount('acc_second', join(dir, 'acc_second'), 'second')

  const ctrl = createLiveQuotaController({
    pool,
    account: acc1,
    inputFamily: 'google',
    activeModel: 'gemini-4-neon',
    emitNotice: () => {},
    onTriggerKill: () => {},
  })

  ctrl.handleQuotaExhausted({
    source: 'subagent-transcript',
    errorText: THIRD_PARTY_ERR,
  })

  const state = ctrl.failoverState()
  assert.equal(state?.family, 'anthropic')
  assert.equal(state?.crossFamily, true)
  const afterLive = pool.getAccounts().find((a) => a.id === acc1.id)!
  assert.equal(afterLive.cooldowns?.google, undefined)
  assert.equal(afterLive.cooldowns?.anthropic, undefined, '429 cooldowns are disabled: live failover never cools a family')
  assert.equal(afterLive.cooldowns?.openai, undefined)

  // Also verify createPoolQuotaHooks.onQuotaExhausted
  const dir2 = mkdtempSync(join(tmpdir(), 'agy-3p-hooks-'))
  const pool2 = new AccountPoolManager(dir2)
  const a1 = pool2.getAccounts()[0]!
  const a2 = pool2.commitStagingAccount('acc_second', join(dir2, 'acc_second'), 'second')
  const hooks = createPoolQuotaHooks(pool2)
  hooks.onQuotaExhausted(a1.id, 'gemini-4-neon', THIRD_PARTY_ERR)
  const afterHook = pool2.getAccounts().find((a) => a.id === a1.id)!
  assert.equal(afterHook.cooldowns?.google, undefined)
  assert.equal(afterHook.cooldowns?.anthropic, undefined)
  assert.equal(afterHook.cooldowns?.openai, undefined)
  assert.equal(pool2.getPoolData().activeAccountIds?.anthropic, a2.id, 'multi-account pool still advances the redirected family')
  assert.equal(pool2.getPoolData().activeAccountIds?.google, a2.id, 'and the originating family rotates too')
})

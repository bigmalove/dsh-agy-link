// Lineage (branch/generation) bindings for DSH Tavern story branches.
//
// `options.sessionId` must stay the REAL host session id so `agents.get`,
// `sessions.get`, `BridgeSteps`, `activeRuns` and the session view all resolve
// the live session. The BRANCH therefore lives in the binding KEY only:
// `<sessionId>#lin:<label>` (item 3).
import assert from 'node:assert/strict'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import type { Message } from '@deepseek-ai/dsh-llm'
import { defaultConfig } from '../../src/common/types.ts'
import type { AgyGenerateOptions } from '../../src/common/protocol.ts'
import { defaultPoolData, type ManagedAccount } from '../../src/common/pool-types.ts'
import { pruneDeletedSessionBindings, stickyAccount } from '../../src/provider/account-selection.ts'
import type { CallContext } from '../../src/provider/call-context.ts'
import { buildPromptPlan } from '../../src/provider/prompt.ts'
import { resolvePromptBinding, type PromptPlanDeps } from '../../src/provider/prompt-binding.ts'
import {
  accountIdForSessionKey,
  accountIdSuffixOf,
  isPoolAccountId,
  lineageBindingKey,
  SessionStore,
  type SessionBinding,
} from '../../src/host/sessions.ts'

// Item 1: the five protocol extensions must exist and stay optional.
const typedOptions: AgyGenerateOptions = {
  provider: 'antigravity',
  model: 'gemini-4-hydrogen',
  messages: [],
  agySessionLineage: 'v2',
  agyDisableCompactionDetection: true,
  agyPreserveCompactionPrompt: true,
  agyInlineContextOnly: true,
  agyEnableAuxTools: true,
}

function user(text: string): Message {
  return { role: 'user', content: [{ type: 'text', text }] } as unknown as Message
}

function binding(conversationId: string): SessionBinding {
  return { conversationId, lastMessageCount: 1, updatedAt: Date.now(), model: 'gemini-4-hydrogen' }
}

function ctx(sessionKey: string): CallContext {
  return {
    cfg: defaultConfig(),
    bin: '/bin/agy',
    purpose: 'chat',
    isReview: false,
    isTitle: false,
    isCompaction: false,
    isTranslate: false,
    isImage: false,
    isCustomAux: false,
    isAux: false,
    translateSession: null,
    isTranslateSession: false,
    permissionMode: 'skip',
    sessionKey,
    workspaceRoot: '/tmp',
    neutralAuxWorkspace: false,
    isCodeMode: false,
    hasToolSupport: false,
  }
}

function resolveDeps(store: SessionStore): PromptPlanDeps {
  return {
    store,
    getActiveRun: () => undefined,
    recentlyCompactedSessions: new Map(),
    deliverContext: async (d) => d,
  }
}

function resolveInput(store: SessionStore, bindingKey: string, extra: Record<string, unknown> = {}) {
  const sessionKey = 'sess-lin'
  return {
    cfg: defaultConfig(),
    ctx: ctx(sessionKey),
    account: undefined,
    activeModel: 'gemini-4-hydrogen',
    currentModel: 'gemini-4-hydrogen',
    persistBinding: true,
    bindingKey,
    sessionAccountKey: bindingKey,
    messages: [user('继续')],
    lastAssistantIdx: -1,
    deps: resolveDeps(store),
    ...extra,
  }
}

test('account-key grammar: only real pool accounts count as an account suffix', () => {
  assert.equal(isPoolAccountId('acc_primary'), true)
  assert.equal(isPoolAccountId('acc_1712345678_ab12'), true)
  assert.equal(isPoolAccountId('gemini_key:key-1'), true)
  assert.equal(isPoolAccountId('v2'), false)
  assert.equal(isPoolAccountId('branch-label'), false)

  assert.equal(accountIdSuffixOf('s:acc_1', 's'), 'acc_1')
  assert.equal(accountIdSuffixOf('s#lin:v2:acc_1', 's'), null)
  assert.equal(accountIdSuffixOf('s#lin:v2:acc_1', 's#lin:v2'), 'acc_1')
  assert.equal(accountIdSuffixOf('s#lin:v2', 's#lin:v2'), null)

  // Bare, translation, and lineage account rows all belong to the session.
  assert.equal(accountIdForSessionKey('s:acc_1', 's'), 'acc_1')
  assert.equal(accountIdForSessionKey('s#tsl:acc_1', 's'), 'acc_1')
  assert.equal(accountIdForSessionKey('s#lin:v2:acc_1', 's'), 'acc_1')
  assert.equal(accountIdForSessionKey('s#lin:v2', 's'), null)
  assert.equal(accountIdForSessionKey('other:acc_1', 's'), null)

  assert.equal(lineageBindingKey('s', 'v2'), 's#lin:v2')
  assert.equal(lineageBindingKey('s', ''), 's')
  assert.equal(lineageBindingKey('', 'v2'), '')
})

test('buildPromptPlan keys the branch under #lin:<label> while ctx.sessionKey stays the real session id', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'agy-lineage-plan-'))
  try {
    const store = new SessionStore(join(dir, 'sessions.json'))
    const plan = await buildPromptPlan({
      options: { ...typedOptions, messages: [user('分支开始')] },
      cfg: defaultConfig(),
      ctx: ctx('sess-real-id'),
      policy: { aux: false, pinLowEffort: false, mirrorTools: true, persistBinding: () => true },
      account: undefined,
      model: 'gemini-4-hydrogen',
      activeModel: 'gemini-4-hydrogen',
      deps: resolveDeps(store),
    })
    assert.equal(plan.bindingKey, 'sess-real-id#lin:v2')
    assert.equal(plan.sessionAccountKey, 'sess-real-id#lin:v2')
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('entering a new lineage purges the previous generation and the bare keys in-process', () => {
  const dir = mkdtempSync(join(tmpdir(), 'agy-lineage-purge-'))
  try {
    const store = new SessionStore(join(dir, 'sessions.json'))
    store.set('sess-lin', binding('conv-bare'))
    store.set('sess-lin:acc_1', binding('conv-bare-acc'))
    store.set('sess-lin#tsl', binding('conv-translation'))
    store.set('sess-lin#lin:v1', binding('conv-v1'))
    store.set('sess-lin#lin:v1:acc_1', binding('conv-v1-acc'))

    const resolved = resolvePromptBinding(resolveInput(store, 'sess-lin#lin:v2', { lineage: 'v2' }))
    assert.equal(resolved.binding, undefined, 'a brand-new lineage starts with no conversation')
    assert.equal(store.get('sess-lin'), undefined)
    assert.equal(store.get('sess-lin:acc_1'), undefined)
    assert.equal(store.get('sess-lin#lin:v1'), undefined)
    assert.equal(store.get('sess-lin#lin:v1:acc_1'), undefined)
    assert.notEqual(store.get('sess-lin#tsl'), undefined, 'the translation conversation is a separate binding')
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('the active lineage keeps its own account key and never adopts a colon sub-key as a conversation', () => {
  const dir = mkdtempSync(join(tmpdir(), 'agy-lineage-own-'))
  try {
    const store = new SessionStore(join(dir, 'sessions.json'))
    store.set('sess-lin#lin:v2:acc_2', binding('conv-v2-acc'))
    store.set('sess-lin#lin:v1', binding('conv-v1'))

    const own = resolvePromptBinding(resolveInput(store, 'sess-lin#lin:v2', { lineage: 'v2', sessionAccountKey: 'sess-lin#lin:v2:acc_2' }))
    assert.equal(own.binding?.conversationId, 'conv-v2-acc')
    assert.notEqual(store.get('sess-lin#lin:v1'), undefined, 'no purge once the lineage has a conversation')

    // A colon-bearing sub-key that is NOT an account id is never adopted: the
    // old `startsWith(`${bindingKey}:`)` lookup returned whatever it found first.
    const other = new SessionStore(join(dir, 'other.json'))
    other.set('sess-lin#lin:v9:branch-label', binding('conv-bogus'))
    const bogus = resolvePromptBinding(resolveInput(other, 'sess-lin#lin:v9', { lineage: 'v9', sessionAccountKey: '' }))
    assert.equal(bogus.binding, undefined)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

function account(id: string): ManagedAccount {
  return { id, alias: id, dir: '', enabled: true, createdAt: 1 } as ManagedAccount
}

function stickyPool(accounts: readonly ManagedAccount[]) {
  return {
    getPoolData: () => ({ ...defaultPoolData(), accounts: [...accounts], lastActiveAccountId: accounts[0]?.id }),
    getAccounts: () => [],
    getAccount: (id: string) => accounts.find((a) => a.id === id),
    isAccountEligible: () => true,
    isAccountEligibleForModel: () => true,
    explainIneligibility: () => null,
    selectAccount: () => null,
    markAccountActive: () => undefined,
  }
}

test('stickyAccount resolves the account of a lineage binding after a branch upgrade', () => {
  const dir = mkdtempSync(join(tmpdir(), 'agy-lineage-sticky-'))
  try {
    const store = new SessionStore(join(dir, 'sessions.json'))
    const acc = account('acc_primary')
    store.set('sess-lin#lin:v3:acc_primary', binding('conv-v3'))
    const deps = {
      pool: stickyPool([acc]) as never,
      store,
      getConfig: () => defaultConfig(),
    }
    assert.equal(stickyAccount(deps, 'google', 'sess-lin', 'gemini-4-hydrogen')?.id, 'acc_primary')
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('pruneDeletedSessionBindings drops rows of vanished accounts only, never a lineage label', () => {
  const dir = mkdtempSync(join(tmpdir(), 'agy-lineage-prune-'))
  try {
    const store = new SessionStore(join(dir, 'sessions.json'))
    store.set('sess-lin:acc_gone', binding('conv-1'))
    store.set('sess-lin#lin:v2:acc_gone', binding('conv-2'))
    store.set('sess-lin#lin:v2:branch-label', binding('conv-3'))
    store.set('sess-lin#lin:v2:acc_primary', binding('conv-4'))
    const deps = {
      pool: stickyPool([account('acc_primary')]) as never,
      store,
      getConfig: () => defaultConfig(),
    }
    pruneDeletedSessionBindings(deps, 'sess-lin')
    assert.equal(store.get('sess-lin:acc_gone'), undefined)
    assert.equal(store.get('sess-lin#lin:v2:acc_gone'), undefined)
    assert.notEqual(store.get('sess-lin#lin:v2:branch-label'), undefined)
    assert.notEqual(store.get('sess-lin#lin:v2:acc_primary'), undefined)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

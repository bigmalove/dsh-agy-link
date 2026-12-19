import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { defaultConfig } from '../../src/common/types/config-defaults.ts'
import { resolveConfig } from '../../src/common/config.ts'
import {
  PASSTHROUGH_AGENT_NAME,
  PASSTHROUGH_NATIVE_TOOLS,
  PASSTHROUGH_NOTOOLS_AGENT_NAME,
  buildPassthroughAgentMarkdown,
  ensurePassthroughAgentFile,
  isManagedPassthroughAgent,
  passthroughAgentFilePath,
  prepareEffectiveAgent,
  resolveEffectiveAgent,
} from '../../src/runtime/agy/passthrough-agent.ts'
import { inspectEcosystem } from '../../src/features/ecosystem/inventory.ts'
import { validateConfigValue } from '../../src/transport/http/routes/config.ts'
import { buildPromptPlan } from '../../src/provider/prompt.ts'
import type { Message } from '@deepseek-ai/dsh-llm'
import { purposePolicy } from '../../src/provider/purpose-policy.ts'
import { SessionStore } from '../../src/host/sessions.ts'

test('defaultConfig enables stripAgySystemPrompt + forwardSystemPrompt and keeps stripBuiltinTools off', () => {
  const cfg = defaultConfig()
  assert.equal(cfg.stripAgySystemPrompt, true)
  assert.equal(cfg.stripBuiltinTools, false)
  assert.equal(cfg.forwardSystemPrompt, true)
  assert.equal(cfg.agent, '')
})

test('resolveConfig honors env vars for stripAgySystemPrompt and stripBuiltinTools', () => {
  const cfg = resolveConfig(undefined, {
    DSH_AGY_STRIP_SYSTEM_PROMPT: 'false',
    DSH_AGY_STRIP_BUILTIN_TOOLS: 'true',
  }, {})
  assert.equal(cfg.stripAgySystemPrompt, false)
  assert.equal(cfg.stripBuiltinTools, true)
})

test('resolveEffectiveAgent respects explicit > cfg.agent > managed passthrough > default', () => {
  const base = defaultConfig()
  assert.equal(resolveEffectiveAgent(undefined, base), PASSTHROUGH_AGENT_NAME)
  assert.equal(resolveEffectiveAgent(undefined, { ...base, stripBuiltinTools: true }), PASSTHROUGH_NOTOOLS_AGENT_NAME)
  assert.equal(resolveEffectiveAgent(undefined, { ...base, stripAgySystemPrompt: false }), '')
  assert.equal(resolveEffectiveAgent(undefined, { ...base, agent: 'my-custom' }), 'my-custom')
  assert.equal(resolveEffectiveAgent('per-call-agent', { ...base, agent: 'my-custom' }), 'per-call-agent')
})

test('ensurePassthroughAgentFile writes idempotent markdown and is hidden from ecosystem inventory', () => {
  const home = mkdtempSync(join(tmpdir(), 'agy-passthrough-test-'))
  try {
    assert.equal(isManagedPassthroughAgent(PASSTHROUGH_AGENT_NAME), true)
    assert.equal(isManagedPassthroughAgent(PASSTHROUGH_NOTOOLS_AGENT_NAME), true)
    assert.equal(isManagedPassthroughAgent('user-agent'), false)

    const agent = prepareEffectiveAgent(undefined, defaultConfig(), home)
    assert.equal(agent, PASSTHROUGH_AGENT_NAME)
    const file = passthroughAgentFilePath(PASSTHROUGH_AGENT_NAME, home)
    const raw = readFileSync(file, 'utf8')
    assert.match(raw, /excludeDefaultComponents:\s*true/)
    assert.match(raw, /tools:/)
    for (const tool of PASSTHROUGH_NATIVE_TOOLS) {
      assert.ok(raw.includes(`  - ${tool}`), `expected tool ${tool}`)
    }
    assert.equal(ensurePassthroughAgentFile(PASSTHROUGH_AGENT_NAME, home), true)

    const noToolsRaw = buildPassthroughAgentMarkdown(PASSTHROUGH_NOTOOLS_AGENT_NAME)
    assert.match(noToolsRaw, /excludeDefaultComponents:\s*true/)
    assert.equal(noToolsRaw.includes('\ntools:\n'), false)
    assert.equal(ensurePassthroughAgentFile(PASSTHROUGH_NOTOOLS_AGENT_NAME, home), true)

    const snap = inspectEcosystem({ primaryHome: home })
    assert.equal(snap.agents.length, 0)
  } finally {
    rmSync(home, { recursive: true, force: true })
  }
})

test('validateConfigValue accepts boolean values for stripAgySystemPrompt and stripBuiltinTools', () => {
  assert.equal(validateConfigValue('stripAgySystemPrompt', true), null)
  assert.equal(validateConfigValue('stripAgySystemPrompt', false), null)
  assert.notEqual(validateConfigValue('stripAgySystemPrompt', 'yes'), null)
  assert.equal(validateConfigValue('stripBuiltinTools', true), null)
  assert.equal(validateConfigValue('stripBuiltinTools', false), null)
  assert.notEqual(validateConfigValue('stripBuiltinTools', 1), null)
})

test('buildPromptPlan routes host system prompt to ACP systemPromptAppend without duplicating in prompt body, and falls back on CLI', async () => {
  const cfg = { ...defaultConfig(), cloakSystemPrompt: false }
  const ctx = {
    cfg,
    purpose: 'chat' as const,
    isTranslate: false,
    sessionKey: 'sess-passthrough',
    workspaceRoot: tmpdir(),
    neutralAuxWorkspace: false,
    isAux: false,
    isTitle: false,
    isCompaction: false,
    isReview: false,
    isCustomAux: false,
    isImage: false,
    isTranslateSession: false,
    translateSession: null,
    isCodeMode: false,
    hasToolSupport: false,
    permissionMode: 'skip' as const,
    bin: 'agy',
  }
  const storeDir = mkdtempSync(join(tmpdir(), 'agy-store-'))
  const store = new SessionStore(join(storeDir, 'sessions.json'))
  const baseInput = {
    options: {
      provider: 'antigravity',
      model: 'gemini-2.5-pro',
      system: 'DSHT_TAVERN_SYSTEM_PROMPT_ONLY',
      messages: [{ id: 'm1', source: 'human', role: 'user', content: '你好，酒馆测试' }] as unknown as Message[],
    },
    cfg,
    ctx,
    policy: purposePolicy(ctx),
    account: undefined,
    model: 'gemini-2.5-pro',
    activeModel: 'gemini-2.5-pro',
    deps: {
      store,
      getActiveRun: () => undefined,
      recentlyCompactedSessions: new Map(),
      deliverContext: async () => '',
    },
  }

  try {
    const acpPlan = await buildPromptPlan({ ...baseInput, cli: false })
    assert.equal(acpPlan.systemPromptAppend, 'DSHT_TAVERN_SYSTEM_PROMPT_ONLY')
    assert.equal(acpPlan.prompt.includes('DSHT_TAVERN_SYSTEM_PROMPT_ONLY'), false)
    assert.ok(acpPlan.prompt.includes('你好，酒馆测试'))

    const cliPlan = await buildPromptPlan({ ...baseInput, cli: true })
    assert.equal(cliPlan.systemPromptAppend, undefined)
    assert.ok(cliPlan.prompt.includes('DSHT_TAVERN_SYSTEM_PROMPT_ONLY'))
    assert.ok(cliPlan.prompt.includes('你好，酒馆测试'))
  } finally {
    rmSync(storeDir, { recursive: true, force: true })
  }
})

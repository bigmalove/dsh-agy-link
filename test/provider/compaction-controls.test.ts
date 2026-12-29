// Compaction controls for a host that owns its own compaction contract
// (DSH Tavern): item 4 (kill the heuristic detector) and item 6a (keep the
// host's Chinese compaction prompt verbatim, still with the full flatten budget).
import assert from 'node:assert/strict'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import type { Message } from '@deepseek-ai/dsh-llm'
import { defaultConfig } from '../../src/common/types.ts'
import type { CallContext } from '../../src/provider/call-context.ts'
import { buildCompactionPrompt } from '../../src/provider/compaction-prompt.ts'
import { buildPromptPlan } from '../../src/provider/prompt.ts'
import { resolvePromptBinding } from '../../src/provider/prompt-binding.ts'
import { SessionStore, type SessionBinding } from '../../src/host/sessions.ts'

function user(text: string): Message {
  return { role: 'user', content: [{ type: 'text', text }] } as unknown as Message
}

function assistant(text: string): Message {
  return { role: 'assistant', content: [{ type: 'text', text }], source: { provider: 'antigravity' } } as unknown as Message
}

function auxCtx(): CallContext {
  return {
    cfg: defaultConfig(),
    bin: '/bin/agy',
    purpose: 'compaction',
    isReview: false,
    isTitle: false,
    isCompaction: true,
    isTranslate: false,
    isImage: false,
    isCustomAux: false,
    isAux: true,
    translateSession: null,
    isTranslateSession: false,
    permissionMode: 'plan',
    sessionKey: 'sess-compact',
    workspaceRoot: '/tmp',
    neutralAuxWorkspace: true,
    isCodeMode: false,
    hasToolSupport: false,
  }
}

function history(): Message[] {
  return [
    user('第一幕：推开门'),
    assistant('烛火摇曳。'),
    user('第二幕：点酒'),
    assistant('麦酒的泡沫。'),
    user('第三幕：离开'),
  ]
}

test('buildCompactionPrompt omits the English framing when the host prompt is preserved', () => {
  const wrapped = buildCompactionPrompt(history(), 0, 800_000)
  assert.match(wrapped, /You are an automated summarizer/)
  assert.match(wrapped, /<conversation_history>/)
  assert.match(wrapped, /第三幕：离开/)

  const preserved = buildCompactionPrompt(history(), 0, 800_000, { preserveHostPrompt: true })
  assert.doesNotMatch(preserved, /You are an automated summarizer/)
  assert.doesNotMatch(preserved, /<conversation_history>/)
  assert.doesNotMatch(preserved, /<\/conversation_history>/)
  assert.match(preserved, /第三幕：离开/)
  // The verbatim body is exactly the flattened history, unwrapped.
  assert.ok(wrapped.includes(preserved), 'the framed prompt wraps the very same body')

  // With an over-budget history the preserved form keeps MORE of it: the bytes
  // the framing would spend stay in the body.
  const big: Message[] = []
  for (let i = 0; i < 200; i++) big.push(user('第' + i + '段：' + '剧情'.repeat(100)))
  const bigWrapped = buildCompactionPrompt(big, 0, 28_000)
  const bigPreserved = buildCompactionPrompt(big, 0, 28_000, { preserveHostPrompt: true })
  assert.ok(Buffer.byteLength(bigPreserved) > Buffer.byteLength(bigWrapped))
})

test('agyPreserveCompactionPrompt forwards the host system prompt and skips the summarizer template', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'agy-compaction-preserve-'))
  try {
    const store = new SessionStore(join(dir, 'sessions.json'))
    const baseInput = {
      options: {
        provider: 'antigravity',
        model: 'gemini-4-hydrogen',
        purpose: 'compaction',
        system: '<compaction_instructions>请输出中文剧情摘要</compaction_instructions>',
        agyPreserveCompactionPrompt: true,
        messages: history(),
      },
      cfg: { ...defaultConfig(), forwardSystemPrompt: false },
      ctx: auxCtx(),
      policy: { aux: true, pinLowEffort: true, mirrorTools: false, persistBinding: () => false },
      account: undefined,
      model: 'gemini-4-hydrogen',
      activeModel: 'gemini-4-hydrogen',
      deps: {
        store,
        getActiveRun: () => undefined,
        recentlyCompactedSessions: new Map(),
        deliverContext: async (d: string) => d,
      },
    }
    const plan = await buildPromptPlan(baseInput)
    assert.match(plan.systemPromptAppend ?? '', /请输出中文剧情摘要/, 'host compaction instructions must be forwarded via ACP system slot')
    assert.doesNotMatch(plan.prompt, /You are an automated summarizer/)
    assert.match(plan.prompt, /第三幕：离开/)

    const cliPlan = await buildPromptPlan({ ...baseInput, cli: true })
    assert.match(cliPlan.prompt, /请输出中文剧情摘要/, 'host compaction instructions must be inlined on CLI')
    assert.equal(cliPlan.systemPromptAppend, undefined)

    // Without the opt-in the legacy summarizer template (and no host system) is used.
    const legacy = await buildPromptPlan({
      options: {
        provider: 'antigravity',
        model: 'gemini-4-hydrogen',
        purpose: 'compaction',
        system: '<compaction_instructions>请输出中文剧情摘要</compaction_instructions>',
        messages: history(),
      },
      cfg: { ...defaultConfig(), forwardSystemPrompt: false },
      ctx: auxCtx(),
      policy: { aux: true, pinLowEffort: true, mirrorTools: false, persistBinding: () => false },
      account: undefined,
      model: 'gemini-4-hydrogen',
      activeModel: 'gemini-4-hydrogen',
      deps: {
        store,
        getActiveRun: () => undefined,
        recentlyCompactedSessions: new Map(),
        deliverContext: async (d) => d,
      },
    })
    assert.match(legacy.prompt, /You are an automated summarizer/)
    assert.doesNotMatch(legacy.prompt, /请输出中文剧情摘要/)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

function compactedBinding(): SessionBinding {
  return {
    conversationId: 'conv-old',
    lastMessageCount: 20,
    lastSurfaceChars: 120_000,
    updatedAt: Date.now(),
    model: 'gemini-4-hydrogen',
  }
}

function resolveWith(store: SessionStore, extra: Record<string, unknown>, messages: readonly Message[]) {
  return resolvePromptBinding({
    cfg: defaultConfig(),
    ctx: { sessionKey: 'sess-heur', isAux: false } as never,
    account: undefined,
    activeModel: 'gemini-4-hydrogen',
    currentModel: 'gemini-4-hydrogen',
    persistBinding: true,
    bindingKey: 'sess-heur',
    sessionAccountKey: 'sess-heur',
    messages,
    lastAssistantIdx: 1,
    deps: {
      store,
      getActiveRun: () => undefined,
      recentlyCompactedSessions: new Map(),
      deliverContext: async (d) => d,
    },
    ...extra,
  })
}

test('agyDisableCompactionDetection / DSH_AGY_DISABLE_COMPACTION=1 turn the heuristic off', () => {
  const dir = mkdtempSync(join(tmpdir(), 'agy-compaction-disable-'))
  const messages: Message[] = [user('a'), assistant('b'), user('c'), assistant('d'), user('e')]
  try {
    const heuristic = new SessionStore(join(dir, 'heuristic.json'))
    heuristic.set('sess-heur', compactedBinding())
    const detected = resolveWith(heuristic, {}, messages)
    assert.notEqual(detected.compactionNotice, undefined, 'the heuristic detects the shrink by default')
    assert.equal(detected.binding, undefined)

    const quiet = new SessionStore(join(dir, 'quiet.json'))
    quiet.set('sess-heur', compactedBinding())
    const suppressed = resolveWith(quiet, { disableCompactionDetection: true }, messages)
    assert.equal(suppressed.compactionNotice, undefined)
    assert.equal(suppressed.binding?.conversationId, 'conv-old', 'the conversation survives when detection is off')

    const env = new SessionStore(join(dir, 'env.json'))
    env.set('sess-heur', compactedBinding())
    const previous = process.env.DSH_AGY_DISABLE_COMPACTION
    process.env.DSH_AGY_DISABLE_COMPACTION = '1'
    try {
      const viaEnv = resolveWith(env, {}, messages)
      assert.equal(viaEnv.compactionNotice, undefined)
      assert.equal(viaEnv.binding?.conversationId, 'conv-old')
    } finally {
      if (previous === undefined) delete process.env.DSH_AGY_DISABLE_COMPACTION
      else process.env.DSH_AGY_DISABLE_COMPACTION = previous
    }
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

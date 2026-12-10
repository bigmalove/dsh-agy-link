// DSH Tavern (dsht) integration: folded-assistant exemption + bridge tool-result
// recognition.
//
// Two independent loss modes are covered here:
//  1. DSHT projects our own `submit_story` reply back into the transcript with
//     `source.provider = 'dsh-tavern'`. Treating that as a foreign model turn
//     re-digested the whole story on every hop; treating a REAL model switch as
//     ours lost the history (item 2).
//  2. A handoff tool result must ride back to agy. The `callId` a handoff call
//     carries decides whether the DSH lifecycle hop keeps that payload or drops
//     it as "agy already has this output" (P0-3).
import assert from 'node:assert/strict'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import type { Message } from '@deepseek-ai/dsh-llm'
import { defaultConfig } from '../../src/common/types.ts'
import type { CallContext } from '../../src/provider/call-context.ts'
import { isForeignAssistant } from '../../src/provider/foreign-assistant.ts'
import { SessionStore } from '../../src/host/sessions.ts'
import { buildPromptPlan } from '../../src/provider/prompt.ts'
import { isForeignAssistant as reexportedFromPromptText } from '../../src/provider/prompt-text.ts'

function assistant(source: unknown, text = 'reply'): Message {
  return { role: 'assistant', content: [{ type: 'text', text }], source } as unknown as Message
}

function user(text: string): Message {
  return { role: 'user', content: [{ type: 'text', text }] } as unknown as Message
}

function toolResult(callId: string, text: string): Message {
  return {
    role: 'tool',
    toolCallId: callId,
    content: [{ type: 'tool-result', toolCallId: callId, content: [{ type: 'text', text }] }],
  } as unknown as Message
}

test('isForeignAssistant keeps DSHT reply projections local but still detects a real model switch', () => {
  // Plain agy turn stays ours.
  assert.equal(isForeignAssistant(assistant({ provider: 'antigravity' })), false)
  // Another provider is foreign.
  assert.equal(isForeignAssistant(assistant({ provider: 'openai' })), true)
  // No source at all is foreign (a replayed/legacy record we cannot claim).
  assert.equal(isForeignAssistant(assistant(undefined)), true)

  // DSHT fold: toolReplay.provider is authoritative.
  assert.equal(isForeignAssistant(assistant({ provider: 'dsh-tavern', toolReplay: { provider: 'antigravity' } })), false)
  assert.equal(isForeignAssistant(assistant({ provider: 'dsh-tavern', toolReplay: { provider: 'claude' } })), true)
  // DSHT fold without toolReplay: only the reply-projection record is ours.
  assert.equal(isForeignAssistant(assistant({ provider: 'dsh-tavern', model: 'reply-projection' })), false)
  assert.equal(isForeignAssistant(assistant({ provider: 'dsh-tavern', model: 'story-summary' })), true)
  // An empty toolReplay.provider is "absent", not "another provider".
  assert.equal(isForeignAssistant(assistant({ provider: 'dsh-tavern', model: 'reply-projection', toolReplay: { provider: '' } })), false)

  // prompt-text keeps re-exporting the predicate for its existing importers.
  assert.equal(reexportedFromPromptText, isForeignAssistant)
})

function promptCtx(sessionKey: string): CallContext {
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

async function promptFor(dir: string, callId: string): Promise<string> {
  const store = new SessionStore(join(dir, 'sessions.json'))
  store.set('sess-bridge', {
    conversationId: 'conv-bridge',
    lastMessageCount: 2,
    updatedAt: Date.now(),
    model: 'gemini-4-hydrogen',
  })
  const plan = await buildPromptPlan({
    options: {
      provider: 'antigravity',
      model: 'gemini-4-hydrogen',
      messages: [user('开始冒险'), assistant({ provider: 'antigravity' }, '第一幕'), toolResult(callId, '工具输出：已提交')],
    },
    cfg: {
      ...defaultConfig(),
      forwardSystemPrompt: false,
      mcpBridge: false,
      contextTransferFileAboveBytes: 1_000_000,
    },
    ctx: promptCtx('sess-bridge'),
    policy: { aux: false, pinLowEffort: false, mirrorTools: true, persistBinding: () => true },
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
  return plan.prompt
}

test('handoff tool results (agytc-bridge-handoff-* and agy-mcp-*) reach agy; other tool payloads are dropped', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'agy-dsht-bridge-'))
  try {
    for (const callId of ['agytc-bridge-handoff-abc', 'agy-mcp-abc']) {
      const prompt = await promptFor(dir, callId)
      assert.match(prompt, /工具输出：已提交/, 'bridge tool result must be forwarded for ' + callId)
      assert.doesNotMatch(prompt, /\[continue — the tool output/)
    }
    // A tool result agy executed itself is still redundant on a bound conversation:
    // the hop falls back to the task text instead of piping agy's own output back.
    const ownOutput = await promptFor(dir, 'call-agy-internal-1')
    assert.doesNotMatch(ownOutput, /工具输出/)
    assert.match(ownOutput, /开始冒险/)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

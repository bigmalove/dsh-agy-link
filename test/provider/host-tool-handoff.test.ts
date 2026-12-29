import assert from 'node:assert/strict'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import type { Message } from '@deepseek-ai/dsh-llm'
import {
  buildForcedToolChoiceHint,
  extractStoryToolCallText,
  hasForcedToolChoice,
  needsHostToolProtocol,
  resolveHostHandoffTools,
  resolveHostStepTools,
} from '../../src/common/host-tool-handoff.ts'
import { defaultConfig } from '../../src/common/types.ts'
import { BridgeSteps } from '../../src/host/bridge-steps.ts'
import { startMcpBridge } from '../../src/host/mcp-bridge.ts'
import { dispatchHostToolHandoff, HOST_HANDOFF_RECEIPT } from '../../src/host/mcp-bridge-handoff.ts'
import { RunRecording } from '../../src/host/recording.ts'
import { SessionStore } from '../../src/host/sessions.ts'
import { EventMapper } from '../../src/provider/mapper/event-mapper.ts'
import { buildPromptPlan } from '../../src/provider/prompt.ts'
import { bindingWatermarks, resolvePromptBinding } from '../../src/provider/prompt-binding.ts'
import { buildDigest, textOf } from '../../src/provider/prompt-text.ts'
import { buildPromptFailure } from '../../src/features/acp/prompt-failure.ts'
import { stageMedia } from '../../src/host/media.ts'

test('host-tool-handoff resolves forced toolChoice, explicit handoffTools, and prompt hint', () => {
  const submitTool = { name: 'submit_story', description: 'submit', parameters: { type: 'object' } }
  const searchTool = { name: 'worldbook_search', description: 'search', parameters: { type: 'object' } }

  assert.equal(hasForcedToolChoice('any'), true)
  assert.equal(hasForcedToolChoice('required'), true)
  assert.equal(hasForcedToolChoice({ type: 'tool', name: 'submit_story' }), true)
  assert.equal(hasForcedToolChoice('auto'), false)
  assert.equal(hasForcedToolChoice(undefined), false)

  // Explicit hostHandoffTools isolates submit_story while leaving lookup tools bridged normally.
  const explicit = resolveHostHandoffTools({
    tools: [submitTool, searchTool],
    toolChoice: 'any',
    hostHandoffTools: ['submit_story'],
  })
  assert.deepEqual([...explicit], ['submit_story'])

  // Strict single-tool forced choice automatically marks that sole tool for handoff.
  const strict = resolveHostHandoffTools({ tools: [submitTool], toolChoice: 'any' })
  assert.deepEqual([...strict], ['submit_story'])

  // Normal chat without toolChoice or handoffTools does not trigger host tool protocol.
  assert.equal(needsHostToolProtocol({ tools: [searchTool] }), false)
  assert.equal(needsHostToolProtocol({ tools: [submitTool], toolChoice: 'any' }), true)
  assert.equal(needsHostToolProtocol({ tools: [submitTool], toolChoice: 'any' }, true), false)

  const hint = buildForcedToolChoiceHint(
    { tools: [submitTool, searchTool], toolChoice: 'any', hostHandoffTools: ['submit_story'] },
    'dsh_bridge_1234',
    defaultConfig(),
  )
  assert.match(hint, /\[DSH tool requirement\]/)
  assert.match(hint, /`submit_story`/)
  assert.match(hint, /dsh_bridge_1234/)
})

test('EventMapper maps host-handoff event to tool-call-delta + block-end + finish(tool-calls)', () => {
  const mapper = new EventMapper({ runId: 'run-hh', cutOnTool: false })
  const chunks = [
    ...mapper.map({ kind: 'step', stepKey: 't1', stepKind: 'thinking', text: '构思剧情', fragment: true }, 0),
    ...mapper.map({
      kind: 'host-handoff',
      callId: 'agy-mcp-submit-1',
      toolName: 'submit_story',
      arguments: JSON.stringify({ content: '第一段正文。' }),
      conversationId: 'conv-42',
    }, 1),
  ]

  assert.equal(mapper.isFinished, true)
  const types = chunks.map(c => c.type)
  assert.ok(types.includes('reasoning-delta'))
  assert.ok(types.includes('tool-call-delta'))
  const delta = chunks.find(c => c.type === 'tool-call-delta') as { name?: string; argumentsDelta: string }
  assert.equal(delta.name, 'submit_story')
  assert.equal(JSON.parse(delta.argumentsDelta).content, '第一段正文。')

  const toolEnd = chunks.find(c => c.type === 'block-end' && c.block.type === 'tool-call') as {
    block: { type: 'tool-call'; name: string; arguments: string }
  }
  assert.equal(toolEnd.block.name, 'submit_story')
  assert.equal(JSON.parse(toolEnd.block.arguments).content, '第一段正文。')

  const finish = chunks[chunks.length - 1] as { type: string; reason: { kind: string }; replayState?: { response?: { conversationId?: string } } }
  assert.equal(finish.type, 'finish')
  assert.equal(finish.reason.kind, 'tool-calls')
  assert.equal(finish.replayState?.response?.conversationId, 'conv-42')
})

test('MCP bridge /call intercepts host-handoff tool without out-of-band execute while running lookup tools normally', async () => {
  const steps = new BridgeSteps()
  const ac = new AbortController()
  const agent = { session: { id: 'sess-tavern-1' } }
  const submitTool = { name: 'submit_story', description: 'submit story', parameters: { type: 'object', properties: { content: { type: 'string' } }, required: ['content'] } }
  const searchTool = { name: 'worldbook_search', description: 'search lore', parameters: { type: 'object', properties: { q: { type: 'string' } } } }

  steps.capture({
    agent,
    signal: ac.signal,
    toolSet: { view: () => new Map<string, unknown>([['submit_story', submitTool], ['worldbook_search', searchTool]]) },
  })
  const lease = steps.enter(agent, {
    sessionId: 'sess-tavern-1',
    signal: ac.signal,
    tools: [submitTool, searchTool],
    toolChoice: 'any',
    hostHandoffTools: ['submit_story'],
  })
  assert.ok(lease)
  const route = lease.bind('owner-1')

  const rec = new RunRecording('run-tavern-1')
  let abortedCount = 0
  rec.requestAbort = () => { rec.markAbortRequested(); abortedCount += 1 }
  rec.append({ kind: 'init', conversationId: 'conv-tavern-1', raw: {} })

  const executedTools: string[] = []
  const bridge = await startMcpBridge({
    bridgeScript: '/tmp/bridge.mjs',
    tools: () => ({
      schemas: () => [submitTool, searchTool],
      execute: async (payload) => {
        executedTools.push(payload.name ?? '')
        return { results: [{ callId: payload.callId, result: { text: 'lore hit' } }] }
      },
    }),
    allowlist: () => '',
    resolveStep: (token) => steps.resolve(token),
    onHostHandoff: (req) => dispatchHostToolHandoff(req, (id) => (id === 'sess-tavern-1' ? rec : undefined), 10),
  })

  try {
    // 1. Lookup tool still runs out-of-band via tools.execute.
    const lookupRes = await fetch(`${bridge.url}/call`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${bridge.token}`,
        'X-DSH-Route': route,
        'X-DSH-Session': 'sess-tavern-1',
      },
      body: JSON.stringify({ dshName: 'worldbook_search', arguments: { q: 'dragon' } }),
    })
    assert.equal(lookupRes.status, 200)
    const lookupBody = await lookupRes.json() as { ok: boolean; text: string }
    assert.equal(lookupBody.ok, true)
    assert.equal(lookupBody.text, 'lore hit')
    assert.deepEqual(executedTools, ['worldbook_search'])
    assert.equal(rec.hasHostHandoff, false)

    // 2. Host-handoff tool (`submit_story`) is intercepted: never calls tools.execute, emits host-handoff event.
    const submitRes = await fetch(`${bridge.url}/call`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${bridge.token}`,
        'X-DSH-Route': route,
        'X-DSH-Session': 'sess-tavern-1',
      },
      body: JSON.stringify({ dshName: 'submit_story', arguments: { content: '夜色降临。' } }),
    })
    assert.equal(submitRes.status, 200)
    const submitBody = await submitRes.json() as { ok: boolean; text: string }
    assert.equal(submitBody.ok, true)
    assert.equal(submitBody.text, HOST_HANDOFF_RECEIPT)
    assert.deepEqual(executedTools, ['worldbook_search'], 'submit_story must NOT execute out-of-band')
    assert.equal(rec.hasHostHandoff, true)

    // Post-handoff cancel fires after the short grace window.
    await new Promise(r => setTimeout(r, 40))
    assert.equal(abortedCount, 1)

    // buildPromptFailure treats post-handoff cancel as a clean success (failure === null).
    const outcome = buildPromptFailure({
      cfg: defaultConfig(),
      deps: {} as never,
      input: { signal: undefined } as never,
      rec,
      err: new Error('ACP session cancelled'),
      stderrText: '',
      logText: '',
      quotaFailover: null,
      quotaCancelled: false,
      emittedAny: true,
      sawRealOutput: false,
      cooledInLiveFamilies: new Set(),
      startedAt: Date.now() - 50,
    })
    assert.equal(outcome.failure, null)
  } finally {
    lease.close()
    await bridge.close()
  }
})

test('textOf and buildDigest preserve replayed submit_story tool-call prose while ignoring coding tool calls', () => {
  const storyCallMsg = {
    role: 'assistant',
    content: [{ type: 'tool-call', id: 'tvh_1', name: 'submit_story', arguments: JSON.stringify({ content: '酒馆里的烛火摇曳。' }) }],
  } as unknown as Message
  const codingCallMsg = {
    role: 'assistant',
    content: [{ type: 'tool-call', id: 'tc_2', name: 'read', arguments: JSON.stringify({ file_path: '/etc/hosts' }) }],
  } as unknown as Message

  assert.equal(extractStoryToolCallText({ type: 'tool-call', name: 'submit_story', arguments: { content: 'abc' } }), 'abc')
  assert.equal(textOf(storyCallMsg), '酒馆里的烛火摇曳。')
  assert.equal(textOf(codingCallMsg), '')

  const digest = buildDigest([
    { role: 'user', content: [{ type: 'text', text: '推开门' }] } as unknown as Message,
    storyCallMsg,
    { role: 'tool', content: [{ type: 'tool-result', toolCallId: 'tvh_1', content: [{ type: 'text', text: '已收到。' }] }] } as unknown as Message,
    { role: 'user', content: [{ type: 'text', text: '点一杯麦酒' }] } as unknown as Message,
  ], 0, 8000)
  assert.match(digest, /酒馆里的烛火摇曳。/)
  assert.match(digest, /点一杯麦酒/)
})

test('resolvePromptBinding invalidates stale conversation on assistant edit/swipe or multi-turn rollback', () => {
  const dir = mkdtempSync(join(tmpdir(), 'agy-handoff-bind-'))
  try {
    const store = new SessionStore(join(dir, 'sessions.json'))
    const turn1: Message[] = [
      { role: 'user', content: [{ type: 'text', text: 'u1' }] } as unknown as Message,
      { role: 'assistant', content: [{ type: 'tool-call', id: 'tvh_1', name: 'submit_story', arguments: JSON.stringify({ content: '第一幕原版' }) }] } as unknown as Message,
      { role: 'user', content: [{ type: 'text', text: 'u2' }] } as unknown as Message,
      { role: 'assistant', content: [{ type: 'text', text: '第二幕原版' }] } as unknown as Message,
      { role: 'user', content: [{ type: 'text', text: 'u3' }] } as unknown as Message,
    ]
    const wm = bindingWatermarks(turn1, undefined)
    store.set('sess-1', {
      conversationId: 'conv-orig',
      lastMessageCount: turn1.length,
      ...wm,
      updatedAt: Date.now(),
      model: 'gemini-4-hydrogen',
    })

    const resolveWith = (messages: Message[]) => resolvePromptBinding({
      cfg: defaultConfig(),
      ctx: { sessionKey: 'sess-1', isAux: false } as never,
      account: undefined,
      activeModel: 'gemini-4-hydrogen',
      currentModel: 'gemini-4-hydrogen',
      persistBinding: true,
      bindingKey: 'sess-1',
      sessionAccountKey: 'sess-1',
      messages,
      lastAssistantIdx: messages.length - 2,
      deps: {
        store,
        getActiveRun: () => undefined,
        recentlyCompactedSessions: new Map(),
        deliverContext: async (d) => d,
      },
    })

    // 1. Growing turn keeps the warm conversation binding.
    const growing: Message[] = [
      ...turn1,
      { role: 'assistant', content: [{ type: 'text', text: '第三幕' }] } as unknown as Message,
      { role: 'user', content: [{ type: 'text', text: 'u4' }] } as unknown as Message,
    ]
    assert.equal(resolveWith(growing).binding?.conversationId, 'conv-orig')

    // 2. Editing an earlier assistant reply invalidates the stale conversation.
    const edited: Message[] = [
      turn1[0]!,
      { role: 'assistant', content: [{ type: 'text', text: '第一幕被玩家精修过' }] } as unknown as Message,
      turn1[2]!,
      turn1[3]!,
      turn1[4]!,
    ]
    assert.equal(resolveWith(edited).binding, undefined)
    assert.equal(store.get('sess-1'), undefined)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('buildPromptPlan auto-forwards system prompt and appends toolChoice hint even when forwardSystemPrompt=false', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'agy-handoff-prompt-'))
  try {
    const store = new SessionStore(join(dir, 'sessions.json'))
    const baseInput = {
      bridgeServer: 'dsh_bridge_9999',
      options: {
        provider: 'antigravity',
        model: 'gemini-4-hydrogen',
        system: '<output_method>\n必须调用 submit_story\n</output_method>',
        messages: [{ role: 'user', content: [{ type: 'text', text: '开始冒险' }] } as unknown as Message],
        tools: [{ name: 'submit_story', description: 'submit', parameters: { type: 'object' } }],
        toolChoice: 'any',
        hostHandoffTools: ['submit_story'],
      },
      cfg: { ...defaultConfig(), forwardSystemPrompt: false, mcpBridge: false },
      ctx: {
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
        permissionMode: 'skip' as const,
        sessionKey: 'sess-auto',
        workspaceRoot: dir,
        neutralAuxWorkspace: false,
        isCodeMode: false,
        hasToolSupport: false,
      },
      policy: { aux: false, pinLowEffort: false, mirrorTools: true, persistBinding: () => true },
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
    assert.match(plan.systemPromptAppend ?? '', /必须调用 submit_story/)
    assert.match(plan.prompt, /\[DSH tool requirement\]/)
    assert.match(plan.prompt, /`submit_story`/)

    const cliPlan = await buildPromptPlan({ ...baseInput, cli: true })
    assert.match(cliPlan.prompt, /必须调用 submit_story/)
    assert.equal(cliPlan.systemPromptAppend, undefined)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('hostStepTools exposes helper tools for normal /call without diluting submit_story or aborting', async () => {
  const submitTool = { name: 'submit_story', description: 'submit', parameters: { type: 'object' } }
  const attachTool = { name: 'tavern_read_attachment', description: 'read attachment', parameters: { type: 'object' } }

  // 1. Classification & routing prompt
  assert.deepEqual([...resolveHostHandoffTools({
    tools: [submitTool, attachTool],
    toolChoice: 'any',
    hostHandoffTools: ['submit_story'],
    hostStepTools: ['tavern_read_attachment'],
  })], ['submit_story'])
  assert.deepEqual([...resolveHostStepTools({
    tools: [submitTool, attachTool],
    hostStepTools: ['tavern_read_attachment', 'missing_tool'],
  })], ['tavern_read_attachment'])
  assert.equal(needsHostToolProtocol({
    tools: [attachTool],
    hostStepTools: ['tavern_read_attachment'],
  }), true)

  const hint = buildForcedToolChoiceHint(
    {
      tools: [submitTool, attachTool],
      toolChoice: 'any',
      hostHandoffTools: ['submit_story'],
      hostStepTools: ['tavern_read_attachment'],
    },
    'dsh_bridge_7777',
    defaultConfig(),
  )
  assert.match(hint, /MUST submit your final output by calling the tool `submit_story`/)
  assert.match(hint, /helper host tool\(s\) \(`tavern_read_attachment`\)/)

  // 2. Standalone bridge step exposes hostStepTools on /tools and executes /call normally without handoff/abort
  const steps = new BridgeSteps()
  const lease = steps.enterStandalone({
    sessionId: 'sess-step',
    tools: [submitTool, attachTool],
    hostHandoffTools: ['submit_story'],
    hostStepTools: ['tavern_read_attachment'],
  })
  assert.ok(lease)
  const route = lease.bind('k1')
  let handoffCount = 0
  let executeCount = 0
  const bridge = await startMcpBridge({
    bridgeScript: '/tmp/bridge.mjs',
    tools: () => ({
      schemas: () => [submitTool, attachTool],
      execute: async (call) => {
        executeCount += 1
        return { results: [{ callId: call.callId, result: { text: `ok:${call.name ?? ''}` } }] }
      },
    }),
    allowlist: () => '',
    resolveStep: (tok) => steps.resolve(tok),
    onHostHandoff: () => {
      handoffCount += 1
      return true
    },
  })
  try {
    const toolsRes = await fetch(`${bridge.url}/tools`, {
      headers: {
        Authorization: `Bearer ${bridge.token}`,
        'X-DSH-Route': route,
        'X-DSH-Session': 'sess-step',
      },
    })
    assert.equal(toolsRes.status, 200)
    const toolsJson = await toolsRes.json() as { tools: Array<{ name: string }> }
    assert.deepEqual(toolsJson.tools.map(t => t.name).sort(), ['submit_story', 'tavern_read_attachment'])

    const callRes = await fetch(`${bridge.url}/call`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${bridge.token}`,
        'X-DSH-Route': route,
        'X-DSH-Session': 'sess-step',
      },
      body: JSON.stringify({ dshName: 'tavern_read_attachment', arguments: { action: 'list' } }),
    })
    assert.equal(callRes.status, 200)
    const callJson = await callRes.json() as { ok: boolean; text: string }
    assert.equal(callJson.ok, true)
    assert.equal(callJson.text, 'ok:tavern_read_attachment')
    assert.equal(executeCount, 1)
    assert.equal(handoffCount, 0)
  } finally {
    lease.close()
    await bridge.close()
  }
})

test('agyFileAttachmentTool routes non-image files to host MCP tool without staging for built-in read_file', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'dsh-agy-file-tool-'))
  try {
    let readCalled = 0
    const res = await stageMedia({
      dir,
      key: 'sess-file-tool',
      items: [{
        attachmentId: 'sha256:09377b89',
        name: 'novel.txt',
        mediaType: 'text/plain',
        bytes: 4_374_024,
      }],
      readMedia: async () => {
        readCalled += 1
        return new Uint8Array([1, 2, 3])
      },
      maxImageBytes: 1024,
      maxFileBytes: 1024,
      fileAttachmentTool: 'tavern_read_attachment',
    })
    assert.equal(readCalled, 0)
    assert.equal(res.staged.length, 0)
    assert.deepEqual(res.stagedIds, ['sha256:09377b89'])
    assert.match(res.promptSuffix, /tavern_read_attachment/)
    assert.match(res.promptSuffix, /action="search"/)
    assert.match(res.promptSuffix, /Do NOT use AGY built-in read_file/)
    assert.doesNotMatch(res.promptSuffix, /exceeds mediaMaxFileBytes/)
    assert.doesNotMatch(res.promptSuffix, /staged at /)

    const store = new SessionStore(join(dir, 'sessions.json'))
    const plan = await buildPromptPlan({
      bridgeServer: 'dsh_bridge_8888',
      options: {
        provider: 'antigravity',
        model: 'gemini-helium',
        messages: [{
          role: 'user',
          content: [
            { type: 'text', text: '检索小说里某段剧情' },
            { type: 'file', attachment: { attachmentId: 'sha256:09377b89', name: 'novel.txt', bytes: 4_374_024 } },
          ],
        } as unknown as Message],
        tools: [{ name: 'tavern_read_attachment', description: 'read attachment', parameters: { type: 'object' } }],
        hostStepTools: ['tavern_read_attachment'],
        agyFileAttachmentTool: 'tavern_read_attachment',
      },
      cfg: { ...defaultConfig(), mcpBridge: true, forwardSystemPrompt: false },
      ctx: {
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
        permissionMode: 'skip' as const,
        sessionKey: 'sess-file-tool',
        workspaceRoot: dir,
        neutralAuxWorkspace: false,
        isCodeMode: false,
        hasToolSupport: false,
      },
      policy: { aux: false, pinLowEffort: false, mirrorTools: true, persistBinding: () => true },
      account: undefined,
      model: 'gemini-helium',
      activeModel: 'gemini-helium',
      deps: {
        store,
        getActiveRun: () => undefined,
        recentlyCompactedSessions: new Map(),
        deliverContext: async (d) => d,
      },
    })
    assert.match(plan.prompt, /For user-attached non-image files, always use DSH MCP tool `tavern_read_attachment`/)
    assert.match(plan.prompt, /do NOT use AGY built-in read_file on them/)
    assert.match(plan.prompt, /\[file attached: "novel\.txt"/)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

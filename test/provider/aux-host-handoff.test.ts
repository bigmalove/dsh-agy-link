// Host-tool handoff, aux edition: the two bugs that broke DSHT's
// `callModel({ tools, onToolCall })` path plus the P0 lifecycle fixes.
//
//  P0-3  a handoff call needs its own callId space (`agytc-bridge-handoff-`)
//  P0-4  a lifecycle hop after a handoff must NEVER rescue/BUSY the finished run
//  P1-1  the post-handoff ACP cancel is a clean end, not an aborted turn
//  P1-4  an aux call with tools gets a standalone, step-scoped handoff bridge
import assert from 'node:assert/strict'
import test from 'node:test'
import type { Message } from '@deepseek-ai/dsh-llm'
import type { Context } from '@deepseek-ai/cordis'
import { defaultConfig } from '../../src/common/types.ts'
import type { AgyGenerateOptions } from '../../src/common/protocol.ts'
import { needsHostToolProtocol, resolveHostHandoffTools } from '../../src/common/host-tool-handoff.ts'
import { BridgeSteps, enterHostStep } from '../../src/host/bridge-steps.ts'
import { startMcpBridge } from '../../src/host/mcp-bridge.ts'
import { dispatchHostToolHandoff, HOST_HANDOFF_RECEIPT } from '../../src/host/mcp-bridge-handoff.ts'
import { RunRecording } from '../../src/host/recording.ts'
import { cancelledAcpOutcome } from '../../src/features/acp/prompt-failure.ts'
import { collect, makeAdapter, msg, opts, waitFor } from '../helpers/adapter-fixtures.ts'

const SUBMIT = { name: 'submit_story', description: 'submit story', parameters: { type: 'object', properties: { content: { type: 'string' } } } }
const LOOKUP = { name: 'worldbook_search', description: 'search lore', parameters: { type: 'object', properties: { q: { type: 'string' } } } }

function auxOptions(extra: Partial<AgyGenerateOptions> = {}): AgyGenerateOptions {
  return {
    provider: 'antigravity',
    model: 'gemini-4-hydrogen',
    purpose: 'tavern-generate-body',
    sessionId: 'sess-aux-tools' as never,
    messages: [{ role: 'user', content: [{ type: 'text', text: '写下一幕' }] }] as unknown as Message[],
    tools: [SUBMIT, LOOKUP] as never,
    toolChoice: 'any',
    hostHandoffTools: ['submit_story'],
    agyEnableAuxTools: true,
    ...extra,
  }
}

test('agyEnableAuxTools is the only way an aux call demands the host-tool protocol', () => {
  // Chat keeps its historical behaviour.
  assert.equal(needsHostToolProtocol(auxOptions({ purpose: 'chat' })), true)
  // Aux without the opt-in still refuses, even with tools + forced choice.
  assert.equal(needsHostToolProtocol(auxOptions({ agyEnableAuxTools: undefined }), true), false)
  // Aux with the opt-in: a host-declared purpose is fine, the handoff set decides.
  assert.equal(needsHostToolProtocol(auxOptions(), true), true)
  assert.equal(needsHostToolProtocol(auxOptions({ toolChoice: undefined, hostHandoffTools: undefined }), true), false,
    'tools alone are not a handoff, even when the opt-in is present')
  // No tools at all ⇒ nothing to hand off.
  assert.equal(needsHostToolProtocol(auxOptions({ tools: [] }), true), false)
  assert.deepEqual([...resolveHostHandoffTools({ tools: [SUBMIT, LOOKUP], toolChoice: 'any', hostHandoffTools: ['submit_story'] })], ['submit_story'])
})

test('an aux host-tool call mints a standalone lease that only admits its handoff tools', async () => {
  const steps = new BridgeSteps()
  const ac = new AbortController()
  // No agents service: an aux call runs outside the DSH driver, so no assembly step exists.
  const ctx = { get: () => undefined } as unknown as Context
  const lease = enterHostStep(ctx, steps, auxOptions({ signal: ac.signal }) as never)
  assert.ok(lease, 'the standalone lease must be minted without an assembly step')
  const route = lease.bind('aux-owner')
  const step = steps.resolve(route)
  assert.equal(step?.standalone, true)
  assert.equal((step?.agent as { session?: { id?: string } } | undefined)?.session?.id, 'sess-aux-tools')

  const rec = new RunRecording('run-aux-handoff')
  const handoffs: Array<{ callId: string; dshName: string; sessionId: string }> = []
  const executed: string[] = []
  const bridge = await startMcpBridge({
    bridgeScript: '/tmp/bridge.mjs',
    tools: () => ({
      schemas: () => [SUBMIT, LOOKUP],
      execute: async (payload) => {
        executed.push(payload.name ?? '')
        return { results: [{ callId: payload.callId, result: { text: 'lore' } }] }
      },
    }),
    allowlist: () => '',
    resolveStep: (token) => steps.resolve(token),
    onHostHandoff: (req) => {
      handoffs.push({ callId: req.callId, dshName: req.dshName, sessionId: req.sessionId })
      return dispatchHostToolHandoff(req, (id) => (id === 'sess-aux-tools' ? rec : undefined), 5)
    },
  })
  const headers = {
    'Content-Type': 'application/json',
    Authorization: `Bearer ${bridge.token}`,
    'X-DSH-Route': route,
    'X-DSH-Session': 'sess-aux-tools',
  }
  try {
    // Only the handoff tool is advertised, so agy cannot wander into host tools.
    const listRes = await fetch(`${bridge.url}/tools`, { headers })
    assert.equal(listRes.status, 200)
    const listBody = await listRes.json() as { tools: Array<{ dshName: string }> }
    assert.deepEqual(listBody.tools.map((t) => t.dshName), ['submit_story'])

    // Non-handoff call: 403, never executed out-of-band.
    const denied = await fetch(`${bridge.url}/call`, {
      method: 'POST',
      headers,
      body: JSON.stringify({ dshName: 'worldbook_search', arguments: { q: 'dragon' } }),
    })
    assert.equal(denied.status, 403)
    assert.deepEqual(executed, [])

    // Handoff call: intercepted with the dedicated callId space (P0-3).
    const submit = await fetch(`${bridge.url}/call`, {
      method: 'POST',
      headers,
      body: JSON.stringify({ dshName: 'submit_story', arguments: { content: '夜色降临。' } }),
    })
    assert.equal(submit.status, 200)
    assert.equal((await submit.json() as { text: string }).text, HOST_HANDOFF_RECEIPT)
    assert.equal(handoffs.length, 1)
    assert.match(handoffs[0]!.callId, /^agytc-bridge-handoff-[0-9a-f-]+$/)
    assert.equal(handoffs[0]!.sessionId, 'sess-aux-tools')
    assert.equal(rec.hasHostHandoff, true)
    assert.deepEqual(executed, [])
  } finally {
    lease.close()
    await bridge.close()
  }

  // Aborting the call retires the lease: the route stops resolving at all.
  ac.abort()
  assert.equal(steps.resolve(route), undefined)
})

test('P1-1: the post-handoff ACP cancel settles as a clean outcome, not an aborted turn', () => {
  const clean = cancelledAcpOutcome({
    hasHostHandoff: true,
    startedAt: Date.now() - 10,
    stderr: '',
    cooledInLiveFamilies: new Set(),
  })
  assert.equal(clean.failure, null, 'the expected post-handoff cancel must not fail the attempt')

  const aborted = cancelledAcpOutcome({
    hasHostHandoff: false,
    startedAt: Date.now() - 10,
    stderr: '',
    cooledInLiveFamilies: new Set(),
  })
  assert.equal(aborted.failure?.kind, 'aborted')
})

test('P0-4: a lifecycle hop after a host handoff waits for the old run instead of rescuing it or throwing BUSY', async () => {
  const { adapter, runs } = makeAdapter()
  process.env.FAKE_AGY_MODE = 'real'
  process.env.FAKE_AGY_DELAY_MS = '5000'
  const sessionId = 'sess-handoff-lifecycle' as never
  try {
    const first = collect(adapter.stream(opts([msg('user', '开始冒险')], { sessionId })))
    const rec = await waitFor(() => adapter.activeRun('sess-handoff-lifecycle'))
    assert.equal(rec.isSettled, false)
    // The bridge handed `submit_story` back to DSH: the agy turn is over by design.
    rec.append({
      kind: 'host-handoff',
      callId: 'agytc-bridge-handoff-1',
      toolName: 'submit_story',
      arguments: JSON.stringify({ content: '正文' }),
    })
    assert.equal(rec.hasHostHandoff, true)

    process.env.FAKE_AGY_DELAY_MS = '0'
    const lifecycle: Message[] = [
      msg('user', '开始冒险'),
      {
        role: 'assistant',
        content: [{ type: 'tool-call', id: 'agytc-bridge-handoff-1', name: 'submit_story', arguments: '{"content":"正文"}' }],
      } as unknown as Message,
      {
        role: 'tool',
        toolCallId: 'agytc-bridge-handoff-1',
        content: [{ type: 'tool-result', toolCallId: 'agytc-bridge-handoff-1', content: [{ type: 'text', text: HOST_HANDOFF_RECEIPT }] }],
      } as unknown as Message,
    ]
    const before = [...runs.runIds]
    // Must not throw Err.BUSY and must not re-drive the finished span: it waits
    // for the old run and dispatches the tool_result as the NEXT turn.
    const hop = await collect(adapter.stream({ ...opts(lifecycle, { sessionId }), purpose: 'chat' } as never))
    const finish = hop[hop.length - 1] as { type: string; reason: { kind: string } }
    assert.equal(finish.type, 'finish', 'the lifecycle hop completed instead of failing BUSY')
    const spawned = runs.runIds.filter((id) => !before.includes(id))
    assert.equal(spawned.length, 1, 'the tool_result must run a NEW agy turn, never a replay of the handoff span')
    await first.catch(() => undefined)
  } finally {
    delete process.env.FAKE_AGY_DELAY_MS
    delete process.env.FAKE_AGY_MODE
  }
})

test('P1-4: an aux host-tool call publishes its live run under the REAL session id', async () => {
  const { adapter } = makeAdapter()
  process.env.FAKE_AGY_MODE = 'real'
  process.env.FAKE_AGY_DELAY_MS = '250'
  try {
    const pending = collect(adapter.stream(auxOptions({
      sessionId: 'sess-aux-run' as never,
      model: 'gemini-3.8-flash',
    }) as never))
    // `dispatchHostToolHandoff` looks the run up by the session id it is handed;
    // without registration the handoff would silently fall back to the
    // out-of-band dispatch path and DSH would never see the tool call.
    const rec = await waitFor(() => adapter.activeRun('sess-aux-run'))
    assert.equal(rec.isSettled, false)
    await pending.catch(() => undefined)
    await waitFor(() => (adapter.activeRun('sess-aux-run') === undefined ? true : undefined))
  } finally {
    delete process.env.FAKE_AGY_DELAY_MS
    delete process.env.FAKE_AGY_MODE
  }
})

test('aux handoff deps keep the config gate honest (no tools ⇒ no bridge step)', () => {
  const steps = new BridgeSteps()
  const ctx = { get: () => undefined } as unknown as Context
  const lease = enterHostStep(ctx, steps, auxOptions({ hostHandoffTools: undefined, toolChoice: undefined }) as never)
  assert.equal(lease, undefined)
  assert.equal(defaultConfig().mcpBridge, false)
})

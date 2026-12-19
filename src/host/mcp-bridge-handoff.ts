// Host-handoff dispatch helper for `/call` on the reverse MCP bridge.
//
// When a host plugin requires a tool (e.g. DSH Tavern's `submit_story`) to execute
// inside DSH's own agent loop so `assistant/message` + `tool/call` + `tool/result`
// and `exec.concludeTurn()` run natively, this helper appends a `host-handoff`
// event onto the live RunRecording and gently cancels the trailing agy turn after
// the MCP bridge returns its lightweight receipt.
import { randomUUID } from 'node:crypto'
import type { IncomingMessage } from 'node:http'
import type { RunRecording } from './recording.ts'

export interface HostHandoffRequest {
  sessionId: string
  dshName: string
  callId: string
  args: unknown
}

export const HOST_HANDOFF_RECEIPT = '已收到。'
const POST_HANDOFF_ABORT_GRACE_MS = 150

/**
 * Forward a bridged MCP call into the live RunRecording as a native DSH
 * `host-handoff` event. Returns false if no live recording is active so the
 * bridge can fall back safely.
 */
export function dispatchHostToolHandoff(
  req: HostHandoffRequest,
  activeRun: (sessionId: string) => RunRecording | undefined,
  graceMs = POST_HANDOFF_ABORT_GRACE_MS,
): boolean {
  if (!req.sessionId) return false
  const rec = activeRun(req.sessionId)
  if (!rec || rec.isSettled) return false
  let argumentsJson: string
  try {
    argumentsJson = JSON.stringify(req.args ?? {})
  } catch {
    argumentsJson = '{}'
  }
  rec.append({
    kind: 'host-handoff',
    callId: req.callId,
    toolName: req.dshName,
    arguments: argumentsJson,
    ...(rec.conversationId ? { conversationId: rec.conversationId } : {}),
  })
  // Allow the HTTP 200 receipt to flush back through bridge.mjs to agy before
  // cancelling any redundant post-submission LLM round inside agy.
  if (graceMs <= 0) {
    if (!rec.isSettled) rec.requestAbort?.()
  } else {
    const timer = setTimeout(() => {
      if (!rec.isSettled) rec.requestAbort?.()
    }, graceMs)
    timer.unref?.()
  }
  return true
}

export function tryBridgeHostHandoff(opts: {
  step: { handoffTools?: ReadonlySet<string>; agent?: unknown } | undefined
  dshName: string
  args: unknown
  req: IncomingMessage
  onHostHandoff: ((req: HostHandoffRequest) => boolean) | undefined
}): boolean {
  if (!opts.step?.handoffTools?.has(opts.dshName) || !opts.onHostHandoff) return false
  const agentSessionId = (opts.step.agent as { session?: { id?: unknown } } | undefined)?.session?.id
  const sessionId = typeof agentSessionId === 'string' && agentSessionId !== ''
    ? agentSessionId
    : String(opts.req.headers['x-dsh-session'] ?? '')
  return opts.onHostHandoff({
    sessionId,
    dshName: opts.dshName,
    callId: 'agytc-bridge-handoff-' + randomUUID(),
    args: opts.args ?? {},
  })
}

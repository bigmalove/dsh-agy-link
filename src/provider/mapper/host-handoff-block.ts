// Host-handoff tool block assembly: emit a native DSH tool-call block (including
// a `tool-call-delta` chunk so incremental tool-reply trackers receive the payload)
// and finish the span with `reason: 'tool-calls'` so the DSH agent loop executes
// the tool natively and records authentic `assistant/message` + `tool/call` +
// `tool/result` session events.
import type { StreamChunk } from '@deepseek-ai/dsh-llm'
import type { RawUsage } from '../../common/types.ts'
import { rememberToolCallId, toToolCallId, type ToolCallState } from './tool-calls.ts'
import { usageFromRaw } from './usage.ts'

export interface HostHandoffBlockInput {
  callId: string
  toolName: string
  argumentsJson: string
  conversationId?: string
  blockIdx: number
  toolCallStates: Map<string, ToolCallState>
  finalUsage: () => RawUsage | null | undefined
}

export interface HostHandoffBlockResult {
  chunks: StreamChunk[]
  nextBlockIdx: number
}

export function buildHostHandoffChunks(input: HostHandoffBlockInput): HostHandoffBlockResult {
  const idx = input.blockIdx
  const assignedCallId = rememberToolCallId(input.toolCallStates, input.callId, input.toolName)
  const tcId = toToolCallId(assignedCallId)
  const trackedUsage = input.finalUsage()
  const chunks: StreamChunk[] = [
    { type: 'block-start', index: idx, blockType: 'tool-call' },
    {
      type: 'tool-call-delta',
      index: idx,
      id: tcId,
      name: input.toolName,
      argumentsDelta: input.argumentsJson,
    },
    {
      type: 'block-end',
      index: idx,
      block: {
        type: 'tool-call',
        id: tcId,
        name: input.toolName,
        arguments: input.argumentsJson,
      },
    },
    ...(trackedUsage !== undefined && trackedUsage !== null && Object.keys(trackedUsage).length > 0
      ? [{ type: 'usage' as const, usage: usageFromRaw(trackedUsage) }]
      : []),
    {
      type: 'finish',
      reason: { kind: 'tool-calls' },
      ...(input.conversationId !== undefined && input.conversationId !== ''
        ? { replayState: { response: { conversationId: input.conversationId } } }
        : {}),
    },
  ]
  return { chunks, nextBlockIdx: idx + 1 }
}

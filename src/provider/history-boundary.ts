import type { Message } from '@deepseek-ai/dsh-llm'
import { isSyntheticHarnessMessage, isToolResultMessage } from './prompt-text.ts'

// Preserve a trailing tool-only continuation. When a new user/report follows,
// the preceding tool result belongs to history.
export function lastHistoryIndex(messages: readonly Message[]): number {
  let pendingUser = false
  for (let i = messages.length - 1; i >= 0; i--) {
    const message = messages[i]!
    if (message.role === 'assistant' || (pendingUser && isToolResultMessage(message))) return i
    if (message.role === 'user' && !isToolResultMessage(message) && !isSyntheticHarnessMessage(message)) pendingUser = true
  }
  return -1
}

/** Index of the last assistant message plus the user/tool messages after it. */
export function trailingSpanOf(messages: readonly Message[]): { lastAssistantIdx: number; trailingUser: Message[] } {
  const lastAssistantIdx = lastHistoryIndex(messages)
  // Include tool-role messages (dsh-llm 0.1.7+) in the trailing span. A
  // post-tool hop's trailing run is otherwise empty and the call is dispatched
  // with no task at all (issue #34).
  const trailingUser = messages.slice(lastAssistantIdx + 1).filter((m) => {
    const role = (m as { role?: string }).role
    return role === 'user' || role === 'tool'
  })
  return { lastAssistantIdx, trailingUser }
}

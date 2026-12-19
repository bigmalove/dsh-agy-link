// Generic host-tool protocol & handoff helpers (pure, zero Node I/O).
//
// Some host plugins (such as DSH Tavern's `submit_story` / `tavern_generate_body`)
// require a model turn to call a specific DSH tool via `toolChoice` and let the
// DSH agent loop itself execute that tool so `assistant/message` + `tool/call` +
// `tool/result` session events and `exec.concludeTurn()` run natively.
import { bridgeAllows, projectBridgeTools } from './bridge-tools.ts'
import type { PluginConfig } from './types.ts'

export interface HostToolDef {
  name: string
  hostHandoff?: boolean
  concludesTurn?: boolean
}

export interface HostToolProtocolOptions {
  purpose?: string
  tools?: readonly HostToolDef[] | undefined
  toolChoice?: unknown
  hostHandoffTools?: readonly string[] | undefined
  hostStepTools?: readonly string[] | undefined
  /** The caller opted an auxiliary call (DSHT `callModel({ tools, onToolCall })`) into host tools. */
  agyEnableAuxTools?: boolean
}

/** Extract explicitly named tool(s) from a `toolChoice` directive across protocol shapes. */
export function namedToolChoiceOf(toolChoice: unknown): string | null {
  if (typeof toolChoice !== 'object' || toolChoice === null) return null
  const tc = toolChoice as { type?: unknown; name?: unknown; function?: { name?: unknown } }
  if (typeof tc.name === 'string' && tc.name.trim() !== '') return tc.name.trim()
  if (tc.function && typeof tc.function.name === 'string' && tc.function.name.trim() !== '') {
    return tc.function.name.trim()
  }
  return null
}

/** True when `toolChoice` forces the model to invoke a tool rather than reply in prose. */
export function hasForcedToolChoice(toolChoice: unknown): boolean {
  if (toolChoice === 'any' || toolChoice === 'required') return true
  if (namedToolChoiceOf(toolChoice) !== null) return true
  if (typeof toolChoice === 'object' && toolChoice !== null) {
    const type = (toolChoice as { type?: unknown }).type
    if (type === 'any' || type === 'required' || type === 'tool' || type === 'function') return true
  }
  return false
}

/**
 * Determine which DSH tool names in this step must be intercepted on the MCP
 * bridge and handed back to the DSH agent loop as native `tool-call` chunks
 * rather than executed out-of-band inside agy.
 */
export function resolveHostHandoffTools(options: HostToolProtocolOptions): ReadonlySet<string> {
  const result = new Set<string>()
  const tools = Array.isArray(options.tools) ? options.tools : []
  const available = new Set(tools.map(t => t.name).filter(Boolean))

  if (Array.isArray(options.hostHandoffTools)) {
    for (const name of options.hostHandoffTools) {
      if (typeof name === 'string' && name.trim() !== '' && (available.size === 0 || available.has(name.trim()))) {
        result.add(name.trim())
      }
    }
  }
  for (const tool of tools) {
    if (tool && (tool.hostHandoff === true || tool.concludesTurn === true)) {
      result.add(tool.name)
    }
  }
  const named = namedToolChoiceOf(options.toolChoice)
  if (named !== null && (available.size === 0 || available.has(named))) {
    result.add(named)
  }
  // Strict single-tool forced choice (e.g. `toolChoice: 'any'` with only `submit_story`).
  if (result.size === 0 && hasForcedToolChoice(options.toolChoice) && tools.length === 1 && tools[0]?.name) {
    result.add(tools[0].name)
  }
  return result
}

/**
 * Determine which host tool names must be exposed on the step-scoped MCP bridge
 * for normal in-turn `/call` execution (without triggering host-handoff abort).
 */
export function resolveHostStepTools(options: HostToolProtocolOptions): ReadonlySet<string> {
  const result = new Set<string>()
  const tools = Array.isArray(options.tools) ? options.tools : []
  const available = new Set(tools.map(t => t.name).filter(Boolean))
  if (Array.isArray(options.hostStepTools)) {
    for (const name of options.hostStepTools) {
      if (typeof name === 'string' && name.trim() !== '' && (available.size === 0 || available.has(name.trim()))) {
        result.add(name.trim())
      }
    }
  }
  return result
}

/**
 * True when a step requires step-scoped host tool bridging + system prompt
 * forwarding even if the user left global `mcpBridge` / `forwardSystemPrompt` off.
 *
 * Auxiliary calls are excluded by default: DSH blocks background work from
 * minting bridge steps. A host package that explicitly asks for a
 * step-scoped standalone handoff bridge (`agyEnableAuxTools`, e.g. DSH
 * Tavern's `callModel({ tools, onToolCall })`) is the one exception — its
 * purpose is a host-declared one, so the purpose gate does not apply either.
 */
export function needsHostToolProtocol(options: HostToolProtocolOptions, isAux = false): boolean {
  const tools = Array.isArray(options.tools) ? options.tools : []
  if (tools.length === 0) return false
  const auxTools = isAux && options.agyEnableAuxTools === true
  if (isAux && !auxTools) return false
  if (!auxTools && options.purpose !== undefined && options.purpose !== 'chat') return false
  return hasForcedToolChoice(options.toolChoice)
    || resolveHostHandoffTools(options).size > 0
    || resolveHostStepTools(options).size > 0
}

/**
 * Build a concise routing directive enforcing `toolChoice` against the exact
 * bridged MCP tool names exposed in this step.
 */
export function buildForcedToolChoiceHint(
  options: HostToolProtocolOptions,
  bridgeServer: string | undefined,
  cfg: Pick<PluginConfig, 'mcpBridgeScope' | 'mcpToolAllowlist'>,
): string {
  if (!hasForcedToolChoice(options.toolChoice)) return ''
  const tools = Array.isArray(options.tools) ? options.tools : []
  if (tools.length === 0) return ''

  const handoff = resolveHostHandoffTools(options)
  const named = namedToolChoiceOf(options.toolChoice)
  const targets = named
    ? tools.filter(t => t.name === named)
    : handoff.size > 0
      ? tools.filter(t => handoff.has(t.name))
      : tools
  if (targets.length === 0) return ''

  const mappedNames = bridgeServer
    ? projectBridgeTools(targets, bridgeAllows(cfg.mcpBridgeScope, cfg.mcpToolAllowlist), 64).map(e => e.name)
    : targets.map(t => t.name)
  if (mappedNames.length === 0) return ''

  const serverRef = bridgeServer ? ` on MCP server \`${bridgeServer}\`` : ''
  const list = mappedNames.map(n => `\`${n}\``).join(', ')
  if (mappedNames.length === 1) {
    const stepTools = resolveHostStepTools(options)
    const helperNames = stepTools.size > 0
      ? (bridgeServer
          ? projectBridgeTools(tools.filter(t => stepTools.has(t.name) && !handoff.has(t.name)), bridgeAllows(cfg.mcpBridgeScope, cfg.mcpToolAllowlist), 64).map(e => e.name)
          : tools.filter(t => stepTools.has(t.name) && !handoff.has(t.name)).map(t => t.name))
      : []
    const helperNote = helperNames.length > 0
      ? ` You may call helper host tool(s) (${helperNames.map(n => `\`${n}\``).join(', ')})${serverRef} first when needed, then finish by calling ${list}.`
      : ' Do NOT invoke unrelated workspace/file tools unless strictly needed first.'
    return `[DSH tool requirement] For this turn you MUST submit your final output by calling the tool ${list}${serverRef}. Do NOT reply with plain prose outside that tool call.${helperNote}\n\n`
  }
  return `[DSH tool requirement] For this turn you MUST invoke one of the required host tools (${list})${serverRef} rather than replying with plain prose alone.\n\n`
}

/**
 * Extract prose content from a replayed `submit_story` tool-call block so
 * history digests and context transfers keep the story body instead of dropping
 * assistant tool-call blocks.
 */
export function extractStoryToolCallText(block: { type?: string; name?: unknown; arguments?: unknown }): string {
  if (block.type !== 'tool-call' || block.name !== 'submit_story') return ''
  const raw = block.arguments
  if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
    const content = (raw as { content?: unknown }).content
    return typeof content === 'string' ? content : ''
  }
  if (typeof raw !== 'string' || raw.trim() === '') return ''
  try {
    const parsed = JSON.parse(raw) as { content?: unknown } | null
    return parsed && typeof parsed.content === 'string' ? parsed.content : ''
  } catch {
    return ''
  }
}

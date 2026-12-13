import { bridgeAllows, projectBridgeTools } from '../common/bridge-tools.ts'
import { buildForcedToolChoiceHint, needsHostToolProtocol } from '../common/host-tool-handoff.ts'
import { NATIVE_SUBAGENTS_DISABLED_NOTICE } from '../common/subagent-policy.ts'
import { lastHistoryIndex } from './history-boundary.ts'
// Prompt assembly (ADR-7): turn DSH messages into the single agy prompt for
// this hop (trailing user/tool selection, binding lookup/invalidation, history
// digest delivery, image staging, and final prompt branches).
import { LlmError, type Message } from '@deepseek-ai/dsh-llm'
import { Err, type PluginConfig } from '../common/types.ts'
import type { AgyGenerateOptions } from '../common/protocol.ts'
import type { ManagedAccount } from '../common/pool-types.ts'
import { resolvePromptBinding, type PromptPlanDeps } from './prompt-binding.ts'
export type { ActiveRunView, PromptPlanDeps } from './prompt-binding.ts'
import { protectTrailingRequest } from './live-last-request.ts'
import { splitDigestForChunkedSeeding } from './chunked-seed.ts'
import { promptBudgetBytes } from './prompt-budget.ts'
import { lineageBindingKey, type SessionBinding } from '../host/sessions.ts'
import type { CompactionNotice } from '../common/compaction.ts'
import type { CallContext } from './call-context.ts'
import { buildCompactionPrompt } from './compaction-prompt.ts'
import { toolCallIdOf } from './continuation.ts'
import { ASK_BRIDGE_PREFIX, askAnswerPrompt, askQuestionsOfCall } from '../host/dsh-ask.ts'
import { stageHistoricalAttachments, stageLivePromptMedia } from './history-media.ts'
import { plannedWatermarks, systemDelta, systemPrefix, type SystemWatermarks } from './system-budget.ts'
import { deliverSystemPrompt } from './system-delivery.ts'
import { extractLeadingAgySlash, formatWithLeadingAgySlash } from './leading-slash.ts'
import type { PurposePolicy } from './purpose-policy.ts'
import {
  buildDigest,
  type DigestBudget,
  isForeignAssistant,
  isSyntheticHarnessMessage,
  isToolResultMessage,
  latestUserMessageAny,
  latestUserTaskText,
  textOf,
  utf8Bytes,
  wrapLiveRequest,
} from './prompt-text.ts'

export interface PromptPlanInput {
  bridgeServer?: string
  options: AgyGenerateOptions
  cfg: PluginConfig
  ctx: CallContext
  policy: PurposePolicy
  account: ManagedAccount | undefined
  model: string
  activeModel: string
  deps: PromptPlanDeps
}

export interface PromptPlan extends SystemWatermarks {
  prompt: string
  /** Optional pre-turn seed prompts to feed sequentially before `prompt` (chunked overflow mode). */
  seedPrompts?: string[]
  /** Roots added because the prompt staged images (mirrors the old stagedDirs). */
  stagedDirs: string[]
  /** Final --add-dir list (workspace root + stagedDirs, deduped). */
  addDirs: string[]
  binding: SessionBinding | undefined
  bindingKey: string
  persistBinding: boolean
  sessionAccountKey: string
  currentModel: string
  compactionNotice: CompactionNotice | undefined
  newlySentImageIds: string[]
  stagedImages: Array<{ path: string; mediaType: string }>
  messages: readonly Message[]
  lastAssistantIdx: number
}

// agy dispatches unqualified calls to its own runtime, which has different session state.
const AGY_BUILTIN_TOOLS = new Set([
  'send_message', 'invoke_subagent', 'define_subagent', 'manage_subagents', 'schedule', 'swarm',
  'run_workflow', 'read_file', 'view_file', 'write_file', 'write_to_file', 'edit_file', 'run_command',
  'list_dir', 'grep_search', 'find_by_name', 'replace_file_content', 'multi_replace_file_content',
  'manage_task', 'update_steps', 'update_focus', 'search_web', 'read_url_content', 'generate_image',
])

function bridgeRouting(server: string, tools: NonNullable<AgyGenerateOptions['tools']>, cfg: PluginConfig): string {
  const exposed = projectBridgeTools(tools, bridgeAllows(cfg.mcpBridgeScope, cfg.mcpToolAllowlist))
  if (!exposed.length) return ''
  const colliding = exposed.filter(({ tool, name }) => AGY_BUILTIN_TOOLS.has(tool.name) || AGY_BUILTIN_TOOLS.has(name))
  let hint = `For this DSH session, use the tools exposed on MCP server ${server}. Use its advertised tool names and schemas for the current step. If a DSH tool is unavailable or its permission is denied, report it. Do not retry a denied call or route it through another tool. Do not read MCP configuration files to discover tools.`
  if (colliding.length) {
    const labels = colliding.map(({ tool, name }) => tool.name === name ? name : `${tool.name} (MCP name ${name})`)
    hint += ` For ${labels.join(', ')}, you MUST use MCP server ${server} in this DSH session. Never call AGY's same-named built-in tools for these operations.`
  }
  return hint + '\n\n'
}

type DigestMode = 'none' | 'first' | 'foreign'
type EffectiveOverflowMode = 'default' | 'inline' | 'archive' | 'chunked'

function resolveOverflowMode(options: AgyGenerateOptions, cfg: PluginConfig): EffectiveOverflowMode {
  if (cfg.overflowContextMode === 'chunked' || cfg.overflowContextMode === 'archive' || cfg.overflowContextMode === 'inline') {
    return cfg.overflowContextMode
  }
  if (options.agyOverflowContextMode === 'chunked' || options.agyOverflowContextMode === 'archive' || options.agyOverflowContextMode === 'inline') {
    return options.agyOverflowContextMode
  }
  return options.agyInlineContextOnly === true ? 'inline' : 'default'
}

function prepareRoutingAndSystem(
  input: PromptPlanInput,
  bindingForDelta: SessionBinding | undefined,
): { routing: string; delta: ReturnType<typeof systemDelta> | undefined; reservedSystemBytes: number } {
  const { options, cfg, ctx } = input
  const { isAux } = ctx
  const hostToolMode = needsHostToolProtocol(options, isAux)
  const bridgeHint = input.bridgeServer && options.tools?.length ? bridgeRouting(input.bridgeServer, options.tools, cfg) : ''
  const toolChoiceHint = !isAux || hostToolMode ? buildForcedToolChoiceHint(options, input.bridgeServer, cfg) : ''
  const subagentHint = !cfg.nativeSubagents && !isAux ? `${NATIVE_SUBAGENTS_DISABLED_NOTICE}\n\n` : ''
  const routing = bridgeHint + toolChoiceHint + subagentHint
  const forward = ((cfg.forwardSystemPrompt || hostToolMode) && (!isAux || hostToolMode)) || ctx.isReview || ctx.isTitle
    || (ctx.isCustomAux && typeof options.system === 'string' && options.system.trim() !== '')
    || (options.agyPreserveCompactionPrompt === true && typeof options.system === 'string' && options.system.trim() !== '')
  const delta = forward ? systemDelta(options.system, options.messages, cfg.cloakSystemPrompt, !isAux, bindingForDelta) : undefined
  const prefix = delta ? systemPrefix(delta.system, delta.snapshots) : ''
  const reservedSystemBytes = utf8Bytes(routing) + utf8Bytes(prefix) + (prefix !== '' ? 4 : 0)
  return { routing, delta, reservedSystemBytes }
}

/** Index of the last assistant message plus the user/tool messages after it. */
function trailingSpanOf(messages: readonly Message[]): { lastAssistantIdx: number; trailingUser: Message[] } {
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

/**
 * agy does not treat process cwd as its Active Workspace — it requires
 * --add-dir. Attach the resolved workspace root (issue #26), EXCEPT for
 * pure-text aux calls: their neutral cwd is deliberately empty and re-adding it
 * would reintroduce project context.
 */
function resolveAddDirs(workspaceRoot: string, stagedDirs: string[], neutralAuxWorkspace: boolean): string[] {
  if (neutralAuxWorkspace) return [...stagedDirs]
  if (workspaceRoot === '') return stagedDirs
  return stagedDirs.includes(workspaceRoot) ? stagedDirs : [workspaceRoot, ...stagedDirs]
}

/**
 * Assemble everything needed to spawn one agy call for this hop. The adapter
 * calls this once; nothing here touches process state or account selection.
 */
export async function buildPromptPlan(input: PromptPlanInput, freshConversation = false): Promise<PromptPlan> {
  const { options, cfg, ctx, policy, account, activeModel, deps } = input
  const { isAux, isTranslateSession, translateSession, sessionKey, isImage, workspaceRoot, neutralAuxWorkspace } = ctx
  const messages = options.messages
  const { lastAssistantIdx, trailingUser } = trailingSpanOf(messages)
  // A declared lineage/branch label gets its OWN conversation binding keyed
  // `<sessionId>#lin:<label>` while `sessionKey` stays the real host session id
  // (agents.get / sessions.get / BridgeSteps / activeRuns all keep resolving it).
  const lineage = typeof options.agySessionLineage === 'string' ? options.agySessionLineage.trim() : ''
  const bindingKey = isTranslateSession && sessionKey !== ''
    ? `${sessionKey}#tsl`
    : !isTranslateSession && lineage !== '' && sessionKey !== ''
      ? lineageBindingKey(sessionKey, lineage)
      : sessionKey
  let persistBinding = policy.persistBinding(isTranslateSession)
  const sessionAccountKey = account ? `${bindingKey}:${account.id}` : bindingKey
  const currentModel = activeModel === '' ? cfg.defaultModel : activeModel

  const resolvedBinding = freshConversation || !persistBinding
    ? { binding: undefined, compactionNotice: undefined, foreignOneShot: false }
    : resolvePromptBinding({
      cfg, ctx, account, activeModel, currentModel, persistBinding,
      bindingKey, sessionAccountKey, messages, lastAssistantIdx, deps,
      ...(lineage !== '' ? { lineage } : {}),
      ...(options.agyDisableCompactionDetection === true ? { disableCompactionDetection: true } : {}),
    })
  const { binding, compactionNotice } = resolvedBinding
  // A one-shot that borrowed the sessionId must not write its throwaway
  // conversation back over the session's binding (issue #275).
  if (resolvedBinding.foreignOneShot === true) persistBinding = false
  const stagedDirs: string[] = []
  const overflowMode = resolveOverflowMode(options, cfg)
  const bindingForDelta = persistBinding ? binding : undefined
  const { routing, delta, reservedSystemBytes } = prepareRoutingAndSystem(input, bindingForDelta)
  const branch = buildBranchPrompt({
    options, cfg, ctx, translateSession, isTranslateSession, isImage, binding, lastAssistantIdx, messages,
  })
  let prompt = branch.prompt
  const leadingSlash = !isAux && !isImage && !isTranslateSession ? extractLeadingAgySlash(prompt) : null
  if (leadingSlash) prompt = leadingSlash.rest
  const slashBytes = leadingSlash ? utf8Bytes(leadingSlash.commandLine) + 2 : 0

  let historicalStagedIds: string[] = []
  let coveredHistory = false
  let seedPrompts: string[] = []
  if (branch.digest !== 'none') {
    const digestRes = await applyContextDigest({
      mode: branch.digest, cfg, ctx, binding, messages, lastAssistantIdx, prompt, stagedDirs, deps,
      overflowMode,
      systemReservedBytes: overflowMode === 'chunked' || overflowMode === 'archive' ? reservedSystemBytes + slashBytes : 0,
    })
    prompt = digestRes.prompt
    historicalStagedIds = digestRes.stagedIds
    coveredHistory = digestRes.coveredHistory
    seedPrompts = digestRes.seedPrompts
  }

  const newlySentImageIds: string[] = [...historicalStagedIds]
  const stagedImages: Array<{ path: string; mediaType: string }> = []
  if (!isAux) {
    const staged = await stageLivePromptMedia({
      cfg, sessionKey, messages, trailingUser, lastAssistantIdx, binding,
      coveredHistory, extraSentIds: historicalStagedIds, prompt,
      ...(deps.readImage ? { readImage: deps.readImage } : {}),
    })
    prompt = staged.prompt
    if (staged.stagedDir !== null && !stagedDirs.includes(staged.stagedDir)) stagedDirs.push(staged.stagedDir)
    newlySentImageIds.push(...staged.stagedIds)
    stagedImages.push(...staged.stagedImages)
  }
  const maxBytes = promptBudgetBytes(cfg)
  const inlineSystemDelivery = overflowMode === 'inline' || overflowMode === 'chunked'
  if (delta && !isAux) {
    const prefixExpired = Boolean(bindingForDelta?.prefixFilesExpireAt && bindingForDelta.prefixFilesExpireAt <= Date.now())
    delta.nextPrefixFilesExpireAt = prefixExpired ? undefined : bindingForDelta?.prefixFilesExpireAt
    const refreshDelta = prefixExpired
      ? systemDelta(options.system, messages, cfg.cloakSystemPrompt, !isAux, undefined)
      : undefined
    const latest = utf8Bytes(prompt) + slashBytes + utf8Bytes(routing) > maxBytes ? latestUserTaskText(messages) : undefined
    const delivered = await deliverSystemPrompt(
      delta, prompt, routing, sessionKey, stagedDirs, slashBytes, maxBytes, latest, refreshDelta,
      inlineSystemDelivery,
    )
    prompt = delivered.prompt
    delta.nextPrefixFilesExpireAt = delivered.expiresAt
  } else {
    const prefix = delta ? systemPrefix(delta.system, delta.snapshots) : ''
    prompt = routing + [prefix, prompt].filter(Boolean).join('\n\n')
  }
  if (leadingSlash) prompt = formatWithLeadingAgySlash({ ...leadingSlash, rest: '' }, prompt)
  if (prompt.trim() === '') {
    throw new LlmError(isAux ? 'request carries no user text to forward to agy' : 'request carries no user text or images to forward to agy', Err.AGY_ERROR)
  }

  // "Live-last" requests (no assistant anchor: DSH's auto-review, session titles)
  // carry their decisive content at the tail. Fit them to the budget here, as the
  // last shaping step, so the generic tail trim downstream never sees them.
  if (lastAssistantIdx < 0 && !isImage && !isTranslateSession && !(isAux && options.purpose === 'compaction')) {
    prompt = protectTrailingRequest(prompt, messages, maxBytes)
  }
  if (compactionNotice && compactionNotice.afterTokens <= 0) {
    compactionNotice.afterTokens = Math.max(100, Math.round(prompt.length / 3.5))
  }
  const addDirs = resolveAddDirs(workspaceRoot, stagedDirs, neutralAuxWorkspace)
  return {
    prompt, ...(seedPrompts.length > 0 ? { seedPrompts } : {}),
    stagedDirs, addDirs, binding, bindingKey, persistBinding, sessionAccountKey,
    ...(delta ? plannedWatermarks(delta) : {}),
    currentModel, compactionNotice, newlySentImageIds, stagedImages, messages, lastAssistantIdx,
  }
}

interface BranchPromptInput {
  options: AgyGenerateOptions
  cfg: PluginConfig
  ctx: CallContext
  translateSession: CallContext['translateSession']
  isTranslateSession: boolean
  isImage: boolean
  binding: SessionBinding | undefined
  lastAssistantIdx: number
  messages: readonly Message[]
}

/**
 * Build the branch-specific base prompt text (before digest / system /
 * images). Returns the digest mode the chat branch still needs applied.
 */
function buildBranchPrompt(input: BranchPromptInput): { prompt: string; digest: DigestMode } {
  const { options, cfg, ctx, translateSession, isTranslateSession, isImage, binding, lastAssistantIdx, messages } = input
  const imagePromptRaw = options.agyImagePrompt
  if (isImage) {
    // Verbatim: the CLI's bridge prompt already pins the tool arguments and
    // the machine-readable reply contract. No session context is mixed in.
    return { prompt: typeof imagePromptRaw === 'string' ? imagePromptRaw : '', digest: 'none' }
  }
  if (isTranslateSession) {
    // The persona (role, the DSH session id, where its history lives and how to
    // read it) travels with the FIRST message only. Once agy owns the
    // conversation, every later translation is just the source text.
    const lastMessage = messages[messages.length - 1] ?? messages[0]
    const text = translateSession !== null && translateSession.text !== ''
      ? translateSession.text
      : lastMessage === undefined ? '' : textOf(lastMessage)
    const prompt = binding === undefined && translateSession !== null
      ? translateSession.setup + (translateSession.setup === '' ? '' : '\n\n=====\n\n') + text
      : text
    return { prompt, digest: 'none' }
  }
  if (ctx.isAux && (options.purpose === 'compaction' || options.agyPreserveCompactionPrompt === true)) {
    // `agyPreserveCompactionPrompt` keeps the host's own (Chinese) compaction
    // system prompt: no English summarizer framing, full flatten budget.
    return {
      prompt: buildCompactionPrompt(messages, cfg.compactionMaxChars, promptBudgetBytes(cfg), {
        preserveHostPrompt: options.agyPreserveCompactionPrompt === true,
      }),
      digest: 'none',
    }
  }

  return { prompt: buildChatPromptText({ binding, lastAssistantIdx, messages }), digest: binding === undefined ? (lastAssistantIdx >= 0 ? 'first' : 'none') : 'foreign' }
}

interface ChatPromptInput {
  binding: SessionBinding | undefined
  lastAssistantIdx: number
  messages: readonly Message[]
}

/**
 * Chat-branch prompt text (before digest). Two corrections over a naive
 * "flatten everything after the last assistant message":
 *
 * 1. REDUNDANCY: tool-result payloads are not re-sent when a live agy
 *    conversation already owns them (agy executed those tools itself).
 * 2. STALE TASK: the prompt task is the LAST user message, never an older one.
 *
 * When returning to an established conversation, start strictly after the
 * watermark so an aborted/interrupted prior message is not dragged in.
 */
function buildChatPromptText(input: ChatPromptInput): string {
  const { binding, lastAssistantIdx, messages } = input
  const trailingStart = binding !== undefined
    ? Math.max(Math.min(binding.lastMessageCount, messages.length), lastAssistantIdx + 1)
    : lastAssistantIdx + 1

  const effectiveTrailingUser = messages.slice(trailingStart).filter((m) => {
    const role = (m as { role?: string }).role
    if (role !== 'user' && role !== 'tool') return false
    if (isSyntheticHarnessMessage(m)) return false
    return true
  })

  // Real task first; the any-message fallback only fires when the sniffing
  // filtered out every user message (a pasted reminder block IS the task).
  const taskText = latestUserTaskText(messages) || latestUserMessageAny(messages)
  const dropToolPayloads = binding !== undefined
  const isBridgeToolResult = (m: Message): boolean => {
    if (!isToolResultMessage(m)) return false
    const callId = toolCallIdOf(m)
    return callId !== null && (callId.startsWith('agytc-bridge-') || callId.startsWith('agy-mcp-'))
  }
  // The answer to the bridge's question (issue #236) is a host result object;
  // agy gets it as readable Q/A lines quoting the question it asked.
  const bridgeText = (m: Message): string => {
    const callId = toolCallIdOf(m)
    if (callId === null || !callId.startsWith(ASK_BRIDGE_PREFIX)) return textOf(m)
    return askAnswerPrompt(textOf(m), askQuestionsOfCall(callId, messages) ?? [])
  }
  const trailingText = effectiveTrailingUser
    .filter((m) => !(dropToolPayloads && isToolResultMessage(m) && !isBridgeToolResult(m)))
    .map(bridgeText)
    .filter((s) => s.trim() !== '')
  const hasBridgeToolResult = effectiveTrailingUser.some(isBridgeToolResult)
  const trailingJoined = trailingText.join('\n\n')
  let prompt: string
  if (hasBridgeToolResult && trailingJoined !== '') {
    // A bridge-synthesized tool result (e.g. exit_plan_mode approval or keep-planning
    // feedback) was executed by DSH, not agy — send it directly instead of repeating
    // the earlier human prompt.
    prompt = trailingJoined
  } else if (taskText !== '') {
    prompt = trailingText.includes(taskText) || trailingJoined.includes(taskText)
      ? trailingJoined
      : (trailingJoined === '' ? taskText : taskText + '\n\n' + trailingJoined)
  } else {
    prompt = trailingJoined
  }
  if (prompt === '' && dropToolPayloads && effectiveTrailingUser.length > 0) {
    // Everything this hop carried was agy's own tool output, which the live
    // conversation already contains: nudge instead of piping it back.
    prompt = '[continue — the tool output for your last tool call is already in this conversation]'
  }
  return prompt
}

interface DigestInput {
  mode: Exclude<DigestMode, 'none'>
  cfg: PluginConfig
  ctx: CallContext
  binding: SessionBinding | undefined
  messages: readonly Message[]
  lastAssistantIdx: number
  prompt: string
  stagedDirs: string[]
  deps: PromptPlanDeps
  /** Overflow delivery strategy for oversized history digests. */
  overflowMode: EffectiveOverflowMode
  /** Bytes reserved on the final turn for system instructions, routing, and slash framing. */
  systemReservedBytes: number
}

/**
 * Per-line caps for the history digest.
 *
 * Default hybrid delivery clips single lines at 40 KB (tool results at 800 B).
 * Inline-only delivery caps lines at the inline room. Explicit `archive` and
 * `chunked` modes preserve full turns up to `contextTransferFileMaxBytes` so
 * oversized opening backstories are never silently truncated before archiving
 * or chunked seeding.
 */
function digestLineCaps(cfg: PluginConfig, overflowMode: EffectiveOverflowMode): Pick<DigestBudget, 'maxLineBytes' | 'toolLineBytes'> {
  if (overflowMode === 'default') return { maxLineBytes: 40_000 }
  if (overflowMode === 'archive' || overflowMode === 'chunked') {
    const fullCap = Math.max(40_000, cfg.contextTransferFileMaxBytes)
    return { maxLineBytes: fullCap, toolLineBytes: fullCap }
  }
  const inlineCap = Math.max(40_000, Math.min(cfg.contextTransferMaxBytes, promptBudgetBytes(cfg)))
  return { maxLineBytes: inlineCap, toolLineBytes: inlineCap }
}

async function deliverHistoryDigest(
  digest: string,
  livePrompt: string,
  input: Pick<DigestInput, 'cfg' | 'ctx' | 'stagedDirs' | 'deps' | 'overflowMode' | 'systemReservedBytes'>,
): Promise<{ prompt: string; seedPrompts: string[] }> {
  if (digest === '') return { prompt: livePrompt, seedPrompts: [] }
  const { cfg, ctx, stagedDirs, deps, overflowMode, systemReservedBytes } = input
  const liveWrapped = wrapLiveRequest(livePrompt)
  if (overflowMode === 'chunked') {
    const chunked = splitDigestForChunkedSeeding(
      digest,
      promptBudgetBytes(cfg),
      utf8Bytes(liveWrapped) + systemReservedBytes,
    )
    const prompt = chunked.finalDigest !== '' ? liveWrapped + chunked.finalDigest : livePrompt
    return { prompt, seedPrompts: chunked.seedPrompts }
  }
  const delivered = await deps.deliverContext(digest, ctx.sessionKey, stagedDirs, {
    liveRequestBytes: utf8Bytes(liveWrapped) + systemReservedBytes,
    ...(overflowMode === 'inline' ? { inlineOnly: true } : {}),
    ...(overflowMode === 'archive' ? { archiveExt: 'txt' as const, strictReadNotice: true } : {}),
  })
  return { prompt: delivered !== '' ? liveWrapped + delivered : livePrompt, seedPrompts: [] }
}

/** Apply the ADR-7 history digest for the chat branch (first contact / foreign turns). */
async function applyContextDigest(input: DigestInput): Promise<{
  prompt: string
  stagedIds: string[]
  coveredHistory: boolean
  seedPrompts: string[]
}> {
  const { mode, cfg, ctx, binding, messages, lastAssistantIdx, prompt, stagedDirs, deps, overflowMode } = input
  if (mode === 'first') {
    const hist = !ctx.isAux && lastAssistantIdx >= 0
      ? await stageHistoricalAttachments({
          cfg,
          sessionKey: ctx.sessionKey,
          messages: messages.slice(0, lastAssistantIdx + 1),
          alreadySentIds: [],
          ...(deps.readImage ? { readImage: deps.readImage } : {}),
        })
      : { attachmentsByMessage: new Map(), stagedDir: null, stagedIds: [] }
    if (hist.stagedDir !== null && !stagedDirs.includes(hist.stagedDir)) stagedDirs.push(hist.stagedDir)
    const digest = buildDigest(messages.slice(0, lastAssistantIdx + 1), 0, cfg.contextTransferMaxChars, {
      maxBytes: cfg.contextTransferFileMaxBytes,
      ...digestLineCaps(cfg, overflowMode),
      includeTaskLine: false,
      ...(hist.attachmentsByMessage.size > 0 ? { attachmentsByMessage: hist.attachmentsByMessage } : {}),
    })
    const res = await deliverHistoryDigest(digest, prompt, input)
    return { prompt: res.prompt, stagedIds: hist.stagedIds, coveredHistory: true, seedPrompts: res.seedPrompts }
  }

  if (binding === undefined) return { prompt, stagedIds: [], coveredHistory: false, seedPrompts: [] }
  const from = Math.min(binding.lastMessageCount, messages.length)
  const end = Math.max(from, lastAssistantIdx + 1)
  const currentConvId = binding.conversationId
  const span = messages
    .slice(from, end)
    .filter((m) => m.role !== 'assistant' || isForeignAssistant(m, currentConvId))
  let out = prompt
  let stagedIds: string[] = []
  let coveredHistory = false
  let seedPrompts: string[] = []
  if (span.some((m) => m.role === 'assistant')) {
    coveredHistory = true
    const hist = !ctx.isAux
      ? await stageHistoricalAttachments({
          cfg,
          sessionKey: ctx.sessionKey,
          messages: span,
          alreadySentIds: binding.sentImageIds ?? [],
          ...(deps.readImage ? { readImage: deps.readImage } : {}),
        })
      : { attachmentsByMessage: new Map(), stagedDir: null, stagedIds: [] }
    if (hist.stagedDir !== null && !stagedDirs.includes(hist.stagedDir)) stagedDirs.push(hist.stagedDir)
    stagedIds = hist.stagedIds
    const foreignDigest = buildDigest(span, 0, cfg.contextTransferMaxChars, {
      maxBytes: cfg.contextTransferFileMaxBytes,
      ...digestLineCaps(cfg, overflowMode),
      includeTaskLine: false,
      ...(hist.attachmentsByMessage.size > 0 ? { attachmentsByMessage: hist.attachmentsByMessage } : {}),
    })
    const res = await deliverHistoryDigest(foreignDigest, out, input)
    out = res.prompt
    seedPrompts = res.seedPrompts
  }
  if (binding.interrupted === true) {
    out = '[the previous turn was interrupted before it finished — do not continue or answer that unfinished work; respond only to the newest request below]\n\n' + out
  }
  return { prompt: out, stagedIds, coveredHistory, seedPrompts }
}

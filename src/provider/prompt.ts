import { sourceKindRulesOf, type SourceKindRules } from '../common/source-kinds.ts'
import { projectStepTools } from '../common/bridge-tools.ts'
import { buildForcedToolChoiceHint, needsHostToolProtocol } from '../common/host-tool-handoff.ts'
import { NATIVE_SUBAGENTS_DISABLED_NOTICE } from '../common/subagent-policy.ts'
import { storyTailForResume } from './story-turn.ts'
import { lastHistoryIndex, trailingUserMessages } from './history-boundary.ts'
import { transferReceipt } from './context-transfer-file.ts'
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
import { estimatePromptTokens } from '../common/token-estimate.ts'
import { promptBudgetBytes } from './prompt-budget.ts'
import { lineageBindingKey, type SessionBinding } from '../common/session-binding.ts'
import type { CompactionNotice } from '../common/compaction.ts'
import type { CallContext } from './call-context.ts'
import { buildCompactionPrompt } from './compaction-prompt.ts'
import { toolCallIdOf } from './continuation.ts'
import { ASK_BRIDGE_PREFIX, askAnswerPrompt, askQuestionsOfCall } from '../host/dsh-ask.ts'
import { stagedAttachmentRoutingHint, stageHistoricalAttachments, stageLivePromptMedia } from './history-media.ts'
import { plannedWatermarks, systemDelta, systemPrefix, type SystemWatermarks } from './system-budget.ts'
import { deliverSystemPrompt } from './system-delivery.ts'
import { discoverAgyNativeSkillNames } from './workspace-skills.ts'
import { extractLeadingAgySlash, formatWithLeadingAgySlash } from './leading-slash.ts'
import type { PurposePolicy } from './purpose-policy.ts'
import { currentTurnHumanMessages } from './prompt-identity.ts'
import {
  buildDigest,
  type DigestBudget,
  isForeignAssistant,
  isSkillCatalog,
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
  routingTools?: AgyGenerateOptions['tools']
  /** 为 true 时按 CLI (`-p`) 路径规划 prompt（不使用 ACP `systemPrompt.append` 槽位）。 */
  cli?: boolean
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
  commitStoryTail?: () => void
  prompt: string
  /** 通过 ACP `_meta.antigravity.systemPrompt.append` 注入的会话级系统提示词。 */
  systemPromptAppend?: string
  /** Optional pre-turn seed prompts to feed sequentially before `prompt` (chunked overflow mode). */
  seedPrompts?: string[]
  /** Directories needed to read staged context and media. */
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

function bridgeRouting({ bridgeServer: server, routingTools, cfg, options, ctx }: PromptPlanInput) {
  const exposed = projectStepTools(cfg, server, options.tools ?? [], {
    transport: options.agyTransport ?? cfg.transport, lease: routingTools, aux: ctx.isAux,
  })
  if (!exposed.length) return
  const colliding = exposed.filter(({ tool, name }) => AGY_BUILTIN_TOOLS.has(tool.name) || AGY_BUILTIN_TOOLS.has(name))
  const names = exposed.map(t => t.name).join(', ')
  // Bound the hint for large registries. The server's actual catalog remains authoritative.
  const listed = names.length <= 640 ? names : 'the operations listed by this server'
  const scope = cfg.mcpBridgeScope === 'all' && !cfg.mcpNativeWeb && !cfg.mcpToolAllowlist.trim() ? ' in workspace and DSH tasks' : ''
  let hint = `Only for ${listed}${scope} always use MCP server ${server} with its advertised tool names and schemas.`
  if (cfg.mcpBridgeScope === 'host-only') hint += ' Use native AGY workspace file, image, and terminal tools where permitted.'
  if (cfg.mcpNativeWeb) hint += ' Use native AGY web search and fetch where permitted.'
  hint += ' Respect plan limits. Report missing tools or denials. Never bypass restrictions or read MCP config files.'
  if (colliding.length) {
    const labels = colliding.map(({ tool, name }) => tool.name === name ? name : `${tool.name} (MCP name ${name})`)
    hint += ` For workspace operations with ${labels.join(', ')}, you MUST use MCP server ${server}. Never call AGY's same-named built-in tools for these operations.`
  }
  hint += stagedAttachmentRoutingHint(options.agyFileAttachmentTool, cfg.mcpBridgeScope === 'host-only')
  return { hint: hint + '\n\n', skill: exposed.some(({ tool }) => tool.name === 'skill') }
}

type DigestMode = 'none' | 'first' | 'foreign'
type EffectiveOverflowMode = 'default' | 'inline' | 'archive' | 'chunked'

function resolveOverflowMode(options: AgyGenerateOptions, cfg: PluginConfig): EffectiveOverflowMode {
  const c = cfg.overflowContextMode
  if (c === 'chunked' || c === 'archive' || c === 'inline') return c
  const o = options.agyOverflowContextMode
  return o === 'chunked' || o === 'archive' || o === 'inline' ? o : (options.agyInlineContextOnly === true ? 'inline' : 'default')
}

function prepareRoutingAndSystem(
  input: PromptPlanInput,
  bindingForDelta: SessionBinding | undefined,
): {
  routing: string
  delta: ReturnType<typeof systemDelta> | undefined
  makeDelta: (previous?: SessionBinding) => ReturnType<typeof systemDelta>
  reservedSystemBytes: number
  systemPromptAppend: string | undefined
} {
  const { options, cfg, ctx } = input
  const { isAux } = ctx
  const hostToolMode = needsHostToolProtocol(options, isAux)
  const bridge = bridgeRouting(input)
  const toolChoiceHint = !isAux || hostToolMode ? buildForcedToolChoiceHint(options, input.bridgeServer, cfg) : ''
  const subagentHint = !cfg.nativeSubagents && !isAux ? `${NATIVE_SUBAGENTS_DISABLED_NOTICE}\n\n` : ''
  const routing = (bridge?.hint ?? '') + toolChoiceHint + subagentHint
  const forward = ((cfg.forwardSystemPrompt || hostToolMode) && (!isAux || hostToolMode)) || ctx.isReview || ctx.isTitle
    || (ctx.isCustomAux && typeof options.system === 'string' && options.system.trim() !== '')
    || (options.agyPreserveCompactionPrompt === true && typeof options.system === 'string' && options.system.trim() !== '')
  const skillCatalog = !isAux && bridge?.skill ? options.messages.findLast(isSkillCatalog) : undefined
  const nativeSkillNames = skillCatalog && !ctx.neutralAuxWorkspace ? discoverAgyNativeSkillNames([ctx.workspaceRoot]) : undefined
  const makeDelta = (previous?: SessionBinding) => systemDelta(forward ? options.system : '', options.messages, cfg.cloakSystemPrompt, forward && !isAux, previous, skillCatalog, nativeSkillNames)
  const delta = forward || skillCatalog ? makeDelta(bindingForDelta) : undefined
  const acpSlot = !input.cli && (options.agyTransport ?? cfg.transport) === 'acp' && cfg.stripAgySystemPrompt
  const restoring = Boolean(bindingForDelta?.replayStoryTail)
  const append = acpSlot && delta && (!bindingForDelta || restoring) ? (restoring && !delta.system ? makeDelta().system : delta.system) : undefined
  const systemPromptAppend = append?.trim() ? append : undefined
  if (systemPromptAppend && delta) delta.system = ''
  const prefix = delta ? systemPrefix(delta.system, delta.snapshots) : ''
  const reservedSystemBytes = utf8Bytes(routing) + utf8Bytes(prefix) + (prefix !== '' ? 4 : 0)
  return { routing, delta, makeDelta, reservedSystemBytes, systemPromptAppend }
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

/** Never reuse a mounted prefix across a root switch. Expired legacy
 * receipts authorize no directory: refresh archives silently as before. */
async function prefixBinding(bound: SessionBinding | undefined, sessionKey: string) {
  if (!bound?.prefixFilesExpireAt) return bound
  if (!bound.prefixDirectoryHash) return bound.prefixFilesExpireAt > Date.now() ? undefined : bound
  return bound.prefixDirectoryHash === await transferReceipt(sessionKey) ? bound : undefined
}

/**
 * Assemble everything needed to spawn one agy call for this hop. The adapter
 * calls this once; nothing here touches process state or account selection.
 */
export async function buildPromptPlan(input: PromptPlanInput, freshConversation = false): Promise<PromptPlan> {
  const { options, cfg, ctx, policy, account, activeModel, deps } = input
  const { isAux, isTranslateSession, translateSession, sessionKey, isImage, workspaceRoot, neutralAuxWorkspace } = ctx
  const sourceRules = sourceKindRulesOf(cfg)
  const lastAssistantIdx = lastHistoryIndex(options.messages, sourceRules)
  const lineage = typeof options.agySessionLineage === 'string' ? options.agySessionLineage.trim() : ''
  const bindingKey = isTranslateSession && sessionKey !== '' ? `${sessionKey}#tsl`
    : !isTranslateSession && lineage !== '' && sessionKey !== '' ? lineageBindingKey(sessionKey, lineage) : sessionKey
  let persistBinding = policy.persistBinding(isTranslateSession)
  const sessionAccountKey = account ? `${bindingKey}:${account.id}` : bindingKey
  const currentModel = activeModel === '' ? cfg.defaultModel : activeModel

  const resolvedBinding = freshConversation || !persistBinding
    ? { binding: undefined, compactionNotice: undefined, foreignOneShot: false }
    : resolvePromptBinding({
      cfg, ctx, account, activeModel, currentModel, persistBinding,
      bindingKey, sessionAccountKey, messages: options.messages, lastAssistantIdx, deps,
      ...(lineage !== '' ? { lineage } : {}),
      ...(options.agyDisableCompactionDetection === true ? { disableCompactionDetection: true } : {}),
    })
  const { binding, compactionNotice } = resolvedBinding
  const tail = !input.cli && !isAux && !isImage && !isTranslateSession ? storyTailForResume(options, binding, lastAssistantIdx) : undefined
  const messages = tail?.messages ?? options.messages
  const trailingUser = trailingUserMessages(messages, lastAssistantIdx)
  // A one-shot that borrowed the sessionId must not write its throwaway
  // conversation back over the session's binding (issue #275).
  if (resolvedBinding.foreignOneShot === true) persistBinding = false
  const stagedDirs: string[] = []
  const overflowMode = resolveOverflowMode(options, cfg)
  const bound = persistBinding ? binding : undefined
  const bindingForDelta = isAux ? bound : await prefixBinding(bound, sessionKey)
  const { routing, delta, makeDelta, reservedSystemBytes, systemPromptAppend } = prepareRoutingAndSystem(input, bindingForDelta)
  const branch = buildBranchPrompt({
    options, cfg, ctx, translateSession, isTranslateSession, isImage, binding, lastAssistantIdx, messages,
  })
  const catalogTail = trailingUser.some(isSkillCatalog) && trailingUser.every((m) => isSyntheticHarnessMessage(m, sourceRules))
  if (catalogTail && !isImage && !isAux && deps.getActiveRun(sessionKey)?.isSettled !== false) {
    throw new LlmError('request carries no user text or images to forward to agy', Err.AGY_ERROR)
  }
  let prompt = branch.prompt
  const leadingSlash = !isAux && !isImage && !isTranslateSession ? extractLeadingAgySlash(prompt) : null
  if (leadingSlash) prompt = leadingSlash.rest
  const slashBytes = leadingSlash ? utf8Bytes(leadingSlash.commandLine) + 2 : 0

  let historicalStagedIds: string[] = []
  let coveredHistory = false
  let seedPrompts: string[] = []
  const fileAttachmentTool = options.agyFileAttachmentTool?.trim() || undefined
  if (branch.digest !== 'none') {
    const digestRes = await applyContextDigest({
      mode: branch.digest, cfg, ctx, binding, messages, lastAssistantIdx, prompt, stagedDirs, deps,
      overflowMode, fileAttachmentTool,
      systemReservedBytes: overflowMode === 'chunked' || overflowMode === 'archive' ? reservedSystemBytes + slashBytes : 0,
    })
    prompt = digestRes.prompt
    historicalStagedIds = digestRes.stagedIds
    coveredHistory = digestRes.coveredHistory
    seedPrompts = digestRes.seedPrompts
  }
  const newlySentImageIds: string[] = [...historicalStagedIds]
  const stagedImages: Array<{ path: string; mediaType: string }> = []
  let liveMedia = false
  if (!isAux) {
    const staged = await stageLivePromptMedia({
      cfg, sessionKey, messages, trailingUser, lastAssistantIdx, binding,
      coveredHistory, extraSentIds: historicalStagedIds, prompt, fileAttachmentTool,
      ...(deps.readImage ? { readImage: deps.readImage } : {}),
    })
    liveMedia = staged.prompt !== prompt
    prompt = staged.prompt
    if (staged.stagedDir !== null && !stagedDirs.includes(staged.stagedDir)) stagedDirs.push(staged.stagedDir)
    newlySentImageIds.push(...staged.stagedIds)
    stagedImages.push(...staged.stagedImages)
  }
  if (!branch.prompt.trim() && !liveMedia) {
    throw new LlmError(isAux ? 'request carries no user text to forward to agy' : 'request carries no user text or images to forward to agy', Err.AGY_ERROR)
  }
  const maxBytes = promptBudgetBytes(cfg)
  const inlineSystemDelivery = overflowMode === 'inline' || overflowMode === 'chunked'
  if (delta && !isAux) {
    const prefixExpired = Boolean(bindingForDelta?.prefixFilesExpireAt && bindingForDelta.prefixFilesExpireAt <= Date.now())
    delta.nextPrefixFilesExpireAt = prefixExpired ? undefined : bindingForDelta?.prefixFilesExpireAt
    const refreshDelta = prefixExpired ? makeDelta() : undefined
    const latest = utf8Bytes(prompt) + slashBytes + utf8Bytes(routing) > maxBytes ? latestUserTaskText(messages, sourceRules) : undefined
    const delivered = await deliverSystemPrompt(delta, prompt, routing, sessionKey, stagedDirs, slashBytes, maxBytes, latest, refreshDelta, inlineSystemDelivery)
    prompt = delivered.prompt
    delta.nextSnapshotHashes = delivered.nextSnapshotHashes
    delta.nextPrefixFilesExpireAt = delivered.expiresAt
    if (delivered.expiresAt) delta.nextPrefixDirectoryHash = await transferReceipt(sessionKey)
  } else {
    const prefix = delta ? systemPrefix(delta.system, delta.snapshots) : ''
    prompt = routing + [prefix, prompt].filter(Boolean).join('\n\n')
  }
  if (leadingSlash) prompt = formatWithLeadingAgySlash({ ...leadingSlash, rest: '' }, prompt)

  // "Live-last" requests (no assistant anchor: DSH's auto-review, session titles)
  // carry their decisive content at the tail. Fit them to the budget here, as the
  // last shaping step, so the generic tail trim downstream never sees them.
  if (lastAssistantIdx < 0 && !isImage && !isTranslateSession && !(isAux && options.purpose === 'compaction')) {
    prompt = protectTrailingRequest(prompt, messages, maxBytes)
  }
  if (compactionNotice && compactionNotice.afterTokens <= 0) {
    // Include the fixed system/tool context overhead measured on the previous
    // confirmed turn; a bare prompt estimate under-reports afterTokens (#373).
    const overhead = Math.max(0, resolvedBinding.contextOverheadTokens ?? 0)
    compactionNotice.afterTokens = Math.max(100, estimatePromptTokens(prompt) + overhead)
  }
  const addDirs = resolveAddDirs(workspaceRoot, stagedDirs, neutralAuxWorkspace)
  return {
    prompt, ...(systemPromptAppend ? { systemPromptAppend } : {}), ...(seedPrompts.length > 0 ? { seedPrompts } : {}),
    stagedDirs, addDirs, binding, bindingKey, persistBinding, sessionAccountKey, ...(tail ? { commitStoryTail: tail.commit } : {}),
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
    const lastMessage = messages.findLast(m => !isSkillCatalog(m))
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

  const seed = binding === undefined || (binding.replayStoryTail && !binding.story?.turns.length)
  return {
    prompt: buildChatPromptText({ binding, lastAssistantIdx, messages, isAux: ctx.isAux, sourceRules: sourceKindRulesOf(cfg) }),
    digest: seed ? (lastAssistantIdx >= 0 ? 'first' : 'none') : 'foreign',
  }
}

interface ChatPromptInput {
  binding: SessionBinding | undefined
  lastAssistantIdx: number
  messages: readonly Message[]
  isAux: boolean
  sourceRules?: SourceKindRules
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
  const { binding, lastAssistantIdx, messages, isAux, sourceRules } = input
  const trailingStart = binding !== undefined
    ? Math.max(Math.min(binding.lastMessageCount, messages.length), lastAssistantIdx + 1)
    : lastAssistantIdx + 1

  const effectiveTrailingUser = messages.slice(trailingStart).filter((m) => {
    const role = (m as { role?: string }).role
    if (role !== 'user' && role !== 'tool') return false
    if (isSyntheticHarnessMessage(m, sourceRules)) return false
    return true
  })

  // Real task first; the any-message fallback only fires when the sniffing
  // filtered out every user message (a pasted reminder block IS the task).
  // When an active non-aux turn already holds unresolved user requests BEFORE
  // `trailingStart` (separated by mid-turn tool steps or an interim watermark,
  // and NOT stopped/interrupted), keep all of them together so steering never
  // drops earlier questions in the turn while leaving aux/linear prompts intact.
  const turnTexts = !isAux && binding?.interrupted !== true && hasTurnHumanBefore(messages, trailingStart, sourceRules)
    ? currentTurnHumanMessages(messages, 0, sourceRules).map(textOf).filter((t) => t.trim() !== '')
    : []
  const latestTask = latestUserTaskText(messages, sourceRules) || latestUserMessageAny(messages)
  const taskText = turnTexts.length >= 2
    ? formatMultiMessageTurnTask(turnTexts)
    : latestTask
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
  } else if (turnTexts.length >= 2) {
    const latest = turnTexts[turnTexts.length - 1]!
    const extraTrailing = trailingText.filter((s) => s !== latest).join('\n\n')
    prompt = extraTrailing === '' ? taskText : extraTrailing + '\n\n' + taskText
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

function hasTurnHumanBefore(
  messages: readonly Message[],
  trailingStart: number,
  rules?: SourceKindRules,
): boolean {
  if (trailingStart <= 0) return false
  const turnMsgs = currentTurnHumanMessages(messages, 0, rules)
  if (turnMsgs.length < 2) return false
  const firstIdx = messages.indexOf(turnMsgs[0]!)
  return firstIdx >= 0 && firstIdx < trailingStart
}

function formatMultiMessageTurnTask(turnTexts: readonly string[]): string {
  const earlier = turnTexts.slice(0, -1)
  const latest = turnTexts[turnTexts.length - 1]!
  return [
    '[Earlier unresolved request(s) in this same turn — keep addressing these as well:]',
    ...earlier.map((t, idx) => (earlier.length > 1 ? `[${idx + 1}] ${t}` : t)),
    '[Latest message from user in this turn:]',
    latest,
  ].join('\n\n')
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
  fileAttachmentTool?: string | undefined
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
  const { mode, cfg, ctx, binding, messages, lastAssistantIdx, prompt, stagedDirs, deps, overflowMode, fileAttachmentTool } = input
  if (mode === 'first') {
    const hist = !ctx.isAux && lastAssistantIdx >= 0
      ? await stageHistoricalAttachments({
          cfg,
          sessionKey: ctx.sessionKey,
          messages: messages.slice(0, lastAssistantIdx + 1),
          alreadySentIds: [],
          ...(deps.readImage ? { readImage: deps.readImage } : {}),
          ...(fileAttachmentTool ? { fileAttachmentTool } : {}),
        })
      : { attachmentsByMessage: new Map(), stagedDir: null, stagedIds: [] }
    if (hist.stagedDir !== null && !stagedDirs.includes(hist.stagedDir)) stagedDirs.push(hist.stagedDir)
    const sourceRules = sourceKindRulesOf(cfg)
    const digest = buildDigest(messages.slice(0, lastAssistantIdx + 1), 0, cfg.contextTransferMaxChars, {
      maxBytes: cfg.contextTransferFileMaxBytes,
      ...digestLineCaps(cfg, overflowMode),
      includeTaskLine: false,
      ...(sourceRules ? { sourceRules } : {}),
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
    .filter((m) => binding.replayStoryTail || m.role !== 'assistant' || isForeignAssistant(m, currentConvId))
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
          ...(fileAttachmentTool ? { fileAttachmentTool } : {}),
        })
      : { attachmentsByMessage: new Map(), stagedDir: null, stagedIds: [] }
    if (hist.stagedDir !== null && !stagedDirs.includes(hist.stagedDir)) stagedDirs.push(hist.stagedDir)
    stagedIds = hist.stagedIds
    const sourceRules = sourceKindRulesOf(cfg)
    const foreignDigest = buildDigest(span, 0, cfg.contextTransferMaxChars, {
      maxBytes: cfg.contextTransferFileMaxBytes,
      ...digestLineCaps(cfg, overflowMode),
      includeTaskLine: false,
      ...(sourceRules ? { sourceRules } : {}),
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

// 自动托管的 Antigravity 透传 Agent（用于去掉 agy 自带系统提示词并按需保留/清空自带工具集）。
// 仅在用户未显式指定 `--agent` 且开启 `stripAgySystemPrompt` 时激活；
// 文件幂等写入 `<home>/.gemini/config/agents/<name>.md`，无需用户手动维护。
import { existsSync, mkdirSync, readFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { dirname, join } from 'node:path'
import { writeFileAtomicSync } from '../../common/atomic-write.ts'
import type { PluginConfig } from '../../common/types.ts'

/** 去掉反重力自带系统提示词、但保留原生工具集的托管 Agent 名称。 */
export const PASSTHROUGH_AGENT_NAME = 'dsh-passthrough'

/** 去掉反重力自带系统提示词、并清空自带工具集的托管 Agent 名称。 */
export const PASSTHROUGH_NOTOOLS_AGENT_NAME = 'dsh-passthrough-notools'

/**
 * 经实测在 `agy` 工具注册表中合法的原生内置工具列表。
 * 注意：不在此列的名称（如 `swarm`）会导致 `agy` 构造 executor 失败；
 * MCP 胶水工具（`call_mcp_tool` / `list_resources` / `read_resource` / `manage_task`）
 * 即使在 `excludeDefaultComponents: true` 下也会由 agy 自动保留。
 */
export const PASSTHROUGH_NATIVE_TOOLS = [
  'read_file',
  'write_file',
  'edit_file',
  'run_command',
  'search_web',
  'define_subagent',
  'invoke_subagent',
  'manage_subagents',
  'send_message',
  'schedule',
  'ask_question',
  'update_steps',
  'run_workflow',
] as const

export function isManagedPassthroughAgent(name: string | undefined): boolean {
  const trimmed = (name ?? '').trim()
  return trimmed === PASSTHROUGH_AGENT_NAME || trimmed === PASSTHROUGH_NOTOOLS_AGENT_NAME
}

/**
 * 解析本次调用最终生效的 `--agent` 名称：
 * 1. 单次调用显式指定 `explicitAgent` 最高优先；
 * 2. 配置中手动指定 `cfg.agent` 次之；
 * 3. 开启 `stripAgySystemPrompt` 时自动选用内部托管透传 Agent（按 `stripBuiltinTools` 区分是否清空工具集）；
 * 4. 否则返回空字符串（沿用 agy 默认内置 Agent）。
 */
export function resolveEffectiveAgent(
  explicitAgent: string | undefined,
  cfg: Pick<PluginConfig, 'agent' | 'stripAgySystemPrompt' | 'stripBuiltinTools'>,
): string {
  const explicit = typeof explicitAgent === 'string' ? explicitAgent.trim() : ''
  if (explicit !== '') return explicit
  const configured = typeof cfg.agent === 'string' ? cfg.agent.trim() : ''
  if (configured !== '') return configured
  if (!cfg.stripAgySystemPrompt) return ''
  return cfg.stripBuiltinTools ? PASSTHROUGH_NOTOOLS_AGENT_NAME : PASSTHROUGH_AGENT_NAME
}

export function buildPassthroughAgentMarkdown(agentName: string): string {
  const stripTools = agentName === PASSTHROUGH_NOTOOLS_AGENT_NAME
  const lines = [
    '---',
    `name: ${agentName}`,
    stripTools
      ? 'description: Managed passthrough agent that strips built-in Antigravity system prompt and built-in tools.'
      : 'description: Managed passthrough agent that strips built-in Antigravity system prompt while keeping native tools.',
    'excludeDefaultComponents: true',
    'mainAgent: true',
    'subagent: false',
  ]
  if (!stripTools) {
    lines.push('tools:')
    for (const tool of PASSTHROUGH_NATIVE_TOOLS) {
      lines.push(`  - ${tool}`)
    }
  }
  lines.push(
    '---',
    'Follow the system instructions and user requests provided for this session.',
    '',
  )
  return lines.join('\n')
}

export function passthroughAgentFilePath(agentName: string, accountHome?: string): string {
  const baseHome = accountHome && accountHome.trim() !== '' ? accountHome.trim() : homedir()
  return join(baseHome, '.gemini', 'config', 'agents', `${agentName}.md`)
}

/**
 * 确保托管透传 Agent 的 `.md` 文件已幂等落盘。
 * 单元测试环境下若未显式传入 `accountHome`，跳过写入宿主机真实 HOME 目录以保证隔离。
 */
export function ensurePassthroughAgentFile(agentName: string | undefined, accountHome?: string): boolean {
  const trimmed = (agentName ?? '').trim()
  if (!isManagedPassthroughAgent(trimmed)) return false
  if (process.env.NODE_TEST_CONTEXT !== undefined && (!accountHome || accountHome.trim() === '')) {
    return false
  }
  const target = passthroughAgentFilePath(trimmed, accountHome)
  const content = buildPassthroughAgentMarkdown(trimmed)
  try {
    if (existsSync(target) && readFileSync(target, 'utf8') === content) return true
    mkdirSync(dirname(target), { recursive: true })
    writeFileAtomicSync(target, content)
    return true
  } catch {
    return false
  }
}

/** 解析最终生效的 `--agent` 名称，并在命中内部托管透传 Agent 时自动落盘 `.md`。 */
export function prepareEffectiveAgent(
  explicitAgent: string | undefined,
  cfg: Pick<PluginConfig, 'agent' | 'stripAgySystemPrompt' | 'stripBuiltinTools'>,
  accountHome?: string,
): string {
  const agent = resolveEffectiveAgent(explicitAgent, cfg)
  if (agent !== '') ensurePassthroughAgentFile(agent, accountHome)
  return agent
}

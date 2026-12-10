// Reverse MCP bridge lifecycle manager: global registry sync plus zero-pollution
// on-demand startup for host-tool-protocol steps (e.g. DSH Tavern `submit_story`).
import type { Context } from '@deepseek-ai/cordis'
import type { PluginConfig } from '../common/types.ts'
import type { BridgeSteps } from './bridge-steps.ts'
import type { RunRecording } from './recording.ts'
import { isolatedHomeEnv } from './runner.ts'
import { mcpBridgeUserQuestionsOpts } from './ask-bridge-mount.ts'
import { dispatchHostToolHandoff } from './mcp-bridge-handoff.ts'
import {
  createBridgeReadyGate,
  DEFAULT_BRIDGE_READY_TIMEOUT_MS,
  mcpRegistryTargets,
  pruneBridgeRegistryTargets,
  registerBridgeMcpConfig,
  sanitizeShimPath,
  startMcpBridge,
  syncStandaloneSchemaDoctor,
  teardownBridgeState,
  type BridgeRegistryState,
  type ToolsServiceLike,
} from './mcp-bridge.ts'

export interface MountMcpBridgeInput {
  bridgeScript: string
  bridgeState: BridgeRegistryState
  bridgeSteps: BridgeSteps
  getConfig: () => PluginConfig
  accountDirs: () => string[]
  resolveAgent: (sessionId: string) => unknown
  activeRun: (sessionId: string) => RunRecording | undefined
  log: (msg: string, level?: 'info' | 'warn') => void
}

export interface MountedMcpBridge {
  sync(): void
  dispose(): void
}

export function mountMcpBridgeLifecycle(ctx: Context, deps: MountMcpBridgeInput): MountedMcpBridge {
  const { bridgeScript, bridgeState, bridgeSteps, getConfig, accountDirs, resolveAgent, activeRun, log } = deps
  let disposed = false
  let starting = false

  const registryTargets = (cfg: PluginConfig): string[] =>
    mcpRegistryTargets(cfg, accountDirs(), isolatedHomeEnv, process.cwd())

  const applyStandaloneDoctor = (): void => {
    const cur = getConfig()
    const curWant = cur.mcpBridge && cur.enabled
    syncStandaloneSchemaDoctor(bridgeState, !curWant && cur.enabled ? registryTargets(cur) : [], {
      enabled: cur.enabled && cur.mcpSchemaDoctor && !curWant,
      shimScript: sanitizeShimPath(bridgeScript),
      nodeBin: process.execPath,
      isElectron: process.versions.electron !== undefined,
      log,
    })
  }

  const startBridgeServer = (onDemand: boolean): Promise<void> => {
    if (disposed || bridgeState.bridge !== null || starting) return Promise.resolve()
    starting = true
    const gate = createBridgeReadyGate()
    bridgeState.ready = gate
    return (async () => {
      try {
        const toolsSvc = ctx.get('tools') as ToolsServiceLike | undefined
        const bridge = await startMcpBridge({
          bridgeScript,
          tools: () => (ctx.get('tools') as ToolsServiceLike | undefined),
          allowlist: () => getConfig().mcpToolAllowlist,
          scope: () => getConfig().mcpBridgeScope,
          alwaysLoadMaxBytes: () => getConfig().mcpAlwaysLoadMaxBytes,
          resolveStep: (token) => bridgeSteps.resolve(token),
          onHostHandoff: (req) => dispatchHostToolHandoff(req, activeRun),
          ...mcpBridgeUserQuestionsOpts(ctx, { getConfig, resolveAgent, activeRun }),
          log,
        })
        const current = getConfig()
        if (disposed || !current.enabled || (!onDemand && !current.mcpBridge)) {
          await bridge.close()
          return
        }
        bridgeState.bridge = bridge
        bridgeState.onDemand = onDemand && !current.mcpBridge
        if (current.mcpBridge) {
          const uniqueTargets = registryTargets(current)
          for (const file of uniqueTargets) registerBridgeMcpConfig(bridgeState, file, current.mcpSchemaDoctor)
          log('mcp bridge ready at ' + bridge.url + ' (registries: ' + uniqueTargets.join(', ') + ')' + (toolsSvc ? '' : ' (tools service not yet available)'))
        } else {
          log('mcp bridge ready on-demand at ' + bridge.url + ' (acp-scoped, no disk registries)')
        }
      } catch (e) {
        await teardownBridgeState(bridgeState)
        log('mcp bridge failed to start: ' + String(e))
      } finally {
        starting = false
        gate.settle()
        if (bridgeState.ready === gate) bridgeState.ready = null
      }
    })()
  }

  bridgeState.ensureOnDemand = async (signal?: AbortSignal): Promise<void> => {
    if (disposed || !getConfig().enabled || bridgeState.bridge !== null || signal?.aborted) return
    if (starting && bridgeState.ready) {
      await bridgeState.ready.wait(DEFAULT_BRIDGE_READY_TIMEOUT_MS, signal)
      return
    }
    const startPromise = startBridgeServer(true)
    const gate = bridgeState.ready
    if (gate) await gate.wait(DEFAULT_BRIDGE_READY_TIMEOUT_MS, signal)
    else await startPromise
  }

  const sync = (): void => {
    const cfg = getConfig()
    const targets = cfg.enabled ? registryTargets(cfg) : []
    pruneBridgeRegistryTargets(targets, log)
    const want = cfg.mcpBridge && cfg.enabled
    if (!want && bridgeState.bridge !== null && (!bridgeState.onDemand || !cfg.enabled)) {
      void teardownBridgeState(bridgeState).then(() => { if (!disposed) applyStandaloneDoctor() })
    } else {
      applyStandaloneDoctor()
    }
    if (want && bridgeState.bridge === null && !starting) {
      void startBridgeServer(false)
    } else if (want && bridgeState.bridge !== null) {
      bridgeState.onDemand = false
      for (const file of targets) registerBridgeMcpConfig(bridgeState, file, cfg.mcpSchemaDoctor)
    }
  }

  return {
    sync,
    dispose: () => { disposed = true },
  }
}

// Tests for `agyOverflowContextMode`:
//   - 'chunked': lossless multi-turn seed chunks (CLI & ACP) with zero archive files
//   - 'archive': lossless `.txt` archive spill (no 40 KB single-turn clip) + explicit read_file notice
//   - 'inline': legacy single-message inline trim
import assert from 'node:assert/strict'
import { chmodSync, existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import type { Message } from '@deepseek-ai/dsh-llm'
import { defaultConfig, type PluginConfig } from '../../src/common/types.ts'
import { resolveConfig } from '../../src/common/config.ts'
import { validateConfigValue } from '../../src/transport/http/routes/config.ts'
import { SessionStore } from '../../src/host/sessions.ts'
import type { CallContext } from '../../src/provider/call-context.ts'
import { splitDigestForChunkedSeeding } from '../../src/provider/chunked-seed.ts'
import { seedCliConversationChunks } from '../../src/provider/cli-seed.ts'
import { deliverContext } from '../../src/provider/context-delivery.ts'
import { buildPromptPlan, type PromptPlanDeps } from '../../src/provider/prompt.ts'
import { utf8Bytes } from '../../src/provider/prompt-text.ts'
import { purposePolicy } from '../../src/provider/purpose-policy.ts'
import { runAcpSeedChunks } from '../../src/features/acp/seed-chunks.ts'
import type { AcpProcess } from '../../src/features/acp/client.ts'

function msg(role: 'user' | 'assistant', text: string): Message {
  return { role, content: [{ type: 'text', text }] } as unknown as Message
}

function withHome<T>(run: (home: string) => Promise<T>): Promise<T> {
  const home = mkdtempSync(join(tmpdir(), 'agy-overflow-mode-'))
  const previous = process.env.DSH_HOME
  process.env.DSH_HOME = home
  return run(home).finally(() => {
    if (previous === undefined) delete process.env.DSH_HOME
    else process.env.DSH_HOME = previous
    rmSync(home, { recursive: true, force: true })
  })
}

function makeCallCtx(sessionKey: string, cfg: PluginConfig): CallContext {
  return {
    cfg, bin: 'agy', purpose: 'chat', sessionKey, workspaceRoot: '',
    neutralAuxWorkspace: false, permissionMode: 'auto', isCodeMode: true, hasToolSupport: true,
    isAux: false, isCustomAux: false, isCompaction: false, isTitle: false, isReview: false,
    isTranslate: false, isImage: false, isTranslateSession: false, translateSession: null,
  }
}

function buildOversizedNovelHistory(): Message[] {
  // Mirrors the real-world tavern case: a ~165 KB opening backstory + 3 ~32 KB story turns (~260 KB total).
  const para = '长江边粮站宿舍的往事细节，人物性格与关系脉络清晰展开。\n\n'
  const opening =
    'BACKSTORY-START-MARKER\n' +
    para.repeat(950) +
    '\nBACKSTORY-MID-MARKER\n' +
    para.repeat(950) +
    '\nBACKSTORY-END-MARKER'
  const turnBody = (tag: string) => `${tag}-HEAD\n` + '续写剧情段落细节描写。\n'.repeat(950) + `\n${tag}-TAIL`
  return [
    msg('assistant', '【导演席已就绪】'),
    msg('user', opening),
    msg('user', '生成续集大纲'),
    msg('assistant', turnBody('TURN81-OUTLINE')),
    msg('user', '写续集四'),
    msg('assistant', turnBody('TURN82-CH1')),
    msg('user', '继续推进场景'),
    msg('assistant', turnBody('TURN84-CH2')),
    msg('user', '继续'),
  ]
}

async function planWithMode(
  messages: Message[],
  cfg: PluginConfig,
  dir: string,
  mode: 'chunked' | 'archive' | 'inline',
  system = 'SYSTEM-POLICY-MARKER ' + '规则条目。'.repeat(1200),
  cli = false,
) {
  const store = new SessionStore(join(dir, 'sessions.json'))
  const deps: PromptPlanDeps = {
    store,
    getActiveRun: () => undefined,
    recentlyCompactedSessions: new Map(),
    deliverContext: (d, k, dirs, o) => deliverContext(d, k, dirs, cfg, o),
  }
  const ctx = makeCallCtx(`sess-${mode}`, cfg)
  return buildPromptPlan({
    cli,
    options: {
      messages,
      system,
      sessionId: `sess-${mode}`,
      agyOverflowContextMode: mode,
      ...(mode === 'inline' ? { agyInlineContextOnly: true } : {}),
    } as never,
    cfg: { ...cfg, forwardSystemPrompt: true },
    ctx,
    policy: purposePolicy(ctx),
    account: { id: 'acc-a' } as never,
    model: 'gemini-4-carbon',
    activeModel: 'gemini-4-carbon',
    deps,
  })
}

test('splitDigestForChunkedSeeding preserves oversized CJK turns without loss or UTF-8 corruption', () => {
  const opening = 'HEAD-MARK ' + '中文故事段落。\n'.repeat(8000) + ' TAIL-MARK'
  const digest = `[conversation so far]\nUser: ${opening}\n\nAssistant: RECENT-TURN\n[end of conversation so far]`
  const res = splitDigestForChunkedSeeding(digest, 150_000, 20_000)

  assert.ok(res.seedPrompts.length >= 2, `expected >=2 chunks for ~192KB opening, got ${res.seedPrompts.length}`)
  for (const chunk of res.seedPrompts) {
    assert.ok(utf8Bytes(chunk) <= 150_000, `seed chunk exceeds 150KB: ${utf8Bytes(chunk)}`)
    assert.ok(!chunk.includes('\uFFFD'), 'chunk must not split UTF-8 code points')
  }
  const combined = res.seedPrompts.join('\n') + '\n' + res.finalDigest
  assert.match(combined, /HEAD-MARK/)
  assert.match(combined, /TAIL-MARK/)
  assert.match(combined, /RECENT-TURN/)
})

test('agyOverflowContextMode=chunked delivers full 260KB backstory across seed chunks + live turn with no archive files', async () => {
  await withHome(async (home) => {
    const cfg = defaultConfig()
    const messages = buildOversizedNovelHistory()
    const plan = await planWithMode(messages, cfg, join(home, 'state'), 'chunked')

    assert.ok(plan.seedPrompts && plan.seedPrompts.length >= 2, 'should produce sequential seed chunks')
    assert.equal(existsSync(join(home, 'agy-link', 'context-transfer')), false, 'chunked mode must not spill archive files')
    assert.ok(utf8Bytes(plan.prompt) <= 150_000, `final live prompt must stay <= 150KB, got ${utf8Bytes(plan.prompt)}`)
    for (const chunk of plan.seedPrompts) {
      assert.ok(utf8Bytes(chunk) <= 150_000, `seed chunk must stay <= 150KB, got ${utf8Bytes(chunk)}`)
    }
    assert.doesNotMatch(plan.prompt, /system instructions elided/, 'final prompt must not trigger middle elision')

    assert.match(plan.systemPromptAppend ?? '', /SYSTEM-POLICY-MARKER/, 'system policy stays in ACP system slot')
    const allSent = [plan.systemPromptAppend ?? '', ...plan.seedPrompts, plan.prompt].join('\n')
    for (const marker of [
      'SYSTEM-POLICY-MARKER',
      'BACKSTORY-START-MARKER',
      'BACKSTORY-MID-MARKER',
      'BACKSTORY-END-MARKER',
      'TURN81-OUTLINE-HEAD',
      'TURN81-OUTLINE-TAIL',
      'TURN82-CH1-HEAD',
      'TURN82-CH1-TAIL',
      'TURN84-CH2-HEAD',
      'TURN84-CH2-TAIL',
    ]) {
      assert.ok(allSent.includes(marker), `missing marker in chunked delivery: ${marker}`)
    }
  })
})

test('agyOverflowContextMode=archive spills full >40KB backstory to a .txt file with read_file recovery notice', async () => {
  await withHome(async (home) => {
    const cfg = defaultConfig()
    const messages = buildOversizedNovelHistory()
    const plan = await planWithMode(messages, cfg, join(home, 'state'), 'archive')

    assert.equal(plan.seedPrompts, undefined, 'archive mode must not create seed chunks')
    assert.ok(utf8Bytes(plan.prompt) <= 150_000, `live prompt must stay <= 150KB, got ${utf8Bytes(plan.prompt)}`)
    assert.match(plan.prompt, /\[BACKGROUND CONTEXT/)
    assert.match(plan.prompt, /\.txt\n/, 'archive pointer should use a .txt file')
    assert.match(plan.prompt, /context-recovery exception/, 'archive notice must override generic no-tool hints')
    assert.match(plan.systemPromptAppend ?? '', /SYSTEM-POLICY-MARKER/, 'system policy stays in ACP system slot')
    assert.match(plan.prompt, /TURN84-CH2-TAIL/, 'newest turn stays inline')

    const cliPlan = await planWithMode(messages, cfg, join(home, 'state-cli'), 'archive', undefined, true)
    assert.ok(utf8Bytes(cliPlan.prompt) <= 150_000, `CLI live prompt must stay <= 150KB, got ${utf8Bytes(cliPlan.prompt)}`)
    assert.match(cliPlan.prompt, /SYSTEM-POLICY-MARKER/, 'system policy stays inline on CLI')

    const transferRoot = join(home, 'agy-link', 'context-transfer')
    const sessionDirs = readdirSync(transferRoot).map((d) => join(transferRoot, d))
    const txtPaths = sessionDirs.flatMap((dir) => readdirSync(dir).filter((f) => f.endsWith('.txt')).map((f) => join(dir, f)))
    assert.equal(txtPaths.length, 1, 'should write exactly one .txt archive file')
    assert.ok(sessionDirs.some((dir) => plan.addDirs.includes(dir)), 'session archive directory must be mounted via --add-dir')

    const archived = readFileSync(txtPaths[0]!, 'utf8')
    assert.match(archived, /BACKSTORY-START-MARKER/)
    assert.match(archived, /BACKSTORY-MID-MARKER/)
    assert.match(archived, /BACKSTORY-END-MARKER/, 'archive mode must not clip single turns at 40 KB')
  })
})

test('agyOverflowContextMode=inline keeps legacy single-message trim without archive files or seed chunks', async () => {
  await withHome(async (home) => {
    const cfg = defaultConfig()
    const messages = buildOversizedNovelHistory()
    const plan = await planWithMode(messages, cfg, join(home, 'state'), 'inline')

    assert.equal(plan.seedPrompts, undefined)
    assert.equal(existsSync(join(home, 'agy-link', 'context-transfer')), false)
    assert.ok(utf8Bytes(plan.prompt) <= 150_000)
    assert.match(plan.prompt, /TURN84-CH2-TAIL/)
  })
})

test('seedCliConversationChunks chains chunks via --conversation and returns the conversationId', async () => {
  await withHome(async (home) => {
    const logFile = join(home, 'invocations.jsonl')
    const fakeBin = join(home, 'fake-agy.mjs')
    writeFileSync(fakeBin, `#!/usr/bin/env node
import { appendFileSync, readFileSync } from 'node:fs'
const stdin = readFileSync(0, 'utf8')
const args = process.argv.slice(2)
appendFileSync(${JSON.stringify(logFile)}, JSON.stringify({ args, stdin }) + '\\n')
const cidIdx = args.indexOf('--conversation')
const cid = cidIdx >= 0 ? args[cidIdx + 1] : 'cid-seeded-123'
console.log(JSON.stringify({ type: 'init', conversation_id: cid }))
console.log(JSON.stringify({ type: 'result', status: 'success', conversation_id: cid, response: 'OK' }))
`, 'utf8')
    chmodSync(fakeBin, 0o755)

    const cfg = defaultConfig()
    const cid = await seedCliConversationChunks(
      { log: () => {} } as never,
      {
        cfg,
        bin: fakeBin,
        permissionMode: 'auto',
        sessionKey: 'sess-cli-seed',
        workspaceRoot: home,
        isAux: false,
        account: undefined,
        prompt: 'live prompt',
        seedPrompts: ['CHUNK-ONE', 'CHUNK-TWO'],
        model: 'gemini-4-carbon',
        activeModel: 'gemini-4-carbon',
        effort: 'high',
        addDirs: [],
        persistBinding: true,
        binding: undefined,
        messages: [],
        newlySentImageIds: [],
        sessionAccountKey: 'sess-cli-seed',
        family: 'gemini' as never,
        signal: undefined,
        agyOnEvent: undefined,
      },
    )

    assert.equal(cid, 'cid-seeded-123')
    const calls = readFileSync(logFile, 'utf8').trim().split('\n').map((l) => JSON.parse(l))
    assert.equal(calls.length, 2)
    assert.ok(!calls[0].args.includes('--conversation'), 'chunk 1 creates a new conversation')
    assert.ok(calls[0].args.includes('--effort') && calls[0].args[calls[0].args.indexOf('--effort') + 1] === 'low', 'seed chunks use low effort')
    assert.match(calls[0].stdin, /CHUNK-ONE/)
    assert.equal(calls[1].args[calls[1].args.indexOf('--conversation') + 1], 'cid-seeded-123', 'chunk 2 resumes chunk 1 conversation')
    assert.match(calls[1].stdin, /CHUNK-TWO/)
  })
})

test('runAcpSeedChunks feeds all chunks in order into the open ACP session', async () => {
  const sent: Array<{ sessionId: string; text: string }> = []
  const fakeProc = {
    async prompt(opts: { sessionId: string; text: string; onUpdate?: (u: Record<string, unknown>) => void }) {
      sent.push({ sessionId: opts.sessionId, text: opts.text })
      opts.onUpdate?.({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'OK' } })
      return { stopReason: 'end_turn' }
    },
  } as unknown as AcpProcess

  await runAcpSeedChunks({
    deps: { log: () => {} } as never,
    input: { seedPrompts: ['ACP-CHUNK-1', 'ACP-CHUNK-2'] } as never,
    proc: fakeProc,
    sid: 'acp-sid-42',
    idleMs: 10_000,
    maxTurnMs: 60_000,
  })

  assert.deepEqual(sent, [
    { sessionId: 'acp-sid-42', text: 'ACP-CHUNK-1' },
    { sessionId: 'acp-sid-42', text: 'ACP-CHUNK-2' },
  ])
})

test('Antigravity settings overflowContextMode validates, loads from overrides/env, and overrides caller hints', async () => {
  assert.equal(validateConfigValue('overflowContextMode', 'auto'), null)
  assert.equal(validateConfigValue('overflowContextMode', 'chunked'), null)
  assert.equal(validateConfigValue('overflowContextMode', 'archive'), null)
  assert.equal(validateConfigValue('overflowContextMode', 'inline'), null)
  assert.ok(validateConfigValue('overflowContextMode', 'bogus') !== null)

  await withHome(async (home) => {
    const cfgFromEnv = resolveConfig({}, { ...process.env, DSH_HOME: home, DSH_AGY_OVERFLOW_CONTEXT_MODE: 'archive' })
    assert.equal(cfgFromEnv.overflowContextMode, 'archive')

    const messages = buildOversizedNovelHistory()
    const store = new SessionStore(join(home, 'state', 'sessions.json'))
    const cfg = { ...defaultConfig(), forwardSystemPrompt: true, overflowContextMode: 'archive' as const }
    const deps: PromptPlanDeps = {
      store,
      getActiveRun: () => undefined,
      recentlyCompactedSessions: new Map(),
      deliverContext: (d, k, dirs, o) => deliverContext(d, k, dirs, cfg, o),
    }
    const ctx = makeCallCtx('sess-cfg-override', cfg)
    const plan = await buildPromptPlan({
      options: { messages, sessionId: 'sess-cfg-override', agyInlineContextOnly: true } as never,
      cfg, ctx, policy: purposePolicy(ctx), account: { id: 'acc-a' } as never,
      model: 'gemini-4-carbon', activeModel: 'gemini-4-carbon', deps,
    })
    assert.match(plan.prompt, /\.txt\n/, 'explicit Antigravity overflowContextMode=archive overrides caller inline hint')
  })
})

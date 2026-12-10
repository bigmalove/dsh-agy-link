// `agyInlineContextOnly` (item 6b/6c): a host that cannot read files from the
// agy sandbox (DSH Tavern rooms) must never receive a `.md` pointer — the
// digest/system prompt is trimmed inline to the budget instead.
import assert from 'node:assert/strict'
import { existsSync, mkdtempSync, readdirSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import type { Message } from '@deepseek-ai/dsh-llm'
import { defaultConfig, type PluginConfig } from '../../src/common/types.ts'
import { SessionStore } from '../../src/host/sessions.ts'
import type { CallContext } from '../../src/provider/call-context.ts'
import { deliverContext } from '../../src/provider/context-delivery.ts'
import { buildPromptPlan, type PromptPlanDeps } from '../../src/provider/prompt.ts'
import { buildDigest, utf8Bytes } from '../../src/provider/prompt-text.ts'
import { deliverSystemPrompt } from '../../src/provider/system-delivery.ts'
import { purposePolicy } from '../../src/provider/purpose-policy.ts'

function msg(role: 'user' | 'assistant', text: string): Message {
  return { role, content: [{ type: 'text', text }] } as unknown as Message
}

function withHome<T>(run: (home: string) => Promise<T>): Promise<T> {
  const home = mkdtempSync(join(tmpdir(), 'agy-inline-home-'))
  const previous = process.env.DSH_HOME
  process.env.DSH_HOME = home
  return run(home).finally(() => {
    if (previous === undefined) delete process.env.DSH_HOME
    else process.env.DSH_HOME = previous
    rmSync(home, { recursive: true, force: true })
  })
}

function bigDigest(turns: number): string {
  const blocks: string[] = []
  for (let i = 0; i < turns; i++) blocks.push('User: 第 ' + i + ' 轮 ' + '剧情'.repeat(200))
  return '[conversation so far]\n' + blocks.join('\n\n') + '\n[end of conversation so far]'
}

function transferDir(home: string): string {
  return join(home, 'agy-link', 'context-transfer')
}

test('deliverContext inlineOnly trims the digest without staging a pointer file', async () => {
  await withHome(async (home) => {
    const cfg = {
      ...defaultConfig(),
      contextTransferFileAboveBytes: 4_000,
      contextTransferMaxBytes: 60_000,
    }
    const digest = bigDigest(60)
    const out = await deliverContext(digest, 'sess-inline', [], cfg, {
      liveRequestBytes: 1_000,
      inlineOnly: true,
    })
    assert.doesNotMatch(out, /\[BACKGROUND CONTEXT/)
    assert.doesNotMatch(out, /Read it with read_file/)
    assert.match(out, /^\[conversation so far\]/)
    assert.match(out, /\[end of conversation so far\]/)
    assert.equal(existsSync(transferDir(home)), false, 'inline-only must not create the archive directory')

    // The hybrid (default) path still archives — proving the flag is what changed.
    const hybrid = await deliverContext(digest, 'sess-inline', [], cfg, { liveRequestBytes: 1_000 })
    assert.match(hybrid, /\[BACKGROUND CONTEXT/)
    assert.ok(existsSync(transferDir(home)))
    assert.ok(readdirSync(transferDir(home)).length >= 1)
  })
})

function bigDelta(bytes: number) {
  const paragraph = '系统策略段落。'.repeat(Math.ceil(bytes / 21))
  return { system: paragraph, snapshots: ['快照：' + '上下文'.repeat(2_000)] }
}

test('deliverSystemPrompt inlineOnly keeps the prompt inside the budget without pointer lines', async () => {
  await withHome(async (home) => {
    const maxBytes = 24_000
    const delivered = await deliverSystemPrompt(
      bigDelta(80_000),
      '请继续下一幕。',
      '',
      'sess-inline-sys',
      [],
      0,
      maxBytes,
      '请继续下一幕。',
      undefined,
      true,
    )
    assert.doesNotMatch(delivered.prompt, /Read the complete system instructions at/)
    assert.doesNotMatch(delivered.prompt, /read declarations at/)
    assert.ok(utf8Bytes(delivered.prompt) <= maxBytes, 'inline prompt must fit the single-message budget')
    assert.match(delivered.prompt, /请继续下一幕。$/)
    assert.equal(delivered.expiresAt, undefined, 'nothing was staged, so nothing expires')
    assert.equal(existsSync(transferDir(home)), false)

    // The archiving path is what the flag suppresses.
    const hybrid = await deliverSystemPrompt(
      bigDelta(80_000),
      '请继续下一幕。',
      '',
      'sess-inline-sys',
      [],
      0,
      maxBytes,
      '请继续下一幕。',
      undefined,
      false,
    )
    assert.match(hybrid.prompt, /Read the complete system instructions at/)
    assert.ok(existsSync(transferDir(home)))
  })
})

// ─── Inline-only must not silently clip a single oversized turn ──────────────
// The hybrid path leans on a `.md` archive to carry whatever a 40 KB line cap
// trims away. Inline-only rooms have no archive, so a capped line is simply
// lost content — the whole turn must ride the inline budget instead.

const HUGE_HEAD = 'HUGE-TURN-HEAD-MARKER '
const HUGE_TAIL = ' HUGE-TURN-TAIL-MARKER'

function makeCallCtx(sessionKey: string, cfg: PluginConfig): CallContext {
  return {
    cfg, bin: 'agy', purpose: 'chat', sessionKey, workspaceRoot: '',
    neutralAuxWorkspace: false, permissionMode: 'auto', isCodeMode: true, hasToolSupport: true,
    isAux: false, isCustomAux: false, isCompaction: false, isTitle: false, isReview: false,
    isTranslate: false, isImage: false, isTranslateSession: false, translateSession: null,
  }
}

async function planPrompt(messages: Message[], cfg: PluginConfig, dir: string, inlineOnly: boolean) {
  const store = new SessionStore(join(dir, 'sessions.json'))
  const deps: PromptPlanDeps = {
    store,
    getActiveRun: () => undefined,
    recentlyCompactedSessions: new Map(),
    deliverContext: (d, k, dirs, o) => deliverContext(d, k, dirs, cfg, o),
  }
  const ctx = makeCallCtx('sess-inline-plan', cfg)
  return buildPromptPlan({
    options: { messages, sessionId: 'sess-inline-plan', agyInlineContextOnly: inlineOnly } as never,
    cfg, ctx, policy: purposePolicy(ctx), account: { id: 'acc-a' } as never,
    model: 'gemini-4-neon-high', activeModel: 'gemini-4-neon-high', deps,
  })
}

test('agyInlineContextOnly keeps a >40KB single history turn intact (no 40KB line cap)', async () => {
  await withHome(async (home) => {
    const dir = join(home, 'state')
    const cfg = defaultConfig()
    const huge = HUGE_HEAD + 'x'.repeat(70_000) + HUGE_TAIL
    const messages: Message[] = [msg('user', huge), msg('assistant', 'got it'), msg('user', 'continue now')]

    const inline = await planPrompt(messages, cfg, dir, true)
    assert.match(inline.prompt, /HUGE-TURN-HEAD-MARKER/)
    assert.match(inline.prompt, /HUGE-TURN-TAIL-MARKER/, 'the tail of a 70KB turn must survive inline-only delivery')
    const start = inline.prompt.indexOf(HUGE_HEAD)
    const end = inline.prompt.indexOf(HUGE_TAIL) + HUGE_TAIL.length
    assert.ok(end - start >= 70_000, 'the whole 70KB turn must be present, got ' + (end - start))

    // The hybrid path keeps its 40 KB line cap (a `.md` archive carries the rest),
    // so the same turn is clipped there — proving the flag is what changed.
    const hybrid = await planPrompt(messages, cfg, dir, false)
    assert.match(hybrid.prompt, /HUGE-TURN-HEAD-MARKER/)
    assert.doesNotMatch(hybrid.prompt, /HUGE-TURN-TAIL-MARKER/, 'the default path still clips at 40 KB')
  })
})

function toolResultMsg(callId: string, text: string): Message {
  return {
    role: 'user',
    content: [{ type: 'tool-result', toolCallId: callId, content: [{ type: 'text', text }] }],
    source: { kind: 'tool', callId },
  } as unknown as Message
}

const STORY_HEAD = 'STORY-CONTEXT-HEAD '
const STORY_TAIL = ' STORY-CONTEXT-TAIL'

test('agyInlineContextOnly does not hard-cap a >800B tool-result envelope (story_context)', async () => {
  await withHome(async (home) => {
    const dir = join(home, 'state')
    const cfg = defaultConfig()
    const story = STORY_HEAD + '正文'.repeat(2_000) + STORY_TAIL
    assert.ok(utf8Bytes(story) > 2_000)
    const messages: Message[] = [
      msg('user', 'write the next scene'),
      { role: 'assistant', content: [{ type: 'tool-call', id: 'c1', name: 'submit_story', arguments: '{}' }] } as unknown as Message,
      toolResultMsg('c1', story),
      msg('assistant', 'scene committed'),
      msg('user', 'keep going'),
    ]

    const inline = await planPrompt(messages, cfg, dir, true)
    assert.doesNotMatch(inline.prompt, /\[elided \d+B\]/, 'nothing is elided at the inline cap')
    const inlineStory = inline.prompt.slice(inline.prompt.indexOf(STORY_HEAD))
    assert.match(inlineStory, /STORY-CONTEXT-TAIL/, 'the tool envelope payload must survive inline-only delivery')
    assert.ok(inlineStory.includes('正文'.repeat(1_900)), 'the payload body must not be middle-elided')

    const hybrid = await planPrompt(messages, cfg, dir, false)
    assert.match(hybrid.prompt, /STORY-CONTEXT-HEAD/)
    const seg = hybrid.prompt.slice(hybrid.prompt.indexOf('Tool result: '), hybrid.prompt.indexOf('\n\nAssistant: scene committed'))
    assert.match(seg, /\[elided \d+B\]/, 'the default 800 B tool cap still elides the middle')
    assert.ok(utf8Bytes(seg) <= 900, 'the default tool line stays near 800 B, got ' + utf8Bytes(seg))
  })
})

test('trimDigestTailToBytes salvages the prefix of an oversized older turn instead of dropping it', async () => {
  await withHome(async () => {
    const cfg = { ...defaultConfig(), contextTransferFileAboveBytes: 10_000, contextTransferMaxBytes: 80_000 }
    const prior = 'PRIOR-TURN-HEAD ' + 'p'.repeat(120_000)
    const newest = 'NEWEST-TURN-HEAD ' + 'n'.repeat(20_000)
    const digest = buildDigest(
      [msg('user', prior), msg('assistant', 'ack'), msg('user', newest)],
      0, 660_000, { maxBytes: 2_000_000, maxLineBytes: 200_000, toolLineBytes: 200_000, includeTaskLine: false },
    )
    assert.ok(utf8Bytes(digest) > 140_000)

    const out = await deliverContext(digest, 'sess-salvage', [], cfg, { liveRequestBytes: 200, inlineOnly: true })
    assert.doesNotMatch(out, /\[BACKGROUND CONTEXT/)
    assert.match(out, /^\[conversation so far\]/)
    // Newest turn fully preserved …
    const nRun = out.match(/n{100,}/)?.[0].length ?? 0
    assert.equal(nRun, 20_000, 'the newest turn must stay whole, got ' + nRun)
    // … and the adjacent oversized turn still contributes its prefix.
    const priorBytes = utf8Bytes(out.slice(out.indexOf('PRIOR-TURN-HEAD'), out.indexOf('Assistant: ack')))
    assert.ok(priorBytes > 55_000, 'the oversized older turn must fill the leftover budget, got ' + priorBytes)
    assert.ok(utf8Bytes(out) <= 80_000, 'the inline ceiling still holds, got ' + utf8Bytes(out))
  })
})

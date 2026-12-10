// `agyInlineContextOnly` (item 6b/6c): a host that cannot read files from the
// agy sandbox (DSH Tavern rooms) must never receive a `.md` pointer — the
// digest/system prompt is trimmed inline to the budget instead.
import assert from 'node:assert/strict'
import { existsSync, mkdtempSync, readdirSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { defaultConfig } from '../../src/common/types.ts'
import { deliverContext } from '../../src/provider/context-delivery.ts'
import { deliverSystemPrompt } from '../../src/provider/system-delivery.ts'
import { utf8Bytes } from '../../src/provider/prompt-text.ts'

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

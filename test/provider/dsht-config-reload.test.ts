// Config hot reload (item 7): DSHT writes `runtime-overrides.json` itself, and
// before this event that write stayed invisible until a DSH restart — the 2 s
// config cache (issue #229) plus every service built from the old snapshot.
import assert from 'node:assert/strict'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { Context } from '@deepseek-ai/cordis'
import { apply } from '../../src/index.ts'
import { overridesPath } from '../../src/common/config.ts'
import { sandboxEnv } from '../helpers/sandbox-env.ts'

test('agy-link/reload-config re-reads runtime-overrides.json and re-syncs the adapter registration', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'agy-reload-'))
  const restoreEnv = sandboxEnv(dir)
  const ctx = new Context()
  const replaced: string[][] = []
  const emitted: string[] = []
  try {
    ctx.plugin({
      name: 'reload-test-host',
      apply(c: Context) {
        c.provide('llm', {
          registerAdapter() {
            return { replace: (providers: string[]) => replaced.push(providers), dispose: () => undefined }
          },
        })
        c.provide('commands', { register() { return () => undefined } })
      },
    })
    const originalEmit = ctx.emit.bind(ctx) as (...args: unknown[]) => void
    ;(ctx as unknown as { emit: (...args: unknown[]) => void }).emit = (...args: unknown[]) => {
      if (typeof args[0] === 'string') emitted.push(args[0])
      originalEmit(...args)
    }
    await new Promise((resolve) => setTimeout(resolve, 20))
    apply(ctx, { enabled: true, agyBin: '/nonexistent/test-agy' })
    await new Promise((resolve) => setTimeout(resolve, 20))
    replaced.length = 0
    emitted.length = 0

    // DSHT's settings panel writes the override file directly, then announces it.
    mkdirSync(join(dir, 'agy-link'), { recursive: true })
    writeFileSync(overridesPath(), JSON.stringify({ enabled: false }, null, 2))
    ;(ctx as unknown as { emit(event: string): void }).emit('agy-link/reload-config')
    await new Promise((resolve) => setTimeout(resolve, 20))

    assert.deepEqual(replaced.at(-1), [], 'the adapter route must be withdrawn after the reload')
    assert.ok(emitted.includes('llm/models-updated'), 'the picker is repainted from the live config')
  } finally {
    await ctx.fiber.dispose()
    restoreEnv()
    rmSync(dir, { recursive: true, force: true })
  }
})

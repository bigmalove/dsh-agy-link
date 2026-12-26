import assert from 'node:assert/strict'
import { randomUUID } from 'node:crypto'
import { EventEmitter } from 'node:events'
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { test, type TestContext } from 'node:test'
import type { Message } from '@deepseek-ai/dsh-llm'
import { defaultConfig } from '../../src/common/types.ts'
import type { AgyGenerateOptions } from '../../src/common/protocol.ts'
import { restoreAcpSession } from '../../src/features/acp/session-ops.ts'
import { AcpSessionPool } from '../../src/features/acp/pool.ts'
import type { AcpProcess } from '../../src/features/acp/client.ts'
import { SessionStore, type SessionBinding } from '../../src/host/sessions.ts'
import { RunRecording } from '../../src/host/recording.ts'
import { finalizeAttempt } from '../../src/provider/finalize.ts'
import { resolveCallContext } from '../../src/provider/call-context.ts'
import { buildPromptPlan } from '../../src/provider/prompt.ts'
import { purposePolicy } from '../../src/provider/purpose-policy.ts'
import { prepareStoryTurn } from '../../src/provider/story-rewind.ts'
import { recordStoryTurn } from '../../src/provider/story-turn.ts'
import { truncateStory } from '../../src/runtime/agy/db/rewind.ts'
import { sandboxEnv } from '../helpers/sandbox-env.ts'

const model = 'gemini-4-neon'
function msg(role: string, text: string): Message {
  return { role, content: [{ type: 'text', text }], source: { provider: 'antigravity' } } as unknown as Message
}

function fixture(t: TestContext) {
  const home = mkdtempSync(join(tmpdir(), 'story-rewind-'))
  const restore = sandboxEnv(home)
  const sid = randomUUID()
  const dir = join(home, '.gemini', 'antigravity-cli', 'conversations')
  mkdirSync(dir, { recursive: true })
  const file = join(dir, sid + '.db')
  const db = new DatabaseSync(file)
  t.after(() => { db.close(); restore(); rmSync(home, { recursive: true, force: true }) })
  db.exec(`
    CREATE TABLE trajectory_meta(cascade_id TEXT, trajectory_type INTEGER);
    CREATE TABLE steps(idx INTEGER PRIMARY KEY, step_type INTEGER, status INTEGER DEFAULT 3,
      step_format INTEGER DEFAULT 0, has_subtrajectory INTEGER DEFAULT 0, step_payload BLOB);
    CREATE TABLE gen_metadata(idx INTEGER PRIMARY KEY, data BLOB);
    CREATE TABLE executor_metadata(idx INTEGER PRIMARY KEY, data BLOB);
    CREATE TABLE parent_references(idx INTEGER PRIMARY KEY);
    CREATE TABLE battle_mode_infos(idx INTEGER PRIMARY KEY);
    CREATE TABLE trajectory_metadata_blob(id TEXT, data BLOB);
    INSERT INTO trajectory_metadata_blob VALUES ('main', x'0102');
  `)
  db.prepare('INSERT INTO trajectory_meta VALUES (?,4)').run(sid)
  const store = new SessionStore(join(home, 'store.json'))
  let binding: SessionBinding | undefined
  const history = [msg('assistant', 'opening')]
  let next = 0
  for (let i = 0; i < 3; i++) {
    for (const type of i === 1 ? [14, 101, 15] : [14, 15]) {
      db.prepare('INSERT INTO steps(idx,step_type,step_payload) VALUES(?,?,?)').run(next++, type, Buffer.from([i, type]))
    }
    db.prepare('INSERT INTO gen_metadata VALUES(?,?)').run(i, Buffer.from([18, 1, next - 1]))
    db.prepare('INSERT INTO executor_metadata VALUES(?,?)').run(i, Buffer.from([8, 4, 16, 1, 24, next - 1]))
    history.push(msg('user', 'user-' + i))
    const story = recordStoryTurn({ id: randomUUID(), sid, previous: binding, messages: history, systemHash: 'sys-' + i })
    assert.ok(story)
    binding = { conversationId: sid, model, lastMessageCount: history.length, updatedAt: Date.now(), story }
    history.push(msg('assistant', 'answer-' + i))
  }
  store.set('game', binding!)
  const options: AgyGenerateOptions = {
    sessionId: 'game' as NonNullable<AgyGenerateOptions['sessionId']>, model, provider: 'antigravity', messages: [...history.slice(0, 5), msg('user', 'replacement')],
    agySessionLineage: 'g1-2', agyStoryTurn: { id: randomUUID(), rewind: { lineage: '', tip: binding!.story!.tip } },
  }
  const deps = {
    store, agyVersion: () => '1.6.1',
    rewindStory: async (id: string, _signal: AbortSignal | undefined, truncate: () => boolean) => {
      assert.equal(id, sid)
      return truncate()
    },
  }
  const prepare = () => prepareStoryTurn({ options, sessionKey: 'game', model, account: undefined, deps, busy: () => false })
  const plan = async (fresh = false, cli = false) => {
    const cfg = { ...defaultConfig(), workspaceRoot: home, forwardSystemPrompt: true }
    const ctx = resolveCallContext({ options, cfg, bin: 'agy', warnOnce: () => {} })
    return buildPromptPlan({
      cli, options, cfg, ctx, policy: purposePolicy(ctx), model, activeModel: model, account: undefined,
      deps: { store, getActiveRun: () => undefined, recentlyCompactedSessions: new Map(), deliverContext: async d => d },
    }, fresh)
  }
  const counts = () => ['steps', 'gen_metadata', 'executor_metadata', 'trajectory_metadata_blob']
    .map(name => db.prepare('SELECT count(*) AS n FROM ' + name).get()!.n)
  return { db, home, sid, history, options, store, prepare, plan, counts, deps, turns: binding!.story!.turns }
}

test('regeneration reuses the SID and sends only the new tail, including after a resumed system step', async t => {
  const { sid, store, prepare, plan, counts } = fixture(t)
  await prepare()
  const result = await plan()
  assert.deepEqual(counts(), [5, 2, 2, 1])
  assert.equal(store.get('game'), undefined)
  assert.equal(result.binding?.conversationId, sid)
  assert.equal(result.binding?.sentSystemHash, 'sys-1')
  assert.equal(result.binding?.story?.turns.length, 2)
  assert.equal(result.prompt, 'replacement')
  await prepare()
  assert.deepEqual(counts(), [5, 2, 2, 1])
})

test('edited native assistant text is replayed from the first changed turn only', async t => {
  const { options, history, prepare, plan, counts, turns } = fixture(t)
  options.agyStoryTurn!.tailAfter = id => id === turns[0]!.id ? { text: 'edited tail', commit() {} } : undefined
  options.messages = [...history.slice(0, 4), msg('assistant', 'edited'), msg('user', 'continue')]
  await prepare()
  const result = await plan()
  assert.deepEqual(counts(), [2, 1, 1, 1])
  assert.match(result.prompt, /edited tail/)
  assert.match(result.prompt.replace('edited tail', ''), /edited/)
  assert.match(result.prompt, /user-1/)
  assert.doesNotMatch(result.prompt, /opening|answer-0|answer-1/)
})

test('rewinding to the first turn replays the opening', async t => {
  const { options, history, prepare, plan, counts, sid } = fixture(t)
  options.messages = [history[0]!, msg('user', 'rewrite')]
  await prepare()
  const result = await plan()
  assert.deepEqual(counts(), [0, 0, 0, 1])
  assert.equal(result.binding?.conversationId, sid)
  assert.match(result.prompt, /opening/)
})

for (const sql of [
  'DELETE FROM steps WHERE idx = 2',
  'UPDATE steps SET step_type = 99 WHERE idx = 3',
  "UPDATE steps SET step_payload = x'02' WHERE idx = 0",
  "UPDATE steps SET step_payload = x'01' WHERE idx = 4",
  "UPDATE gen_metadata SET data = x'120107' WHERE idx = 2",
  'DELETE FROM executor_metadata WHERE idx = 1',
  'DELETE FROM trajectory_metadata_blob',
  "UPDATE trajectory_metadata_blob SET data = x''",
  'CREATE TABLE extra_state(idx INTEGER)',
  "UPDATE trajectory_meta SET cascade_id = 'another-session'",
]) {
  test('refuses to change a mismatched trajectory after ' + sql, t => {
    const { home, sid, db, counts, turns } = fixture(t)
    db.exec(sql)
    const before = counts()
    assert.equal(truncateStory(home, sid, turns, 1), false, sql)
    assert.deepEqual(counts(), before)
  })
}

test('a stale tip, unconfirmed close or unsupported version falls back to a full seed', async t => {
  const { options, deps, prepare, plan, counts } = fixture(t)
  const tip = options.agyStoryTurn!.rewind!.tip
  options.agyStoryTurn!.rewind!.tip = randomUUID()
  await prepare()
  assert.deepEqual(counts(), [7, 3, 3, 1])
  options.agyStoryTurn!.rewind!.tip = tip
  deps.agyVersion = () => '1.7.0'
  await prepare()
  assert.deepEqual(counts(), [7, 3, 3, 1])
  deps.agyVersion = () => '1.6.1'
  deps.rewindStory = async () => false
  await prepare()
  const result = await plan()
  assert.equal(result.binding, undefined)
  assert.match(result.prompt, /answer-0/)
  assert.deepEqual(counts(), [7, 3, 3, 1])
})

test('pool requires an idle isolated worker and a confirmed close before writing', async t => {
  const sid = randomUUID()
  let confirmed = false, active = false, exited = false, writes = 0
  const pool = new AcpSessionPool({
    cfg: defaultConfig, bin: () => 'agy', strays: null,
    createProcess: () => {
      let open = true
      const emitter = new EventEmitter()
      Object.defineProperty(emitter, 'sessionCount', { get: () => open ? 1 : 0 })
      return Object.assign(emitter, {
        isAlive: () => true, hasOpenSession: () => open, hasPendingPromptFor: () => active,
        waitForExit: async () => exited,
        closeSessionConfirmed: async () => { if (confirmed) open = false; return confirmed },
        close() { emitter.emit('exit') },
      }) as unknown as AcpProcess
    },
  })
  t.after(() => pool.dispose())
  const request = { bin: 'agy', mode: 'plan' as const, cwd: '/tmp', sandbox: false, agent: '' }
  const regular = pool.acquireProcess(request)
  const rewind = () => pool.rewindStory(sid, undefined, () => { writes++; return true })
  assert.equal(await rewind(), false)
  regular.emit('exit')
  pool.acquireProcess({ ...request, storyKey: 'game' })
  assert.equal(await rewind(), false)
  confirmed = true
  active = true
  assert.equal(await rewind(), false)
  active = false
  const release = pool.retainSession(sid, 'game')
  assert.equal(await rewind(), false)
  release()
  assert.equal(await rewind(), false)
  exited = true
  pool.acquireProcess({ ...request, storyKey: 'game' })
  assert.equal(await rewind(), true)
  assert.equal(writes, 1)
})

test('session/resume reapplies the native system append and keeps it out of the live prompt', async t => {
  const { options, sid, prepare, plan } = fixture(t)
  options.system = 'static instructions'
  await prepare()
  const result = await plan()
  assert.equal(result.systemPromptAppend, options.system)
  assert.doesNotMatch(result.prompt, /static instructions/)
  let calls = 0
  await restoreAcpSession({
    request: async (method, params) => {
      calls++
      assert.equal(method, 'session/resume')
      assert.deepEqual(params._meta, { antigravity: { systemPrompt: { append: options.system } } })
      return { sessionId: sid }
    },
    subscribeSession: () => () => {},
    rememberModels: () => {},
    closeSession: async () => {},
    sessionModelsFor: () => undefined,
  }, sid, '/tmp', [], undefined, [], result.systemPromptAppend)
  assert.equal(calls, 1)
})

test('only the retained native turn selects a compact tail, with full fresh and CLI fallbacks', async t => {
  const { options, prepare, plan, turns, store, sid, db } = fixture(t)
  const lookups: string[] = []
  let commits = 0
  options.agyStoryTurn!.tailAfter = (id, full) => {
    lookups.push(id + '/' + full)
    return { text: 'short reminder', commit: () => { commits++ } }
  }
  await prepare()
  const result = await plan()
  assert.equal(result.prompt, 'short reminder')
  assert.match((await plan(true)).prompt, /replacement/)
  assert.equal((await plan(false, true)).prompt, 'replacement')
  assert.deepEqual(lookups, [turns[1]!.id + '/replacement'])
  assert.equal(commits, 0)
  const rec = new RunRecording('story')
  rec.append({ kind: 'result', ok: true, conversationId: sid, response: 'done', usage: {}, raw: {} })
  const settle = (confirmed: boolean) => finalizeAttempt({
    rec, store, failure: null, family: 'google', persistBinding: true, sessionKey: 'game',
    sessionAccountKey: result.sessionAccountKey, conversationId: sid, binding: result.binding!,
    storyTurnId: options.agyStoryTurn!.id, commitStoryTail: result.commitStoryTail!,
    outcome: { code: 0, signal: null, timedOut: false, aborted: false, capped: false, durationMs: 1, stdout: '', stderrTail: '', idleGraceTerminated: !confirmed },
    messages: options.messages, model, activeModel: model, superseded: false,
    newlySentImageIds: [], rawErrText: '', runLogText: '', silentTimeout: false,
    clearNetworkStreak() {}, dropFailoverBudget() {}, clearRateLimitFailover() {}, sharesSingleEgress: () => false,
  })
  db.exec("INSERT INTO steps(idx,step_type,step_payload) VALUES (5,14,x'02'),(6,15,x'03')")
  await settle(false)
  assert.equal(commits, 0)
  await settle(true)
  assert.equal(commits, 1)
  assert.equal(store.get(result.sessionAccountKey)?.story?.turns.at(-1)?.id, options.agyStoryTurn!.id)
})

test('missing or unusable Tavern watermarks keep the complete prompt', async t => {
  const { options, prepare, plan } = fixture(t)
  await prepare()
  for (const callback of [() => undefined, () => { throw new Error('unavailable') }, () => ({ text: '', commit() {} })]) {
    options.agyStoryTurn!.tailAfter = callback
    const result = await plan()
    assert.equal(result.prompt, 'replacement')
    assert.equal(result.commitStoryTail, undefined)
  }
})

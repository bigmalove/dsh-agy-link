// agy 1.6.1 local ACP trajectories. Only plain completed story turns are
// eligible. Deliberately never search other account homes for a writable DB.
import { createHash } from 'node:crypto'
import { lstatSync } from 'node:fs'
import { join } from 'node:path'
import type { DatabaseSync } from 'node:sqlite'
import type { StoryTurn } from '../../../common/session-binding.ts'
import { readVarint } from './extract.ts'
import { invalidateConversationCache } from './cache.ts'

function open(home: string, sid: string, readOnly: boolean): DatabaseSync {
  if (!home || !/^[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}$/.test(sid)) throw new Error('invalid story session')
  const file = join(home, '.gemini', 'antigravity-cli', 'conversations', sid + '.db')
  const stat = lstatSync(file)
  if (!stat.isFile() || stat.nlink !== 1) throw new Error('invalid story database')
  const { DatabaseSync } = process.getBuiltinModule('node:sqlite') as typeof import('node:sqlite')
  return new DatabaseSync(file, { readOnly })
}

function digest(rows: { step_payload?: unknown }[]): string {
  const hash = createHash('sha256')
  for (const { step_payload: payload } of rows) {
    if (!(payload instanceof Uint8Array) || !payload.length) throw new Error('missing story step')
    hash.update(String(payload.length) + ':').update(payload)
  }
  return hash.digest('hex')
}

/** Capture the actual DB boundary after a successful prompt. A gap, extra
 * prompt, tool call or compaction invalidates the chain. */
export function storyBoundary(home: string, sid: string, start: number) {
  let db: DatabaseSync | undefined
  try {
    db = open(home, sid, true)
    const rows = db.prepare('SELECT idx, step_type, status, step_payload FROM steps WHERE idx >= ? ORDER BY idx LIMIT 4').all(start)
    if (!['14,15', '14,101,15'].includes(rows.map(row => row.step_type).join(',')) ||
        rows.some((row, i) => row.idx !== start + i || row.status !== 3)) return
    return { end: start + rows.length, digest: digest(rows) }
  } catch {
    return undefined
  } finally {
    db?.close()
  }
}

// A single packed step index in generation field 2, and the final index in
// executor field 3. Reject another wire layout instead of guessing offsets.
function matchesMetadata(gen: unknown, exec: unknown, last: number): boolean {
  if (!(gen instanceof Uint8Array) || !(exec instanceof Uint8Array)) return false
  const g = Buffer.from(gen), e = Buffer.from(exec)
  const index = readVarint(g, 2)
  return g[0] === 18 && index?.val === last && index.next === 2 + g[1]!
    && e[0] === 8 && e[1] === 4 && e[2] === 16 && e[3] === 1 && e[4] === 24 && readVarint(e, 5)?.val === last
}

function validate(db: DatabaseSync, sid: string, turns: readonly StoryTurn[]): boolean {
  const tables = db.prepare("SELECT name FROM sqlite_master WHERE type IN ('table','trigger','view') ORDER BY name").all()
  if (tables.map(t => t.name).join(',') !== 'battle_mode_infos,executor_metadata,gen_metadata,parent_references,steps,trajectory_meta,trajectory_metadata_blob') return false
  const meta = db.prepare('SELECT cascade_id, trajectory_type FROM trajectory_meta').all()
  const blobs = db.prepare('SELECT id, length(data) AS bytes FROM trajectory_metadata_blob').all()
  if (meta.length !== 1 || meta[0]?.cascade_id !== sid || meta[0].trajectory_type !== 4 ||
      blobs.length !== 1 || blobs[0]?.id !== 'main' || !blobs[0].bytes ||
      db.prepare('SELECT 1 FROM parent_references UNION ALL SELECT 1 FROM battle_mode_infos LIMIT 1').get()) return false
  const steps = db.prepare('SELECT idx, step_type, status, step_format, has_subtrajectory, length(step_payload) AS bytes FROM steps ORDER BY idx').all()
  if (steps.length !== turns.at(-1)?.end || steps.some((s, i) => s.idx !== i || s.status !== 3 ||
      s.step_format !== 0 || s.has_subtrajectory !== 0 || !s.bytes)) return false
  const gen = db.prepare('SELECT idx, substr(data,1,16) AS head FROM gen_metadata ORDER BY idx').all()
  const exec = db.prepare('SELECT idx, substr(data,1,16) AS head FROM executor_metadata ORDER BY idx').all()
  if (gen.length !== turns.length || exec.length !== turns.length) return false
  const payload = db.prepare('SELECT step_payload FROM steps WHERE idx BETWEEN ? AND ? ORDER BY idx')
  let start = 0
  for (const [i, turn] of turns.entries()) {
    const last = turn.end - 1
    if (!Number.isSafeInteger(turn.end) || steps[start]?.step_type !== 14 || steps[last]?.step_type !== 15 ||
        !(last === start + 1 || (last === start + 2 && steps[start + 1]?.step_type === 101)) ||
        gen[i]?.idx !== i || exec[i]?.idx !== i || !matchesMetadata(gen[i]?.head, exec[i]?.head, last) ||
        digest(payload.all(start, last)) !== turn.digest) return false
    start = turn.end
  }
  return true
}

/** Called only under the ACP claim after confirmed worker close. SQLite
 * rolls back all three deletes together, including on process exit. */
export function truncateStory(home: string, sid: string, turns: readonly StoryTurn[], keep: number): boolean {
  if (!Number.isSafeInteger(keep) || keep < 0 || keep >= turns.length) return false
  let db: DatabaseSync | undefined
  try {
    db = open(home, sid, false)
    db.exec('PRAGMA busy_timeout = 80; PRAGMA trusted_schema = OFF; BEGIN IMMEDIATE')
    if (!validate(db, sid, turns)) return false
    const end = keep === 0 ? 0 : turns[keep - 1]!.end
    db.prepare('DELETE FROM steps WHERE idx >= ?').run(end)
    db.prepare('DELETE FROM gen_metadata WHERE idx >= ?').run(keep)
    db.prepare('DELETE FROM executor_metadata WHERE idx >= ?').run(keep)
    db.exec('COMMIT')
    invalidateConversationCache(sid)
    return true
  } catch {
    return false
  } finally {
    db?.close()
  }
}

// Split oversized history digests into sequential seed-turn prompts so a brand-new
// agy conversation receives the full history losslessly without exceeding agy's
// single-message byte cap or relying on `read_file` tool permissions.
import { trimToUtf8Bytes, utf8Bytes } from './prompt-text.ts'

const DIGEST_HEADER = '[conversation so far]\n'
const DIGEST_FOOTER = '\n[end of conversation so far]'
const TURN_BOUNDARY_RE = /\n\n(?=(?:User|Assistant(?: \(background report\))?|Tool result): )/
const FRAMING_RESERVE_BYTES = 2_000
const SEED_ENVELOPE_RESERVE_BYTES = 1_200
const DEFAULT_MAX_CHUNK_BYTES = 128_000
const MIN_CHUNK_BYTES = 12_000
const MAX_SEED_CHUNKS = 12

export interface ChunkedSeedResult {
  /** Pre-turn prompts to feed sequentially into the same agy conversation before the live prompt. */
  seedPrompts: string[]
  /** Remaining newest digest portion to keep inline in the live prompt (empty if all history went into seed chunks). */
  finalDigest: string
}

/**
 * Split one oversized text block along paragraph, newline, or UTF-8 code-point
 * boundaries so no single piece exceeds `limitBytes` and no bytes are lost.
 */
function splitOversizedText(text: string, limitBytes: number): string[] {
  if (utf8Bytes(text) <= limitBytes) return [text]
  const out: string[] = []
  let rest = text
  while (rest !== '' && utf8Bytes(rest) > limitBytes) {
    const prefix = trimToUtf8Bytes(rest, limitBytes, false)
    if (prefix === '') break
    let cut = prefix.length
    const minBreak = Math.floor(prefix.length * 0.5)
    const paraBreak = prefix.lastIndexOf('\n\n')
    if (paraBreak >= minBreak) {
      cut = paraBreak + 2
    } else {
      const lineBreak = prefix.lastIndexOf('\n')
      if (lineBreak >= minBreak) cut = lineBreak + 1
    }
    const piece = rest.slice(0, cut).trimEnd()
    if (piece !== '') out.push(piece)
    rest = rest.slice(cut).replace(/^\n+/, '')
  }
  if (rest.trim() !== '') out.push(rest)
  return out
}

/** Pack history blocks into ordered chunks, each strictly within `chunkBudget` bytes. */
function packHistoryBlocks(blocks: readonly string[], chunkBudget: number): string[] {
  const chunks: string[] = []
  let current = ''
  let currentBytes = 0
  const flush = (): void => {
    if (current !== '') {
      chunks.push(current)
      current = ''
      currentBytes = 0
    }
  }
  for (const block of blocks) {
    const pieces = utf8Bytes(block) > chunkBudget ? splitOversizedText(block, chunkBudget) : [block]
    for (const piece of pieces) {
      const pieceBytes = utf8Bytes(piece)
      const sepBytes = current === '' ? 0 : 2
      if (current !== '' && currentBytes + sepBytes + pieceBytes > chunkBudget) flush()
      current = current === '' ? piece : `${current}\n\n${piece}`
      currentBytes = current === '' ? 0 : utf8Bytes(current)
    }
  }
  flush()
  return chunks
}

function wrapSeedChunk(body: string, index: number, total: number): string {
  return (
    `[HISTORY CONTEXT CHUNK ${index}/${total} — STORE ONLY, DO NOT ANSWER YET]\n` +
    `This is part ${index} of ${total} of earlier conversation history being loaded into this session.\n` +
    `Do NOT call any tools, do NOT write story prose, and do NOT answer anything inside this chunk.\n` +
    `Simply reply with "OK" to acknowledge receipt. The actual request will follow once all chunks are loaded.\n\n` +
    `${body}\n\n` +
    `[END OF HISTORY CONTEXT CHUNK ${index}/${total} — Reply ONLY "OK"]`
  )
}

/**
 * Partition a `[conversation so far]` digest into `seedPrompts` + `finalDigest`
 * so the final live prompt (including `reservedLiveBytes` for system instructions,
 * routing, and the live request) stays safely within `maxBytes`.
 */
export function splitDigestForChunkedSeeding(
  digest: string,
  maxBytes: number,
  reservedLiveBytes: number,
): ChunkedSeedResult {
  if (digest === '') return { seedPrompts: [], finalDigest: '' }
  const finalBudget = Math.max(0, maxBytes - Math.max(0, reservedLiveBytes) - FRAMING_RESERVE_BYTES)
  if (utf8Bytes(digest) <= finalBudget) {
    return { seedPrompts: [], finalDigest: digest }
  }

  const trimmed = digest.trimEnd()
  const isWrapped = trimmed.startsWith(DIGEST_HEADER) && trimmed.endsWith(DIGEST_FOOTER)
  const inner = isWrapped
    ? trimmed.slice(DIGEST_HEADER.length, trimmed.length - DIGEST_FOOTER.length)
    : trimmed
  const blocks = inner.split(TURN_BOUNDARY_RE).filter((b) => b !== '')
  if (blocks.length === 0) return { seedPrompts: [], finalDigest: '' }

  const wrapperBytes = utf8Bytes(DIGEST_HEADER) + utf8Bytes(DIGEST_FOOTER + '\n\n')
  const tailBodyBudget = Math.max(0, finalBudget - wrapperBytes)
  const tailBlocks: string[] = []
  let usedTail = 0
  for (let i = blocks.length - 1; i >= 0; i--) {
    const block = blocks[i]!
    const add = utf8Bytes(block) + (tailBlocks.length > 0 ? 2 : 0)
    if (usedTail + add > tailBodyBudget) break
    tailBlocks.unshift(block)
    usedTail += add
  }

  const headBlocks = blocks.slice(0, blocks.length - tailBlocks.length)
  if (headBlocks.length === 0) {
    return { seedPrompts: [], finalDigest: digest }
  }

  const chunkBodyBudget = Math.max(
    MIN_CHUNK_BYTES,
    Math.min(maxBytes - SEED_ENVELOPE_RESERVE_BYTES - FRAMING_RESERVE_BYTES, DEFAULT_MAX_CHUNK_BYTES),
  )
  let rawChunks = packHistoryBlocks(headBlocks, chunkBodyBudget)
  if (rawChunks.length > MAX_SEED_CHUNKS) {
    rawChunks = rawChunks.slice(rawChunks.length - MAX_SEED_CHUNKS)
  }
  const total = rawChunks.length
  const seedPrompts = rawChunks.map((body, idx) => wrapSeedChunk(body, idx + 1, total))
  const finalDigest = tailBlocks.length > 0
    ? `${DIGEST_HEADER}${tailBlocks.join('\n\n')}${DIGEST_FOOTER}\n\n`
    : ''
  return { seedPrompts, finalDigest }
}

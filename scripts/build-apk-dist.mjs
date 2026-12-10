#!/usr/bin/env node
// Build a compact runtime tarball + manifest for Android APK in-app updates.
// Usage:
//   node scripts/build-apk-dist.mjs <outDir> <revision> <releaseSequence> [--repo owner/repo] [--branch main]
//   node scripts/build-apk-dist.mjs --attach-commit <manifestPath> <archiveCommit> <archivePath>
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { cp, mkdir, mkdtemp, readdir, readFile, rm, stat, writeFile } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import process from 'node:process'

const MAX_ARCHIVE_BYTES = 20_000_000
const RUNTIME_ENTRIES = ['package.json', 'cordis.patch.yml', 'LICENSE', 'dist', 'assets', 'locale']

function sha256(bytes) {
  return createHash('sha256').update(bytes).digest('hex')
}

async function copyRuntimeEntry(srcRoot, stagePkg, rel) {
  const src = path.join(srcRoot, rel)
  let info
  try {
    info = await stat(src)
  } catch (error) {
    if (error?.code === 'ENOENT') return
    throw error
  }
  if (info.isDirectory()) {
    const items = await readdir(src, { withFileTypes: true })
    for (const item of items) {
      if (item.name.startsWith('.')) continue
      const childRel = path.join(rel, item.name)
      if (!item.isDirectory() && (item.name.endsWith('.d.ts') || item.name.endsWith('.map'))) continue
      await copyRuntimeEntry(srcRoot, stagePkg, childRel)
    }
    return
  }
  const dst = path.join(stagePkg, rel)
  await mkdir(path.dirname(dst), { recursive: true })
  await cp(src, dst)
}

async function attachCommit(manifestPath, archiveCommit, archivePath) {
  if (!/^[0-9a-f]{40}$/i.test(archiveCommit)) throw new Error('Archive commit must be a 40-char SHA')
  const manifest = JSON.parse(await readFile(manifestPath, 'utf8'))
  const archiveBytes = await readFile(archivePath)
  if (archiveBytes.length >= MAX_ARCHIVE_BYTES) {
    throw new Error(`Archive ${archivePath} is ${archiveBytes.length} bytes (limit ${MAX_ARCHIVE_BYTES})`)
  }
  manifest.archive = {
    commit: archiveCommit,
    path: path.basename(archivePath),
    sha256: sha256(archiveBytes),
    size: archiveBytes.length,
  }
  await writeFile(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`, 'utf8')
}

async function build(argv) {
  if (argv[0] === '--attach-commit') {
    const [, manifestPath, archiveCommit, archivePath] = argv
    if (!manifestPath || !archiveCommit || !archivePath) {
      throw new Error('Usage: build-apk-dist.mjs --attach-commit <manifest> <commit> <archive>')
    }
    await attachCommit(manifestPath, archiveCommit, archivePath)
    return
  }

  const positional = []
  const opts = {}
  for (let i = 0; i < argv.length; i++) {
    if (argv[i].startsWith('--')) opts[argv[i].slice(2)] = argv[++i]
    else positional.push(argv[i])
  }
  const [outDir, revision, seqArg] = positional
  const releaseSequence = Number(seqArg)
  if (!outDir) throw new Error('Output directory is required')
  if (!/^[0-9a-f]{40}$/i.test(String(revision || ''))) throw new Error('A 40-char Git commit SHA is required')
  if (!Number.isSafeInteger(releaseSequence) || releaseSequence <= 0) throw new Error('A positive releaseSequence is required')

  const root = process.cwd()
  const pkg = JSON.parse(await readFile(path.join(root, 'package.json'), 'utf8'))
  if (!pkg.version) throw new Error('package.json missing version')
  await stat(path.join(root, 'dist/index.js')).catch(() => {
    throw new Error('dist/index.js missing; run npm run build first')
  })

  await mkdir(outDir, { recursive: true })
  const stageRoot = await mkdtemp(path.join(os.tmpdir(), 'agy-apk-dist-'))
  try {
    const stagePkg = path.join(stageRoot, 'package')
    await mkdir(stagePkg, { recursive: true })
    for (const entry of RUNTIME_ENTRIES) {
      await copyRuntimeEntry(root, stagePkg, entry)
    }
    const archivePath = path.resolve(outDir, 'dsh-agy-link.tgz')
    execFileSync('tar', ['-czf', archivePath, '-C', stageRoot, 'package'], { stdio: 'inherit' })
    const archiveBytes = await readFile(archivePath)
    if (archiveBytes.length >= MAX_ARCHIVE_BYTES) {
      throw new Error(`dsh-agy-link.tgz exceeds jsDelivr 20 MB limit: ${archiveBytes.length} bytes`)
    }
    const manifest = {
      schemaVersion: 1,
      name: String(pkg.name || 'dsh-agy-link'),
      repo: String(opts.repo || 'bigmalove/dsh-agy-link'),
      branch: String(opts.branch || 'main'),
      version: String(pkg.version),
      revision,
      releaseSequence,
      dependencies: pkg.dependencies || {},
      archive: {
        path: 'dsh-agy-link.tgz',
        sha256: sha256(archiveBytes),
        size: archiveBytes.length,
      },
    }
    const manifestPath = path.resolve(outDir, 'dsh-agy-link-manifest.json')
    await writeFile(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`, 'utf8')
    console.log(`Built ${archivePath} (${archiveBytes.length} bytes) and ${manifestPath}`)
  } finally {
    await rm(stageRoot, { recursive: true, force: true })
  }
}

build(process.argv.slice(2)).catch((error) => {
  console.error(error?.stack || String(error))
  process.exit(1)
})

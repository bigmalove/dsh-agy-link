// Reset countdowns and old-log sweeping for AccountPoolManager.
// Extracted so pure countdown queries and filesystem log retention stay
// self-contained and keep AccountPoolManager well within the file budget.
import { existsSync, readdirSync, rmSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { baseModelSlug, effectiveFamilyCooldown, effectiveFamilyQuota, type ManagedAccount, type ModelFamily } from '../../common/pool-types.ts'
import { is5hQuotaBenched, isWeeklyQuotaBenched, effectiveQuotaGateClearedAt, isAccountCriticalAuth } from '../../common/quota-bench.ts'
import { LOW_QUOTA_5H, LOW_QUOTA_WEEKLY } from './selection.ts'

/** 429 cooldowns are disabled: no account ever has a cooldown reset countdown. */
export function earliestResetCountdown(
  _accounts: readonly ManagedAccount[],
  _family: ModelFamily,
  _now = Date.now(),
): number | null {
  return null
}

/**
 * Earliest moment ANY enabled account could serve `family` again (quota-window
 * resets only; 429 cooldowns are disabled).
 */
export function earliestAvailableCountdown(
  accounts: readonly ManagedAccount[],
  family: ModelFamily,
  now = Date.now(),
  _model?: string,
): number | null {
  let earliest: number | null = null
  const bump = (at: number | null): void => {
    if (at === null || Number.isNaN(at) || at <= now) return
    if (earliest === null || at < earliest) earliest = at
  }
  const parseFutureReset = (iso: string | undefined): number | null => {
    if (typeof iso !== 'string' || iso === '') return null
    const ms = Date.parse(iso)
    return !Number.isNaN(ms) && ms > now ? ms : null
  }
  for (const acc of accounts) {
    if (!acc.enabled || isAccountCriticalAuth(acc)) continue
    let accountUnblockAt: number | null = null
    let indefiniteBlock = false
    const requireAtLeast = (ms: number | null): void => {
      if (ms === null) {
        indefiniteBlock = true
        return
      }
      if (accountUnblockAt === null || ms > accountUnblockAt) accountUnblockAt = ms
    }
    const quota = effectiveFamilyQuota(acc, family)
    const clearedAt = effectiveQuotaGateClearedAt(acc, family)
    if (is5hQuotaBenched(quota, clearedAt, now)) {
      requireAtLeast(parseFutureReset(quota?.resetTime))
    }
    if (isWeeklyQuotaBenched(quota, clearedAt, now)) {
      requireAtLeast(parseFutureReset(quota?.weeklyResetTime))
    }
    if (!indefiniteBlock && accountUnblockAt !== null) bump(accountUnblockAt)
  }
  return earliest !== null ? Math.max(0, (earliest as number) - now) : null
}

/**
 * Sweep `cli-*.log` files older than `maxDays` across managed account homes
 * plus the system `~/.gemini/antigravity-cli/log` directory.
 *
 * `extraLogDirs` carries directories outside those homes — the plugin's own
 * `logs/` directory holding the `acp-*.log` files the ACP transport asks agy
 * to write (`--log-file`). They follow the same retention window so a long
 * lived persistent session cannot accumulate logs forever.
 */
export function sweepOldAgyLogs(
  accounts: readonly ManagedAccount[],
  systemHome: string,
  maxDays = 7,
  now = Date.now(),
  extraLogDirs: readonly string[] = [],
): number {
  const maxAgeMs = Math.max(1, maxDays) * 86_400_000
  let removed = 0
  const targetLogDirs = [join(systemHome, '.gemini', 'antigravity-cli', 'log')]
  for (const acc of accounts) {
    if (acc.dir) {
      targetLogDirs.push(join(acc.dir, '.gemini', 'antigravity-cli', 'log'))
    }
  }
  for (const extra of extraLogDirs) targetLogDirs.push(extra)
  for (const logDir of targetLogDirs) {
    if (!existsSync(logDir)) continue
    try {
      for (const f of readdirSync(logDir)) {
        if (!f.endsWith('.log')) continue
        if (!f.startsWith('cli-') && !f.startsWith('acp-')) continue
        const fp = join(logDir, f)
        try {
          const st = statSync(fp)
          if (now - st.mtimeMs > maxAgeMs) {
            rmSync(fp, { force: true })
            removed++
          }
        } catch {
          // Ignore file error
        }
      }
    } catch {
      // Ignore dir error
    }
  }
  return removed
}

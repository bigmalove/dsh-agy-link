// Model-scoped cooldown bookkeeping — the "second dimension" of availability.
//
// A model family groups several quota buckets. `google` owns both the text
// models and the image model (`gemini-3.1-flash-image`), and Google meters the
// image bucket separately. Cooling the FAMILY for an image 429 is therefore
// wrong: it pauses text models that still have quota. This module owns the
// per-model half of the rules; `cooldowns[family]` keeps its meaning.
import type { FamilyCooldownState, ManagedAccount } from '../../common/pool-types.ts'
import { baseModelSlug } from '../../common/pool-types.ts'
import { isModelScopedQuotaFailure, parseResetDurationMs } from '../../common/types.ts'

/** Cooldown ceiling inputs shared with family-scoped recording. */
export interface CooldownBudget {
  defaultCooldownMs: number
  maxCooldownMs: number
}

/**
 * 429 cooldowns are disabled: always return `now` (0ms penalty).
 */
export function cooldownUntilFor(
  _budget: CooldownBudget,
  _failures: number,
  _reason: string,
  _serverResetTime?: string,
  now = Date.now(),
): number {
  return now
}

/** 429 model-scoped cooldowns are disabled: clear any stale bucket and return null. */
export function applyModelFailure(
  acc: ManagedAccount,
  model: string,
  _reason: string,
  _serverResetTime: string | undefined,
  _budget: CooldownBudget,
  _now = Date.now(),
): FamilyCooldownState | null {
  const key = baseModelSlug(model)
  if (key !== '' && acc.modelCooldowns?.[key] !== undefined) {
    delete acc.modelCooldowns[key]
  }
  return null
}

/** 429 model-scoped cooldowns are disabled: always false. */
export function hasModelCooldown(_acc: ManagedAccount, _model: string, _now = Date.now()): boolean {
  return false
}

/** Clear one model's cooldown; returns true when something changed. */
export function clearModelCooldown(acc: ManagedAccount, model: string): boolean {
  const key = baseModelSlug(model)
  if (key === '' || acc.modelCooldowns?.[key] === undefined) return false
  delete acc.modelCooldowns[key]
  return true
}

/**
 * Migration: earlier builds cooled the whole FAMILY on a model-scoped 429
 * (image quota). Drop exactly those legacy entries; genuine family cooldowns
 * have unrelated reasons and stay.
 */
export function dropLegacyModelScopedFamilyCooldowns(accounts: readonly ManagedAccount[]): number {
  let dropped = 0
  for (const acc of accounts) {
    const cooldowns = acc.cooldowns
    if (!cooldowns) continue
    for (const family of Object.keys(cooldowns) as Array<keyof typeof cooldowns>) {
      const cd = cooldowns[family]
      if (cd && isModelScopedQuotaFailure(cd.reason)) {
        delete cooldowns[family]
        dropped += 1
      }
    }
  }
  return dropped
}

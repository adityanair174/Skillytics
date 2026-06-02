import { describe, expect, it } from 'vitest';
import {
  applyAttributeGains,
  calculateUpdatedStreak,
  createInitialAttributes,
  getLevelFromXp,
  getNextLevelXp,
  mergeAttributeDeltas,
} from './progression';

describe('progression rules', () => {
  it('creates starting attributes by skill level', () => {
    expect(createInitialAttributes('Beginner').pace).toBe(45);
    expect(createInitialAttributes('Intermediate').strength).toBe(60);
    expect(createInitialAttributes('Competitive').reaction).toBe(70);
  });

  it('caps attributes at 99', () => {
    const updated = applyAttributeGains(createInitialAttributes('Competitive'), {
      pace: 40,
      stamina: 50,
    });

    expect(updated.pace).toBe(99);
    expect(updated.stamina).toBe(99);
  });

  it('calculates level thresholds deterministically', () => {
    expect(getLevelFromXp(0)).toBe(1);
    expect(getLevelFromXp(100)).toBe(2);
    expect(getLevelFromXp(250)).toBe(3);
    expect(getLevelFromXp(1000)).toBe(6);
    expect(getLevelFromXp(1350)).toBe(7);
    expect(getNextLevelXp(1000)).toBe(1350);
  });

  it('merges attribute deltas', () => {
    expect(mergeAttributeDeltas({ pace: 1 }, { pace: 2, stamina: 3 })).toEqual({
      pace: 3,
      stamina: 3,
    });
  });

  it('increments streak once per new day and resets after a gap', () => {
    expect(calculateUpdatedStreak(null, '2026-06-02', 0)).toMatchObject({
      currentStreak: 1,
      incremented: true,
      reset: false,
    });

    expect(calculateUpdatedStreak('2026-06-02', '2026-06-02', 1)).toMatchObject({
      currentStreak: 1,
      incremented: false,
      reset: false,
    });

    expect(calculateUpdatedStreak('2026-06-02', '2026-06-03', 1)).toMatchObject({
      currentStreak: 2,
      incremented: true,
      reset: false,
    });

    expect(calculateUpdatedStreak('2026-06-02', '2026-06-05', 4)).toMatchObject({
      currentStreak: 1,
      incremented: true,
      reset: true,
    });
  });
});

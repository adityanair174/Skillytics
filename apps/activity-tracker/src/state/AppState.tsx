import React, { createContext, useContext, useEffect, useMemo, useState } from 'react';
import { MISSIONS } from '../data/missions';
import {
  applyAttributeGains,
  buildRewards,
  calculateUpdatedStreak,
  createInitialAttributes,
  createInitialProgress,
  createSessionRecord,
  getLevelFromXp,
} from '../lib/progression';
import { loadPersistedState, savePersistedState } from '../lib/storage';
import type {
  AttributeMap,
  MissionDefinition,
  PersistedAppState,
  PlayerProfile,
  ProgressState,
  RewardRecord,
  SessionCommitPayload,
  SessionCommitResult,
  SessionRecord,
} from '../types/models';

interface OnboardingInput {
  name: string;
  position: PlayerProfile['position'];
  dominantFoot: PlayerProfile['dominantFoot'];
  trainingGoal: PlayerProfile['trainingGoal'];
  skillLevel: PlayerProfile['skillLevel'];
}

interface AppStateContextValue {
  isHydrated: boolean;
  profile: PlayerProfile | null;
  attributes: AttributeMap | null;
  progress: ProgressState;
  sessions: SessionRecord[];
  rewards: RewardRecord[];
  createProfile: (input: OnboardingInput) => void;
  saveCompletedSession: (payload: SessionCommitPayload) => SessionCommitResult;
  getTodaysMission: () => MissionDefinition | null;
}

const defaultPersistedState: PersistedAppState = {
  profile: null,
  attributes: null,
  progress: createInitialProgress(),
  sessions: [],
  rewards: [],
};

const AppStateContext = createContext<AppStateContextValue | undefined>(undefined);

export function AppProvider({ children }: { children: React.ReactNode }) {
  const [isHydrated, setIsHydrated] = useState(false);
  const [profile, setProfile] = useState<PlayerProfile | null>(defaultPersistedState.profile);
  const [attributes, setAttributes] = useState<AttributeMap | null>(defaultPersistedState.attributes);
  const [progress, setProgress] = useState<ProgressState>(defaultPersistedState.progress);
  const [sessions, setSessions] = useState<SessionRecord[]>(defaultPersistedState.sessions);
  const [rewards, setRewards] = useState<RewardRecord[]>(defaultPersistedState.rewards);

  useEffect(() => {
    async function hydrate() {
      const stored = await loadPersistedState();
      if (stored) {
        setProfile(stored.profile);
        setAttributes(stored.attributes);
        setProgress(stored.progress);
        setSessions(stored.sessions);
        setRewards(stored.rewards);
      }
      setIsHydrated(true);
    }

    hydrate();
  }, []);

  useEffect(() => {
    if (!isHydrated) {
      return;
    }

    const stateToPersist: PersistedAppState = {
      profile,
      attributes,
      progress,
      sessions,
      rewards,
    };

    savePersistedState(stateToPersist).catch(() => undefined);
  }, [attributes, isHydrated, profile, progress, rewards, sessions]);

  function createProfile(input: OnboardingInput) {
    const now = new Date().toISOString();
    const nextProfile: PlayerProfile = {
      id: `player-${Date.now()}`,
      createdAt: now,
      ...input,
    };
    setProfile(nextProfile);
    setAttributes(createInitialAttributes(input.skillLevel));
    setProgress(createInitialProgress());
    setSessions([]);
    setRewards([]);
  }

  function saveCompletedSession(payload: SessionCommitPayload): SessionCommitResult {
    if (!attributes) {
      throw new Error('Cannot save a session before onboarding');
    }

    const sessionId = `session-${Date.now()}`;
    const session = createSessionRecord({
      sessionId,
      ...payload,
    });
    const nextAttributes = applyAttributeGains(attributes, payload.attributeDelta);
    const streakUpdate = calculateUpdatedStreak(
      progress.lastCompletedSessionDate,
      payload.dateLocal,
      progress.currentStreak,
    );
    const nextProgress: ProgressState = {
      totalXp: progress.totalXp + payload.earnedXp,
      level: getLevelFromXp(progress.totalXp + payload.earnedXp),
      currentStreak: streakUpdate.currentStreak,
      lastCompletedSessionDate: streakUpdate.lastCompletedSessionDate,
      sessionsCompletedCount: progress.sessionsCompletedCount + 1,
    };
    const nextRewards = [...rewards, ...buildRewards(payload.completedDrillIds, sessionId, payload.completedAt)];
    const nextSessions = [session, ...sessions];

    setAttributes(nextAttributes);
    setProgress(nextProgress);
    setRewards(nextRewards);
    setSessions(nextSessions);

    return {
      session,
      progress: nextProgress,
      attributes: nextAttributes,
      rewards: nextRewards,
      streakIncremented: streakUpdate.incremented,
      streakReset: streakUpdate.reset,
    };
  }

  function getTodaysMission() {
    return profile ? MISSIONS[profile.trainingGoal] : null;
  }

  const value = useMemo<AppStateContextValue>(
    () => ({
      isHydrated,
      profile,
      attributes,
      progress,
      sessions,
      rewards,
      createProfile,
      saveCompletedSession,
      getTodaysMission,
    }),
    [attributes, isHydrated, profile, progress, rewards, sessions],
  );

  return <AppStateContext.Provider value={value}>{children}</AppStateContext.Provider>;
}

export function useAppState() {
  const context = useContext(AppStateContext);
  if (!context) {
    throw new Error('useAppState must be used inside AppProvider');
  }
  return context;
}

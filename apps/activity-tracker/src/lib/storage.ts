import AsyncStorage from '@react-native-async-storage/async-storage';
import type { CvDrillPersonalBest, PersistedAppState } from '../types/models';

const STORAGE_KEY = 'skillytics.activity-tracker.v1';
const CV_LAB_PERSONAL_BESTS_KEY = 'skillytics.activity-tracker.cv-lab.personal-bests.v1';

export async function loadPersistedState(): Promise<PersistedAppState | null> {
  const raw = await AsyncStorage.getItem(STORAGE_KEY);
  return raw ? (JSON.parse(raw) as PersistedAppState) : null;
}

export async function savePersistedState(state: PersistedAppState): Promise<void> {
  await AsyncStorage.setItem(STORAGE_KEY, JSON.stringify(state));
}

export async function loadCvDrillPersonalBest(drillId: string): Promise<CvDrillPersonalBest | null> {
  const raw = await AsyncStorage.getItem(CV_LAB_PERSONAL_BESTS_KEY);
  if (!raw) {
    return null;
  }

  const allBests = JSON.parse(raw) as Record<string, CvDrillPersonalBest>;
  return allBests[drillId] ?? null;
}

export async function saveCvDrillPersonalBest(best: CvDrillPersonalBest): Promise<void> {
  const raw = await AsyncStorage.getItem(CV_LAB_PERSONAL_BESTS_KEY);
  const allBests = raw ? (JSON.parse(raw) as Record<string, CvDrillPersonalBest>) : {};
  allBests[best.drillId] = best;
  await AsyncStorage.setItem(CV_LAB_PERSONAL_BESTS_KEY, JSON.stringify(allBests));
}

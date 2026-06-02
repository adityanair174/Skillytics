import AsyncStorage from '@react-native-async-storage/async-storage';
import type { PersistedAppState } from '../types/models';

const STORAGE_KEY = 'skillytics.activity-tracker.v1';

export async function loadPersistedState(): Promise<PersistedAppState | null> {
  const raw = await AsyncStorage.getItem(STORAGE_KEY);
  return raw ? (JSON.parse(raw) as PersistedAppState) : null;
}

export async function savePersistedState(state: PersistedAppState): Promise<void> {
  await AsyncStorage.setItem(STORAGE_KEY, JSON.stringify(state));
}

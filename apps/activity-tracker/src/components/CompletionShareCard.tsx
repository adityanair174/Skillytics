import React from 'react';
import { StyleSheet, Text, View } from 'react-native';
import { ATTRIBUTE_LABELS } from '../constants/options';
import type { AttributeDelta, PlayerProfile, ProgressState } from '../types/models';
import { Pill, SectionCard } from './Ui';

export function CompletionShareCard({
  profile,
  progress,
  earnedXp,
  earnedRewards,
  attributeDelta,
  streakIncremented,
}: {
  profile: PlayerProfile;
  progress: ProgressState;
  earnedXp: number;
  earnedRewards: string[];
  attributeDelta: AttributeDelta;
  streakIncremented: boolean;
}) {
  const attributeEntries = Object.entries(attributeDelta);

  return (
    <SectionCard style={styles.card}>
      <View style={styles.header}>
        <Text style={styles.title}>Session complete</Text>
        <Pill label={`Lv ${progress.level}`} active />
      </View>
      <Text style={styles.name}>{profile.name}</Text>
      <Text style={styles.meta}>{profile.position} • {profile.trainingGoal}</Text>

      <View style={styles.heroRow}>
        <View style={styles.heroBox}>
          <Text style={styles.heroValue}>+{earnedXp}</Text>
          <Text style={styles.heroLabel}>Session XP</Text>
        </View>
        <View style={styles.heroBox}>
          <Text style={styles.heroValue}>{progress.currentStreak}</Text>
          <Text style={styles.heroLabel}>Day streak</Text>
        </View>
      </View>

      <View style={styles.listBlock}>
        <Text style={styles.blockTitle}>Rewards earned</Text>
        {earnedRewards.map((reward) => (
          <Text key={reward} style={styles.listItem}>• {reward}</Text>
        ))}
      </View>

      <View style={styles.listBlock}>
        <Text style={styles.blockTitle}>Attribute gains</Text>
        {attributeEntries.map(([key, value]) => (
          <Text key={key} style={styles.listItem}>• {ATTRIBUTE_LABELS[key as keyof typeof ATTRIBUTE_LABELS]} +{value}</Text>
        ))}
      </View>

      <Text style={styles.footer}>
        {streakIncremented ? 'Streak updated today.' : 'Streak unchanged — already counted today.'}
      </Text>
    </SectionCard>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: '#ffffff',
    borderColor: '#0f172a',
    borderWidth: 2,
  },
  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  title: {
    fontSize: 28,
    fontWeight: '900',
    color: '#0f172a',
  },
  name: {
    fontSize: 20,
    fontWeight: '800',
    color: '#166534',
  },
  meta: {
    color: '#334155',
    fontSize: 14,
    fontWeight: '600',
  },
  heroRow: {
    flexDirection: 'row',
    gap: 12,
  },
  heroBox: {
    flex: 1,
    borderRadius: 16,
    backgroundColor: '#f8fafc',
    borderWidth: 1,
    borderColor: '#cbd5e1',
    padding: 14,
    alignItems: 'center',
  },
  heroValue: {
    fontSize: 26,
    fontWeight: '900',
    color: '#0f172a',
  },
  heroLabel: {
    fontSize: 12,
    color: '#64748b',
    fontWeight: '700',
  },
  listBlock: {
    gap: 6,
  },
  blockTitle: {
    fontSize: 15,
    fontWeight: '800',
    color: '#0f172a',
  },
  listItem: {
    fontSize: 14,
    color: '#334155',
  },
  footer: {
    marginTop: 4,
    fontSize: 13,
    fontWeight: '700',
    color: '#166534',
  },
});

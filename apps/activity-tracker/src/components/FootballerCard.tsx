import React from 'react';
import { StyleSheet, Text, View } from 'react-native';
import { ATTRIBUTE_LABELS } from '../constants/options';
import { getNextLevelXp } from '../lib/progression';
import type { AttributeMap, PlayerProfile, ProgressState } from '../types/models';
import { BodyText, Pill, ProgressBar, SectionCard, Subheading } from './Ui';

export function FootballerCard({
  profile,
  progress,
  attributes,
}: {
  profile: PlayerProfile;
  progress: ProgressState;
  attributes: AttributeMap;
}) {
  const nextLevelXp = getNextLevelXp(progress.totalXp);
  const xpProgress = nextLevelXp === progress.totalXp ? 100 : (progress.totalXp / nextLevelXp) * 100;

  return (
    <SectionCard style={styles.card}>
      <View style={styles.rowBetween}>
        <View style={styles.identityWrap}>
          <Text style={styles.name}>{profile.name}</Text>
          <BodyText muted>
            {profile.position} • {profile.dominantFoot}-footed • {profile.trainingGoal}
          </BodyText>
        </View>
        <Pill label={`Lv ${progress.level}`} active />
      </View>

      <View style={styles.statsRow}>
        <View style={styles.statBox}>
          <Text style={styles.statValue}>{progress.totalXp}</Text>
          <Text style={styles.statLabel}>Total XP</Text>
        </View>
        <View style={styles.statBox}>
          <Text style={styles.statValue}>{progress.currentStreak}</Text>
          <Text style={styles.statLabel}>Day streak</Text>
        </View>
        <View style={styles.statBox}>
          <Text style={styles.statValue}>{progress.sessionsCompletedCount}</Text>
          <Text style={styles.statLabel}>Sessions</Text>
        </View>
      </View>

      <View style={styles.progressBlock}>
        <View style={styles.rowBetween}>
          <Subheading>Road to next level</Subheading>
          <Text style={styles.progressText}>{progress.totalXp} / {nextLevelXp} XP</Text>
        </View>
        <ProgressBar progress={xpProgress} />
      </View>

      <View style={styles.attributeGrid}>
        {Object.entries(attributes).map(([key, value]) => (
          <View key={key} style={styles.attributeItem}>
            <Text style={styles.attributeLabel}>{ATTRIBUTE_LABELS[key as keyof AttributeMap]}</Text>
            <Text style={styles.attributeValue}>{value}</Text>
          </View>
        ))}
      </View>
    </SectionCard>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: '#0f172a',
    borderColor: '#1e293b',
  },
  rowBetween: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    gap: 12,
  },
  identityWrap: {
    flex: 1,
    gap: 6,
  },
  name: {
    fontSize: 24,
    fontWeight: '800',
    color: '#f8fafc',
  },
  statsRow: {
    flexDirection: 'row',
    gap: 12,
  },
  statBox: {
    flex: 1,
    borderRadius: 16,
    backgroundColor: '#1e293b',
    padding: 12,
    alignItems: 'center',
  },
  statValue: {
    fontSize: 22,
    fontWeight: '800',
    color: '#f8fafc',
  },
  statLabel: {
    fontSize: 12,
    color: '#cbd5e1',
  },
  progressBlock: {
    gap: 10,
  },
  progressText: {
    fontSize: 12,
    fontWeight: '700',
    color: '#cbd5e1',
  },
  attributeGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 10,
  },
  attributeItem: {
    width: '47%',
    borderRadius: 14,
    backgroundColor: '#1e293b',
    padding: 12,
  },
  attributeLabel: {
    fontSize: 12,
    color: '#cbd5e1',
  },
  attributeValue: {
    marginTop: 4,
    fontSize: 20,
    fontWeight: '800',
    color: '#f8fafc',
  },
});

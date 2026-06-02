import React from 'react';
import { StyleSheet, Text, View } from 'react-native';
import type { ActiveMissionState, DrillDefinition } from '../types/models';
import { BodyText, Pill, PrimaryButton, Screen, SecondaryButton, SectionCard, Subheading } from '../components/Ui';

function formatSeconds(totalSeconds: number) {
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${minutes}:${`${seconds}`.padStart(2, '0')}`;
}

export function ActiveSessionScreen({
  currentDrill,
  missionDrills,
  activeMission,
  onStart,
  onPause,
  onResume,
  onCompleteDrill,
  onFinishSession,
}: {
  currentDrill: DrillDefinition;
  missionDrills: DrillDefinition[];
  activeMission: ActiveMissionState;
  onStart: () => void;
  onPause: () => void;
  onResume: () => void;
  onCompleteDrill: () => void;
  onFinishSession: () => void;
}) {
  const completedCount = activeMission.completedDrillIds.length;

  return (
    <Screen>
      <SectionCard>
        <Pill active label={`Drill ${activeMission.currentDrillIndex + 1} of ${missionDrills.length}`} />
        <Subheading>{currentDrill.name}</Subheading>
        <BodyText muted>{currentDrill.trainingGoal} focus</BodyText>
        <View style={styles.timerWrap}>
          <Text style={styles.timerText}>{formatSeconds(activeMission.remainingSeconds)}</Text>
          <Text style={styles.timerHint}>{activeMission.timerStatus.toUpperCase()}</Text>
        </View>
        <BodyText>Session XP banked: {activeMission.earnedXp}</BodyText>
        <BodyText>Completed drills: {completedCount}</BodyText>
      </SectionCard>

      <SectionCard>
        <Subheading>Instructions</Subheading>
        {currentDrill.instructions.map((step) => (
          <Text key={step} style={styles.listItem}>• {step}</Text>
        ))}
      </SectionCard>

      <View style={styles.buttonStack}>
        {activeMission.timerStatus === 'idle' ? <PrimaryButton onPress={onStart} title="Start drill" /> : null}
        {activeMission.timerStatus === 'running' ? <SecondaryButton onPress={onPause} title="Pause drill" /> : null}
        {activeMission.timerStatus === 'paused' ? <SecondaryButton onPress={onResume} title="Resume drill" /> : null}
        <PrimaryButton onPress={onCompleteDrill} title="Complete drill" />
        {completedCount > 0 && completedCount < missionDrills.length ? (
          <SecondaryButton onPress={onFinishSession} title="Finish session now" />
        ) : null}
      </View>
    </Screen>
  );
}

const styles = StyleSheet.create({
  timerWrap: {
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
    borderRadius: 20,
    backgroundColor: '#0f172a',
    paddingVertical: 20,
  },
  timerText: {
    fontSize: 44,
    fontWeight: '900',
    color: '#f8fafc',
  },
  timerHint: {
    fontSize: 13,
    fontWeight: '800',
    color: '#86efac',
  },
  listItem: {
    color: '#334155',
    fontSize: 15,
    lineHeight: 22,
    marginBottom: 8,
  },
  buttonStack: {
    gap: 12,
  },
});

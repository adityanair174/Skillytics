import React from 'react';
import { StyleSheet, Text, View } from 'react-native';
import type { DrillDefinition } from '../types/models';
import { BodyText, Pill, PrimaryButton, Screen, SecondaryButton, SectionCard, Subheading } from '../components/Ui';

export function DrillDetailScreen({
  drill,
  onBack,
  onStartMission,
}: {
  drill: DrillDefinition;
  onBack: () => void;
  onStartMission: () => void;
}) {
  return (
    <Screen>
      <SecondaryButton onPress={onBack} title="Back to mission" />
      <SectionCard>
        <Pill active label={drill.trainingGoal} />
        <Subheading>{drill.name}</Subheading>
        <BodyText muted>{Math.round(drill.durationSeconds / 60)} min drill</BodyText>
        <BodyText>XP reward: {drill.xpReward}</BodyText>
        <BodyText>Attribute gains:</BodyText>
        <View style={styles.list}>
          {Object.entries(drill.attributeGains).map(([key, value]) => (
            <Text key={key} style={styles.listItem}>• {key} +{value}</Text>
          ))}
        </View>
      </SectionCard>

      <SectionCard>
        <Subheading>How to run it</Subheading>
        <View style={styles.list}>
          {drill.instructions.map((step) => (
            <Text key={step} style={styles.listItem}>• {step}</Text>
          ))}
        </View>
        {drill.equipmentNeeded?.length ? (
          <BodyText muted>Equipment: {drill.equipmentNeeded.join(', ')}</BodyText>
        ) : null}
      </SectionCard>

      <PrimaryButton onPress={onStartMission} title="Start today's mission" />
    </Screen>
  );
}

const styles = StyleSheet.create({
  list: {
    gap: 8,
  },
  listItem: {
    color: '#334155',
    fontSize: 15,
    lineHeight: 22,
  },
});

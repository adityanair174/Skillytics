import React, { useMemo, useState } from 'react';
import { StyleSheet, View } from 'react-native';
import { DOMINANT_FEET, POSITIONS, SKILL_LEVELS, TRAINING_GOALS } from '../constants/options';
import { useAppState } from '../state/AppState';
import type { DominantFoot, Position, SkillLevel, TrainingGoal } from '../types/models';
import {
  AppTextInput,
  BodyText,
  FieldLabel,
  Heading,
  PrimaryButton,
  Screen,
  SectionCard,
  SelectOption,
  Subheading,
} from '../components/Ui';

export function OnboardingScreen() {
  const { createProfile } = useAppState();
  const [name, setName] = useState('');
  const [position, setPosition] = useState<Position>('Forward');
  const [dominantFoot, setDominantFoot] = useState<DominantFoot>('Right');
  const [trainingGoal, setTrainingGoal] = useState<TrainingGoal>('Finishing');
  const [skillLevel, setSkillLevel] = useState<SkillLevel>('Beginner');

  const canContinue = useMemo(() => name.trim().length > 0, [name]);

  return (
    <Screen>
      <Heading>Build your footballer</Heading>
      <BodyText muted>
        Milestone 1 keeps this simple: create a local player profile, get one mission, finish drills, and watch your card improve.
      </BodyText>

      <SectionCard>
        <Subheading>Player profile</Subheading>
        <View style={styles.fieldGroup}>
          <FieldLabel>Name</FieldLabel>
          <AppTextInput placeholder="Enter your first name" value={name} onChangeText={setName} />
        </View>

        <View style={styles.fieldGroup}>
          <FieldLabel>Position</FieldLabel>
          <View style={styles.optionGrid}>
            {POSITIONS.map((option) => (
              <SelectOption key={option} label={option} onPress={() => setPosition(option)} selected={position === option} />
            ))}
          </View>
        </View>

        <View style={styles.fieldGroup}>
          <FieldLabel>Dominant foot</FieldLabel>
          <View style={styles.optionGrid}>
            {DOMINANT_FEET.map((option) => (
              <SelectOption key={option} label={option} onPress={() => setDominantFoot(option)} selected={dominantFoot === option} />
            ))}
          </View>
        </View>

        <View style={styles.fieldGroup}>
          <FieldLabel>Training goal</FieldLabel>
          <View style={styles.optionGrid}>
            {TRAINING_GOALS.map((option) => (
              <SelectOption key={option} label={option} onPress={() => setTrainingGoal(option)} selected={trainingGoal === option} />
            ))}
          </View>
        </View>

        <View style={styles.fieldGroup}>
          <FieldLabel>Skill level</FieldLabel>
          <View style={styles.optionGrid}>
            {SKILL_LEVELS.map((option) => (
              <SelectOption key={option} label={option} onPress={() => setSkillLevel(option)} selected={skillLevel === option} />
            ))}
          </View>
        </View>

        <PrimaryButton
          disabled={!canContinue}
          onPress={() =>
            createProfile({
              name: name.trim(),
              position,
              dominantFoot,
              trainingGoal,
              skillLevel,
            })
          }
          containerStyle={!canContinue ? styles.disabledButton : undefined}
          title="Save profile and start"
        />
      </SectionCard>
    </Screen>
  );
}

const styles = StyleSheet.create({
  fieldGroup: {
    gap: 8,
  },
  optionGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 10,
  },
  disabledButton: {
    opacity: 0.45,
  },
});

import React from 'react';
import { Text, View } from 'react-native';
import { CompletionShareCard } from '../components/CompletionShareCard';
import { BodyText, PrimaryButton, Screen, SecondaryButton, SectionCard, Subheading } from '../components/Ui';
import type { AttributeMap, PlayerProfile, ProgressState, SessionRecord } from '../types/models';

export function CompletionScreen({
  profile,
  progress,
  attributes,
  session,
  streakIncremented,
  onBackHome,
  onOpenProgress,
}: {
  profile: PlayerProfile;
  progress: ProgressState;
  attributes: AttributeMap;
  session: SessionRecord;
  streakIncremented: boolean;
  onBackHome: () => void;
  onOpenProgress: () => void;
}) {
  return (
    <Screen>
      <SectionCard>
        <Subheading>Mission summary</Subheading>
        <BodyText>Completed drills: {session.completedDrillIds.length}</BodyText>
        <BodyText>Session XP: +{session.earnedXp}</BodyText>
        <BodyText>Total XP: {progress.totalXp}</BodyText>
        <BodyText>Streak result: {streakIncremented ? 'Incremented' : 'Already counted today'}</BodyText>
        <View>
          {session.earnedRewards.map((reward) => (
            <Text key={reward}>• {reward}</Text>
          ))}
        </View>
      </SectionCard>

      <CompletionShareCard
        attributeDelta={session.attributeDelta}
        earnedRewards={session.earnedRewards}
        earnedXp={session.earnedXp}
        profile={profile}
        progress={progress}
        streakIncremented={streakIncremented}
      />

      <SectionCard>
        <Subheading>Updated card snapshot</Subheading>
        <BodyText>Level {progress.level} • Streak {progress.currentStreak} • Sessions {progress.sessionsCompletedCount}</BodyText>
        <BodyText>Top line attributes: Pace {attributes.pace}, Ball Control {attributes.ballControl}, Reaction {attributes.reaction}</BodyText>
      </SectionCard>

      <PrimaryButton onPress={onOpenProgress} title="View footballer card" />
      <SecondaryButton onPress={onBackHome} title="Back home" />
    </Screen>
  );
}

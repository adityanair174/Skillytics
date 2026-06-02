import React from 'react';
import { FootballerCard } from '../components/FootballerCard';
import { BodyText, Screen, SecondaryButton } from '../components/Ui';
import type { AttributeMap, PlayerProfile, ProgressState } from '../types/models';

export function ProgressScreen({
  profile,
  progress,
  attributes,
  onBack,
}: {
  profile: PlayerProfile;
  progress: ProgressState;
  attributes: AttributeMap;
  onBack: () => void;
}) {
  return (
    <Screen>
      <SecondaryButton onPress={onBack} title="Back home" />
      <FootballerCard attributes={attributes} profile={profile} progress={progress} />
      <BodyText muted>
        Your footballer card updates from local milestone 1 progress only. No backend, sync, or external analytics are connected.
      </BodyText>
    </Screen>
  );
}

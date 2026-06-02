import React, { useEffect, useMemo, useState } from 'react';
import { StyleSheet, Text, View } from 'react-native';
import { FootballerCard } from '../components/FootballerCard';
import { BodyText, Heading, Pill, PrimaryButton, Screen, SecondaryButton, SectionCard, Subheading } from '../components/Ui';
import { DRILLS_BY_ID } from '../data/drills';
import { getMissionDrills, getTodayLocalKey, mergeAttributeDeltas } from '../lib/progression';
import { useAppState } from '../state/AppState';
import type { ActiveMissionState, DrillDefinition, SessionCommitResult, SessionRecord } from '../types/models';
import { ActiveSessionScreen } from './ActiveSessionScreen';
import { CompletionScreen } from './CompletionScreen';
import { CvLabScreen } from './CvLabScreen';
import { DrillDetailScreen } from './DrillDetailScreen';
import { ProgressScreen } from './ProgressScreen';

type ViewState = 'home' | 'detail' | 'session' | 'completion' | 'progress' | 'cv-lab';

export function HomeScreen() {
  const { profile, attributes, progress, getTodaysMission, saveCompletedSession } = useAppState();
  const [view, setView] = useState<ViewState>('home');
  const [selectedDrill, setSelectedDrill] = useState<DrillDefinition | null>(null);
  const [activeMission, setActiveMission] = useState<ActiveMissionState | null>(null);
  const [completionResult, setCompletionResult] = useState<{ result: SessionCommitResult; session: SessionRecord } | null>(null);

  const mission = getTodaysMission();
  const missionDrills = useMemo(() => (mission ? getMissionDrills(mission.drillIds) : []), [mission]);
  const currentDrill = activeMission ? missionDrills[activeMission.currentDrillIndex] : null;

  useEffect(() => {
    if (!activeMission || activeMission.timerStatus !== 'running') {
      return;
    }

    const interval = setInterval(() => {
      setActiveMission((previous) => {
        if (!previous || previous.timerStatus !== 'running') {
          return previous;
        }
        if (previous.remainingSeconds <= 1) {
          return { ...previous, remainingSeconds: 0, timerStatus: 'paused' };
        }
        return { ...previous, remainingSeconds: previous.remainingSeconds - 1 };
      });
    }, 1000);

    return () => clearInterval(interval);
  }, [activeMission]);

  if (!profile || !attributes || !mission) {
    return null;
  }

  const currentMission = mission;

  function startMission() {
    const firstDrill = DRILLS_BY_ID[currentMission.drillIds[0]];
    setActiveMission({
      id: `active-${Date.now()}`,
      missionId: currentMission.id,
      startedAt: new Date().toISOString(),
      dateLocal: getTodayLocalKey(),
      currentDrillIndex: 0,
      completedDrillIds: [],
      earnedXp: 0,
      earnedRewards: [],
      attributeDelta: {},
      timerStatus: 'idle',
      remainingSeconds: firstDrill.durationSeconds,
    });
    setView('session');
  }

  function startCurrentDrill() {
    setActiveMission((previous) => (previous ? { ...previous, timerStatus: 'running' } : previous));
  }

  function pauseCurrentDrill() {
    setActiveMission((previous) => (previous ? { ...previous, timerStatus: 'paused' } : previous));
  }

  function resumeCurrentDrill() {
    setActiveMission((previous) => (previous ? { ...previous, timerStatus: 'running' } : previous));
  }

  function completeDrill() {
    if (!activeMission || !currentDrill) {
      return;
    }

    const nextCompletedIds = [...activeMission.completedDrillIds, currentDrill.id];
    const nextEarnedRewards = [...activeMission.earnedRewards, currentDrill.rewardLabel];
    const nextAttributeDelta = mergeAttributeDeltas(activeMission.attributeDelta, currentDrill.attributeGains);
    const nextEarnedXp = activeMission.earnedXp + currentDrill.xpReward;
    const nextIndex = activeMission.currentDrillIndex + 1;

    if (nextIndex >= missionDrills.length) {
      const result = saveCompletedSession({
        missionId: activeMission.missionId,
        startedAt: activeMission.startedAt,
        completedAt: new Date().toISOString(),
        completedDrillIds: nextCompletedIds,
        earnedXp: nextEarnedXp,
        earnedRewards: nextEarnedRewards,
        attributeDelta: nextAttributeDelta,
        dateLocal: activeMission.dateLocal,
      });
      setCompletionResult({ result, session: result.session });
      setActiveMission(null);
      setView('completion');
      return;
    }

    const nextDrill = missionDrills[nextIndex];
    setActiveMission({
      ...activeMission,
      currentDrillIndex: nextIndex,
      completedDrillIds: nextCompletedIds,
      earnedRewards: nextEarnedRewards,
      attributeDelta: nextAttributeDelta,
      earnedXp: nextEarnedXp,
      timerStatus: 'idle',
      remainingSeconds: nextDrill.durationSeconds,
    });
  }

  function finishSessionNow() {
    if (!activeMission || activeMission.completedDrillIds.length === 0) {
      return;
    }

    const result = saveCompletedSession({
      missionId: activeMission.missionId,
      startedAt: activeMission.startedAt,
      completedAt: new Date().toISOString(),
      completedDrillIds: activeMission.completedDrillIds,
      earnedXp: activeMission.earnedXp,
      earnedRewards: activeMission.earnedRewards,
      attributeDelta: activeMission.attributeDelta,
      dateLocal: activeMission.dateLocal,
    });
    setCompletionResult({ result, session: result.session });
    setActiveMission(null);
    setView('completion');
  }

  if (view === 'detail' && selectedDrill) {
    return <DrillDetailScreen drill={selectedDrill} onBack={() => setView('home')} onStartMission={startMission} />;
  }

  if (view === 'session' && activeMission && currentDrill) {
    return (
      <ActiveSessionScreen
        activeMission={activeMission}
        currentDrill={currentDrill}
        missionDrills={missionDrills}
        onCompleteDrill={completeDrill}
        onFinishSession={finishSessionNow}
        onPause={pauseCurrentDrill}
        onResume={resumeCurrentDrill}
        onStart={startCurrentDrill}
      />
    );
  }

  if (view === 'completion' && completionResult) {
    return (
      <CompletionScreen
        attributes={completionResult.result.attributes}
        onBackHome={() => setView('home')}
        onOpenProgress={() => setView('progress')}
        profile={profile}
        progress={completionResult.result.progress}
        session={completionResult.session}
        streakIncremented={completionResult.result.streakIncremented}
      />
    );
  }

  if (view === 'progress') {
    return <ProgressScreen attributes={attributes} onBack={() => setView('home')} profile={profile} progress={progress} />;
  }

  if (view === 'cv-lab') {
    return <CvLabScreen onBack={() => setView('home')} />;
  }

  return (
    <Screen>
      <Heading>Welcome back, {profile.name}</Heading>
      <BodyText muted>Today’s mission is tailored to your {profile.trainingGoal.toLowerCase()} goal.</BodyText>

      <FootballerCard attributes={attributes} profile={profile} progress={progress} />

      <SectionCard>
        <Pill active label={`${progress.currentStreak} day streak`} />
        <Subheading>{mission.title}</Subheading>
        <BodyText>{mission.headline}</BodyText>
        <View style={styles.drillList}>
          {missionDrills.map((drill, index) => (
            <PressableDrill
              key={drill.id}
              drill={drill}
              index={index}
              onOpen={() => {
                setSelectedDrill(drill);
                setView('detail');
              }}
            />
          ))}
        </View>
        <PrimaryButton onPress={startMission} title="Start today's mission" />
      </SectionCard>

      <SectionCard>
        <Subheading>Quick actions</Subheading>
        <SecondaryButton onPress={() => setView('progress')} title="Open footballer card" />
        <SecondaryButton onPress={() => setView('cv-lab')} title="Open CV Lab prototype" />
      </SectionCard>

      <SectionCard>
        <Pill active label="CV Lab" />
        <Subheading>Lateral shuffle prototype</Subheading>
        <BodyText muted>
          Browser-camera drill validation for one lateral shuffle between two virtual cones. This stays separate from normal mission completion.
        </BodyText>
        <SecondaryButton onPress={() => setView('cv-lab')} title="Launch lateral shuffle lab" />
      </SectionCard>
    </Screen>
  );
}

function PressableDrill({
  drill,
  index,
  onOpen,
}: {
  drill: DrillDefinition;
  index: number;
  onOpen: () => void;
}) {
  return (
    <SectionCard style={styles.drillCard}>
      <Text style={styles.drillIndex}>Drill {index + 1}</Text>
      <Subheading>{drill.name}</Subheading>
      <BodyText muted>{Math.round(drill.durationSeconds / 60)} min • +{drill.xpReward} XP</BodyText>
      <SecondaryButton onPress={onOpen} title="View drill details" />
    </SectionCard>
  );
}

const styles = StyleSheet.create({
  drillList: {
    gap: 12,
  },
  drillCard: {
    backgroundColor: '#f8fafc',
  },
  drillIndex: {
    fontSize: 12,
    fontWeight: '800',
    color: '#166534',
    textTransform: 'uppercase',
  },
});

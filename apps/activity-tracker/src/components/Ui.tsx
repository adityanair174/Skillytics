import React from 'react';
import {
  Pressable,
  ScrollView,
  StyleProp,
  StyleSheet,
  Text,
  TextInput,
  View,
  ViewStyle,
  type GestureResponderEvent,
  type TextInputProps,
  type ViewProps,
} from 'react-native';

interface ButtonProps {
  title: string;
  onPress?: ((event: GestureResponderEvent) => void) | null;
  disabled?: boolean;
  containerStyle?: StyleProp<ViewStyle>;
}

export function Screen({ children, style, ...props }: ViewProps) {
  return (
    <ScrollView contentContainerStyle={[styles.screen, style]} {...props}>
      {children}
    </ScrollView>
  );
}

export function SectionCard({ children, style, ...props }: ViewProps) {
  return (
    <View style={[styles.card, style]} {...props}>
      {children}
    </View>
  );
}

export function Heading({ children }: { children: React.ReactNode }) {
  return <Text style={styles.heading}>{children}</Text>;
}

export function Subheading({ children }: { children: React.ReactNode }) {
  return <Text style={styles.subheading}>{children}</Text>;
}

export function BodyText({ children, muted = false }: { children: React.ReactNode; muted?: boolean }) {
  return <Text style={[styles.bodyText, muted && styles.muted]}>{children}</Text>;
}

export function PrimaryButton({
  title,
  containerStyle,
  onPress,
  disabled,
}: ButtonProps) {
  return (
    <Pressable disabled={disabled} onPress={onPress} style={[styles.primaryButton, disabled && styles.disabled, containerStyle]}>
      <Text style={styles.primaryButtonText}>{title}</Text>
    </Pressable>
  );
}

export function SecondaryButton({
  title,
  containerStyle,
  onPress,
  disabled,
}: ButtonProps) {
  return (
    <Pressable disabled={disabled} onPress={onPress} style={[styles.secondaryButton, disabled && styles.disabled, containerStyle]}>
      <Text style={styles.secondaryButtonText}>{title}</Text>
    </Pressable>
  );
}

export function Pill({ label, active = false }: { label: string; active?: boolean }) {
  return <Text style={[styles.pill, active && styles.pillActive]}>{label}</Text>;
}

export function FieldLabel({ children }: { children: React.ReactNode }) {
  return <Text style={styles.fieldLabel}>{children}</Text>;
}

export function AppTextInput(props: TextInputProps) {
  return <TextInput placeholderTextColor="#94a3b8" style={styles.input} {...props} />;
}

export function SelectOption({
  label,
  selected,
  onPress,
}: {
  label: string;
  selected: boolean;
  onPress: () => void;
}) {
  return (
    <Pressable style={({ pressed }) => [styles.selectOption, selected && styles.selectOptionSelected, pressed && styles.pressed]} onPress={onPress}>
      <Text style={[styles.selectOptionText, selected && styles.selectOptionTextSelected]}>{label}</Text>
    </Pressable>
  );
}

export function ProgressBar({ progress }: { progress: number }) {
  return (
    <View style={styles.progressTrack}>
      <View style={[styles.progressFill, { width: `${Math.max(0, Math.min(progress, 100))}%` }]} />
    </View>
  );
}

const styles = StyleSheet.create({
  screen: {
    flexGrow: 1,
    gap: 16,
    paddingHorizontal: 20,
    paddingTop: 20,
    paddingBottom: 32,
    backgroundColor: '#f8fafc',
  },
  card: {
    gap: 12,
    backgroundColor: '#ffffff',
    borderRadius: 20,
    padding: 18,
    borderWidth: 1,
    borderColor: '#e2e8f0',
  },
  heading: {
    fontSize: 28,
    fontWeight: '800',
    color: '#0f172a',
  },
  subheading: {
    fontSize: 18,
    fontWeight: '700',
    color: '#0f172a',
  },
  bodyText: {
    fontSize: 15,
    lineHeight: 22,
    color: '#334155',
  },
  muted: {
    color: '#64748b',
  },
  primaryButton: {
    alignItems: 'center',
    justifyContent: 'center',
    minHeight: 52,
    borderRadius: 16,
    backgroundColor: '#16a34a',
    paddingHorizontal: 18,
  },
  primaryButtonText: {
    color: '#ffffff',
    fontSize: 16,
    fontWeight: '800',
  },
  secondaryButton: {
    alignItems: 'center',
    justifyContent: 'center',
    minHeight: 52,
    borderRadius: 16,
    backgroundColor: '#eff6ff',
    borderWidth: 1,
    borderColor: '#bfdbfe',
    paddingHorizontal: 18,
  },
  secondaryButtonText: {
    color: '#1d4ed8',
    fontSize: 16,
    fontWeight: '700',
  },
  pressed: {
    opacity: 0.82,
  },
  disabled: {
    opacity: 0.45,
  },
  pill: {
    alignSelf: 'flex-start',
    borderRadius: 999,
    backgroundColor: '#e2e8f0',
    paddingHorizontal: 12,
    paddingVertical: 6,
    fontSize: 12,
    fontWeight: '700',
    color: '#334155',
  },
  pillActive: {
    backgroundColor: '#dcfce7',
    color: '#166534',
  },
  fieldLabel: {
    fontSize: 14,
    fontWeight: '700',
    color: '#0f172a',
  },
  input: {
    minHeight: 52,
    borderRadius: 16,
    borderWidth: 1,
    borderColor: '#cbd5e1',
    backgroundColor: '#ffffff',
    paddingHorizontal: 14,
    color: '#0f172a',
    fontSize: 16,
  },
  selectOption: {
    minHeight: 46,
    alignItems: 'center',
    justifyContent: 'center',
    borderRadius: 14,
    borderWidth: 1,
    borderColor: '#cbd5e1',
    backgroundColor: '#ffffff',
    paddingHorizontal: 12,
  },
  selectOptionSelected: {
    borderColor: '#16a34a',
    backgroundColor: '#dcfce7',
  },
  selectOptionText: {
    fontSize: 14,
    fontWeight: '600',
    color: '#334155',
  },
  selectOptionTextSelected: {
    color: '#166534',
  },
  progressTrack: {
    height: 10,
    borderRadius: 999,
    overflow: 'hidden',
    backgroundColor: '#dbeafe',
  },
  progressFill: {
    height: '100%',
    backgroundColor: '#2563eb',
  },
});

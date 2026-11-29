import { Monitor, Moon, Sun } from 'lucide-react';
import type { ThemePreference } from '../hooks/useTheme';

export function ThemeToggle({ preference, onChange }: { preference: ThemePreference; onChange: (value: ThemePreference) => void }) {
  return (
    <div className="theme-toggle" role="group" aria-label="Color theme">
      {([
        { value: 'light', label: 'Use light theme', Icon: Sun },
        { value: 'dark', label: 'Use dark theme', Icon: Moon },
        { value: 'system', label: 'Use system theme', Icon: Monitor },
      ] as const).map(({ value, label, Icon }) => (
        <button key={value} type="button" aria-label={label} title={label} aria-pressed={preference === value} onClick={() => onChange(value)}>
          <Icon size={15} strokeWidth={1.7} aria-hidden="true" />
        </button>
      ))}
    </div>
  );
}

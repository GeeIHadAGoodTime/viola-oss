import { beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom/vitest';
import SettingsModal from './SettingsModal';

const harness = vi.hoisted(() => ({
  settings: {}, loading: false, saving: false, error: null,
  devices: { input: [], output: [] }, playlists: [],
  updateSettings: vi.fn(() => Promise.resolve(true)),
  syncPlaylists: vi.fn(), renamePlaylist: vi.fn(), setDefaultPlaylist: vi.fn(),
  deletePlaylist: vi.fn(), clearError: vi.fn(), refreshDevices: vi.fn(), refreshPlaylists: vi.fn(),
}));
const saveSettingsWithSnapshot = async values => {
  await harness.updateSettings(values);
  harness.settings = { ...values };
  return { ok: true, settings: harness.settings };
};

vi.mock('../hooks/useSettings', () => ({ useSettings: () => ({ ...harness, saveSettingsWithSnapshot }) }));
vi.mock('../hooks/useViolaApi', () => ({
  apiFetch: vi.fn(() => Promise.resolve({})),
  authFetch: vi.fn(() => Promise.resolve({ ok: true, json: () => Promise.resolve({}) })),
}));
vi.mock('./AccountTab', () => ({ default: () => null, CalendarSettings: () => null }));
vi.mock('./MessagingTab', () => ({ default: () => null }));
vi.mock('./ai/CodexAuthCard', () => ({ default: () => null }));

async function openVoice(settings = {}) {
  harness.settings = { theme: 'dark', ai_source: 'managed', ...settings };
  render(<SettingsModal isOpen onClose={vi.fn()} />);
  fireEvent.click(screen.getByRole('button', { name: 'Voice' }));
  return screen.findByRole('switch', { name: 'Quiet hours' });
}
async function save() {
  fireEvent.click(screen.getByRole('button', { name: /save changes/i }));
  await waitFor(() => expect(harness.updateSettings).toHaveBeenCalled());
  return harness.updateSettings.mock.calls.at(-1)[0];
}

describe('SettingsModal quiet hours', () => {
  beforeEach(() => harness.updateSettings.mockClear());

  it('is off, with no times, when nothing is saved', async () => {
    expect(await openVoice()).not.toBeChecked();
    expect(screen.queryByLabelText('Quiet hours start')).not.toBeInTheDocument();
  });

  it('turns on and saves the chosen times', async () => {
    fireEvent.click(await openVoice({ quiet_hours_enabled: false, quiet_hours_start: '22:00', quiet_hours_end: '07:00' }));
    fireEvent.change(screen.getByLabelText('Quiet hours start'), { target: { value: '21:30' } });
    fireEvent.change(screen.getByLabelText('Quiet hours end'), { target: { value: '06:15' } });
    expect(await save()).toMatchObject({ quiet_hours_enabled: true, quiet_hours_start: '21:30', quiet_hours_end: '06:15' });
  });

  it('shows a saved "on" and can turn it off', async () => {
    const toggle = await openVoice({ quiet_hours_enabled: true, quiet_hours_start: '23:00', quiet_hours_end: '05:00' });
    expect(toggle).toBeChecked();
    expect(screen.getByLabelText('Quiet hours start')).toHaveValue('23:00');
    fireEvent.click(toggle);
    expect((await save()).quiet_hours_enabled).toBe(false);
  });

  it('never saves an empty time and warns when both times match', async () => {
    await openVoice({ quiet_hours_enabled: true, quiet_hours_start: '22:00', quiet_hours_end: '07:00' });
    const start = screen.getByLabelText('Quiet hours start');
    fireEvent.change(start, { target: { value: '' } });
    expect(start).toHaveValue('22:00');
    fireEvent.change(start, { target: { value: '07:00' } });
    expect(screen.getByRole('note')).toHaveTextContent('quiet hours will not run');
  });
});

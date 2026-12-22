import React from 'react';
import PropTypes from 'prop-types';
import { THEME, getCurrentThemeMode } from '../../config';
import SectionDivider from './SectionDivider';
import SettingRow from './SettingRow';
import Toggle from './Toggle';

const theme = THEME;
const DEFAULT_START = '22:00';
const DEFAULT_END = '07:00';

/**
 * Settings > Voice > Quiet Hours. Off by default (core.constants
 * QUIET_HOURS_DEFAULT_ENABLED): it also makes Viola harder to wake, so it only
 * runs for people who turned it on. The times show only while it is on.
 */
function QuietHoursSettings({ enabled, start, end, onChange }) {
  const from = start || DEFAULT_START;
  const until = end || DEFAULT_END;
  // Built on each render: applyTheme changes theme.colors in place.
  const mode = getCurrentThemeMode();
  const timeInputStyle = {
    boxSizing: 'border-box',
    padding: '10px 14px',
    minHeight: '44px',
    borderRadius: '12px',
    border: `1px solid ${theme.colors.borderLight}`,
    backgroundColor: theme.colors.bgCard,
    color: theme.colors.textPrimary,
    colorScheme: mode === 'system' ? 'light dark' : mode,
    fontSize: '14px',
  };
  // A cleared time field reports ''; keep the last real time instead of saving it.
  const changeTime = (key) => (event) => {
    if (event.target.value) onChange(key, event.target.value);
  };

  return (
    <>
      <SettingRow
        title="Quiet Hours"
        description="During the hours you choose, Viola speaks more softly, holds most notifications until later, and needs a clearer wake word"
      >
        <Toggle
          checked={enabled}
          onChange={(value) => onChange('quiet_hours_enabled', value)}
          ariaLabel="Quiet hours"
        />
      </SettingRow>
      {enabled && (
        <>
          <SectionDivider />
          <SettingRow title="From">
            <input
              type="time"
              aria-label="Quiet hours start"
              value={from}
              onChange={changeTime('quiet_hours_start')}
              style={timeInputStyle}
            />
          </SettingRow>
          <SettingRow title="Until">
            <input
              type="time"
              aria-label="Quiet hours end"
              value={until}
              onChange={changeTime('quiet_hours_end')}
              style={timeInputStyle}
            />
          </SettingRow>
          {from === until && (
            <div role="note" style={{ padding: '0 20px 16px', color: theme.colors.textMuted, fontSize: '13px' }}>
              The start and end are the same, so quiet hours will not run.
            </div>
          )}
        </>
      )}
    </>
  );
}

QuietHoursSettings.propTypes = {
  enabled: PropTypes.bool.isRequired,
  start: PropTypes.string,
  end: PropTypes.string,
  onChange: PropTypes.func.isRequired,
};

export default QuietHoursSettings;

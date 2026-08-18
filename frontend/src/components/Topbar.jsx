/* The top bar carries the current subject and real system state. Nothing else.

   What used to be here and is gone, all of it because there is no auth:

     - a profile block reading "Race Engineer / Team Alpha" behind a 👤 avatar.
       There is no account, no team and no session, so it named a person who does
       not exist.
     - two notification bells. Notifications are addressed to somebody; with no
       identity there is nobody to address, and warnings from a run belong on the
       run, which is where they now are.
     - a hardcoded 08:15:32 clock and a hardcoded "18°C Light Rain". The clock now
       ticks. The weather is gone rather than faked -- no live weather source is
       wired to this UI yet, and inventing one next to a real prediction is the
       fastest way to make the real number look invented too. */

import { useEffect, useState } from 'react';
import { ArrowLeft, Activity, Menu } from 'lucide-react';

function Clock() {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => {
    const id = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(id);
  }, []);
  return (
    <div className="flex-col topbar-clock">
      <span className="text-sm font-mono font-bold">{now.toLocaleTimeString()}</span>
      <span className="text-xs text-dim">Local time</span>
    </div>
  );
}

export default function Topbar({ health, source, result, onReset, onToggleNav }) {
  const ok = health?.status === 'ok';
  const degraded = health?.status === 'degraded';

  return (
    <header className="topbar px-4 sm:px-6 flex items-center justify-between gap-3 h-16 shrink-0 border-b border-[var(--line)] bg-[var(--bg)]">
      <div className="flex items-center gap-3 min-w-0">
        <button
          className="icon-btn mobile-nav-toggle p-1.5 rounded hover:bg-[var(--panel-hover)] transition-colors"
          onClick={onToggleNav}
          aria-label="Open menu"
        >
          <Menu size={20} />
        </button>
        {result && (
          <button className="icon-btn p-1.5 rounded hover:bg-[var(--panel-hover)] transition-colors" onClick={onReset} aria-label="Back to home">
            <ArrowLeft size={18} />
          </button>
        )}
        <div className="min-w-0">
          <h2 className="topbar-title text-base sm:text-lg md:text-xl font-bold truncate">
            {result ? source?.label : 'Track condition analysis'}
          </h2>
          <div className="text-xs text-dim truncate hidden sm:block">
            {result
              ? `${result.summary.n_frames} frames · ${result.summary.duration_s.toFixed(0)}s · sampled every ${result.summary.interval_s}s · mode ${result.mode}`
              : 'Open tool — no sign-in, nothing stored'}
          </div>
        </div>
      </div>

      <div className="flex items-center gap-2 sm:gap-4 shrink-0">
        {result && (
          <button className="text-xs sm:text-sm px-3 py-1.5 rounded bg-[var(--panel-hover)] hover:bg-[var(--line)] transition-colors" onClick={onReset}>New analysis</button>
        )}

        <div className="health-pill flex items-center gap-2 px-3 py-1 rounded-full bg-white/5 border border-[var(--line)]" title={health?.detail ?? ''}>
          <span className={`status-dot ${ok ? '' : degraded ? 'amber' : 'red'}`} />
          <div className="flex flex-col">
            <span
              className="text-xs font-bold leading-tight"
              style={{ color: ok ? 'var(--green)' : degraded ? 'var(--amber)' : 'var(--red)' }}
            >
              {ok ? 'READY' : degraded ? 'DEGRADED' : 'OFFLINE'}
            </span>
            <span className="text-[0.6rem] text-dim flex items-center gap-1">
              <Activity size={9} /> API
            </span>
          </div>
        </div>

        <Clock />
      </div>
    </header>
  );
}

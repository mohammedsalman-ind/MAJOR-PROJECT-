/* Warnings the analysis itself raised.

   Renamed from "Alerts" and stripped of its "View All" button. Both implied a
   notification feed belonging to someone -- there is no account here, so there is
   no history and no elsewhere to view. These are the caveats attached to this one
   run, and this is all of them. */

import { AlertTriangle, CheckCircle2 } from 'lucide-react';

export default function AlertsWidget({ warnings }) {
  const list = warnings ?? [];

  return (
    <div className="widget h-full">
      <div className="widget-header">
        <span>Caveats on this run</span>
        {list.length > 0 && <span className="text-xs text-dim">{list.length}</span>}
      </div>

      {list.length === 0 ? (
        <div className="widget-empty">
          <CheckCircle2 size={20} style={{ color: 'var(--green)' }} />
          <p className="text-sm">The backend flagged nothing about this run.</p>
        </div>
      ) : (
        <div className="alert-list">
          {list.map((w, i) => (
            <div key={i} className="alert-item">
              <div className="alert-icon" style={{ background: 'var(--amber-dim)', color: 'var(--amber)' }}>
                <AlertTriangle size={13} />
              </div>
              <span className="text-sm">{w}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

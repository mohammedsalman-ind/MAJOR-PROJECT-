/* Brand, what the service is running, and where the code lives.

   The nav that used to be here listed nine destinations -- Live Cameras, Track
   Map, Predictions, AI Race Engineer, Strategy Simulator, Analytics, Alerts,
   Settings -- and eight of them rendered "Page under construction". Two of those
   only make sense with an account at all: Settings has no user whose preferences
   it could store, and Alerts has no inbox to deliver to. The rest were views of
   the one analysis, so they are panels on the page rather than routes.

   What replaces them is the thing a visitor with no account actually needs: proof
   the backend is alive, and what model is about to run. Status is bound to
   /health and /model -- the old version drew a permanently green "Weather API
   Connected" dot for a weather API this frontend never called. */

import { Code2, Boxes, Database, X } from 'lucide-react';

function Dot({ ok, warn }) {
  return <span className={`status-dot ${ok ? '' : warn ? 'amber' : 'red'}`} />;
}

export default function Sidebar({ health, model, races, isOpen, onClose }) {
  const apiOk = health?.status === 'ok';
  const backboneOk = health?.backbone_loaded;

  return (
    <>
      <div
        className={`sidebar-backdrop ${isOpen ? 'open' : ''}`}
        onClick={onClose}
        aria-hidden="true"
      />
      <aside className={`sidebar ${isOpen ? 'open' : ''}`}>
        <div className="brand" style={{ position: 'relative' }}>
          {onClose && (
            <button
              className="icon-btn sidebar-close-btn"
              onClick={onClose}
              aria-label="Close sidebar"
              style={{ position: 'absolute', right: 0, top: 0 }}
            >
              <X size={18} />
            </button>
          )}
          <div className="brand-title">
            WEATHER <span className="red">WHIPLASH</span>
          </div>
          <div className="brand-subtitle">Track condition from video</div>
        </div>

      <div className="side-block">
        <div className="side-title">What's loaded</div>
        <div className="side-row">
          <Dot ok={apiOk} warn={health?.status === 'degraded'} />
          <span>{apiOk ? 'API ready' : health?.status === 'degraded' ? 'API degraded' : 'API unreachable'}</span>
        </div>
        <div className="side-row">
          <Dot ok={backboneOk} warn={!backboneOk && apiOk} />
          <span>
            {backboneOk ? 'Backbone in memory' : 'Backbone loads on first run'}
          </span>
        </div>
        <div className="side-row">
          <Dot ok={races.length > 0} />
          <span>{races.length} races extracted</span>
        </div>
      </div>

      {model && (
        <div className="side-block">
          <div className="side-title">Model</div>
          <div className="side-kv">
            <Boxes size={13} className="text-dim" />
            <span className="font-mono text-xs truncate" title={model.backbone}>
              {model.backbone}
            </span>
          </div>
          <div className="side-kv">
            <Database size={13} className="text-dim" />
            <span className="text-xs">
              {model.head} · {model.feature_dim}-dim
            </span>
          </div>
          <div className="side-note">
            Trained on {model.n_races} races, {model.n_train.toLocaleString()} frames.
            The left {Math.round(model.crop_left_frac * 100)}% of every frame is cropped
            away so the model cannot read the timing tower.
          </div>
        </div>
      )}

      <div className="sidebar-bottom">
        <a
          className="side-link"
          href="https://huggingface.co/facebook/dinov2-base"
          target="_blank"
          rel="noreferrer"
        >
          <Boxes size={14} /> facebook/dinov2-base
        </a>
        <a
          className="side-link"
          href="https://github.com/Naman-27072004/GP"
          target="_blank"
          rel="noreferrer"
        >
          <Code2 size={14} /> Source
        </a>
        <div className="side-fine">
          Open tool. No accounts, no cookies, nothing stored between visits.
        </div>
      </div>
    </aside>
  </>
);
}

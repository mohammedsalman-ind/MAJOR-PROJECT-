/* Bring your own footage.

   `analyseVideo` has been in api.js since the first cut and nothing ever called
   it, which meant the only thing a visitor could do was replay races we had
   already scored. With no auth there is no other way to make the tool feel like
   it belongs to whoever opened it, so this is the second entry point and it sits
   at the same level as the dataset rather than in a menu.

   Mode defaults to `raw` because the backend does, and for the same reason: most
   footage anyone has to hand is edited highlights, where the timeline is cuts and
   the state machine's slope would be fiction. The radio says so out loud instead
   of letting someone pick `temporal` and read a confident lie. */

import { useRef, useState } from 'react';
import { UploadCloud, Film, X } from 'lucide-react';

const ALLOWED = ['.mp4', '.mkv', '.mov', '.webm', '.avi'];
const MAX_BYTES = 600 * 1024 * 1024;

const mb = (b) => `${(b / (1024 * 1024)).toFixed(1)} MB`;

export default function VideoDrop({ onSubmit, disabled }) {
  const [file, setFile] = useState(null);
  const [interval, setInterval] = useState(1.0);
  const [mode, setMode] = useState('raw');
  const [hover, setHover] = useState(false);
  const [reject, setReject] = useState(null);
  const input = useRef(null);

  function accept(f) {
    if (!f) return;
    const dot = f.name.lastIndexOf('.');
    const ext = dot === -1 ? '' : f.name.slice(dot).toLowerCase();
    if (!ALLOWED.includes(ext)) {
      setReject(`${ext || 'that'} is not a video format this accepts — ${ALLOWED.join(', ')}.`);
      return;
    }
    if (f.size > MAX_BYTES) {
      setReject(`${mb(f.size)} is over the 600 MB limit.`);
      return;
    }
    setReject(null);
    setFile(f);
  }

  return (
    <div className="widget entry-card">
      <div className="widget-header">
        <span>Analyse your own clip</span>
      </div>

      <p className="entry-lede">
        Any trackside or onboard footage. It is scored in memory and the upload is
        deleted when the job finishes — nothing is kept, because there is no
        account to keep it under.
      </p>

      <div
        className={`dropzone ${hover ? 'hover' : ''} ${file ? 'filled' : ''}`}
        onDragOver={(e) => { e.preventDefault(); setHover(true); }}
        onDragLeave={() => setHover(false)}
        onDrop={(e) => {
          e.preventDefault();
          setHover(false);
          accept(e.dataTransfer.files?.[0]);
        }}
        onClick={() => !file && input.current?.click()}
      >
        <input
          ref={input}
          type="file"
          accept={ALLOWED.join(',')}
          hidden
          onChange={(e) => accept(e.target.files?.[0])}
        />
        {file ? (
          <div className="dropzone-file">
            <Film size={18} className="text-muted" />
            <div className="flex-col" style={{ minWidth: 0 }}>
              <span className="text-sm font-medium truncate">{file.name}</span>
              <span className="text-xs text-dim">{mb(file.size)}</span>
            </div>
            <button
              className="icon-btn"
              aria-label="Remove file"
              onClick={(e) => { e.stopPropagation(); setFile(null); }}
            >
              <X size={14} />
            </button>
          </div>
        ) : (
          <>
            <UploadCloud size={26} className="text-dim" />
            <span className="text-sm">Drop a video here, or click to browse</span>
            <span className="text-xs text-dim">{ALLOWED.join(' · ')} — up to 600 MB</span>
          </>
        )}
      </div>

      {reject && <div className="text-xs" style={{ color: 'var(--red)' }}>{reject}</div>}

      <div className="opt">
        <label className="opt-label" htmlFor="vd-interval">Sample every</label>
        <select
          id="vd-interval"
          value={interval}
          onChange={(e) => setInterval(Number(e.target.value))}
        >
          <option value={0.5}>0.5 s — slow, dense</option>
          <option value={1}>1 s — default</option>
          <option value={2}>2 s</option>
          <option value={5}>5 s — quick look</option>
        </select>
      </div>

      <fieldset className="opt-modes">
        <legend className="opt-label">Read the trend?</legend>
        <label className={mode === 'raw' ? 'sel' : ''}>
          <input type="radio" checked={mode === 'raw'} onChange={() => setMode('raw')} />
          <div>
            <b>Per-frame only</b>
            <span>Right for highlights. Cuts make a trend meaningless.</span>
          </div>
        </label>
        <label className={mode === 'temporal' ? 'sel' : ''}>
          <input type="radio" checked={mode === 'temporal'} onChange={() => setMode('temporal')} />
          <div>
            <b>Trend and tyre call</b>
            <span>Only for continuous footage on one unbroken clock.</span>
          </div>
        </label>
      </fieldset>

      <button
        className="primary w-full"
        disabled={!file || disabled}
        onClick={() => onSubmit(file, { interval, mode })}
      >
        {disabled ? 'API unavailable' : 'Analyse clip'}
      </button>
    </div>
  );
}
